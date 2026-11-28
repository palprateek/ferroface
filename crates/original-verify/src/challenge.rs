use super::{Error, Input, LivenessFailure as Failure, Measurements, Outcome, Status, separation};
use omafaze_original_attention::head_pose;
use omafaze_original_recognition::Face;
use std::time::Duration;

const SETTLE: Duration = Duration::from_secs(5);
const ANSWER: Duration = Duration::from_millis(2500);
const TOO_FAST: Duration = Duration::from_millis(150);
const LOST: Duration = Duration::from_secs(1);

#[derive(Clone, Copy, PartialEq)]
enum Place {
    Center,
    Left,
    Right,
}

impl Place {
    fn other(self) -> Self {
        match self {
            Self::Center => Self::Center,
            Self::Left => Self::Right,
            Self::Right => Self::Left,
        }
    }

    fn at(self, yaw: f32) -> bool {
        match self {
            Self::Center => yaw.abs() <= 0.15,
            Self::Left => yaw >= 0.18,
            Self::Right => yaw <= -0.18,
        }
    }

    fn prompt(self) -> Status {
        match self {
            Self::Center => Status::TurnBack,
            Self::Left => Status::TurnLeft,
            Self::Right => Status::TurnRight,
        }
    }
}

enum Phase {
    Settle {
        start: Duration,
        since: Duration,
        count: u32,
        pause: Duration,
        yaw: f32,
    },
    Hold {
        start: Duration,
        since: Duration,
        pause: Duration,
        target: Place,
    },
    Answer {
        asked: Duration,
        target: Place,
    },
}

pub(super) enum Progress {
    Wait,
    Prompt(Status),
    End(Outcome),
}

pub(super) struct Challenge {
    threshold: f64,
    box_: [f32; 4],
    seen: Duration,
    yaw: f32,
    place: Place,
    step: usize,
    random: [u8; 8],
    phase: Phase,
    /// The final identity score of a completed challenge, kept as evidence
    /// for the broker instead of being discarded with the verdict.
    score: Option<f64>,
}

impl Challenge {
    pub(super) fn begin(
        now: Duration,
        face: Face,
        threshold: f64,
        entropy: &mut impl FnMut(&mut [u8]) -> bool,
    ) -> Result<Option<Self>, Error> {
        let [yaw, _] = head_pose(&face).map_err(|_| Error::Models)?;
        let mut random = [0];
        if !entropy(&mut random) {
            return Ok(None);
        }
        Ok(Some(Self {
            threshold,
            box_: face.bounds,
            seen: now,
            yaw,
            place: Place::Center,
            step: 0,
            random: [0; 8],
            phase: Phase::Settle {
                start: now,
                since: now,
                count: 0,
                pause: pause(0.4, 0.6, random[0]),
                yaw,
            },
            score: None,
        }))
    }

    /// The score that completed the challenge, if it completed with a match.
    pub(super) fn score(&self) -> Option<f64> {
        self.score
    }

    pub(super) fn observe(
        &mut self,
        now: Duration,
        min_width: f32,
        input: Input<'_>,
        models: &mut impl Measurements,
        entropy: &mut impl FnMut(&mut [u8]) -> bool,
    ) -> Result<Progress, Error> {
        // The original challenge has its own timers once the scan reaches
        // the required streak. A caller can still cancel the request.
        if matches!(input, Input::Deadline) {
            return Ok(Progress::End(Outcome::Timeout));
        }
        match self.phase {
            Phase::Settle { start, .. } if now - start > SETTLE => {
                return Ok(Progress::End(Outcome::Unsettled));
            }
            Phase::Hold {
                since,
                pause,
                target,
                ..
            } if now - since >= pause => {
                self.phase = Phase::Answer { asked: now, target };
                return Ok(Progress::Prompt(target.prompt()));
            }
            Phase::Hold { start, pause, .. } if now - start > ANSWER + pause => {
                return Ok(failed(Failure::Slow));
            }
            Phase::Answer { asked, .. } if now - asked > ANSWER => {
                return Ok(failed(Failure::Slow));
            }
            _ => {}
        }
        if now - self.seen > LOST {
            return Ok(failed(Failure::Lost));
        }
        let Input::Frame(frame) = input else {
            return Ok(Progress::Wait);
        };
        let found = models.detect(frame, 0.0)?;
        let Some(face) = found.largest.filter(|f| f.bounds[2] >= min_width * 0.8) else {
            return Ok(Progress::Wait);
        };
        if found.count > 1 {
            return Ok(Progress::End(Outcome::Crowd));
        }
        if separation(face.bounds, self.box_) > 0.35 * self.box_[2] {
            return Ok(failed(Failure::Lost));
        }
        self.box_ = face.bounds;
        self.seen = now;
        let [yaw, _] = head_pose(&face).map_err(|_| Error::Models)?;
        let turn = yaw - self.yaw;
        match &mut self.phase {
            Phase::Settle {
                since,
                count,
                pause,
                yaw: matched,
                ..
            } => {
                if !Place::Center.at(yaw - *matched) {
                    *count = 0;
                    return Ok(Progress::Wait);
                }
                if *count == 0 {
                    *since = now;
                    self.yaw = yaw;
                } else {
                    self.yaw = self.yaw * 0.8 + yaw * 0.2;
                }
                *count = count.saturating_add(1);
                if *count >= 3 && now - *since >= *pause {
                    if !entropy(&mut self.random) {
                        return Ok(failed(Failure::Lost));
                    }
                    self.hold(now);
                }
            }
            Phase::Hold { since, .. } => {
                if !self.place.at(turn) {
                    *since = now;
                }
            }
            Phase::Answer { asked, target } => {
                if target.at(turn) {
                    if now - *asked < TOO_FAST {
                        return Ok(failed(Failure::Early));
                    }
                    self.place = *target;
                    self.step += 1;
                    if self.step >= 3 && self.place == Place::Center {
                        let identity = models.identity(frame, &face)?;
                        if !identity.score.is_finite() {
                            return Err(Error::Models);
                        }
                        self.score = Some(identity.score);
                        return Ok(if identity.score < self.threshold {
                            failed(Failure::Identity)
                        } else {
                            Progress::End(Outcome::Match)
                        });
                    }
                    self.hold(now);
                } else {
                    let wrong = if self.place == Place::Center {
                        target.other()
                    } else if *target == Place::Center {
                        self.place.other()
                    } else {
                        Place::Center
                    };
                    if (wrong == Place::Left && turn >= 0.25)
                        || (wrong == Place::Right && turn <= -0.25)
                    {
                        return Ok(failed(Failure::Wrong));
                    }
                }
            }
        }
        Ok(Progress::Wait)
    }

    fn hold(&mut self, now: Duration) {
        let bit = self.random[self.step] & 1 != 0;
        let target = if self.step == 3 {
            Place::Center
        } else if self.place == Place::Center {
            if bit { Place::Left } else { Place::Right }
        } else if bit {
            self.place.other()
        } else {
            Place::Center
        };
        self.phase = Phase::Hold {
            start: now,
            since: now,
            target,
            pause: pause(0.15, 0.3, self.random[4 + self.step]),
        };
    }
}

fn pause(base: f64, span: f64, byte: u8) -> Duration {
    Duration::from_secs_f64(base + f64::from(byte) / 255.0 * span)
}

fn failed(reason: Failure) -> Progress {
    Progress::End(Outcome::Liveness(reason))
}
