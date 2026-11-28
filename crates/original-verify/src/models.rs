use super::{Camera, Config, Error, Measurements};
use omafaze_original_attention::{Assessment, Attention, Calibration, Lane, RgbLiveness, Verdict};
use omafaze_original_enrollment::Gallery;
use omafaze_original_frame::Frame;
use omafaze_original_recognition::{Detection, Face, Recognition};
use omafaze_original_scorer::Match;
use ort::environment::Environment;
use std::path::Path;

type EyeConfirmation = Box<dyn FnMut(&Frame, &Face) -> bool>;

/// Concrete model path for the candidate scanner. `Gallery` is the
/// candidate's separate fresh-enrollment payload, supplied by the caller.
pub struct VerificationModels<'a> {
    camera: Camera,
    gallery: &'a Gallery,
    recognition: Recognition,
    attention: Option<Attention>,
    liveness: Option<RgbLiveness>,
    eye_confirmation: Option<EyeConfirmation>,
}

impl<'a> VerificationModels<'a> {
    pub fn open(
        env: &Environment,
        dir: &Path,
        cfg: Config,
        gallery: &'a Gallery,
    ) -> Result<Self, Error> {
        let (recognition, attention, liveness) = std::thread::scope(|scope| {
            let h_rec = scope.spawn(|| Recognition::open(env, dir).map_err(|_| Error::Models));
            let h_att = scope.spawn(|| {
                cfg.attention
                    .then(|| Attention::open(env, dir))
                    .transpose()
                    .map_err(|_| Error::Models)
            });
            let h_live = scope.spawn(|| {
                (cfg.camera == Camera::Rgb)
                    .then(|| RgbLiveness::open(env, dir))
                    .transpose()
                    .map_err(|_| Error::Models)
            });
            let recognition = h_rec.join().map_err(|_| Error::Models)??;
            let attention = h_att.join().map_err(|_| Error::Models)??;
            let liveness = h_live.join().map_err(|_| Error::Models)??;
            Ok::<_, Error>((recognition, attention, liveness))
        })?;
        Ok(Self {
            camera: cfg.camera,
            gallery,
            recognition,
            attention,
            liveness,
            eye_confirmation: None,
        })
    }

    /// A separate signal may veto a previously attentive frame. It never
    /// changes a refusal into an attentive observation.
    pub fn with_eye_confirmation(
        mut self,
        confirm: impl FnMut(&Frame, &Face) -> bool + 'static,
    ) -> Self {
        self.eye_confirmation = Some(Box::new(confirm));
        self
    }

    fn attention_setup(&self, index: Option<usize>) -> Result<(Calibration, Lane), Error> {
        let appearances = self.gallery.appearances();
        let appearance = match index {
            Some(index) => appearances.get(index).filter(|a| a.camera() == self.camera),
            None => appearances.iter().find(|a| a.camera() == self.camera),
        }
        .ok_or(Error::Models)?;
        let head = appearance.center();
        let calibration = Calibration {
            head_yaw: head.yaw,
            head_pitch: head.pitch,
            gaze: appearance.gaze().map(|p| [p.yaw, p.pitch]),
        };
        let lane = if self.camera == Camera::Ir {
            Lane::Ir
        } else {
            Lane::Rgb
        };
        Ok((calibration, lane))
    }

    fn apply_eye_confirmation(&mut self, frame: &Frame, face: &Face, assessment: &mut Assessment) {
        if assessment.verdict == Verdict::Attentive
            && let Some(confirm) = self.eye_confirmation.as_mut()
            && !confirm(frame, face)
        {
            assessment.verdict = Verdict::EyesUnconfirmed;
        }
    }
}

impl Measurements for VerificationModels<'_> {
    fn camera(&self) -> Camera {
        self.camera
    }

    fn enrolled(&self) -> bool {
        self.gallery
            .appearances()
            .iter()
            .any(|a| a.camera() == self.camera)
    }

    fn detect(&mut self, frame: &Frame, count_width: f32) -> Result<Detection, Error> {
        self.recognition
            .detect(frame, count_width)
            .map_err(|_| Error::Models)
    }

    fn identity(&mut self, frame: &Frame, face: &Face) -> Result<Match, Error> {
        let embedding = self
            .recognition
            .embed(frame, face)
            .map_err(|_| Error::Models)?;
        self.gallery
            .score(self.camera, &embedding)
            .map_err(|_| Error::Models)
    }

    fn attention(
        &mut self,
        frame: &Frame,
        face: &Face,
        index: Option<usize>,
    ) -> Result<Assessment, Error> {
        let (calibration, lane) = self.attention_setup(index)?;
        let mut assessment = self
            .attention
            .as_mut()
            .ok_or(Error::Models)?
            .check(frame, face, calibration, lane)
            .map_err(|_| Error::Models)?;
        self.apply_eye_confirmation(frame, face, &mut assessment);
        Ok(assessment)
    }

    fn live(&mut self, frame: &Frame, face: &Face) -> Result<f32, Error> {
        self.liveness
            .as_mut()
            .ok_or(Error::Models)?
            .score(frame, face)
            .map_err(|_| Error::Models)
    }

    fn attention_and_live(
        &mut self,
        frame: &Frame,
        face: &Face,
        index: Option<usize>,
    ) -> Result<(Assessment, f32), Error> {
        let (calibration, lane) = self.attention_setup(index)?;
        let liveness = self.liveness.as_mut().ok_or(Error::Models)?;
        let (mut assessment, live) = self
            .attention
            .as_mut()
            .ok_or(Error::Models)?
            .check_with_liveness(frame, face, calibration, lane, liveness)
            .map_err(|_| Error::Models)?;
        self.apply_eye_confirmation(frame, face, &mut assessment);
        Ok((assessment, live))
    }
}
