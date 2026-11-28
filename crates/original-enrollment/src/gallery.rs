//! Versioned candidate payload, not a reader or writer for any system gallery.

use super::{CENTER_SAMPLES, Capture, FRONTAL_MAX, Pose, SEGMENTS};
use omaface_original_scorer::{
    Appearance as ScoreGroup, Camera, Embedding, Match, NonFiniteScore, best_match,
};
use serde::ser::SerializeSeq;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

const SCHEMA: &str = "omaface-original-scanner-gallery-v1";
const MAX_APPEARANCES: usize = 3;
const MAX_NAME: usize = 40;
const MAX_BYTES: usize = 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Appearance {
    name: String,
    created: String,
    ir: bool,
    center: Pose,
    gaze: Option<Pose>,
    #[serde(serialize_with = "encode_samples", deserialize_with = "decode_samples")]
    samples: Vec<Embedding>,
}

impl Appearance {
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn created(&self) -> &str {
        &self.created
    }

    pub fn center(&self) -> Pose {
        self.center
    }

    pub fn gaze(&self) -> Option<Pose> {
        self.gaze
    }

    pub fn samples(&self) -> &[Embedding] {
        &self.samples
    }

    pub fn camera(&self) -> Camera {
        if self.ir { Camera::Ir } else { Camera::Rgb }
    }

    fn valid(&self) -> bool {
        !self.name.is_empty()
            && self.name == clean_name(&self.name)
            && self.created.len() <= 40
            && !self.created.is_empty()
            && self.center.is_finite()
            && self.gaze.is_none_or(Pose::is_finite)
            && (CENTER_SAMPLES + SEGMENTS / 2..=SEGMENTS + FRONTAL_MAX)
                .contains(&self.samples.len())
            && self.samples.iter().all(valid_sample)
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Gallery {
    appearances: Vec<Appearance>,
}

#[derive(Debug)]
pub enum GalleryError {
    Full,
    Invalid,
    Encoding(serde_json::Error),
}

#[derive(Serialize)]
struct Envelope<'a> {
    schema: &'static str,
    appearances: &'a [Appearance],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReadEnvelope {
    schema: String,
    appearances: Vec<Appearance>,
}

impl Gallery {
    pub fn appearances(&self) -> &[Appearance] {
        &self.appearances
    }

    pub fn into_capture(mut self) -> Result<Capture, GalleryError> {
        if self.appearances.len() != 1 {
            return Err(GalleryError::Invalid);
        }
        let Some(appearance) = self.appearances.pop() else {
            return Err(GalleryError::Invalid);
        };
        Ok(Capture {
            camera: appearance.camera(),
            center: appearance.center,
            gaze: appearance.gaze,
            samples: appearance.samples,
        })
    }

    pub fn rename(&mut self, index: usize, name: &str) -> Option<String> {
        let name = clean_name(name);
        if name.is_empty() {
            return None;
        }
        self.appearances.get_mut(index)?.name = name.clone();
        Some(name)
    }

    pub fn remove(&mut self, index: usize) -> Option<String> {
        self.appearances.get(index)?;
        Some(self.appearances.remove(index).name)
    }

    pub fn clear(&mut self) {
        self.appearances.clear();
    }

    pub fn append(
        &mut self,
        capture: Capture,
        name: &str,
        created: &str,
    ) -> Result<usize, GalleryError> {
        let index = self.appearances.len();
        if index >= MAX_APPEARANCES {
            return Err(GalleryError::Full);
        }
        let mut name = clean_name(name);
        if name.is_empty() {
            name = if index == 0 {
                "Face".into()
            } else {
                format!("Appearance {}", index + 1)
            };
        }
        let appearance = Appearance {
            name,
            created: created.into(),
            ir: capture.camera == Camera::Ir,
            center: capture.center,
            gaze: capture.gaze,
            samples: capture.samples,
        };
        if !appearance.valid() {
            return Err(GalleryError::Invalid);
        }
        self.appearances.push(appearance);
        Ok(index)
    }

    /// Only a payload; callers may seal it. This module never opens a path.
    pub fn encode(&self) -> Result<Vec<u8>, GalleryError> {
        serde_json::to_vec(&Envelope {
            schema: SCHEMA,
            appearances: &self.appearances,
        })
        .map_err(GalleryError::Encoding)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, GalleryError> {
        if bytes.len() > MAX_BYTES {
            return Err(GalleryError::Invalid);
        }
        let data: ReadEnvelope = serde_json::from_slice(bytes).map_err(GalleryError::Encoding)?;
        if data.schema != SCHEMA
            || data.appearances.len() > MAX_APPEARANCES
            || !data.appearances.iter().all(Appearance::valid)
        {
            return Err(GalleryError::Invalid);
        }
        Ok(Self {
            appearances: data.appearances,
        })
    }

    pub fn score(&self, camera: Camera, probe: &Embedding) -> Result<Match, NonFiniteScore> {
        let groups: Vec<_> = self
            .appearances
            .iter()
            .map(|a| ScoreGroup {
                camera: a.camera(),
                samples: &a.samples,
            })
            .collect();
        best_match(&groups, camera, probe)
    }
}

pub(crate) fn valid_sample(embedding: &Embedding) -> bool {
    let norm_sq = embedding.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
    (0.98..=1.02).contains(&norm_sq)
}

fn encode_samples<S: Serializer>(samples: &[Embedding], ser: S) -> Result<S::Ok, S::Error> {
    let mut seq = ser.serialize_seq(Some(samples.len()))?;
    for sample in samples {
        seq.serialize_element(sample.as_slice())?;
    }
    seq.end()
}

fn decode_samples<'de, D: Deserializer<'de>>(de: D) -> Result<Vec<Embedding>, D::Error> {
    Vec::<Vec<f32>>::deserialize(de)?
        .into_iter()
        .map(|row| {
            row.try_into()
                .map_err(|_: Vec<f32>| serde::de::Error::custom("not 128 values"))
        })
        .collect()
}

pub(crate) fn clean_name(name: &str) -> String {
    let mut out = String::new();
    let mut space = false;
    for ch in name.chars() {
        if ch.is_ascii_control() || matches!(ch, '"' | '\\' | ' ') {
            space = !out.is_empty();
            continue;
        }
        if out.len() + usize::from(space) + ch.len_utf8() > MAX_NAME {
            break;
        }
        if space {
            out.push(' ');
            space = false;
        }
        out.push(ch);
    }
    out
}
