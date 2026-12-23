// This file is part of the open-source port of SeetaFace engine, which originally includes three modules:
//      SeetaFace Detection, SeetaFace Alignment, and SeetaFace Identification.
//
// This file is part of the SeetaFace Detection module, containing codes implementing the face detection method described in the following paper:
//
//      Funnel-structured cascade for multi-view face detection with alignment awareness,
//      Shuzhe Wu, Meina Kan, Zhenliang He, Shiguang Shan, Xilin Chen.
//      In Neurocomputing (under review)
//
// Copyright (C) 2016, Visual Information Processing and Learning (VIPL) group,
// Institute of Computing Technology, Chinese Academy of Sciences, Beijing, China.
//
// As an open-source face recognition engine: you can redistribute SeetaFace source codes
// and/or modify it under the terms of the BSD 2-Clause License.
//
// You should have received a copy of the BSD 2-Clause License along with the software.
// If not, see < https://opensource.org/licenses/BSD-2-Clause>.

use std::fs::File;
use std::io::{self, Read};
use std::path::Path;
use std::sync::Arc;

use crate::classifier::{Feature, Group, LabBoostedClassifier, Layer, SurfMlpClassifier};
use crate::feat::SurfFeature;

/// A trained face detection model.
///
/// Models are immutable and cheap to clone: all clones share the same data. This makes it possible to create
/// multiple detectors with different settings, while loading the model only once.
#[derive(Clone)]
pub struct Model(Arc<Funnel>);

/// The funnel-structured cascade: a number of fast classifiers that are applied to every window in an image,
/// followed by hierarchies of ever slower and more accurate ones, that are applied to the windows that are left.
pub(crate) struct Funnel {
    /// Classifiers of the first hierarchy, each of which selects its own candidates.
    pub first: Vec<LabBoostedClassifier>,
    /// The hierarchies after the first one.
    pub rest: Vec<Vec<Cascade>>,
}

pub(crate) struct Cascade {
    /// Which members of the previous hierarchy to take the candidates from. Never empty.
    pub sources: Vec<usize>,
    pub stages: Vec<SurfMlpClassifier>,
}

impl Model {
    #[inline]
    pub(crate) fn funnel(&self) -> &Funnel {
        &self.0
    }
}

/// Load model from a file.
///
/// # Errors
///
/// Fails if the file can not be read, or if it does not contain a valid model.
pub fn load_model(path: impl AsRef<Path>) -> Result<Model, io::Error> {
    read_model(io::BufReader::new(File::open(path)?))
}

/// Load model from any stream or buffer.
///
/// # Errors
///
/// Fails if reading fails, or if the data is not a valid model.
pub fn read_model<R: Read>(reader: R) -> Result<Model, io::Error> {
    ModelReader {
        reader,
        surf_features: SurfFeature::pool(),
    }
    .read()
}

const LAB_BOOSTED: i32 = 0;
const SURF_MLP: i32 = 1;

/// Upper bound for all counts and dimensions in a model, which leaves plenty of room for
/// larger models but does not let a product of two of them overflow.
const MAX_COUNT: i32 = 1 << 15;

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

struct ModelReader<R> {
    reader: R,
    /// Features are referred to by their position in this list.
    surf_features: Vec<SurfFeature>,
}

impl<R: Read> ModelReader<R> {
    fn read(mut self) -> io::Result<Model> {
        let num_hierarchies = self.read_count("hierarchies")?;

        let first_size = self.read_count("classifiers")?;
        let mut first = Vec::new();
        for _ in 0..first_size {
            let num_stages = self.read_count("stages")?;
            if num_stages != 1 {
                return Err(invalid(
                    "classifiers in the first hierarchy must have one stage",
                ));
            }
            match self.read_i32()? {
                LAB_BOOSTED => first.push(self.read_lab_boosted()?),
                kind => {
                    return Err(invalid(format!(
                        "unexpected classifier {kind} in the first hierarchy"
                    )));
                }
            }
            // The first hierarchy looks at all windows, so it has no sources.
            for _ in 0..self.read_i32()? {
                self.read_i32()?;
            }
        }

        let mut rest = Vec::new();
        let mut previous_size = first_size;
        for _ in 1..num_hierarchies {
            let size = self.read_count("classifiers")?;
            let mut hierarchy = Vec::new();
            for _ in 0..size {
                hierarchy.push(self.read_cascade(previous_size)?);
            }
            rest.push(hierarchy);
            previous_size = size;
        }

        Ok(Model(Arc::new(Funnel { first, rest })))
    }

    fn read_cascade(&mut self, num_sources: usize) -> io::Result<Cascade> {
        let num_stages = self.read_count("stages")?;
        let mut stages = Vec::new();
        for _ in 0..num_stages {
            match self.read_i32()? {
                SURF_MLP => stages.push(self.read_surf_mlp()?),
                kind => {
                    return Err(invalid(format!(
                        "unexpected classifier {kind} after the first hierarchy"
                    )));
                }
            }
        }

        let mut sources = Vec::new();
        for _ in 0..self.read_count("window sources")? {
            match usize::try_from(self.read_i32()?) {
                Ok(source) if source < num_sources => sources.push(source),
                _ => return Err(invalid("window source out of range")),
            }
        }
        Ok(Cascade { sources, stages })
    }

    fn read_lab_boosted(&mut self) -> io::Result<LabBoostedClassifier> {
        let num_features = self.read_count("LAB features")?;
        let num_bins = self.read_i32()?;
        if !num_features.is_multiple_of(LabBoostedClassifier::GROUP_SIZE) {
            return Err(invalid(format!(
                "unsupported number of LAB features: {num_features}"
            )));
        }
        // The value of a feature is a byte.
        if num_bins != 255 {
            return Err(invalid(format!(
                "unsupported number of LAB bins: {num_bins}"
            )));
        }

        let mut positions = Vec::new();
        for _ in 0..num_features {
            positions.push((self.read_lab_offset()?, self.read_lab_offset()?));
        }
        let thresholds = self.read_f32s(num_features)?;

        let mut groups = Vec::new();
        let (positions, _) = positions.as_chunks::<{ LabBoostedClassifier::GROUP_SIZE }>();
        let (thresholds, _) = thresholds.as_chunks::<{ LabBoostedClassifier::GROUP_SIZE }>();
        for (positions, thresholds) in positions.iter().zip(thresholds) {
            let mut features = Vec::new();
            for &(x, y) in positions {
                let weights = self.read_f32s(256)?.try_into().expect("256 weights");
                features.push(Feature { x, y, weights });
            }
            groups.push(Group {
                features: features.try_into().ok().expect("complete group"),
                // The other thresholds are not used.
                thresh: thresholds[LabBoostedClassifier::GROUP_SIZE - 1],
            });
        }
        Ok(LabBoostedClassifier::new(groups))
    }

    fn read_lab_offset(&mut self) -> io::Result<u8> {
        match u8::try_from(self.read_i32()?) {
            Ok(offset @ 0..=LabBoostedClassifier::MAX_FEATURE_OFFSET) => Ok(offset),
            _ => Err(invalid("LAB feature is outside of the window")),
        }
    }

    fn read_surf_mlp(&mut self) -> io::Result<SurfMlpClassifier> {
        // This includes the input layer.
        let num_layers = self.read_count("layers")?;
        if num_layers < 2 {
            return Err(invalid("a perceptron needs an output layer"));
        }

        let num_features = self.read_count("SURF features")?;
        let mut features = Vec::new();
        for _ in 0..num_features {
            // Identifiers start at 1.
            let id = usize::try_from(self.read_i32()?).unwrap_or(0);
            let feature = id.checked_sub(1).and_then(|i| self.surf_features.get(i));
            features.push(*feature.ok_or_else(|| invalid("SURF feature out of range"))?);
        }
        let thresh = self.read_f32()?;

        let mut dim = self.read_count("inputs")?;
        if dim != num_features * SurfFeature::DIM {
            return Err(invalid(
                "size of the input layer does not match the features",
            ));
        }
        let mut hidden_layers = Vec::new();
        for _ in 1..num_layers - 1 {
            let layer = self.read_layer(&mut dim)?;
            hidden_layers.push(layer);
        }
        let output_layer = self.read_layer(&mut dim)?;
        if dim != SurfMlpClassifier::OUTPUT_DIM {
            return Err(invalid(format!(
                "unexpected size of the output layer: {dim}"
            )));
        }
        Ok(SurfMlpClassifier::new(
            features,
            thresh,
            hidden_layers,
            output_layer,
        ))
    }

    /// Read a layer, given the size of the previous one. Updates it to the size of this layer.
    fn read_layer(&mut self, dim: &mut usize) -> io::Result<Layer> {
        let input_dim = std::mem::replace(dim, self.read_count("outputs")?);
        let weights = self.read_f32s(input_dim * *dim)?;
        let biases = self.read_f32s(*dim)?;
        Ok(Layer::new(&weights, biases))
    }

    /// Read a number of things, of which there has to be at least one.
    fn read_count(&mut self, what: &str) -> io::Result<usize> {
        match self.read_i32()? {
            count @ 1..=MAX_COUNT => Ok(count as usize),
            count => Err(invalid(format!("invalid number of {what}: {count}"))),
        }
    }

    fn read_i32(&mut self) -> io::Result<i32> {
        let mut bytes = [0; 4];
        self.reader.read_exact(&mut bytes)?;
        Ok(i32::from_le_bytes(bytes))
    }

    fn read_f32(&mut self) -> io::Result<f32> {
        let mut bytes = [0; 4];
        self.reader.read_exact(&mut bytes)?;
        Ok(f32::from_le_bytes(bytes))
    }

    fn read_f32s(&mut self, count: usize) -> io::Result<Vec<f32>> {
        // Do not allocate memory upfront for data that may not even be there.
        let mut bytes = Vec::new();
        let num_bytes = 4 * count as u64;
        self.reader
            .by_ref()
            .take(num_bytes)
            .read_to_end(&mut bytes)?;
        if bytes.len() as u64 != num_bytes {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        Ok(bytes
            .as_chunks()
            .0
            .iter()
            .map(|&bytes| f32::from_le_bytes(bytes))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MODEL: &[u8] = include_bytes!("../../model/seeta_fd_frontal_v1.0.bin");

    fn error_of(model: &[u8]) -> io::ErrorKind {
        read_model(model)
            .err()
            .expect("model should be rejected")
            .kind()
    }

    fn patched(offset: usize, value: i32) -> Vec<u8> {
        let mut model = MODEL.to_vec();
        model[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        model
    }

    #[test]
    fn reads_the_bundled_model() {
        let model = read_model(MODEL).unwrap();
        assert_eq!(model.funnel().first.len(), 3);
        let stages: Vec<Vec<_>> = model
            .funnel()
            .rest
            .iter()
            .map(|h| h.iter().map(|c| c.stages.len()).collect())
            .collect();
        assert_eq!(stages, [[2], [1]]);
        assert_eq!(model.funnel().rest[0][0].sources, [0, 1, 2]);
        assert_eq!(model.funnel().rest[1][0].sources, [0]);
    }

    #[test]
    fn clones_share_their_data() {
        let model = read_model(MODEL).unwrap();
        assert!(Arc::ptr_eq(&model.0, &model.clone().0));
    }

    #[test]
    fn truncated_models_are_rejected() {
        for len in [0, 3, 4, 100, 5_000, 500_000, MODEL.len() - 1] {
            assert_eq!(
                error_of(&MODEL[..len]),
                io::ErrorKind::UnexpectedEof,
                "{len} bytes"
            );
        }
    }

    #[test]
    fn invalid_models_are_rejected() {
        // Offsets of: hierarchies, classifiers, stages, kind, features, bins, position of the first feature.
        for offset in [0, 4, 8, 12, 16, 20, 24] {
            for value in [-1, i32::MIN, i32::MAX] {
                assert_eq!(
                    error_of(&patched(offset, value)),
                    io::ErrorKind::InvalidData,
                    "{value} at {offset}"
                );
            }
            // May also run into the end of the file.
            assert!(
                read_model(patched(offset, 32).as_slice()).is_err(),
                "32 at {offset}"
            );
        }
        // The only window source of the last classifier.
        assert_eq!(
            error_of(&patched(MODEL.len() - 4, 1)),
            io::ErrorKind::InvalidData
        );
    }
}
