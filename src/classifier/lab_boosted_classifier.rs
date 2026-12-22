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

use super::Score;
use crate::ImageData;
use crate::feat::LabBoostedFeatureMap;

/// Windows with a lower standard deviation do not contain enough detail to be a face.
const MIN_STD_DEV: f64 = 10.0;

/// A cascade of groups of LAB features.
pub struct LabBoostedClassifier {
    groups: Vec<Group>,
}

/// The score so far is compared to a threshold after each group of features.
pub struct Group {
    pub features: [Feature; LabBoostedClassifier::GROUP_SIZE],
    pub thresh: f32,
}

pub struct Feature {
    /// Position relative to the window.
    pub x: u8,
    pub y: u8,
    /// How much each value of the feature contributes to the score.
    pub weights: Box<[f32; 256]>,
}

impl LabBoostedClassifier {
    /// The number of features in a group.
    pub const GROUP_SIZE: usize = 10;

    /// Features cover 9x9 pixels, and have to fit in a window.
    pub const MAX_FEATURE_OFFSET: u8 = 40 - 9;

    pub fn new(groups: Vec<Group>) -> Self {
        LabBoostedClassifier { groups }
    }

    /// Classify the window of the given size at (x, y).
    pub fn classify(
        &self,
        image: &ImageData<'_>,
        feature_map: &LabBoostedFeatureMap,
        x: usize,
        y: usize,
        size: usize,
    ) -> Score {
        let width = feature_map.width();
        let values = &feature_map.values()[y * width + x..];

        let mut score = 0.0;
        for group in &self.groups {
            for feature in &group.features {
                let value = values[usize::from(feature.y) * width + usize::from(feature.x)];
                score += feature.weights[usize::from(value)];
            }
            // Written such that NaN is rejected.
            if !(score >= group.thresh) {
                return Score {
                    positive: false,
                    score,
                };
            }
        }
        Score {
            positive: std_dev(image, x, y, size) > MIN_STD_DEV,
            score,
        }
    }
}

/// The standard deviation of the pixels in a window.
fn std_dev(image: &ImageData<'_>, x: usize, y: usize, size: usize) -> f64 {
    let (mut sum, mut sum_of_squares) = (0, 0);
    for row in image
        .data()
        .chunks_exact(image.width() as usize)
        .skip(y)
        .take(size)
    {
        for &pixel in &row[x..][..size] {
            let pixel = u32::from(pixel);
            sum += pixel;
            sum_of_squares += pixel * pixel;
        }
    }
    let area = (size * size) as f64;
    let mean = f64::from(sum) / area;
    (f64::from(sum_of_squares) / area - mean * mean).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn std_dev_only_considers_the_window() {
        let mut pixels = [255; 5 * 4];
        for (i, pixel) in [2, 4, 4, 4, 5, 5, 7, 9, 5].into_iter().enumerate() {
            pixels[(1 + i / 3) * 5 + 1 + i % 3] = pixel;
        }
        // The first 8 numbers are known to have a mean of 5 and a standard deviation of 2.
        let std_dev = std_dev(&ImageData::new(&pixels, 5, 4), 1, 1, 3);
        assert!((std_dev - (32.0f64 / 9.0).sqrt()).abs() < 1e-9);
    }
}
