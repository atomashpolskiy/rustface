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

use crate::common::{ImageData, WINDOW_SIZE};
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
    pub weights: [f32; 256],
}

impl LabBoostedClassifier {
    /// The number of features in a group.
    pub const GROUP_SIZE: usize = 10;

    /// Features cover 9x9 pixels, and have to fit in a window.
    pub const MAX_FEATURE_OFFSET: u8 = WINDOW_SIZE as u8 - 9;

    pub fn new(groups: Vec<Group>) -> Self {
        LabBoostedClassifier { groups }
    }

    /// Classify a row of windows, which start at (x, y) for each x in `windows`.
    /// Stores the position and score of the ones that may be a face in `selected`.
    ///
    /// Computing a feature for all windows before moving on to the next one is much faster than doing it the other way
    /// around: the feature values are next to each other in memory, and the processor does not have to wait for the
    /// score of a window to be updated before it can handle the next feature.
    pub fn classify_row(
        &self,
        image: &ImageData<'_>,
        feature_map: &LabBoostedFeatureMap,
        windows: impl Iterator<Item = usize>,
        y: usize,
        selected: &mut Vec<(usize, f32)>,
    ) {
        selected.clear();
        selected.extend(windows.map(|x| (x, 0.0)));

        for group in &self.groups {
            for feature in &group.features {
                let values = &feature_map.row(y + usize::from(feature.y))[usize::from(feature.x)..];
                for (x, score) in selected.iter_mut() {
                    *score += feature.weights[usize::from(values[*x])];
                }
            }

            // Drop the windows that are rejected.
            let mut num_kept = 0;
            for i in 0..selected.len() {
                let window = selected[i];
                selected[num_kept] = window;
                num_kept += usize::from(window.1 >= group.thresh);
            }
            selected.truncate(num_kept);
            if selected.is_empty() {
                return;
            }
        }

        selected.retain(|&(x, _)| std_dev(image, x, y, WINDOW_SIZE) > MIN_STD_DEV);
    }
}

/// The standard deviation of the pixels in a window of the given size.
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
