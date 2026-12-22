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

use std::array;

/// Width and height of the images that features are extracted from.
const SIZE: usize = 40;

/// Patches are placed at multiples of this step.
const PATCH_STEP: usize = 16;
const MIN_PATCH_SIZE: usize = 16;

/// The aspect ratios of patches.
const PATCH_FORMATS: [(usize, usize); 5] = [(1, 1), (1, 2), (2, 1), (2, 3), (3, 2)];

/// Sums of the horizontal gradient dx, |dx|, the vertical gradient dy and |dy|. Each of them is split in two,
/// according to the sign of the gradient in the other direction.
const NUM_CHANNELS: usize = 8;
type Channels = [i32; NUM_CHANNELS];

/// A patch of an image that is divided in 2x2 cells.
#[derive(Clone, Copy, Debug)]
pub struct SurfFeature {
    x: usize,
    y: usize,
    cell_width: usize,
    cell_height: usize,
}

impl SurfFeature {
    /// The dimension of a feature vector.
    pub const DIM: usize = 4 * NUM_CHANNELS;

    /// All features that a classifier can choose from.
    pub fn pool() -> Vec<SurfFeature> {
        let mut pool = Vec::new();
        for (format_width, format_height) in PATCH_FORMATS {
            for height in MIN_PATCH_SIZE..=SIZE {
                let width = height / format_height * format_width;
                if height % format_height != 0
                    || height % 2 != 0
                    || width % 2 != 0
                    || !(MIN_PATCH_SIZE..=SIZE).contains(&width)
                {
                    continue;
                }
                for y in (0..=SIZE - height).step_by(PATCH_STEP) {
                    for x in (0..=SIZE - width).step_by(PATCH_STEP) {
                        pool.push(SurfFeature {
                            x,
                            y,
                            cell_width: width / 2,
                            cell_height: height / 2,
                        });
                    }
                }
            }
        }
        pool
    }
}

/// A set of rows of the integral image of a window.
#[derive(Clone, Copy, Default)]
pub struct Rows(u64);

impl Rows {
    /// The rows that are needed to compute the given features.
    pub fn of(features: &[SurfFeature]) -> Self {
        let rows = features
            .iter()
            .flat_map(|f| [f.y, f.y + f.cell_height, f.y + 2 * f.cell_height]);
        Rows(rows.fold(0, |rows, row| rows | 1 << row))
    }

    #[inline]
    fn contains(self, row: usize) -> bool {
        self.0 & (1 << row) != 0
    }
}

/// Speeded-Up Robust Features of a window.
pub struct SurfMlpFeatureMap {
    /// Element (x, y) contains the sums of all pixels to the left of x and above y.
    integral: Box<[[Channels; SIZE + 1]; SIZE + 1]>,
}

impl SurfMlpFeatureMap {
    pub fn new() -> Self {
        SurfMlpFeatureMap {
            integral: vec![[[0; NUM_CHANNELS]; SIZE + 1]; SIZE + 1]
                .try_into()
                .expect("correct size"),
        }
    }

    /// Prepare for computing features that need the given rows.
    pub fn compute(&mut self, pixels: &[[u8; SIZE]; SIZE], rows: Rows) {
        // Sums of the rows so far. An i16 is large enough for 40 gradients of at most 2 * 255.
        let mut sums = [[0i16; SIZE]; NUM_CHANNELS];
        for y in 0..SIZE {
            let [dx, dy] = gradients(pixels, y);
            add_channels(&dx, &dy, &mut sums);

            if rows.contains(y + 1) {
                let mut row_sum = [0; NUM_CHANNELS];
                for x in 0..SIZE {
                    for i in 0..NUM_CHANNELS {
                        row_sum[i] += i32::from(sums[i][x]);
                    }
                    self.integral[y + 1][x + 1] = row_sum;
                }
            }
        }
    }

    /// Get the normalized feature vector.
    pub fn feature_vector(&self, feature: &SurfFeature) -> [f32; SurfFeature::DIM] {
        // Corners of the cells.
        let corners: [[&Channels; 3]; 3] = array::from_fn(|row| {
            let row = &self.integral[feature.y + row * feature.cell_height];
            array::from_fn(|column| &row[feature.x + column * feature.cell_width])
        });
        let vector: [i32; SurfFeature::DIM] = array::from_fn(|i| {
            let (cell, channel) = (i / NUM_CHANNELS, i % NUM_CHANNELS);
            let (row, column) = (cell / 2, cell % 2);
            corners[row + 1][column + 1][channel] + corners[row][column][channel]
                - corners[row][column + 1][channel]
                - corners[row + 1][column][channel]
        });
        normalize(&vector)
    }
}

/// Horizontal and vertical gradients of a row of pixels.
/// Differences between adjacent pixels at the edges are doubled, as other gradients span two pixels.
fn gradients(pixels: &[[u8; SIZE]; SIZE], y: usize) -> [[i16; SIZE]; 2] {
    let row = &pixels[y];
    let mut dx = [0; SIZE];
    for x in 1..SIZE - 1 {
        dx[x] = i16::from(row[x + 1]) - i16::from(row[x - 1]);
    }
    dx[0] = 2 * (i16::from(row[1]) - i16::from(row[0]));
    dx[SIZE - 1] = 2 * (i16::from(row[SIZE - 1]) - i16::from(row[SIZE - 2]));

    let (above, below) = (&pixels[y.saturating_sub(1)], &pixels[(y + 1).min(SIZE - 1)]);
    let scale = if y == 0 || y == SIZE - 1 { 2 } else { 1 };
    let dy = array::from_fn(|x| scale * (i16::from(below[x]) - i16::from(above[x])));

    [dx, dy]
}

/// Split the gradients of a row of pixels into channels, and add these to the sums.
fn add_channels(dx: &[i16; SIZE], dy: &[i16; SIZE], sums: &mut [[i16; SIZE]; NUM_CHANNELS]) {
    // All bits are set if the number is negative, none otherwise.
    let is_negative = |x: i16| x >> 15;
    for (i, values, signs) in [(0, dx, dy), (4, dy, dx)] {
        add_channel(&mut sums[i], values, signs, |x, y| x & !is_negative(y));
        add_channel(&mut sums[i + 1], values, signs, |x, y| {
            x.abs() & !is_negative(y)
        });
        add_channel(&mut sums[i + 2], values, signs, |x, y| x & is_negative(y));
        add_channel(&mut sums[i + 3], values, signs, |x, y| {
            x.abs() & is_negative(y)
        });
    }
}

/// This is much faster than updating multiple channels in the same loop, as the compiler does not vectorize that.
#[inline]
fn add_channel(
    sums: &mut [i16; SIZE],
    values: &[i16; SIZE],
    signs: &[i16; SIZE],
    channel: impl Fn(i16, i16) -> i16,
) {
    for ((sum, &value), &sign) in sums.iter_mut().zip(values).zip(signs) {
        *sum += channel(value, sign);
    }
}

/// Scale a vector to unit length.
fn normalize(vector: &[i32; SurfFeature::DIM]) -> [f32; SurfFeature::DIM] {
    // Squares of the sums do not necessarily fit in an i32.
    let sum_of_squares: i64 = vector.iter().map(|&x| i64::from(x) * i64::from(x)).sum();
    if sum_of_squares == 0 {
        return [0.0; SurfFeature::DIM];
    }
    let norm = (sum_of_squares as f64).sqrt() as f32;
    vector.map(|x| x as f32 / norm)
}

#[cfg(test)]
mod tests {
    use std::slice;

    use super::*;

    fn feature_vector(pixels: impl Fn(usize, usize) -> u8, feature: &SurfFeature) -> [f32; 32] {
        let mut map = SurfMlpFeatureMap::new();
        let pixels = array::from_fn(|y| array::from_fn(|x| pixels(x, y)));
        map.compute(&pixels, Rows::of(slice::from_ref(feature)));
        map.feature_vector(feature)
    }

    #[test]
    fn pool_contains_the_expected_features() {
        let pool = SurfFeature::pool();
        assert_eq!(pool.len(), 56);
        for feature in pool {
            assert!(feature.x + 2 * feature.cell_width <= SIZE);
            assert!(feature.y + 2 * feature.cell_height <= SIZE);
        }
    }

    #[test]
    fn channels_split_gradients_by_sign() {
        let channels = |dx, dy| {
            let mut sums = [[0; SIZE]; NUM_CHANNELS];
            add_channels(&[dx; SIZE], &[dy; SIZE], &mut sums);
            sums.map(|sums| sums[7])
        };
        assert_eq!(channels(3, 5), [3, 3, 0, 0, 5, 5, 0, 0]);
        assert_eq!(channels(-3, 5), [-3, 3, 0, 0, 0, 0, 5, 5]);
        assert_eq!(channels(3, -5), [0, 0, 3, 3, -5, 5, 0, 0]);
        assert_eq!(channels(0, 0), [0; 8]);
    }

    #[test]
    fn feature_of_a_uniform_image_is_zero() {
        for feature in SurfFeature::pool() {
            assert_eq!(feature_vector(|_, _| 42, &feature), [0.0; 32]);
        }
    }

    #[test]
    fn feature_of_a_horizontal_gradient() {
        // Away from the edges, dx is 4 and dy is 0 everywhere. So dx contributes equally to 2 channels of 4 cells.
        let feature = SurfFeature {
            x: 16,
            y: 16,
            cell_width: 8,
            cell_height: 8,
        };
        let vector = feature_vector(|x, _| 2 * x as u8, &feature);
        for (i, value) in vector.into_iter().enumerate() {
            let expected = if i % 8 < 2 { 1.0 / 8.0f32.sqrt() } else { 0.0 };
            assert!((value - expected).abs() < 1e-6, "{vector:?}");
        }
    }

    #[test]
    fn feature_vectors_are_normalized_for_extreme_contrast() {
        // The squares of these sums overflow an i32.
        for feature in SurfFeature::pool() {
            let vector = feature_vector(|x, _| if x % 4 < 2 { 0 } else { 255 }, &feature);
            let length = vector.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((length - 1.0).abs() < 1e-5, "{length}");
        }
    }
}
