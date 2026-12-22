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

use crate::ImageData;

/// Width and height of the rectangles that are compared to each other.
const RECT_SIZE: usize = 3;

/// Width and height of a feature, which consists of 3x3 rectangles.
const FEATURE_SIZE: usize = 3 * RECT_SIZE;

/// Locally Assembled Binary features.
///
/// Each feature compares the brightness of the rectangle in the center of an area of 3x3 rectangles to that of the
/// 8 rectangles around it. The outcomes of these comparisons are the bits of the value of the feature.
pub struct LabBoostedFeatureMap {
    width: usize,
    /// The value of the feature at every position, as far as the feature fits in the image.
    /// Rows have the width of the image. The contents of their last few columns are not meaningful.
    values: Vec<u8>,
    /// Circular buffer with the sums of the rectangles for the rows of the image that are needed to compute a row of
    /// features. The sum of a rectangle is stored at the position of its top left corner.
    rect_sums: Vec<Vec<u16>>,
}

impl LabBoostedFeatureMap {
    pub fn new() -> Self {
        LabBoostedFeatureMap {
            width: 0,
            values: Vec::new(),
            // The rectangles of a feature start at rows 0, 3 and 6.
            rect_sums: vec![Vec::new(); 2 * RECT_SIZE + 1],
        }
    }

    /// The width of the image, and thereby the distance between vertically adjacent features in `values`.
    #[inline]
    pub fn width(&self) -> usize {
        self.width
    }

    #[inline]
    pub fn values(&self) -> &[u8] {
        &self.values
    }

    /// Compute the features of an image, which has to be large enough for at least one.
    pub fn compute(&mut self, image: &ImageData<'_>) {
        let width = image.width() as usize;
        let height = image.height() as usize;
        assert!(width >= FEATURE_SIZE && height >= FEATURE_SIZE);

        self.width = width;
        self.values.resize(width * (height - FEATURE_SIZE + 1), 0);
        for sums in &mut self.rect_sums {
            sums.resize(width - RECT_SIZE + 1, 0);
        }

        let num_buffers = self.rect_sums.len();
        for y in 0..=height - RECT_SIZE {
            let rows = &image.data()[y * width..][..RECT_SIZE * width];
            sum_rects(rows, &mut self.rect_sums[y % num_buffers]);

            if let Some(y) = y.checked_sub(2 * RECT_SIZE) {
                let [top, middle, bottom] =
                    [0, 1, 2].map(|i| self.rect_sums[(y + i * RECT_SIZE) % num_buffers].as_slice());
                let values = &mut self.values[y * width..][..width - FEATURE_SIZE + 1];
                compute_features(top, middle, bottom, values);
            }
        }
    }
}

/// Compute the sums of all 3x3 rectangles in 3 rows of an image.
fn sum_rects(rows: &[u8], sums: &mut [u16]) {
    let width = rows.len() / RECT_SIZE;
    let (top, rest) = rows.split_at(width);
    let (middle, bottom) = rest.split_at(width);
    let n = sums.len();

    let column = |x: usize| {
        let pixels = [top, middle, bottom].map(|row| &row[x..][..n]);
        move |i: usize| u16::from(pixels[0][i]) + u16::from(pixels[1][i]) + u16::from(pixels[2][i])
    };
    let (left, center, right) = (column(0), column(1), column(2));
    for (i, sum) in sums.iter_mut().enumerate() {
        *sum = left(i) + center(i) + right(i);
    }
}

/// Compute a row of features, given the sums of the rectangles in each of their three rows.
fn compute_features(top: &[u16], middle: &[u16], bottom: &[u16], values: &mut [u8]) {
    let n = values.len();
    let columns = |sums| [0, 1, 2].map(|i| &<[u16]>::split_at(sums, i * RECT_SIZE).1[..n]);
    let [t0, t1, t2] = columns(top);
    let [m0, center, m2] = columns(middle);
    let [b0, b1, b2] = columns(bottom);

    for (i, value) in values.iter_mut().enumerate() {
        let bit = |sums: &[u16], shift: u32| u8::from(center[i] >= sums[i]) << shift;
        *value = bit(t0, 7)
            | bit(t1, 6)
            | bit(t2, 5)
            | bit(m0, 4)
            | bit(m2, 3)
            | bit(b0, 2)
            | bit(b1, 1)
            | bit(b2, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Straightforward implementation of the definition.
    fn feature(image: &ImageData<'_>, x: usize, y: usize) -> u8 {
        let sum = |col: usize, row: usize| -> u32 {
            (0..9)
                .map(|i| {
                    let (x, y) = (x + 3 * col + i % 3, y + 3 * row + i / 3);
                    u32::from(image.data()[y * image.width() as usize + x])
                })
                .sum()
        };
        [
            (0, 0),
            (1, 0),
            (2, 0),
            (0, 1),
            (2, 1),
            (0, 2),
            (1, 2),
            (2, 2),
        ]
        .iter()
        .fold(0, |bits, &(col, row)| {
            bits << 1 | u8::from(sum(1, 1) >= sum(col, row))
        })
    }

    #[test]
    fn features_match_their_definition() {
        let mut map = LabBoostedFeatureMap::new();
        // Reuse the map, to test that it does not matter what is left from the previous image.
        for (width, height) in [(50, 40), (9, 9), (23, 10), (9, 31), (64, 64)] {
            let pixels: Vec<u8> = (0..width * height)
                .map(|i: u32| (i.wrapping_mul(2_654_435_761) >> 24) as u8)
                .collect();
            let image = ImageData::new(&pixels, width, height);
            map.compute(&image);

            let width = width as usize;
            for y in 0..=height as usize - 9 {
                for x in 0..=width - 9 {
                    assert_eq!(map.values()[y * width + x], feature(&image, x, y));
                }
            }
        }
    }
}
