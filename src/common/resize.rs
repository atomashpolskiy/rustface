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

use std::mem;

use super::ImageData;

/// A rectangular part of an image.
#[derive(Clone, Copy)]
pub struct View<'a> {
    /// Starts at the first pixel of the view.
    data: &'a [u8],
    /// The distance between vertically adjacent pixels.
    stride: usize,
    width: usize,
    height: usize,
}

impl<'a> View<'a> {
    /// View the part of an image with its top left corner at (x, y), which has to be inside of the image.
    pub fn new(image: &ImageData<'a>, x: usize, y: usize, width: usize, height: usize) -> Self {
        let stride = image.width() as usize;
        assert!(x + width <= stride && y + height <= image.height() as usize);
        View {
            data: &image.data()[y * stride + x..],
            stride,
            width,
            height,
        }
    }

    #[inline]
    fn row(&self, y: usize) -> &'a [u8] {
        &self.data[y * self.stride..][..self.width]
    }
}

impl<'a> From<&ImageData<'a>> for View<'a> {
    fn from(image: &ImageData<'a>) -> Self {
        View::new(image, 0, 0, image.width() as usize, image.height() as usize)
    }
}

/// Scales images using bilinear interpolation.
#[derive(Default)]
pub struct Resizer {
    /// For each column in the destination, the first of the two source columns to interpolate between,
    /// and the weight of the second one.
    columns: Vec<(usize, f64)>,
    /// Two rows of the source, interpolated horizontally.
    top: Vec<f64>,
    bottom: Vec<f64>,
}

impl Resizer {
    /// Scale an image of at least 2x2 pixels to the given width, and the height that follows from the size of `dest`.
    pub fn resize(&mut self, src: View<'_>, dest: &mut [u8], width: usize) {
        let height = dest.len() / width;
        assert_eq!(dest.len(), width * height);

        if (src.width, src.height) == (width, height) {
            for (y, dest) in dest.chunks_exact_mut(width).enumerate() {
                dest.copy_from_slice(src.row(y));
            }
            return;
        }

        assert!(src.width >= 2 && src.height >= 2);
        let x_scale = src.width as f64 / width as f64;
        let y_scale = src.height as f64 / height as f64;

        self.columns.clear();
        self.columns
            .extend((0..width).map(|x| position(x, x_scale, src.width)));
        self.top.resize(width, 0.0);
        self.bottom.resize(width, 0.0);

        // The source rows that `top` and `bottom` have been computed from.
        let (mut top_row, mut bottom_row) = (None, None);
        for (y, dest) in dest.chunks_exact_mut(width).enumerate() {
            let (row, weight) = position(y, y_scale, src.height);
            if bottom_row == Some(row) {
                mem::swap(&mut self.top, &mut self.bottom);
                mem::swap(&mut top_row, &mut bottom_row);
            }
            if top_row != Some(row) {
                interpolate_row(src.row(row), &self.columns, &mut self.top);
                top_row = Some(row);
            }
            if bottom_row != Some(row + 1) {
                interpolate_row(src.row(row + 1), &self.columns, &mut self.bottom);
                bottom_row = Some(row + 1);
            }

            for ((dest, top), bottom) in dest.iter_mut().zip(&self.top).zip(&self.bottom) {
                *dest = ((1.0 - weight) * top + weight * bottom) as u8;
            }
        }
    }
}

/// Find the position in the source of row or column `i` of the destination. Returns the first of the two source rows
/// or columns to interpolate between, and the weight of the second one.
fn position(i: usize, scale: f64, src_len: usize) -> (usize, f64) {
    let position = scale * i as f64;
    let first = (position as usize).min(src_len - 2);
    (first, position - first as f64)
}

fn interpolate_row(src: &[u8], columns: &[(usize, f64)], dest: &mut [f64]) {
    for (dest, &(column, weight)) in dest.iter_mut().zip(columns) {
        let (left, right) = (f64::from(src[column]), f64::from(src[column + 1]));
        *dest = (1.0 - weight) * left + weight * right;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resize(src: &[u8], src_width: u32, width: usize, height: usize) -> Vec<u8> {
        let image = ImageData::new(src, src_width, src.len() as u32 / src_width);
        let mut dest = vec![0; width * height];
        Resizer::default().resize(View::from(&image), &mut dest, width);
        dest
    }

    #[test]
    fn resizing_interpolates() {
        #[rustfmt::skip]
        let src = [
            0,  40,
            80, 120,
        ];
        #[rustfmt::skip]
        let expected = [
            0,  20,  40,  60,
            40, 60,  80,  100,
            80, 100, 120, 140,
            120, 140, 160, 180,
        ];
        assert_eq!(resize(&src, 2, 4, 4), expected);
    }

    #[test]
    fn resizing_to_the_same_size_copies() {
        let src: Vec<u8> = (0..30).collect();
        assert_eq!(resize(&src, 6, 6, 5), src);
    }

    #[test]
    fn views_ignore_the_rest_of_the_image() {
        let mut pixels = [255; 6 * 5];
        for y in 1..4 {
            pixels[y * 6 + 2..][..3].fill(7);
        }
        let view = View::new(&ImageData::new(&pixels, 6, 5), 2, 1, 3, 3);
        for (width, height) in [(3, 3), (2, 2), (7, 5)] {
            let mut dest = vec![0; width * height];
            Resizer::default().resize(view, &mut dest, width);
            assert_eq!(dest, vec![7; width * height]);
        }
    }
}
