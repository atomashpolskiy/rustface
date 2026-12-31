use crate::parallel::for_each_chunk;

/// The number of bytes to resize that is worth involving another thread for.
const MIN_BYTES_PER_THREAD: usize = 1 << 17;

/// The pixels of an image.
#[derive(Clone, Copy, Debug)]
pub struct ImageData<'a> {
    data: &'a [u8],
    width: u32,
    height: u32,
    format: Format,
}

#[derive(Clone, Copy, Debug)]
enum Format {
    Rgb,
    Gray,
}

impl<'a> ImageData<'a> {
    /// Create an image from its pixels in row-major order, using three bytes for each: red, green and blue.
    ///
    /// # Panics
    ///
    /// Panics if the length of `data` is not equal to `width * height * 3`, or if it is 0.
    pub fn from_rgb(data: &'a [u8], width: u32, height: u32) -> Self {
        Self::new(data, width, height, Format::Rgb)
    }

    /// Create a grayscale image from its pixels in row-major order, using one byte for each.
    ///
    /// Color images give better results, so do not convert them to grayscale.
    ///
    /// # Panics
    ///
    /// Panics if the length of `data` is not equal to `width * height`, or if it is 0.
    pub fn from_gray(data: &'a [u8], width: u32, height: u32) -> Self {
        Self::new(data, width, height, Format::Gray)
    }

    fn new(data: &'a [u8], width: u32, height: u32, format: Format) -> Self {
        let image = ImageData {
            data,
            width,
            height,
            format,
        };
        assert!(width > 0 && height > 0, "Illegal size: {width}x{height}");
        assert_eq!(data.len(), image.stride() * height as usize);
        image
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    fn bytes_per_pixel(&self) -> usize {
        match self.format {
            Format::Rgb => 3,
            Format::Gray => 1,
        }
    }

    /// The number of bytes in a row.
    fn stride(&self) -> usize {
        self.width as usize * self.bytes_per_pixel()
    }

    fn row(&self, y: usize) -> &'a [u8] {
        &self.data[y * self.stride()..][..self.stride()]
    }

    /// The size after making the image smaller by a factor. Pixels at the right and bottom that do not add up to a whole
    /// pixel are left out.
    fn smaller_size(&self, factor: f32) -> (u32, u32) {
        let divide = |length: u32| ((length as f32 / factor) as u32).max(1);
        (divide(self.width), divide(self.height))
    }

    /// Returns the pixels of the image after making it smaller by a factor of at least 1. Each of them is the average of
    /// the area that it covers.
    pub(crate) fn shrink(&self, factor: f32) -> Vec<u8> {
        let bytes = self.bytes_per_pixel();
        let (width, height) = self.smaller_size(factor);
        let columns: Vec<_> = (0..width)
            .map(|x| Span::new(x, factor, self.width))
            .collect();

        let stride = width as usize * bytes;
        let mut pixels = vec![0; stride * height as usize];
        let min_rows = MIN_BYTES_PER_THREAD.div_ceil((self.stride() as f32 * factor) as usize);
        for_each_chunk(&mut pixels, stride, min_rows, |y, output| {
            let mut sums = vec![0.0; self.stride()];
            for (y, weight) in Span::new(y as u32, factor, self.height).weights() {
                for (sum, &value) in sums.iter_mut().zip(self.row(y)) {
                    *sum += weight * f32::from(value);
                }
            }
            for (output, column) in output.chunks_exact_mut(bytes).zip(&columns) {
                for (color, output) in output.iter_mut().enumerate() {
                    let sum: f32 = column
                        .weights()
                        .map(|(x, weight)| weight * sums[x * bytes + color])
                        .sum();
                    *output = (sum + 0.5) as u8;
                }
            }
        });
        pixels
    }

    /// The image that consists of the result of `shrink`.
    pub(crate) fn with_smaller_size<'b>(&self, data: &'b [u8], factor: f32) -> ImageData<'b> {
        let (width, height) = self.smaller_size(factor);
        ImageData::new(data, width, height, self.format)
    }

    /// Copy a row to pixels of red, green and blue.
    pub(crate) fn read_row(&self, y: usize, dest: &mut [f32]) {
        let row = self.row(y);
        match self.format {
            Format::Rgb => {
                for (dest, &value) in dest.iter_mut().zip(row) {
                    *dest = f32::from(value);
                }
            }
            Format::Gray => {
                for (dest, &value) in dest.as_chunks_mut::<3>().0.iter_mut().zip(row) {
                    *dest = [f32::from(value); 3];
                }
            }
        }
    }
}

/// The adjacent pixels in one direction that a pixel of a smaller image covers, the first and last of them partially.
struct Span {
    first: usize,
    last: usize,
    first_weight: f32,
    weight: f32,
    last_weight: f32,
}

impl Span {
    fn new(position: u32, factor: f32, length: u32) -> Self {
        let start = position as f32 * factor;
        let end = (start + factor).min(length as f32);
        let first = start as usize;
        let last = (end.ceil() as usize - 1).max(first);
        let size = end - start;
        let covered = |pixel: usize| (end.min(pixel as f32 + 1.0) - start.max(pixel as f32)) / size;
        Span {
            first,
            last,
            first_weight: covered(first),
            weight: 1.0 / size,
            last_weight: covered(last),
        }
    }

    /// The pixels with their weights, which add up to 1.
    fn weights(&self) -> impl Iterator<Item = (usize, f32)> {
        (self.first..=self.last).map(|pixel| {
            let weight = if pixel == self.first {
                self.first_weight
            } else if pixel == self.last {
                self.last_weight
            } else {
                self.weight
            };
            (pixel, weight)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shrink(data: &[u8], width: u32, height: u32, factor: f32) -> (Vec<u8>, u32, u32) {
        let image = ImageData::from_gray(data, width, height);
        let pixels = image.shrink(factor);
        let smaller = image.with_smaller_size(&pixels, factor);
        (pixels.clone(), smaller.width(), smaller.height())
    }

    #[test]
    fn pixels_of_smaller_images_are_averages() {
        let data = [
            10, 20, 30, 40, 99, //
            50, 61, 70, 80, 99, //
            99, 99, 99, 99, 99,
        ];
        assert_eq!(shrink(&data, 5, 3, 2.0), (vec![35, 55], 2, 1));
        assert_eq!(shrink(&[0, 60, 120], 3, 1, 1.5), (vec![20, 100], 2, 1));
        assert_eq!(shrink(&[0, 60, 120, 200], 4, 1, 3.0), (vec![60], 1, 1));
        assert_eq!(shrink(&data, 5, 3, 1.0), (data.to_vec(), 5, 3));
        // Smaller than a pixel
        assert_eq!(shrink(&[10, 30], 2, 1, 100.0), (vec![20], 1, 1));
    }

    #[test]
    fn colors_of_smaller_images_are_separate() {
        let image = ImageData::from_rgb(&[10, 100, 200, 30, 120, 220], 2, 1);
        assert_eq!(image.shrink(2.0), [20, 110, 210]);
    }
}
