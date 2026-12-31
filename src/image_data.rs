use std::ops::Range;
use std::sync::Arc;

use crate::network::TaskResult;
use crate::tasks::{Inputs, Rows, Tasks};

/// The pixels of an image.
#[derive(Clone, Copy, Debug)]
pub struct ImageData<'a> {
    data: &'a [u8],
    width: u32,
    height: u32,
    format: Format,
}

#[derive(Clone, Copy, Debug)]
pub enum Format {
    Rgb,
    Gray,
}

impl Format {
    fn bytes_per_pixel(self) -> usize {
        match self {
            Format::Rgb => 3,
            Format::Gray => 1,
        }
    }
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
        assert!(width > 0 && height > 0, "Illegal size: {width}x{height}");
        // This can overflow if `usize` has 32 bits.
        let len = (width as usize)
            .checked_mul(format.bytes_per_pixel())
            .and_then(|stride| stride.checked_mul(height as usize));
        assert!(
            len == Some(data.len()),
            "Illegal length for {width}x{height} pixels: {}",
            data.len()
        );
        ImageData {
            data,
            width,
            height,
            format,
        }
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    /// The number of bytes in a row.
    fn stride(&self) -> usize {
        self.width as usize * self.format.bytes_per_pixel()
    }

    fn row(&self, y: usize) -> &'a [u8] {
        &self.data[y * self.stride()..][..self.stride()]
    }
}

/// An image, or a smaller version of it that is the result of some tasks.
#[derive(Clone)]
pub struct Image<'a> {
    /// The pixels, unless they are the result of tasks.
    original: Option<ImageData<'a>>,
    rows: Rows,
    width: usize,
    format: Format,
}

impl<'a> Image<'a> {
    pub fn new(image: ImageData<'a>, tasks: &Tasks<'a, TaskResult>) -> Self {
        Image {
            original: Some(image),
            rows: tasks.divide(image.height as usize),
            width: image.width as usize,
            format: image.format,
        }
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.rows.count()
    }

    pub fn rows(&self) -> &Rows {
        &self.rows
    }

    /// The tasks that compute some rows.
    pub fn tasks(&self, rows: Range<usize>) -> Range<usize> {
        match self.original {
            Some(_) => 0..0,
            None => self.rows.tasks(rows),
        }
    }

    /// Returns row `y`, given the result of its task.
    fn row<'r>(&self, results: &'r Inputs<TaskResult>, y: usize) -> &'r [u8]
    where
        'a: 'r,
    {
        if let Some(image) = self.original {
            return image.row(y);
        }
        let (TaskResult::Pixels(pixels), y) = self.rows.find(results, y) else {
            unreachable!("the task computes something else");
        };
        let stride = self.width * self.format.bytes_per_pixel();
        &pixels[y * stride..][..stride]
    }

    /// Copy a row to pixels of red, green and blue.
    pub fn read_row(&self, results: &Inputs<TaskResult>, y: usize, dest: &mut [f32]) {
        let row = self.row(results, y);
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

    /// Add tasks that make the image smaller by a factor of at least 1. Each pixel becomes the average of the area that
    /// it covers. Pixels at the right and bottom that do not add up to a whole pixel are left out.
    pub fn shrink(&self, tasks: &mut Tasks<'a, TaskResult>, factor: f32) -> Image<'a> {
        let divide = |length: usize| ((length as f32 / factor) as usize).max(1);
        let (width, height) = (divide(self.width), divide(self.height()));
        let bytes = self.format.bytes_per_pixel();
        let columns: Arc<[Span]> = (0..width)
            .map(|x| Span::new(x, factor, self.width))
            .collect();
        let input_rows = |rows: Range<usize>| {
            let span = |y| Span::new(y, factor, self.height());
            span(rows.start).first..span(rows.end - 1).last + 1
        };
        let rows = self
            .rows
            .divide_output(height, tasks.next_index(), input_rows);
        for band in rows.bands() {
            // Go from top to bottom, like the tasks that use the pixels, so few of them have to be in memory.
            let mut previous = None;
            for output_rows in band {
                let image = self.clone();
                let columns = Arc::clone(&columns);
                let inputs = self.tasks(input_rows(output_rows.clone()));
                let index = tasks.next_index();
                tasks.add(previous, inputs, move |results| {
                    let mut pixels = Vec::with_capacity(output_rows.len() * width * bytes);
                    let mut sums = vec![0.0; image.width * bytes];
                    for y in output_rows {
                        sums.fill(0.0);
                        for (y, weight) in Span::new(y, factor, image.height()).weights() {
                            for (sum, &value) in sums.iter_mut().zip(image.row(results, y)) {
                                *sum += weight * f32::from(value);
                            }
                        }
                        for column in &*columns {
                            for color in 0..bytes {
                                let sum: f32 = column
                                    .weights()
                                    .map(|(x, weight)| weight * sums[x * bytes + color])
                                    .sum();
                                pixels.push((sum + 0.5) as u8);
                            }
                        }
                    }
                    TaskResult::Pixels(pixels)
                });
                previous = Some(index);
            }
        }
        Image {
            original: None,
            rows,
            width,
            format: self.format,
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
    fn new(position: usize, factor: f32, length: usize) -> Self {
        let start = position as f32 * factor;
        let end = (start + factor).min(length as f32);
        // Numbers above 2^24 are rounded, so these could be outside of the image.
        let first = (start as usize).min(length - 1);
        let last = (end.ceil() as usize - 1).clamp(first, length - 1);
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

    fn shrink(image: ImageData, factor: f32) -> (Vec<u8>, usize, usize) {
        let mut tasks = Tasks::new(2);
        let smaller = Image::new(image, &tasks).shrink(&mut tasks, factor);
        let pixels = tasks.run().into_iter().flat_map(|result| match result {
            TaskResult::Pixels(pixels) => pixels,
            _ => unreachable!(),
        });
        (pixels.collect(), smaller.width(), smaller.height())
    }

    #[test]
    fn pixels_of_smaller_images_are_averages() {
        let data = [
            10, 20, 30, 40, 99, //
            50, 61, 70, 80, 99, //
            99, 99, 99, 99, 99,
        ];
        assert_eq!(
            shrink(ImageData::from_gray(&data, 5, 3), 2.0),
            (vec![35, 55], 2, 1)
        );
        assert_eq!(
            shrink(ImageData::from_gray(&[0, 60, 120], 3, 1), 1.5),
            (vec![20, 100], 2, 1)
        );
        assert_eq!(
            shrink(ImageData::from_gray(&[0, 60, 120, 200], 4, 1), 3.0),
            (vec![60], 1, 1)
        );
        assert_eq!(
            shrink(ImageData::from_gray(&data, 5, 3), 1.0),
            (data.to_vec(), 5, 3)
        );
        // Smaller than a pixel
        assert_eq!(
            shrink(ImageData::from_gray(&[10, 30], 2, 1), 100.0),
            (vec![20], 1, 1)
        );
    }

    #[test]
    fn pixels_of_huge_images_are_not_outside_of_them() {
        for length in (1 << 24)..(1 << 24) + 20 {
            for factor in [1.1, 4.0 / 3.0, 2.0, 3.7] {
                let count = (length as f32 / factor) as usize;
                for position in count - 5..count {
                    let span = Span::new(position, factor, length);
                    assert!(span.first <= span.last && span.last < length);
                }
            }
        }
    }

    #[test]
    fn colors_of_smaller_images_are_separate() {
        let image = ImageData::from_rgb(&[10, 100, 200, 30, 120, 220], 2, 1);
        assert_eq!(shrink(image, 2.0), (vec![20, 110, 210], 1, 1));
    }
}
