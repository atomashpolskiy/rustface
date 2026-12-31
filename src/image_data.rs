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

    /// Returns the pixels of the image at half the size, by averaging groups of 2x2 pixels. If a side is odd, the last
    /// row or column is not used.
    pub(crate) fn halve(&self) -> Vec<u8> {
        let bytes = self.bytes_per_pixel();
        let mut pixels = Vec::with_capacity(self.data.len() / 4);
        for y in 0..self.height as usize / 2 {
            let (top, bottom) = (self.row(2 * y), self.row(2 * y + 1));
            for (top, bottom) in top
                .chunks_exact(2 * bytes)
                .zip(bottom.chunks_exact(2 * bytes))
            {
                for i in 0..bytes {
                    let values = [top[i], top[i + bytes], bottom[i], bottom[i + bytes]];
                    pixels.push(((values.map(u16::from).iter().sum::<u16>() + 2) / 4) as u8);
                }
            }
        }
        pixels
    }

    /// The image that consists of the result of `halve`.
    pub(crate) fn with_half_size<'b>(&self, data: &'b [u8]) -> ImageData<'b> {
        ImageData::new(data, self.width / 2, self.height / 2, self.format)
    }

    /// Copy a row to pixels of blue, green and red, which is the order that the network expects.
    pub(crate) fn read_row<'b>(&self, y: usize, dest: impl Iterator<Item = &'b mut [f32; 3]>) {
        let row = self.row(y);
        match self.format {
            Format::Rgb => {
                for (dest, &[r, g, b]) in dest.zip(row.as_chunks().0) {
                    *dest = [b, g, r].map(f32::from);
                }
            }
            Format::Gray => {
                for (dest, &value) in dest.zip(row) {
                    *dest = [f32::from(value); 3];
                }
            }
        }
    }
}
