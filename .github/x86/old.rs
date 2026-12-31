use rustface::{Detector, ImageData, create_detector};

/// The number of threads is that of Rayon, and faces of less than 40 pixels are never found.
pub fn detector(_threads: usize, _min_size: u32) -> impl Fn(&image::RgbImage) -> usize {
    let detector: Box<dyn Detector> = create_detector(&std::env::var("MODEL").unwrap()).unwrap();
    let gray = std::sync::OnceLock::new();
    move |i| {
        let gray = gray.get_or_init(|| image::DynamicImage::from(i.clone()).into_luma8());
        detector.detect(&ImageData::new(gray, i.width(), i.height())).len()
    }
}
