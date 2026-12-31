use rustface::{ImageData, create_detector};

/// Like `old.rs`. The setting for the minimum size does nothing in this version.
pub fn detector(_threads: usize, _min_size: u32) -> impl Fn(&image::RgbImage) -> usize {
    let detector = std::cell::RefCell::new(create_detector(&std::env::var("MODEL").unwrap()).unwrap());
    let gray = std::sync::OnceLock::new();
    move |i| {
        let gray = gray.get_or_init(|| image::DynamicImage::from(i.clone()).into_luma8());
        detector.borrow_mut().detect(&ImageData::new(gray, i.width(), i.height())).len()
    }
}
