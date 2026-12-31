use rustface::{Detector, ImageData};

pub fn detector(threads: usize, min_size: u32) -> impl Fn(&image::RgbImage) -> usize {
    let mut detector = Detector::new();
    detector.set_max_threads(threads);
    detector.set_min_face_size(min_size);
    move |i| detector.detect(&ImageData::from_rgb(i, i.width(), i.height())).len()
}
