//! Usage: threads <callers> <width> <height> <detections for each caller>. Shows the time per image in ms.
use rustface::{Detector, ImageData};
use std::time::Instant;
fn main() {
    let a: Vec<u32> = std::env::args().skip(1).map(|x| x.parse().unwrap()).collect();
    let img = image::open("assets/test/scientists.jpg").unwrap().to_rgb8();
    let c = image::imageops::crop_imm(&img, 0, 0, a[1], a[2]).to_image();
    let d = Detector::new();
    let mut best = f64::MAX;
    for _ in 0..5 {
        let t = Instant::now();
        std::thread::scope(|s| for _ in 0..a[0] { s.spawn(|| for _ in 0..a[3] { std::hint::black_box(d.detect(&ImageData::from_rgb(&c, a[1], a[2]))); }); });
        let e = t.elapsed().as_secs_f64() * 1e3;
        best = best.min(e / (a[0] * a[3]) as f64);
    }
    println!("{best:.3}");
}
