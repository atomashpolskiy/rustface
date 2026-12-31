// usage: lite <raw rgb file> <width> <height> <repeats>
use rustface::{Detector, ImageData};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n = |i: usize| a[i].parse::<u32>().unwrap();
    let data = std::fs::read(&a[1]).unwrap();
    let image = ImageData::from_rgb(&data, n(2), n(3));
    let d = Detector::new();
    let mut best = f64::MAX;
    let mut sum = 0.0;
    for _ in 0..n(4) {
        let t = std::time::Instant::now();
        sum = d.detect(&image).iter().map(|f| f.score() + f.bbox().x()).sum::<f32>();
        best = best.min(t.elapsed().as_secs_f64() * 1e3);
    }
    println!("{best:.2} {sum:.2}");
}
