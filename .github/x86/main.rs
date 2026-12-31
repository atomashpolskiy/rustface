//! Usage: app <image> <width> <height, or 0 for the original size> <threads> <minimum size>. Shows the time in ms.
mod version;
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let n = |i: usize| a[i].parse::<u32>().unwrap();
    let mut image = image::open(&a[0]).unwrap().to_rgb8();
    if n(1) > 0 {
        image = image::imageops::resize(&image, n(1), n(2), image::imageops::FilterType::Triangle);
    }
    let detect = version::detector(n(3) as usize, n(4));
    let start = Instant::now();
    let mut best = f64::MAX;
    let mut runs = 0;
    while runs < 3 || start.elapsed().as_millis() < 250 {
        let t = Instant::now();
        std::hint::black_box(detect(&image));
        best = best.min(t.elapsed().as_secs_f64() * 1e3);
        runs += 1;
    }
    println!("{best}");
}
