use std::hint::black_box;
use std::time::Duration;

use criterion::{Criterion, criterion_group, criterion_main};
use rustface::{Detector, ImageData};

const IMAGES: [&str; 3] = ["scientists.jpg", "sts107.png", "apollo11.png"];

fn bench_detect(c: &mut Criterion) {
    let mut group = c.benchmark_group("detect");
    group
        .sample_size(20)
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(5));

    let detector = Detector::new();
    for name in IMAGES {
        let img = image::open(format!("assets/test/{name}"))
            .expect("failed to read the test image")
            .to_rgb8();
        group.bench_function(name, |b| {
            let image = ImageData::from_rgb(&img, img.width(), img.height());
            b.iter(|| detector.detect(black_box(&image)))
        });
    }
    group.finish();
}

fn bench_new(c: &mut Criterion) {
    c.bench_function("new", |b| b.iter(Detector::new));
}

criterion_group!(benches, bench_detect, bench_new);
criterion_main!(benches);
