//! End-to-end detection benchmarks. Run with `cargo bench`.

use std::hint::black_box;
use std::time::Duration;

use criterion::{Criterion, criterion_group, criterion_main};
use rustface::{Detector, ImageData};

const MODEL: &str = "model/seeta_fd_frontal_v1.0.bin";
const IMAGES: [&str; 3] = ["scientists.jpg", "sts107.png", "apollo11.png"];

fn detector() -> Box<dyn Detector> {
    let mut detector = rustface::create_detector(MODEL).expect("failed to load the model");
    detector.set_min_face_size(20);
    detector.set_score_thresh(2.0);
    detector.set_pyramid_scale_factor(0.8);
    detector.set_slide_window_step(4, 4);
    detector
}

fn bench_detect(c: &mut Criterion) {
    let mut group = c.benchmark_group("detect");
    group
        .sample_size(20)
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(5));

    for name in IMAGES {
        let img = image::open(format!("assets/test/{name}"))
            .expect("failed to read the test image")
            .to_luma8();
        let (width, height) = img.dimensions();
        let mut detector = detector();
        group.bench_function(name, |b| {
            let image = ImageData::new(&img, width, height);
            b.iter(|| detector.detect(black_box(&image)))
        });
    }
    group.finish();
}

fn bench_load_model(c: &mut Criterion) {
    let bytes = std::fs::read(MODEL).expect("failed to read the model");
    c.bench_function("load_model", |b| {
        b.iter(|| rustface::read_model(black_box(bytes.as_slice())).unwrap())
    });
}

criterion_group!(benches, bench_detect, bench_load_model);
criterion_main!(benches);
