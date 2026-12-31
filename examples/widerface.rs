//! Runs the detector on the WIDER FACE validation set, for the benchmark in `benchmarks/widerface`.
//!
//! Usage: widerface <model> <images-dir> <output-dir> [max-side | xFACTOR]
//!        widerface --time <model> <images-dir> <number-of-images> [max-side | xFACTOR]
//!
//! Images are used at their original size by default. They can also be resized to fit in a square of
//! `max-side` pixels, or by a factor, such as `x2`. Predictions refer to the original image.

use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use image::GrayImage;
use image::imageops::{FilterType, resize};
use rustface::{Detector, ImageData};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

#[derive(Clone, Copy)]
enum Size {
    Original,
    MaxSide(u32),
    Factor(f32),
}

impl Size {
    fn parse(arg: Option<&str>) -> Result<Self> {
        Ok(match arg {
            None => Size::Original,
            Some(arg) => match arg.strip_prefix('x') {
                Some(factor) => Size::Factor(factor.parse()?),
                None => Size::MaxSide(arg.parse()?),
            },
        })
    }

    /// Load an image, and return it with the factor by which it was resized.
    fn load(self, path: &Path) -> Result<(GrayImage, f32)> {
        let image = image::open(path)?.to_luma8();
        let (width, height) = image.dimensions();
        let factor = match self {
            Size::Original => return Ok((image, 1.0)),
            Size::MaxSide(side) => side as f32 / width.max(height) as f32,
            Size::Factor(factor) => factor,
        };
        let scale = |length: u32| ((length as f32 * factor).round() as u32).max(1);
        let resized = resize(&image, scale(width), scale(height), FilterType::Triangle);
        Ok((resized, factor))
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args[..] {
        ["--time", model, images, count, ref size @ ..] => time(
            &*create_detector(model)?,
            &list_images(Path::new(images))?,
            count.parse()?,
            Size::parse(size.first().copied())?,
        ),
        [model, images, output, ref size @ ..] => {
            // Nearly all detections are needed for a complete precision-recall curve.
            let mut detector = create_detector(model)?;
            detector.set_score_thresh(f64::MIN_POSITIVE);
            predict(
                &*detector,
                &list_images(Path::new(images))?,
                Path::new(output),
                Size::parse(size.first().copied())?,
            )
        }
        _ => Err("see the source of this example for its usage".into()),
    }
}

fn create_detector(model: &str) -> Result<Box<dyn Detector>> {
    rustface::create_detector(model).map_err(|e| format!("{model}: {e}").into())
}

/// The images are in one directory for each type of event.
fn list_images(root: &Path) -> Result<Vec<PathBuf>> {
    let mut images = Vec::new();
    for event in fs::read_dir(root).map_err(|e| format!("{}: {e}", root.display()))? {
        for image in fs::read_dir(event?.path())? {
            images.push(image?.path());
        }
    }
    images.sort();
    Ok(images)
}

fn predict(detector: &dyn Detector, images: &[PathBuf], output: &Path, size: Size) -> Result<()> {
    let next = AtomicUsize::new(0);
    let work = || -> Result<()> {
        while let Some(path) = images.get(next.fetch_add(1, Ordering::Relaxed)) {
            let (image, factor) = size.load(path)?;
            let faces = detector.detect(&ImageData::new(&image, image.width(), image.height()));

            let mut text = String::new();
            for face in faces {
                let bbox = face.bbox();
                let [x, y] = [bbox.x(), bbox.y()].map(|v| v as f32 / factor);
                let [w, h] = [bbox.width(), bbox.height()].map(|v| v as f32 / factor);
                writeln!(text, "{x} {y} {w} {h} {}", face.score())?;
            }
            let event = path.parent().and_then(Path::file_name).ok_or("no event")?;
            let directory = output.join(event);
            fs::create_dir_all(&directory)?;
            let name = path.file_stem().ok_or("no file name")?;
            fs::write(
                directory.join(format!("{}.txt", name.to_string_lossy())),
                text,
            )?;
        }
        Ok(())
    };
    let threads = thread::available_parallelism()?.get();
    thread::scope(|scope| {
        let workers: Vec<_> = (0..threads).map(|_| scope.spawn(work)).collect();
        workers
            .into_iter()
            .try_for_each(|worker| worker.join().expect("a worker panicked"))
    })
}

/// Measure the mean time for detection with the default settings, for images that are evenly spread over the set.
fn time(detector: &dyn Detector, images: &[PathBuf], count: usize, size: Size) -> Result<()> {
    let mut total = Duration::ZERO;
    let step = (images.len() / count.max(1)).max(1);
    let sample: Vec<_> = images.iter().step_by(step).take(count).collect();
    for path in &sample {
        let (image, _) = size.load(path)?;
        let image = ImageData::new(&image, image.width(), image.height());
        let start = Instant::now();
        std::hint::black_box(detector.detect(&image));
        total += start.elapsed();
    }
    let mean = total.as_secs_f64() * 1000.0 / sample.len() as f64;
    println!("{mean:.1} ms per image, for {} images", sample.len());
    Ok(())
}
