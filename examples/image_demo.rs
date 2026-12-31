//! Draws a rectangle around each face in an image, and dots on its eyes, nose and corners of the mouth.

use std::error::Error;
use std::process::ExitCode;
use std::time::Instant;

use image::{Rgb, RgbImage};
use rustface::{Detector, FaceInfo, ImageData};

const DEFAULT_OUTPUT_PATH: &str = "faces.png";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let result = match args[..] {
        [image_path] => run(image_path, DEFAULT_OUTPUT_PATH),
        [image_path, output_path] => run(image_path, output_path),
        _ => Err("Usage: image_demo <image-path> [output-path]".into()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

fn run(image_path: &str, output_path: &str) -> Result<(), Box<dyn Error>> {
    let mut image = image::open(image_path)
        .map_err(|e| format!("Failed to read image: {e}"))?
        .to_rgb8();

    let detector = Detector::new();
    let start = Instant::now();
    let faces = detector.detect(&ImageData::from_rgb(&image, image.width(), image.height()));
    println!(
        "Found {} faces in {} ms",
        faces.len(),
        start.elapsed().as_millis()
    );

    for face in &faces {
        draw_face(&mut image, face);
    }
    image
        .save(output_path)
        .map_err(|e| format!("Failed to save result: {e}"))?;
    println!("Saved result to {output_path}");
    Ok(())
}

fn draw_face(image: &mut RgbImage, face: &FaceInfo) {
    const RED: Rgb<u8> = Rgb([255, 0, 0]);
    const GREEN: Rgb<u8> = Rgb([0, 255, 0]);

    let bbox = face.bbox();
    let (left, top) = (bbox.x() as i32, bbox.y() as i32);
    let (right, bottom) = (left + bbox.width() as i32, top + bbox.height() as i32);
    for x in left..=right {
        draw_pixel(image, x, top, RED);
        draw_pixel(image, x, bottom, RED);
    }
    for y in top..=bottom {
        draw_pixel(image, left, y, RED);
        draw_pixel(image, right, y, RED);
    }

    let landmarks = face.landmarks();
    for (x, y) in [
        landmarks.right_eye,
        landmarks.left_eye,
        landmarks.nose,
        landmarks.right_mouth_corner,
        landmarks.left_mouth_corner,
    ] {
        for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            draw_pixel(image, x as i32 + dx, y as i32 + dy, GREEN);
        }
    }
}

/// Does nothing if the pixel is outside of the image.
fn draw_pixel(image: &mut RgbImage, x: i32, y: i32, color: Rgb<u8>) {
    if let (Ok(x), Ok(y)) = (u32::try_from(x), u32::try_from(y))
        && let Some(pixel) = image.get_pixel_mut_checked(x, y)
    {
        *pixel = color;
    }
}
