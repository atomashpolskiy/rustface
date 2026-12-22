// This file is part of the open-source port of SeetaFace engine, which originally includes three modules:
//      SeetaFace Detection, SeetaFace Alignment, and SeetaFace Identification.
//
// This file is part of the SeetaFace Detection module, containing codes implementing the face detection method described in the following paper:
//
//      Funnel-structured cascade for multi-view face detection with alignment awareness,
//      Shuzhe Wu, Meina Kan, Zhenliang He, Shiguang Shan, Xilin Chen.
//      In Neurocomputing (under review)
//
// Copyright (C) 2016, Visual Information Processing and Learning (VIPL) group,
// Institute of Computing Technology, Chinese Academy of Sciences, Beijing, China.
//
// As an open-source face recognition engine: you can redistribute SeetaFace source codes
// and/or modify it under the terms of the BSD 2-Clause License.
//
// You should have received a copy of the BSD 2-Clause License along with the software.
// If not, see < https://opensource.org/licenses/BSD-2-Clause>.

use std::error::Error;
use std::process::ExitCode;
use std::time::Instant;

use image::{GrayImage, Rgb, RgbImage};
use rustface::{FaceInfo, ImageData, Rectangle};

const DEFAULT_OUTPUT_PATH: &str = "faces.png";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let result = match args[..] {
        [model_path, image_path] => run(model_path, image_path, DEFAULT_OUTPUT_PATH),
        [model_path, image_path, output_path] => run(model_path, image_path, output_path),
        _ => Err("Usage: image_demo <model-path> <image-path> [output-path]".into()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

fn run(model_path: &str, image_path: &str, output_path: &str) -> Result<(), Box<dyn Error>> {
    let image = image::open(image_path).map_err(|e| format!("Failed to read image: {e}"))?;
    let faces = detect_faces(model_path, &image.to_luma8())?;

    let mut rgb = image.to_rgb8();
    for face in faces {
        draw_rectangle(&mut rgb, face.bbox());
    }
    rgb.save(output_path)
        .map_err(|e| format!("Failed to save result: {e}"))?;
    println!("Saved result to {output_path}");
    Ok(())
}

fn detect_faces(model_path: &str, gray: &GrayImage) -> Result<Vec<FaceInfo>, Box<dyn Error>> {
    let mut detector = rustface::create_detector(model_path)
        .map_err(|e| format!("Failed to create detector: {e}"))?;
    detector.set_score_thresh(2.0);
    detector.set_pyramid_scale_factor(0.8);
    detector.set_slide_window_step(4, 4);

    let image = ImageData::new(gray, gray.width(), gray.height());
    let start = Instant::now();
    let faces = detector.detect(&image);
    println!(
        "Found {} faces in {} ms",
        faces.len(),
        start.elapsed().as_millis()
    );
    Ok(faces)
}

/// Draw the outline of a rectangle, which may be partially outside of the image.
fn draw_rectangle(image: &mut RgbImage, rect: &Rectangle) {
    let (left, top) = (rect.x(), rect.y());
    let (right, bottom) = (
        left + rect.width() as i32 - 1,
        top + rect.height() as i32 - 1,
    );
    let horizontal = (left..=right).flat_map(|x| [(x, top), (x, bottom)]);
    let vertical = (top..=bottom).flat_map(|y| [(left, y), (right, y)]);
    for (x, y) in horizontal.chain(vertical) {
        if let (Ok(x), Ok(y)) = (u32::try_from(x), u32::try_from(y))
            && let Some(pixel) = image.get_pixel_mut_checked(x, y)
        {
            *pixel = Rgb([255, 0, 0]);
        }
    }
}
