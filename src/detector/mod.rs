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

use std::iter;

use crate::Detector;
use crate::classifier::{LabBoostedClassifier, SurfMlpBuffers, SurfMlpClassifier};
use crate::common::{FaceInfo, ImageData, Rectangle, Resizer, View};
use crate::feat::{LabBoostedFeatureMap, SurfMlpFeatureMap};
use crate::model::Model;

const FUST_MIN_WINDOW_SIZE: u32 = 20;

/// Width and height of the windows that are classified. Faces are found by scaling the image.
const WINDOW_SIZE: usize = 40;

pub struct FuStDetector {
    model: Model,
    lab_scanner: LabScanner,
    window_classifier: WindowClassifier,
    slide_wnd_step_x: u32,
    slide_wnd_step_y: u32,
    max_face_size: u32,
    cls_thresh: f64,
    image_pyramid_scale_factor: f32,
}

impl FuStDetector {
    pub fn new(model: Model) -> Self {
        FuStDetector {
            model,
            lab_scanner: LabScanner::new(),
            window_classifier: WindowClassifier::new(),
            slide_wnd_step_x: 4,
            slide_wnd_step_y: 4,
            max_face_size: 0,
            cls_thresh: 3.85,
            image_pyramid_scale_factor: 0.8,
        }
    }
}

impl Detector for FuStDetector {
    fn detect(&mut self, image: &ImageData<'_>) -> Vec<FaceInfo> {
        if !is_legal_image(image) {
            panic!("Illegal image: {:?}", image);
        }

        let mut max_face_size = image.height().min(image.width());
        if self.max_face_size > 0 {
            max_face_size = max_face_size.min(self.max_face_size);
        }
        let min_scale = WINDOW_SIZE as f32 / max_face_size as f32;

        let mut faces = self.detect_impl(image, min_scale);
        faces.retain(|face| face.score() >= self.cls_thresh);
        faces
    }

    fn set_window_size(&mut self, wnd_size: u32) {
        if wnd_size < FUST_MIN_WINDOW_SIZE {
            panic!("Illegal window size: {}", wnd_size);
        }
    }

    fn set_slide_window_step(&mut self, step_x: u32, step_y: u32) {
        if step_x == 0 {
            panic!("Illegal horizontal step: {}", step_x);
        }
        if step_y == 0 {
            panic!("Illegal vertical step: {}", step_y);
        }
        self.slide_wnd_step_x = step_x;
        self.slide_wnd_step_y = step_y;
    }

    fn set_min_face_size(&mut self, min_face_size: u32) {
        if min_face_size < FUST_MIN_WINDOW_SIZE {
            panic!("Illegal min face size: {}", min_face_size);
        }
    }

    #[inline]
    fn set_max_face_size(&mut self, max_face_size: u32) {
        self.max_face_size = max_face_size;
    }

    fn set_pyramid_scale_factor(&mut self, scale_factor: f32) {
        if !(0.01..=0.99).contains(&scale_factor) {
            panic!("Illegal scale factor: {}", scale_factor);
        }
        self.image_pyramid_scale_factor = scale_factor;
    }

    fn set_score_thresh(&mut self, thresh: f64) {
        if thresh <= 0.0 {
            panic!("Illegal threshold: {}", thresh);
        }
        self.cls_thresh = thresh;
    }
}

#[inline]
fn is_legal_image(image: &ImageData<'_>) -> bool {
    image.num_channels() == 1 && image.width() > 0 && image.height() > 0
}

impl FuStDetector {
    fn detect_impl(&mut self, image: &ImageData<'_>, min_scale: f32) -> Vec<FaceInfo> {
        let model = self.model.clone();
        let funnel = model.funnel();
        let mut candidates = self.scan_image(&funnel.first, image, min_scale);

        for (i, hierarchy) in funnel.rest.iter().enumerate() {
            let is_last_hierarchy = i == funnel.rest.len() - 1;
            candidates = hierarchy
                .iter()
                .map(|cascade| {
                    let mut faces: Vec<FaceInfo> = cascade
                        .sources
                        .iter()
                        .flat_map(|&source| candidates[source].iter().copied())
                        .collect();
                    for (k, stage) in cascade.stages.iter().enumerate() {
                        faces = faces
                            .iter()
                            .filter_map(|face| self.window_classifier.refine(stage, face, image))
                            .collect();
                        if k < cascade.stages.len() - 1 {
                            faces = non_maximum_suppression(faces, 0.8);
                        } else if is_last_hierarchy {
                            faces = non_maximum_suppression(faces, 0.3);
                        }
                    }
                    faces
                })
                .collect();
        }
        candidates.swap_remove(0)
    }

    /// Apply the classifiers of the first hierarchy to all windows, at all scales.
    /// Returns the windows selected by each of the classifiers.
    fn scan_image(
        &mut self,
        classifiers: &[LabBoostedClassifier],
        image: &ImageData<'_>,
        min_scale: f32,
    ) -> Vec<Vec<FaceInfo>> {
        let mut candidates = vec![Vec::new(); classifiers.len()];
        let step = (self.slide_wnd_step_x, self.slide_wnd_step_y);
        for scale in iter::successors(Some(1.0), |scale| {
            Some(scale * self.image_pyramid_scale_factor)
        })
        .take_while(|&scale| scale >= min_scale)
        {
            self.lab_scanner
                .scan(classifiers, image, scale, step, &mut candidates);
        }
        candidates
            .into_iter()
            .map(|candidates| non_maximum_suppression(candidates, 0.8))
            .collect()
    }
}

/// Applies the fast classifiers of the first hierarchy to all windows in an image.
struct LabScanner {
    resizer: Resizer,
    scaled: Vec<u8>,
    feature_map: LabBoostedFeatureMap,
}

impl LabScanner {
    fn new() -> Self {
        LabScanner {
            resizer: Resizer::default(),
            scaled: Vec::new(),
            feature_map: LabBoostedFeatureMap::new(),
        }
    }

    /// Scale the image, and add the windows selected by each of the classifiers to its list of candidates.
    fn scan(
        &mut self,
        classifiers: &[LabBoostedClassifier],
        image: &ImageData<'_>,
        scale: f32,
        (step_x, step_y): (u32, u32),
        candidates: &mut [Vec<FaceInfo>],
    ) {
        let width = (image.width() as f32 * scale) as usize;
        let height = (image.height() as f32 * scale) as usize;
        // Rounding may have made the image slightly smaller than the window.
        let (Some(max_x), Some(max_y)) = (
            width.checked_sub(WINDOW_SIZE),
            height.checked_sub(WINDOW_SIZE),
        ) else {
            return;
        };

        self.scaled.resize(width * height, 0);
        self.resizer
            .resize(View::from(image), &mut self.scaled, width);
        let image = ImageData::new(&self.scaled, width as u32, height as u32);
        self.feature_map.compute(&image);

        let size = (WINDOW_SIZE as f32 / scale + 0.5) as u32;
        for y in (0..=max_y).step_by(step_y as usize) {
            for x in (0..=max_x).step_by(step_x as usize) {
                for (classifier, candidates) in classifiers.iter().zip(&mut *candidates) {
                    if let Some(score) =
                        classifier.classify(&image, &self.feature_map, x, y, WINDOW_SIZE)
                    {
                        let mut face = FaceInfo::new();
                        *face.bbox_mut() = Rectangle::new(
                            (x as f32 / scale + 0.5) as i32,
                            (y as f32 / scale + 0.5) as i32,
                            size,
                            size,
                        );
                        face.set_score(f64::from(score));
                        candidates.push(face);
                    }
                }
            }
        }
    }
}

/// Applies the slow but accurate classifiers to individual windows.
struct WindowClassifier {
    resizer: Resizer,
    padded: Vec<u8>,
    window: [[u8; WINDOW_SIZE]; WINDOW_SIZE],
    feature_map: SurfMlpFeatureMap,
    buffers: SurfMlpBuffers,
}

impl WindowClassifier {
    fn new() -> Self {
        WindowClassifier {
            resizer: Resizer::default(),
            padded: Vec::new(),
            window: [[0; WINDOW_SIZE]; WINDOW_SIZE],
            feature_map: SurfMlpFeatureMap::new(),
            buffers: SurfMlpBuffers::default(),
        }
    }

    /// Classify the part of an image that may contain a face.
    /// Returns the face with an improved position, size and score, or `None` if it is not a face.
    fn refine(
        &mut self,
        classifier: &SurfMlpClassifier,
        face: &FaceInfo,
        image: &ImageData<'_>,
    ) -> Option<FaceInfo> {
        self.extract_window(image, face.bbox())?;
        self.feature_map.compute(&self.window);
        let prediction = classifier.classify(&self.feature_map, &mut self.buffers)?;

        let bbox = face.bbox();
        let (x, y) = (bbox.x().max(0) as f32, bbox.y().max(0) as f32);
        let (w, h) = (bbox.width() as f32, bbox.height() as f32);
        let size = ((prediction.size * 2.0 - 1.0) * w + w + 0.5).floor();
        let mut face = FaceInfo::new();
        *face.bbox_mut() = Rectangle::new(
            ((prediction.x * 2.0 - 1.0) * w + x + (w - size) * 0.5 + 0.5).floor() as i32,
            ((prediction.y * 2.0 - 1.0) * h + y + (h - size) * 0.5 + 0.5).floor() as i32,
            size as u32,
            size as u32,
        );
        face.set_score(f64::from(prediction.score));
        Some(face)
    }

    /// Scale a part of the image to the size of a window. Anything outside of the image is black.
    /// Returns `None` if it is entirely outside of the image, or too small to be scaled.
    fn extract_window(&mut self, image: &ImageData<'_>, bbox: &Rectangle) -> Option<()> {
        let (width, height) = (bbox.width() as usize, bbox.height() as usize);
        if width < 2 || height < 2 {
            return None;
        }
        let columns = Overlap::new(bbox.x(), width, image.width() as usize)?;
        let rows = Overlap::new(bbox.y(), height, image.height() as usize)?;

        let window = self.window.as_flattened_mut();
        if columns.len == width && rows.len == height {
            let view = View::new(image, columns.start, rows.start, width, height);
            self.resizer.resize(view, window, WINDOW_SIZE);
            return Some(());
        }

        self.padded.clear();
        self.padded.resize(width * height, 0);
        for (dest, src) in self
            .padded
            .chunks_exact_mut(width)
            .skip(rows.padding)
            .zip(
                image
                    .data()
                    .chunks_exact(image.width() as usize)
                    .skip(rows.start),
            )
            .take(rows.len)
        {
            dest[columns.padding..][..columns.len]
                .copy_from_slice(&src[columns.start..][..columns.len]);
        }
        let padded = ImageData::new(&self.padded, bbox.width(), bbox.height());
        self.resizer
            .resize(View::from(&padded), window, WINDOW_SIZE);
        Some(())
    }
}

/// The part of a range of pixels that is inside of the image, in one dimension.
#[derive(Debug, PartialEq)]
struct Overlap {
    /// Where it starts in the image.
    start: usize,
    len: usize,
    /// The number of pixels before the start of the image.
    padding: usize,
}

impl Overlap {
    /// Returns `None` if there is no overlap.
    fn new(position: i32, len: usize, image_len: usize) -> Option<Self> {
        let start = usize::try_from(position).unwrap_or(0);
        let padding = usize::try_from(-i64::from(position)).unwrap_or(0);
        let len = len.checked_sub(padding)?.min(image_len.checked_sub(start)?);
        (len > 0).then_some(Overlap {
            start,
            len,
            padding,
        })
    }
}

/// Merge overlapping faces into the one with the highest score, which is increased by the scores of the others.
/// The result is sorted by the original scores, from high to low.
fn non_maximum_suppression(mut faces: Vec<FaceInfo>, iou_thresh: f32) -> Vec<FaceInfo> {
    faces.sort_by(|a, b| b.score().total_cmp(&a.score()));

    let mut selected = 0;
    while selected < faces.len() {
        let bbox = *faces[selected].bbox();
        let mut score = faces[selected].score();
        // Move the faces that are not merged forward.
        let mut num_kept = selected + 1;
        for i in selected + 1..faces.len() {
            if intersection_over_union(&bbox, faces[i].bbox()) > iou_thresh {
                score += faces[i].score();
            } else {
                faces[num_kept] = faces[i];
                num_kept += 1;
            }
        }
        faces.truncate(num_kept);
        faces[selected].set_score(score);
        selected += 1;
    }
    faces
}

fn intersection_over_union(a: &Rectangle, b: &Rectangle) -> f32 {
    let right = |r: &Rectangle| r.x() + r.width() as i32;
    let bottom = |r: &Rectangle| r.y() + r.height() as i32;
    let width = right(a).min(right(b)) - a.x().max(b.x());
    let height = bottom(a).min(bottom(b)) - a.y().max(b.y());
    if width <= 0 || height <= 0 {
        return 0.0;
    }

    let area = |r: &Rectangle| (u64::from(r.width()) * u64::from(r.height())) as f32;
    let intersection = (i64::from(width) * i64::from(height)) as f32;
    intersection / (area(a) + area(b) - intersection)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlap_of_a_range_with_the_image() {
        let overlap =
            |position, len| Overlap::new(position, len, 100).map(|o| (o.start, o.len, o.padding));
        assert_eq!(overlap(10, 20), Some((10, 20, 0)));
        assert_eq!(overlap(0, 100), Some((0, 100, 0)));
        assert_eq!(overlap(-5, 20), Some((0, 15, 5)));
        assert_eq!(overlap(90, 20), Some((90, 10, 0)));
        assert_eq!(overlap(-5, 200), Some((0, 100, 5)));
        assert_eq!(overlap(-20, 20), None);
        assert_eq!(overlap(-30, 20), None);
        assert_eq!(overlap(100, 20), None);
        assert_eq!(overlap(i32::MAX, 20), None);
        assert_eq!(overlap(i32::MIN, 20), None);
    }

    #[test]
    fn windows_are_padded_outside_of_the_image() {
        let mut classifier = WindowClassifier::new();
        let pixels = [9; 60 * 50];
        let image = ImageData::new(&pixels, 60, 50);
        for (x, y) in [
            (5, 5),
            (-10, 0),
            (0, -10),
            (-3, -7),
            (40, 0),
            (0, 30),
            (35, 25),
        ] {
            let bbox = Rectangle::new(x, y, 40, 40);
            classifier.extract_window(&image, &bbox).unwrap();
            for (i, &pixel) in classifier.window.as_flattened().iter().enumerate() {
                let (x, y) = (x + (i % 40) as i32, y + (i / 40) as i32);
                let is_inside = (0..60).contains(&x) && (0..50).contains(&y);
                assert_eq!(pixel, if is_inside { 9 } else { 0 }, "({x}, {y})");
            }
        }
        for bbox in [
            Rectangle::new(-40, 0, 40, 40),
            Rectangle::new(0, 50, 40, 40),
            Rectangle::new(60, 0, 40, 40),
            Rectangle::new(10, 10, 0, 0),
            Rectangle::new(10, 10, 1, 1),
        ] {
            assert!(classifier.extract_window(&image, &bbox).is_none());
        }
    }

    #[test]
    fn overlapping_faces_are_merged() {
        let face = |x, y, size, score| {
            let mut face = FaceInfo::new();
            *face.bbox_mut() = Rectangle::new(x, y, size, size);
            face.set_score(score);
            face
        };
        let merged = non_maximum_suppression(
            vec![
                face(1, 1, 10, 1.0),
                face(50, 50, 10, 2.0),
                face(0, 0, 10, 4.0),
                face(9, 9, 10, 3.0),
                face(50, 51, 10, 0.5),
            ],
            0.5,
        );
        let merged: Vec<_> = merged.iter().map(|f| (f.bbox().x(), f.score())).collect();
        assert_eq!(merged, [(0, 5.0), (9, 3.0), (50, 2.5)]);
        assert!(non_maximum_suppression(Vec::new(), 0.5).is_empty());
    }
}
