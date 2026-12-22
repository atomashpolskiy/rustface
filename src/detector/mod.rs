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
use crate::common::{FaceInfo, ImageData, Rectangle, Resizer, View, map_with};
use crate::feat::LabBoostedFeatureMap;
use crate::model::Model;

const FUST_MIN_WINDOW_SIZE: u32 = 20;

/// Width and height of the windows that are classified. Faces are found by scaling the image.
const WINDOW_SIZE: usize = 40;

/// The number of rows of windows, and that of individual windows, that are worth involving another thread for.
/// Both take in the order of 50 to 100 microseconds.
const ROWS_PER_BLOCK: usize = 8;
const MIN_WINDOWS_PER_THREAD: usize = 16;

pub struct FuStDetector {
    model: Model,
    slide_wnd_step_x: u32,
    slide_wnd_step_y: u32,
    min_face_size: u32,
    max_face_size: u32,
    cls_thresh: f64,
    image_pyramid_scale_factor: f32,
}

impl FuStDetector {
    pub fn new(model: Model) -> Self {
        FuStDetector {
            model,
            slide_wnd_step_x: 4,
            slide_wnd_step_y: 4,
            min_face_size: FUST_MIN_WINDOW_SIZE,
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
        // The original implementation enlarges the image to find faces that are smaller than the window,
        // at a cost that is proportional to the increase in the number of pixels.
        let max_scale = (WINDOW_SIZE as f32 / self.min_face_size as f32).min(1.0);
        let scales: Vec<f32> = iter::successors(Some(max_scale), |scale| {
            Some(scale * self.image_pyramid_scale_factor)
        })
        .take_while(|&scale| scale >= min_scale)
        .collect();

        let mut faces = self.detect_impl(image, &scales);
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
        self.min_face_size = min_face_size;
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
    fn detect_impl(&self, image: &ImageData<'_>, scales: &[f32]) -> Vec<FaceInfo> {
        let funnel = self.model.funnel();
        let mut candidates = self.scan_image(&funnel.first, image, scales);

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
                        faces = map_with(
                            &faces,
                            MIN_WINDOWS_PER_THREAD,
                            WindowClassifier::new,
                            |classifier, face| classifier.refine(stage, face, image),
                        )
                        .into_iter()
                        .flatten()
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
        &self,
        classifiers: &[LabBoostedClassifier],
        image: &ImageData<'_>,
        scales: &[f32],
    ) -> Vec<Vec<FaceInfo>> {
        let step = (
            self.slide_wnd_step_x as usize,
            self.slide_wnd_step_y as usize,
        );
        let candidates = map_with(scales, 1, LabScanner::new, |scanner, &scale| {
            scanner.scan(classifiers, image, scale, step)
        });
        let candidates = concat_each(classifiers.len(), candidates);
        map_with(
            &candidates,
            1,
            || (),
            |_, candidates| non_maximum_suppression(candidates.clone(), 0.8),
        )
    }
}

/// Concatenate the first lists of all parts, the second ones, etc.
fn concat_each<T>(num_lists: usize, parts: Vec<Vec<Vec<T>>>) -> Vec<Vec<T>> {
    let mut lists: Vec<Vec<T>> = iter::repeat_with(Vec::new).take(num_lists).collect();
    for part in parts {
        for (list, mut items) in lists.iter_mut().zip(part) {
            list.append(&mut items);
        }
    }
    lists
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

    /// Scale the image, and find the windows that are selected by each of the classifiers.
    fn scan(
        &mut self,
        classifiers: &[LabBoostedClassifier],
        image: &ImageData<'_>,
        scale: f32,
        (step_x, step_y): (usize, usize),
    ) -> Vec<Vec<FaceInfo>> {
        let width = (image.width() as f32 * scale) as usize;
        let height = (image.height() as f32 * scale) as usize;
        // Rounding may have made the image slightly smaller than the window.
        let (Some(max_x), Some(max_y)) = (
            width.checked_sub(WINDOW_SIZE),
            height.checked_sub(WINDOW_SIZE),
        ) else {
            return Vec::new();
        };

        self.scaled.resize(width * height, 0);
        self.resizer
            .resize(View::from(image), &mut self.scaled, width);
        let image = ImageData::new(&self.scaled, width as u32, height as u32);
        self.feature_map.compute(&image);
        let feature_map = &self.feature_map;

        let size = (WINDOW_SIZE as f32 / scale + 0.5) as u32;
        let rows: Vec<usize> = (0..=max_y).step_by(step_y).collect();
        let blocks: Vec<&[usize]> = rows.chunks(ROWS_PER_BLOCK).collect();
        let candidates = map_with(&blocks, 1, Vec::new, |selected, rows| {
            let mut candidates = vec![Vec::new(); classifiers.len()];
            for &y in *rows {
                for (classifier, candidates) in classifiers.iter().zip(&mut candidates) {
                    let windows = (0..=max_x).step_by(step_x);
                    classifier.classify_row(&image, feature_map, windows, y, WINDOW_SIZE, selected);
                    candidates.extend(selected.iter().map(|&(x, score)| {
                        let bbox = Rectangle::new(
                            (x as f32 / scale + 0.5) as i32,
                            (y as f32 / scale + 0.5) as i32,
                            size,
                            size,
                        );
                        FaceInfo::with(bbox, f64::from(score))
                    }));
                }
            }
            candidates
        });
        concat_each(classifiers.len(), candidates)
    }
}

/// Applies the slow but accurate classifiers to individual windows.
struct WindowClassifier {
    resizer: Resizer,
    padded: Vec<u8>,
    window: [[u8; WINDOW_SIZE]; WINDOW_SIZE],
    buffers: SurfMlpBuffers,
}

impl WindowClassifier {
    fn new() -> Self {
        WindowClassifier {
            resizer: Resizer::default(),
            padded: Vec::new(),
            window: [[0; WINDOW_SIZE]; WINDOW_SIZE],
            buffers: SurfMlpBuffers::new(),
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
        let prediction = classifier.classify(&self.window, &mut self.buffers)?;

        let bbox = face.bbox();
        let (x, y) = (bbox.x() as f32, bbox.y() as f32);
        let (w, h) = (bbox.width() as f32, bbox.height() as f32);
        let size = ((prediction.size * 2.0 - 1.0) * w + w + 0.5).floor();
        // Like the original implementation, this rounds negative coordinates towards zero.
        let bbox = Rectangle::new(
            ((prediction.x * 2.0 - 1.0) * w + x + (w - size) * 0.5 + 0.5) as i32,
            ((prediction.y * 2.0 - 1.0) * h + y + (h - size) * 0.5 + 0.5) as i32,
            size as u32,
            size as u32,
        );
        Some(FaceInfo::with(bbox, f64::from(prediction.score)))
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

    // Vertical positions, to quickly find the faces that may overlap.
    let mut positions: Vec<(i32, usize)> =
        faces.iter().map(|face| face.bbox().y()).zip(0..).collect();
    positions.sort_unstable();

    let mut is_merged = vec![false; faces.len()];
    let mut merged = Vec::new();
    for selected in 0..faces.len() {
        if is_merged[selected] {
            continue;
        }
        let bbox = *faces[selected].bbox();

        // The intersection over union of two rectangles is at most the height of their intersection divided by the
        // height of the tallest one. So for the threshold to be exceeded, the height of the other rectangle has to be
        // less than `height / thresh`. Of that height, less than a fraction `1 - thresh` can stick out.
        let reach = (bbox.height() as f32 * (1.0 - iou_thresh) / iou_thresh) as i32 + 1;
        let start = positions.partition_point(|&(y, _)| y < bbox.y().saturating_sub(reach));
        let nearby = positions[start..]
            .iter()
            .take_while(|&&(y, _)| y <= bbox.y().saturating_add(reach));

        merged.clear();
        merged.extend(nearby.map(|&(_, i)| i).filter(|&i| {
            i > selected
                && !is_merged[i]
                && intersection_over_union(&bbox, faces[i].bbox()) > iou_thresh
        }));
        // The order in which scores are added up may affect the last digits of the outcome.
        merged.sort_unstable();
        let mut score = faces[selected].score();
        for &i in &merged {
            is_merged[i] = true;
            score += faces[i].score();
        }
        faces[selected].set_score(score);
    }

    let mut is_merged = is_merged.into_iter();
    faces.retain(|_| is_merged.next() == Some(false));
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
        let face = |x, y, size, score| FaceInfo::with(Rectangle::new(x, y, size, size), score);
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

    #[test]
    fn faces_are_merged_according_to_the_definition() {
        let mut state = 1u32;
        let mut random = |n: u32| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 16) % n
        };
        for thresh in [0.3, 0.8] {
            let faces: Vec<FaceInfo> = (0..1000)
                .map(|_| {
                    let (x, y) = (random(100) as i32 - 10, random(100) as i32 - 10);
                    let (width, height) = (20 + random(20), 20 + random(20));
                    // There are faces with the same score.
                    FaceInfo::with(
                        Rectangle::new(x, y, width, height),
                        f64::from(random(500)) / 7.0,
                    )
                })
                .collect();

            let mut expected = Vec::new();
            let mut rest = faces.clone();
            rest.sort_by(|a, b| b.score().total_cmp(&a.score()));
            while !rest.is_empty() {
                let mut best = rest.remove(0);
                let bbox = *best.bbox();
                rest.retain(|face| {
                    let is_merged = intersection_over_union(&bbox, face.bbox()) > thresh;
                    if is_merged {
                        best.set_score(best.score() + face.score());
                    }
                    !is_merged
                });
                expected.push(best);
            }
            assert!(expected.len() < faces.len());
            assert_eq!(non_maximum_suppression(faces, thresh), expected);
        }
    }
}
