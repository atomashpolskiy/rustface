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

use std::{cmp, ptr};

use crate::Detector;
use crate::classifier::{LabBoostedClassifier, SurfMlpBuffers, SurfMlpClassifier};
use crate::common::{FaceInfo, ImageData, ImagePyramid, Rectangle, resize_image};
use crate::feat::FeatureMap;
use crate::feat::LabBoostedFeatureMap;
use crate::feat::SurfMlpFeatureMap;
use crate::model::Model;

const FUST_MIN_WINDOW_SIZE: u32 = 20;

impl Detector for FuStDetector {
    fn detect(&mut self, image: &ImageData) -> Vec<FaceInfo> {
        if !is_legal_image(image) {
            panic!("Illegal image: {:?}", image);
        }

        let mut min_img_size = cmp::min(image.height(), image.width());
        if self.max_face_size > 0 {
            min_img_size = cmp::min(self.max_face_size as u32, min_img_size);
        }

        const K_WND_SIZE: f32 = 40.0;

        let mut image_pyramid = ImagePyramid::new();
        image_pyramid.set_image_1x(image.data(), image.width(), image.height());
        // TODO: uncomment (expect perf hit)
        //        image_pyramid.set_max_scale(K_WND_SIZE / self.min_face_size as f32);
        image_pyramid.set_min_scale(K_WND_SIZE / min_img_size as f32);
        image_pyramid.set_scale_step(self.image_pyramid_scale_factor);
        self.set_window_size(K_WND_SIZE as u32);

        self.detect_impl(&mut image_pyramid)
            .into_iter()
            .filter(|x| x.score() >= self.cls_thresh)
            .collect()
    }

    fn set_window_size(&mut self, wnd_size: u32) {
        if wnd_size < FUST_MIN_WINDOW_SIZE {
            panic!("Illegal window size: {}", wnd_size);
        }
        self.wnd_size = wnd_size;
    }

    fn set_slide_window_step(&mut self, step_x: u32, step_y: u32) {
        if step_x <= 0 {
            panic!("Illegal horizontal step: {}", step_x);
        }
        if step_y <= 0 {
            panic!("Illegal vertical step: {}", step_y);
        }
        self.slide_wnd_step_x = step_x;
        self.slide_wnd_step_y = step_y;
    }

    fn set_min_face_size(&mut self, min_face_size: u32) {
        if min_face_size < FUST_MIN_WINDOW_SIZE {
            panic!("Illegal min face size: {}", min_face_size);
        }
        self.min_face_size = min_face_size as i32;
    }

    #[inline]
    fn set_max_face_size(&mut self, max_face_size: u32) {
        self.max_face_size = max_face_size as i32;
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
fn is_legal_image(image: &ImageData) -> bool {
    image.num_channels() == 1 && image.width() > 0 && image.height() > 0
}

pub struct FuStDetector {
    feature_maps: FeatureMaps,
    model: Model,
    wnd_data_buf: Vec<u8>,
    wnd_data: Vec<u8>,
    wnd_size: u32,
    slide_wnd_step_x: u32,
    slide_wnd_step_y: u32,
    min_face_size: i32,
    max_face_size: i32,
    cls_thresh: f64,
    image_pyramid_scale_factor: f32,
}

struct FeatureMaps {
    lab_boosted: LabBoostedFeatureMap,
    surf_mlp: SurfMlpFeatureMap,
    surf_buf: SurfMlpBuffers,
}

impl FuStDetector {
    pub fn new(model: Model) -> Self {
        let wnd_size = 40;
        let slide_wnd_step_x = 4;
        let slide_wnd_step_y = 4;

        FuStDetector {
            feature_maps: FeatureMaps {
                lab_boosted: LabBoostedFeatureMap::new(),
                surf_mlp: SurfMlpFeatureMap::new(),
                surf_buf: SurfMlpBuffers::new(),
            },
            model,
            wnd_data_buf: vec![0; (wnd_size * wnd_size) as usize],
            wnd_data: vec![0; (wnd_size * wnd_size) as usize],
            wnd_size,
            slide_wnd_step_x,
            slide_wnd_step_y,
            min_face_size: 20,
            max_face_size: -1,
            cls_thresh: 3.85,
            image_pyramid_scale_factor: 0.8,
        }
    }

    fn get_window_data(&mut self, img: &ImageData, wnd: &mut Rectangle) {
        let roi = wnd;

        let roi_width = roi.width() as i32;
        let roi_height = roi.height() as i32;
        let img_width = img.width() as i32;
        let img_height = img.height() as i32;

        let pad_right = cmp::max(roi.x() + roi_width - img_width, 0);
        let pad_left = if roi.x() >= 0 {
            0
        } else {
            let t = roi.x();
            roi.set_x(0);
            -t
        };
        let pad_bottom = cmp::max(roi.y() + roi_height - img_height, 0);
        let pad_top = if roi.y() >= 0 {
            0
        } else {
            let t = roi.y();
            roi.set_y(0);
            -t
        };

        self.wnd_data_buf
            .resize((roi_width * roi_height) as usize, 0);
        let mut src;
        unsafe {
            src = img
                .data()
                .as_ptr()
                .offset((roi.y() * img_width + roi.x()) as isize);
        }
        let mut dest = self.wnd_data_buf.as_mut_ptr();
        let len = roi_width as usize;
        let len2 = (roi_width - pad_left - pad_right) as usize;

        if pad_top > 0 {
            unsafe {
                ptr::write_bytes(dest, 0, len * pad_top as usize);
                dest = dest.offset((roi_width * pad_top) as isize);
            }
        }

        match (pad_left, pad_right) {
            (0, 0) => {
                for _y in pad_top..(roi_height - pad_bottom) {
                    unsafe {
                        ptr::copy_nonoverlapping(src, dest, len);
                        src = src.offset(img_width as isize);
                        dest = dest.offset(roi_width as isize);
                    }
                }
            }
            (0, _) => {
                for _y in pad_top..(roi_height - pad_bottom) {
                    unsafe {
                        ptr::copy_nonoverlapping(src, dest, len2);
                        src = src.offset(img_width as isize);
                        dest = dest.offset(roi_width as isize);
                        ptr::write_bytes(dest.offset(-pad_right as isize), 0, pad_right as usize);
                    }
                }
            }
            (_, 0) => {
                for _y in pad_top..(roi_height - pad_bottom) {
                    unsafe {
                        ptr::write_bytes(dest, 0, pad_left as usize);
                        ptr::copy_nonoverlapping(src, dest.offset(pad_left as isize), len2);
                        src = src.offset(img_width as isize);
                        dest = dest.offset(roi_width as isize);
                    }
                }
            }
            (_, _) => {
                for _y in pad_top..(roi_height - pad_bottom) {
                    unsafe {
                        ptr::write_bytes(dest, 0, pad_left as usize);
                        ptr::copy_nonoverlapping(src, dest.offset(pad_left as isize), len2);
                        src = src.offset(img_width as isize);
                        dest = dest.offset(roi_width as isize);
                        ptr::write_bytes(dest.offset(-pad_right as isize), 0, pad_right as usize);
                    }
                }
            }
        }

        if pad_bottom > 0 {
            unsafe {
                ptr::write_bytes(dest, 0, len * pad_bottom as usize);
            }
        }

        let src_img = ImageData::new(&self.wnd_data_buf, roi.width(), roi.height());
        resize_image(&src_img, &mut self.wnd_data, self.wnd_size, self.wnd_size);
    }

    fn detect_impl(&mut self, image: &mut ImagePyramid) -> Vec<FaceInfo> {
        let model = self.model.clone();
        let funnel = model.funnel();
        let mut candidates = self.scan_windows(&funnel.first, image);

        let image = image.get_image_1x();
        for (i, hierarchy) in funnel.rest.iter().enumerate() {
            let is_last_hierarchy = i == funnel.rest.len() - 1;
            candidates = hierarchy
                .iter()
                .map(|cascade| {
                    let mut faces: Vec<FaceInfo> = cascade
                        .sources
                        .iter()
                        .flat_map(|&source| candidates[source].iter().cloned())
                        .collect();
                    for (k, stage) in cascade.stages.iter().enumerate() {
                        faces = self.refine(stage, faces, &image);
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
    fn scan_windows(
        &mut self,
        classifiers: &[LabBoostedClassifier],
        image: &mut ImagePyramid,
    ) -> Vec<Vec<FaceInfo>> {
        let mut candidates = vec![Vec::new(); classifiers.len()];

        while let Some((image_scaled, scale_factor)) = image.get_next_scale_image() {
            // Rounding may have made the image slightly smaller than the window.
            let (Some(max_x), Some(max_y)) = (
                image_scaled.width().checked_sub(self.wnd_size),
                image_scaled.height().checked_sub(self.wnd_size),
            ) else {
                continue;
            };
            let feature_map = &mut self.feature_maps.lab_boosted;
            feature_map.compute(&image_scaled);

            let size = (self.wnd_size as f32 / scale_factor + 0.5) as u32;
            for y in (0..=max_y).step_by(self.slide_wnd_step_y as usize) {
                for x in (0..=max_x).step_by(self.slide_wnd_step_x as usize) {
                    for (classifier, candidates) in classifiers.iter().zip(&mut candidates) {
                        let score = classifier.classify(
                            &image_scaled,
                            feature_map,
                            x as usize,
                            y as usize,
                            self.wnd_size as usize,
                        );
                        if score.is_positive() {
                            let mut face = FaceInfo::new();
                            *face.bbox_mut() = Rectangle::new(
                                (x as f32 / scale_factor + 0.5) as i32,
                                (y as f32 / scale_factor + 0.5) as i32,
                                size,
                                size,
                            );
                            face.set_score(f64::from(score.score()));
                            candidates.push(face);
                        }
                    }
                }
            }
        }

        candidates
            .into_iter()
            .map(|candidates| non_maximum_suppression(candidates, 0.8))
            .collect()
    }

    /// Drop the candidates that are rejected by the classifier, and improve the position and size of the others.
    fn refine(
        &mut self,
        classifier: &SurfMlpClassifier,
        mut faces: Vec<FaceInfo>,
        image: &ImageData<'_>,
    ) -> Vec<FaceInfo> {
        let mut outputs = Vec::new();
        faces.retain_mut(|face| {
            let bbox = face.bbox();
            if bbox.x() + bbox.width() as i32 <= 0 || bbox.y() + bbox.height() as i32 <= 0 {
                return false;
            }

            self.get_window_data(image, face.bbox_mut());
            let maps = &mut self.feature_maps;
            maps.surf_mlp.compute(&ImageData::new(
                &self.wnd_data,
                self.wnd_size,
                self.wnd_size,
            ));
            let window = Rectangle::new(0, 0, self.wnd_size, self.wnd_size);
            let score =
                classifier.classify(&mut outputs, &mut maps.surf_buf, &mut maps.surf_mlp, window);
            if !score.is_positive() {
                return false;
            }

            let bbox = face.bbox_mut();
            let (x, y) = (bbox.x() as f32, bbox.y() as f32);
            let (w, h) = (bbox.width() as f32, bbox.height() as f32);
            let size = ((outputs[3] * 2.0 - 1.0) * w + w + 0.5).floor();
            *bbox = Rectangle::new(
                ((outputs[1] * 2.0 - 1.0) * w + x + (w - size) * 0.5 + 0.5).floor() as i32,
                ((outputs[2] * 2.0 - 1.0) * h + y + (h - size) * 0.5 + 0.5).floor() as i32,
                size as u32,
                size as u32,
            );
            face.set_score(f64::from(score.score()));
            true
        });
        faces
    }
}

/// Merge overlapping faces into the one with the highest score.
/// The resulting faces are sorted by descending score, before adding up the scores of the merged ones.
fn non_maximum_suppression(mut bboxes: Vec<FaceInfo>, iou_thresh: f32) -> Vec<FaceInfo> {
    let mut bboxes_nms: Vec<FaceInfo> = Vec::new();
    bboxes.sort_by(|x, y| y.score().total_cmp(&x.score()));

    let mut select_idx = 0;
    let mut mask_merged = vec![false; bboxes.len()];

    loop {
        while select_idx < bboxes.len() && mask_merged[select_idx] {
            select_idx += 1;
        }

        if select_idx == bboxes.len() {
            break;
        }

        bboxes_nms.push(bboxes[select_idx].clone());
        mask_merged[select_idx] = true;

        let mut score;
        {
            score = bboxes_nms.last().unwrap().score();
        }

        let area1;
        let x1;
        let y1;
        let x2;
        let y2;
        {
            area1 = (bboxes[select_idx].bbox().width() * bboxes[select_idx].bbox().height()) as f32;
            x1 = bboxes[select_idx].bbox().x();
            y1 = bboxes[select_idx].bbox().y();
            x2 = bboxes[select_idx].bbox().x() + bboxes[select_idx].bbox().width() as i32 - 1;
            y2 = bboxes[select_idx].bbox().y() + bboxes[select_idx].bbox().height() as i32 - 1;
        }

        select_idx += 1;

        for i in select_idx..bboxes.len() {
            if mask_merged[i] {
                continue;
            }

            let x = cmp::max(x1, bboxes[i].bbox().x());
            let y = cmp::max(y1, bboxes[i].bbox().y());
            let w = cmp::min(
                x2,
                bboxes[i].bbox().x() + bboxes[i].bbox().width() as i32 - 1,
            ) - x
                + 1;
            let h = cmp::min(
                y2,
                bboxes[i].bbox().y() + bboxes[i].bbox().height() as i32 - 1,
            ) - y
                + 1;

            if w <= 0 || h <= 0 {
                continue;
            }

            let area2 = (bboxes[i].bbox().width() * bboxes[i].bbox().height()) as f32;
            let area_intersect = (w * h) as f32;
            let area_union = area1 + area2 - area_intersect;
            if area_intersect / area_union > iou_thresh {
                mask_merged[i] = true;
                let bbox_i_score = bboxes[i].score();
                score += bbox_i_score;
            }
        }

        bboxes_nms.last_mut().unwrap().set_score(score);
    }

    bboxes_nms
}
