use std::thread;

use crate::image_data::Image;
use crate::network::{Network, NetworkOutput, TaskResult};
use crate::tasks::Tasks;
use crate::{FaceInfo, ImageData, Landmarks, Rectangle};

const DEFAULT_SCORE_THRESHOLD: f32 = 0.8;

/// Of the detections that overlap more than this, only the one with the highest score is returned.
const MAX_OVERLAP: f32 = 0.45;

/// The network does not recognize faces that are much larger than this. To find those, images of which both sides are
/// larger are also searched at half the size, repeatedly.
const MAX_SIZE: usize = 480;

/// If the minimum size of the faces is larger than this, the image is made smaller such that it becomes this. The
/// network can find faces of 10 pixels, but misses many of those below about 30 pixels.
const MIN_RELIABLE_FACE_SIZE: f32 = 30.0;

/// The number of pixels for which it is worth starting another thread.
const PIXELS_PER_THREAD: usize = 10_000;

/// Finds faces in images. A detector can be shared between threads.
pub struct Detector {
    network: Network,
    score_threshold: f32,
    min_face_size: u32,
    threads: usize,
}

impl Default for Detector {
    fn default() -> Self {
        Self::new()
    }
}

impl Detector {
    /// Create a detector. It can be used for any number of images.
    pub fn new() -> Self {
        Detector {
            network: Network::new(),
            score_threshold: DEFAULT_SCORE_THRESHOLD,
            min_face_size: 0,
            threads: thread::available_parallelism().map_or(1, |threads| threads.get()),
        }
    }

    /// Set the minimum score of the faces to return, from 0 to 1. The default is 0.8.
    ///
    /// A lower value finds more faces, but also more things that are not a face. Values near 0 make detection far slower
    /// for large images, as there are many overlapping results to compare.
    ///
    /// # Panics
    ///
    /// Panics if `threshold` is not in the range from 0 to 1.
    pub fn set_score_threshold(&mut self, threshold: f32) {
        assert!(
            (0.0..=1.0).contains(&threshold),
            "Illegal threshold: {threshold}"
        );
        self.score_threshold = threshold;
    }

    /// Set the minimum size of the faces to return, in pixels. This is the largest of the width and height of the
    /// rectangle around a face. The default is 0.
    ///
    /// Values above 30 make detection faster, as they allow for making the image smaller: about 3 times for a value of
    /// 60, and 10 times for 120. Some faces that are not much larger than the minimum are not found because of this.
    pub fn set_min_face_size(&mut self, size: u32) {
        self.min_face_size = size;
    }

    /// Set the maximum number of threads to use for an image, including the one that calls `detect`. The default is the
    /// number of CPU cores that are available to the program. Small images use fewer threads.
    ///
    /// If you handle many images at the same time, a single thread for each of them is the most efficient.
    ///
    /// # Panics
    ///
    /// Panics if `threads` is 0.
    pub fn set_max_threads(&mut self, threads: usize) {
        assert!(threads > 0, "At least one thread is needed");
        self.threads = threads;
    }

    /// Find the faces in an image. Those with the highest score come first.
    pub fn detect(&self, image: &ImageData<'_>) -> Vec<FaceInfo> {
        let min_size = self.min_face_size as f32;
        let first_factor = (min_size / MIN_RELIABLE_FACE_SIZE).max(1.0);
        let pixels = image.width() as f32 * image.height() as f32 / first_factor.powi(2);
        let threads = self.threads.min(1 + pixels as usize / PIXELS_PER_THREAD);
        let mut tasks = Tasks::new(threads);

        let mut image = Image::new(*image, &tasks);
        if first_factor > 1.0 {
            image = image.shrink(&mut tasks, first_factor);
        }
        // Each with the size of the original image relative to it
        let mut images = vec![(image, first_factor)];
        while let Some((image, scale)) = images.last()
            && image.width().min(image.height()) > MAX_SIZE
        {
            let smaller = image.shrink(&mut tasks, 2.0);
            images.push((smaller, scale * 2.0));
        }
        // Tasks that are added last go first. Those for the largest image take most of the time.
        for (image, scale) in images.into_iter().rev() {
            self.network.add_tasks(&mut tasks, image, move |output| {
                self.find_faces(&output, scale)
            });
        }

        let faces = tasks.run().into_iter().flat_map(|result| match result {
            TaskResult::Faces(faces) => faces,
            _ => unreachable!("the results of all other tasks are used"),
        });
        let mut faces = non_maximum_suppression(faces.collect());
        faces.retain(|face| face.bbox.width.max(face.bbox.height) >= min_size);
        faces
    }

    fn find_faces(&self, output: &NetworkOutput, scale: f32) -> Vec<FaceInfo> {
        let mut faces = Vec::new();
        let stride = output.stride as f32 * scale;
        for (y, row) in (output.first_row..).zip(output.data.chunks_exact(output.width)) {
            for (x, values) in row.iter().enumerate() {
                let &[
                    class,
                    objectness,
                    center_x,
                    center_y,
                    width,
                    height,
                    ref landmarks @ ..,
                ] = values;
                let score = (sigmoid(class) * sigmoid(objectness)).sqrt();
                if score < self.score_threshold {
                    continue;
                }
                let position =
                    |dx: f32, dy: f32| ((x as f32 + dx) * stride, (y as f32 + dy) * stride);
                let (center_x, center_y) = position(center_x, center_y);
                let [width, height] = [width, height].map(|size| size.exp() * stride);
                let landmark = |i: usize| position(landmarks[2 * i], landmarks[2 * i + 1]);
                faces.push(FaceInfo {
                    bbox: Rectangle {
                        x: center_x - width / 2.0,
                        y: center_y - height / 2.0,
                        width,
                        height,
                    },
                    score,
                    landmarks: Landmarks {
                        right_eye: landmark(0),
                        left_eye: landmark(1),
                        nose: landmark(2),
                        right_mouth_corner: landmark(3),
                        left_mouth_corner: landmark(4),
                    },
                });
            }
        }
        faces
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn non_maximum_suppression(mut faces: Vec<FaceInfo>) -> Vec<FaceInfo> {
    faces.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut selected: Vec<FaceInfo> = Vec::new();
    for face in faces {
        if selected
            .iter()
            .all(|other| face.bbox.overlap(&other.bbox) <= MAX_OVERLAP)
        {
            selected.push(face);
        }
    }
    selected
}
