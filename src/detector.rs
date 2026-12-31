use crate::network::{FeatureMap, Network};
use crate::parallel::join;
use crate::{FaceInfo, ImageData, Landmarks, Rectangle};

const DEFAULT_SCORE_THRESHOLD: f32 = 0.8;

/// Of the detections that overlap more than this, only the one with the highest score is returned.
const MAX_OVERLAP: f32 = 0.45;

/// The network does not recognize faces that are much larger than this. To find those, images of which both sides are
/// larger are also searched at half the size, repeatedly.
const MAX_SIZE: u32 = 480;

/// Finds faces in images. A detector can be shared between threads.
pub struct Detector {
    network: Network,
    score_threshold: f32,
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
        }
    }

    /// Set the minimum score of the faces to return, from 0 to 1. The default is 0.8.
    ///
    /// A lower value finds more faces, but also more things that are not a face.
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

    /// Find the faces in an image. Those with the highest score come first.
    pub fn detect(&self, image: &ImageData<'_>) -> Vec<FaceInfo> {
        non_maximum_suppression(self.detect_at_scale(image, 1.0))
    }

    /// `scale` is the size of the original image, relative to this one.
    fn detect_at_scale(&self, image: &ImageData<'_>, scale: f32) -> Vec<FaceInfo> {
        let (mut faces, larger_faces) = join(
            || {
                let mut faces = Vec::new();
                for (output, stride) in self.network.apply(image).iter().zip([8.0, 16.0, 32.0]) {
                    self.decode(output, stride * scale, &mut faces);
                }
                faces
            },
            || {
                if image.width().min(image.height()) <= MAX_SIZE {
                    return Vec::new();
                }
                let pixels = image.halve();
                self.detect_at_scale(&image.with_half_size(&pixels), scale * 2.0)
            },
        );
        faces.extend(larger_faces);
        faces
    }

    fn decode(&self, output: &FeatureMap, stride: f32, faces: &mut Vec<FaceInfo>) {
        for (y, row) in output.rows().enumerate() {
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
