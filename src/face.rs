/// A face that was found in an image.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FaceInfo {
    pub(crate) bbox: Rectangle,
    pub(crate) score: f32,
    pub(crate) landmarks: Landmarks,
}

impl FaceInfo {
    pub fn bbox(&self) -> &Rectangle {
        &self.bbox
    }

    /// How certain it is that this is a face, from 0 to 1.
    pub fn score(&self) -> f32 {
        self.score
    }

    pub fn landmarks(&self) -> &Landmarks {
        &self.landmarks
    }
}

/// The position of a face in pixels. It may be partially outside of the image.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rectangle {
    pub(crate) x: f32,
    pub(crate) y: f32,
    pub(crate) width: f32,
    pub(crate) height: f32,
}

impl Rectangle {
    /// The left edge.
    pub fn x(&self) -> f32 {
        self.x
    }

    /// The top edge.
    pub fn y(&self) -> f32 {
        self.y
    }

    pub fn width(&self) -> f32 {
        self.width
    }

    pub fn height(&self) -> f32 {
        self.height
    }

    /// The area of the intersection of two rectangles, divided by that of their union.
    pub(crate) fn overlap(&self, other: &Rectangle) -> f32 {
        let width = (self.x + self.width).min(other.x + other.width) - self.x.max(other.x);
        let height = (self.y + self.height).min(other.y + other.height) - self.y.max(other.y);
        let intersection = width.max(0.0) * height.max(0.0);
        intersection / (self.width * self.height + other.width * other.height - intersection)
    }
}

/// The positions of parts of a face, as (x, y) in pixels.
///
/// Left and right are those of the person. The right eye is on the left side of the image, if the person faces the
/// camera.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Landmarks {
    pub right_eye: (f32, f32),
    pub left_eye: (f32, f32),
    pub nose: (f32, f32),
    pub right_mouth_corner: (f32, f32),
    pub left_mouth_corner: (f32, f32),
}
