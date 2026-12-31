//! Finds faces in images, using the [YuNet](https://github.com/ShiqiYu/YuNet.train) neural network.
//!
//! ```no_run
//! # let (bytes, width, height) = (vec![0; 640 * 480 * 3], 640, 480);
//! let detector = rustface::Detector::new();
//! let image = rustface::ImageData::from_rgb(&bytes, width, height);
//! for face in detector.detect(&image) {
//!     println!("found face with score {} at {:?}", face.score(), face.bbox());
//! }
//! ```

#![forbid(unsafe_code)]

mod detector;
mod face;
mod image_data;
mod network;
mod parallel;

pub use crate::detector::Detector;
pub use crate::face::{FaceInfo, Landmarks, Rectangle};
pub use crate::image_data::ImageData;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeExamples;
