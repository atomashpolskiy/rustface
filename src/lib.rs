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
//!
//! # Make it twice as fast on x86 CPUs
//!
//! By default, Rust does not use the AVX2 and FMA instructions of x86 CPUs, which make detection about twice as fast. To
//! use them, add this to your own project:
//!
//! ```toml
//! # .cargo/config.toml
//! [target.'cfg(target_arch = "x86_64")']
//! rustflags = ["-C", "target-cpu=x86-64-v3"]
//! ```
//!
//! Your program then only runs on x86 CPUs that have these instructions. Most of those since about 2015 do, but some
//! budget models do not. Other CPUs, such as those of recent Macs, do not need this.
//!
//! Without this setting, detection on x86 CPUs is still 2.6 to 10 times as fast as in version 0.1.7, but slower than in
//! 0.2.0.
//!
//! If the environment variable `RUSTFLAGS` is set, which is common in CI, Cargo ignores these flags. Add them to that
//! variable instead.
//!
//! # Debug builds
//!
//! Without optimizations, detection takes hundreds of times as long. To optimize this crate in debug builds as well, add
//! this to your `Cargo.toml`:
//!
//! ```toml
//! [profile.dev.package.rustface]
//! opt-level = 3
//! ```

#![forbid(unsafe_code)]

mod detector;
mod face;
mod image_data;
mod network;
mod tasks;

pub use crate::detector::Detector;
pub use crate::face::{FaceInfo, Landmarks, Rectangle};
pub use crate::image_data::ImageData;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeExamples;
