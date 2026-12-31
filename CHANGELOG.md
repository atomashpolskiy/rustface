## Unreleased

Uses the YuNet neural network instead of SeetaFace. It finds far more faces: at the default thresholds, the part of the
faces in the hard subset of WIDER FACE that is found increases from 19% to 59%, with about the same precision (97%).

It also looks for faces smaller than 40 pixels, which earlier versions do not. Use `set_min_face_size(40)` if you do not
need them. This is how many times as fast detection is as in earlier versions, for the same image:

| | 0.1.7 | 0.2.0 |
| --- | ---: | ---: |
| **Default** | | |
| x86 | 2.6 to 10 | 0.4 to 0.8 |
| x86, compiled with `-C target-cpu=x86-64-v3` | 6 to 22 | 0.8 to 1.7 |
| Apple M1 Pro | 3.7 to 40 | 0.7 |
| **Faces from 40 pixels** | | |
| x86 | 4.5 to 20 | 0.7 to 1.7 |
| x86, compiled with `-C target-cpu=x86-64-v3` | 9 to 40 | 1.3 to 3.2 |
| Apple M1 Pro | 5.5 to 60 | 1.1 to 1.2 |

The difference with 0.1.7 is the largest if you use multiple threads, which is the default.

If you upgrade from 0.2.0 and use x86 CPUs, compile your program for `x86-64-v3` to avoid most of the slowdown. This is
also worth it if you upgrade from 0.1.7. The README explains how.

Detection needs less memory than in 0.1.7. Compared to 0.2.0 with a minimum of 40 pixels, it needs about 2 to 3 times as
much for small images, and less for large photos.

**Breaking changes**
* The model is included, so there is no need to load a file. `Detector::new` replaces `create_detector`,
  `create_detector_with_model`, `load_model` and `read_model`.
* `Detector` is a struct instead of a trait.
* `ImageData::from_rgb` and `ImageData::from_gray` replace `ImageData::new`. Use the former if you can, as color images
  give better results.
* Scores are numbers from 0 to 1, and `set_score_threshold` replaces `set_score_thresh`.
* Rectangles consist of floating-point numbers, and are not square.
* Requires Rust 1.93.
* The default of `set_min_face_size` is 0 instead of 20. Values above 30 make detection faster, instead of those above
  40.
* Removed the optional dependency on Rayon, and the feature `rayon`. Use `Detector::set_max_threads` instead of
  `RAYON_NUM_THREADS` or disabling the feature.
* Removed the other settings of the detector, and the methods that modify a `FaceInfo` or `Rectangle`.

**Improvements**
* `FaceInfo::landmarks` returns the positions of the eyes, nose and corners of the mouth.
* Finds faces with a height of 10 to 20 pixels and up, instead of 40.

## 0.2.0 (2026-12-23)

Detection is about 5 times faster on a single thread, and about 50 times with the default settings on a CPU with 8 cores.

**Breaking changes**
* Removed the `math` module.
* Removed the methods of `Model`, which returned types that were not accessible.
* Models that are not supported are rejected when loading them. This does not affect the model that is included.
* `Detector` requires `Send` and `Sync`, and its method `detect` takes `&self`. This only affects your own implementations of it.
* Requires Rust 1.88.

**Fixes**
* There is no more unsafe code. Fixes undefined behavior (issues [#45](https://github.com/atomashpolskiy/rustface/issues/45) and [#47](https://github.com/atomashpolskiy/rustface/issues/47)).
* Faces at the left and top edges of an image were missed, or their position was wrong.
* `set_min_face_size` had no effect. As a result, code that sets a minimum size of more than 40 finds fewer small faces than before, but is much faster.
* Invalid models return an error instead of causing a panic or undefined behavior.
* Fixed integer overflows, that caused panics in debug builds, for large images and ones with a high contrast.

**Improvements**
* Multiple threads are used in a way that makes detection faster instead of slower (issue [#30](https://github.com/atomashpolskiy/rustface/issues/30)).
* Uses about 60% (8 threads) to 80% (1 thread) less memory for large images.
* A `Detector` can be shared between threads, and `detect` no longer requires it to be mutable.
* Cloning a `Model` no longer copies its data.
* `load_model` and `create_detector` accept any type of path.
* `FaceInfo`, `Rectangle` and `ImageData` implement `Copy`, and the first two `PartialEq`.
* Rayon is the only dependency that is left, and it is optional.

## 0.1.7 (2021-06-25)
* Avoid out-of-bounds memory read (issue [#42](https://github.com/atomashpolskiy/rustface/issues/42)) (thanks @mashedcode!)

## 0.1.6 (2020-11-02)
* Made model struct immutable and `Clone`-able so it can be re-used (issue [#12](https://github.com/atomashpolskiy/rustface/issues/12)) (thanks @kornelski!)
* Made `Rectangle` public (thanks @kornelski!).

## 0.1.5 (2020-10-28)
* Reduced use of `unsafe` (thanks @kornelski!).
* Performance improvements (thanks @kornelski!).

## 0.1.4 (2020-10-01)
* Made Rayon an optional dependency using a feature flag. It is enabled by default. Parallel processing can now be disabled by providing the `--no-default-features` flag at build time.

## 0.1.3 (2020-09-08)
* Edition 2018
* Updated dependencies
* Various code quality improvements, such as reduced unsafety (thanks @kornelski!)
