## 0.3.0 (2027-01-01)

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

The numbers for x86 are for 2 photos at 4 sizes on several Intel and AMD CPUs. The difference with 0.1.7 is the largest
if you use multiple threads, which is the default.

If you upgrade from 0.2.0 and use x86 CPUs, compile your program for `x86-64-v3` to avoid most of the slowdown. This is
also worth it if you upgrade from 0.1.7. The README explains how.

Detection needs far less memory than in 0.1.7 for large photos, and up to about 1.5 times as much for small images.
Compared to 0.2.0, it needs about 2 to 5 times as much for small images. Large photos need slightly more, or less if you
use `set_min_face_size(40)`.

Debug builds are slower than with 0.2.0, but not than with 0.1.7. The README explains how to make them fast.

### Upgrading from 0.1.7

Before:

```rust
let mut detector = rustface::create_detector("seeta_fd_frontal_v1.0.bin")?;
detector.set_min_face_size(20);
detector.set_score_thresh(2.0);
detector.set_pyramid_scale_factor(0.8);
detector.set_slide_window_step(4, 4);

let gray = image.to_luma8();
let faces = detector.detect(&ImageData::new(&gray, gray.width(), gray.height()));
```

After:

```rust
let detector = rustface::Detector::new();

let rgb = image.to_rgb8();
let faces = detector.detect(&ImageData::from_rgb(&rgb, rgb.width(), rgb.height()));
```

1. Delete your copy of `seeta_fd_frontal_v1.0.bin`, and the code that loads it. The new model is part of the crate.
2. Use color images if you have them, as these give better results. Use `ImageData::from_gray` if you do not.
3. Remove `set_score_thresh`. Start with the default threshold, and only use `set_score_threshold` if you find too many or
   too few faces. Scores are now from 0 to 1, so old values such as 2.0 can not be converted.
4. Remove the calls to `set_window_size`, `set_slide_window_step` and `set_pyramid_scale_factor`. The new model does not
   need them. If you used `set_max_face_size`, leave out larger faces yourself, using `FaceInfo::bbox`.
5. Check your value for `set_min_face_size`. **It had no effect in 0.1.7, but now smaller faces are left out.** Remove it to
   find all faces, or use 40 to find faces of about the same size as before.
6. Positions, sizes and scores of faces are now `f32`. Round them if you need whole pixels, and note that a face can be
   partially outside of the image.
7. If you enable the feature `rayon` explicitly, remove it. Use `set_max_threads(1)` if you had disabled it.

### Changes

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
