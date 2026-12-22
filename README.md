
<h1 align="center">
    <a href="http://atomashpolskiy.github.io/rustface/">Rustface</a>
</h1>

<p align="center"><strong>
<sup>
<br/>SeetaFace detection library for the Rust programming language
</sup>
</strong></p>

<p align="center">
    <img src="https://atomashpolskiy.github.io/static/img/scientists.png" alt="Bt Example">
    <i>Example of demo program output</i>
</p>

<p align="left">
    <a href="https://crates.io/crates/rustface">
        <img src="https://img.shields.io/crates/v/rustface.svg"
             alt="crates.io">
    </a>
    <a href="https://docs.rs/rustface">
            <img src="https://docs.rs/rustface/badge.svg"
                 alt="docs.rs">
        </a>
    <a href="https://github.com/atomashpolskiy/rustface/actions/workflows/ci.yml">
        <img src="https://github.com/atomashpolskiy/rustface/actions/workflows/ci.yml/badge.svg"
             alt="CI">
    </a>
    <a href="https://opensource.org/licenses/BSD-2-Clause">
        <img src="https://img.shields.io/badge/license-BSD-blue.svg"
             alt="License">
    </a>
</p>

* **[SEETAFACE C++](https://github.com/seetaface/SeetaFaceEngine/tree/master/FaceDetection)** – Github repository for the original library
* **[PYTHON BINDINGS](https://github.com/torchbox/rustface-py)** – call Rustface from Python code
* **[LICENSE](https://github.com/atomashpolskiy/rustface/blob/master/LICENSE)** – licensed under permissive BSD 2-Clause

## About

SeetaFace Detection is an implementation of Funnel-Structured cascade, which is designed for **real-time** multi-view face detection. FuSt aims at a good trade-off between accuracy and speed by using a coarse-to-fine structure. It consists of multiple view-specific fast LAB cascade classifiers at early stages, followed by coarse Multilayer Perceptron (MLP) cascades at later stages. The final stage is one unified fine MLP cascade, processing all proposed windows in a centralized style. 

[Read more...](https://github.com/seetaface/SeetaFaceEngine/tree/master/FaceDetection#seetaface-detection)

## Performance

Time to detect the faces in `assets/test/scientists.jpg` (1666x1136 pixels, 29 faces) on an Apple M1 Pro:

| | Time (ms) |
| --- | ---: |
| Original C++ version, without SSE and OpenMP | 314 |
| Rustface 0.1.7, 1 thread | 450 |
| Rustface 0.1.7, default settings (8 threads) | 1000 |
| Rustface 0.2.0, 1 thread | 75 |
| Rustface 0.2.0, 2 threads | 41 |
| Rustface 0.2.0, 4 threads | 22 |
| Rustface 0.2.0, default settings (8 threads) | 20 |

You can run the benchmarks using `cargo bench`.

If you do not need to find small faces, use `set_min_face_size` to make detection a lot faster.

This library uses [Rayon](https://github.com/rayon-rs/rayon) to make use of multiple threads. By default there is one
for each CPU. The number of threads can be limited with the `RAYON_NUM_THREADS` environment variable, or by calling
`detect` from within a Rayon thread pool of your own. To not use multiple threads at all, disable the default features
of this crate.

## Usage example

```rust,no_run
use rustface::ImageData;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut detector = rustface::create_detector("/path/to/model")?;
    detector.set_min_face_size(40);
    detector.set_score_thresh(2.0);
    detector.set_pyramid_scale_factor(0.8);
    detector.set_slide_window_step(4, 4);

    // The pixels of a grayscale image, one byte for each.
    let (width, height) = (640, 480);
    let bytes = vec![0; 640 * 480];

    let image = ImageData::new(&bytes, width, height);
    for face in detector.detect(&image) {
        // print confidence score and coordinates
        println!("found face: {face:?}");
    }
    Ok(())
}
```

The model can be found in this repository: [`model/seeta_fd_frontal_v1.0.bin`](https://github.com/atomashpolskiy/rustface/blob/master/model/seeta_fd_frontal_v1.0.bin).
Use `rustface::read_model` to load it from memory, for example to embed it in your program using `include_bytes!`.

## How to build

The project is a library crate and also contains a runnable example for demonstration purposes.

Then just use the standard Cargo `build` command:

```sh
cargo build --release
```

## Run demo

Code for the demo is located in `examples/image_demo.rs` file. It performs face detection for a given image and saves the result to `faces.png` in the working directory, or to the path given as the third argument.

You can run the demo using:

```sh
cargo run --release --example image_demo model/seeta_fd_frontal_v1.0.bin assets/test/scientists.jpg
```

## Authors

- Andrei Tomashpolskiy [@atomashpolskiy](https://github.com/atomashpolskiy)
  
  _Original developer and maintainer_

- Jurriaan BW [@jjhbw](https://github.com/jjhbw)

  _Contributor and chief maintainer_
  
- Ashley [@expenses](https://github.com/expenses)

  _Contributor. Added the switch from OpenCV to [Image](https://crates.io/crates/image)._

This library is based on the following works:

- Face detection method described in the paper: _"Funnel-structured cascade for multi-view face detection with alignment awareness, Shuzhe Wu, Meina Kan, Zhenliang He, Shiguang Shan, Xilin Chen. In Neurocomputing (under review)"_

- [original C++ implementation](https://github.com/seetaface/SeetaFaceEngine/tree/master/FaceDetection)

## License

Original SeetaFace Detection is released under the [BSD 2-Clause license](https://github.com/seetaface/SeetaFaceEngine/blob/master/LICENSE). This project is a derivative work and uses the same license as the original.
