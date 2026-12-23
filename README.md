<h1 align="center">Rustface</h1>

<p align="center"><strong>
<sup>
<br/>SeetaFace detection library for the Rust programming language
</sup>
</strong></p>

<p align="center">
    <img src="https://atomashpolskiy.github.io/static/img/scientists.png" alt="Group photo with a rectangle around each face">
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

## Usage

```sh
cargo add rustface
cargo add image # or anything else that gives you the pixels of a grayscale image
```

Download the model: [`seeta_fd_frontal_v1.0.bin`](https://github.com/atomashpolskiy/rustface/blob/master/model/seeta_fd_frontal_v1.0.bin).

```rust,no_run
use rustface::ImageData;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut detector = rustface::create_detector("seeta_fd_frontal_v1.0.bin")?;
    detector.set_score_thresh(2.0);

    let image = image::open("photo.jpg")?.to_luma8();
    let (width, height) = image.dimensions();

    for face in detector.detect(&ImageData::new(&image, width, height)) {
        println!("score {}, position {:?}", face.score(), face.bbox());
    }
    Ok(())
}
```

* To embed the model in your program, use `include_bytes!` and `rustface::read_model`.
* Faces smaller than 40x40 pixels are not detected. Enlarge the image first if you need to find those.
* If you only need larger faces, `set_min_face_size` makes detection a lot faster.

See the [documentation](https://docs.rs/rustface) for the other settings.

## Demo

[`examples/image_demo.rs`](https://github.com/atomashpolskiy/rustface/blob/master/examples/image_demo.rs) draws a rectangle around each face, and saves the result to `faces.png`. Run it from a clone of this repository:

```sh
cargo run --release --example image_demo model/seeta_fd_frontal_v1.0.bin assets/test/scientists.jpg
```

## Performance

Time to find the 29 faces in `assets/test/scientists.jpg` (1666x1136 pixels) on an Apple M1 Pro, which has 8 cores:

| | 1 thread | 8 threads |
| --- | ---: | ---: |
| Rustface 0.1.7 | 450 ms | 1000 ms |
| Rustface 0.2.0 | 75 ms | 20 ms |

Multiple threads are used by default, by means of [Rayon](https://github.com/rayon-rs/rayon). Set `RAYON_NUM_THREADS` to
limit their number, or disable the default features of this crate to use a single thread and have no dependencies at all.

Run the benchmarks using `cargo bench`.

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
