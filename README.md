<h1 align="center">Rustface</h1>

<p align="center"><strong>
<sup>
<br/>Face detection library for the Rust programming language
</sup>
</strong></p>

<p align="center">
    <img src="https://raw.githubusercontent.com/atomashpolskiy/rustface/master/assets/faces.jpg" alt="Group photo with a rectangle around each face">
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

Rustface finds faces in images, and the position of the eyes, nose and mouth of each face. It is an implementation of
[YuNet](https://github.com/ShiqiYu/YuNet.train), a small neural network that is made to run on a CPU. The model is
included, there is no unsafe code, and the only dependency is optional.

Versions up to 0.2 use SeetaFace instead, which is up to 1.4 times as fast but finds far fewer faces.

## Usage

```sh
cargo add rustface
cargo add image # or anything else that gives you the pixels of an image
```

```rust,no_run
use rustface::{Detector, ImageData};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let detector = Detector::new();
    let image = image::open("photo.jpg")?.to_rgb8();

    for face in detector.detect(&ImageData::from_rgb(&image, image.width(), image.height())) {
        println!("score {}, position {:?}", face.score(), face.bbox());
        println!("nose at {:?}", face.landmarks().nose);
    }
    Ok(())
}
```

* Faces have to be at least 10 to 20 pixels high. Enlarge the image first if you need to find smaller ones.
* The time and memory that are needed are proportional to the number of pixels: about 180 MB for a photo of 12
  megapixels. Use `set_min_face_size` if you do not need to find small faces, as this makes detection
  [much faster](#performance).
* Use `set_score_threshold` to find more faces, at the cost of more false positives.

See the [documentation](https://docs.rs/rustface) for more information.

## Demo

[`examples/image_demo.rs`](https://github.com/atomashpolskiy/rustface/blob/master/examples/image_demo.rs) draws a rectangle around each face, and saves the result to `faces.png`. Run it from a clone of this repository:

```sh
cargo run --release --example image_demo assets/test/scientists.jpg
```

## Accuracy

Average precision (in %) on the [WIDER FACE](http://shuoyang1213.me/WIDERFACE/) validation set, and the time per image on
an Apple M1 Pro. These images are 1024 pixels wide.

| | Easy | Medium | Hard | 1 thread | 8 threads |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rustface | 90.8 | 89.3 | 81.1 | 43 ms | 11 ms |
| Rustface, images resized to 640 pixels | 90.3 | 87.3 | 70.1 | 11 ms | 4 ms |
| Rustface 0.2 (SeetaFace) | 69.4 | 59.3 | 27.2 | 34 ms | 8 ms |

There is a [comparison with other detectors](https://github.com/atomashpolskiy/rustface/tree/master/benchmarks/widerface).

## Performance

The most effective way to make detection faster is to set the minimum size of the faces, using `set_min_face_size`. These
are the time and total memory use of a program for a photo of 12 megapixels on an Apple M1 Pro:

| Minimum size | 1 thread | 8 threads | Memory |
| ---: | ---: | ---: | ---: |
| none (default) | 610 ms | 130 ms | 180 MB |
| 40 pixels | 395 ms | 84 ms | 135 MB |
| 60 pixels | 175 ms | 40 ms | 85 MB |
| 120 pixels | 48 ms | 13 ms | 75 MB |
| 240 pixels | 14 ms | 4 ms | 75 MB |

Loading the photo takes 75 MB by itself.

Values up to 30 only leave out smaller faces. With higher ones, some of the faces that are not much larger than the
minimum are not found: for a minimum of 60 pixels, 79% of the faces of at least that size in WIDER FACE are found, instead
of 82%.

Multiple threads are used by default, by means of [Rayon](https://github.com/rayon-rs/rayon). Set `RAYON_NUM_THREADS` to
limit their number, or disable the default features of this crate to use a single thread and have no dependencies at all.

By default, Rust does not use all instructions of x86 CPUs. If yours is not older than about 10 years, detection is about
twice as fast when you compile your program with `RUSTFLAGS="-C target-cpu=x86-64-v3"`.

Run the benchmarks using `cargo bench`.

## Authors

- Andrei Tomashpolskiy [@atomashpolskiy](https://github.com/atomashpolskiy)
  
  _Original developer and maintainer_

- Jurriaan BW [@jjhbw](https://github.com/jjhbw)

  _Contributor and chief maintainer_
  
- Ashley [@expenses](https://github.com/expenses)

  _Contributor. Added the switch from OpenCV to [Image](https://crates.io/crates/image)._

The neural network is described in the paper _["YuNet: A Tiny Millisecond-level Face
Detector"](https://doi.org/10.1007/s11633-023-1423-y), Wei Wu, Hanyang Peng, Shiqi Yu. In Machine Intelligence Research,
2023_.

## License

Rustface is released under the [BSD 2-Clause license](https://github.com/atomashpolskiy/rustface/blob/master/LICENSE), and
the [model](https://github.com/atomashpolskiy/rustface/blob/master/model/LICENSE) under the BSD 3-Clause license by Shiqi
Yu. The model was trained on WIDER FACE, which is available for non-commercial use. It is not clear if that affects the
model.
