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
included, and the crate has no unsafe code and no dependencies.

Versions up to 0.2 use SeetaFace instead. It finds far fewer faces, and does not look for those smaller than 40 pixels.
This version does so by default, which takes more time. See the [comparison](#accuracy) for the same minimum size.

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
* The time is proportional to the number of pixels. Use `set_min_face_size` if you do not need to find small faces, as
  this makes detection [much faster](#performance).
* Use `set_score_threshold` to find more faces, at the cost of more false positives.

See the [documentation](https://docs.rs/rustface) for more information.

### Make it twice as fast on x86 CPUs

By default, Rust does not use the AVX2 and FMA instructions of x86 CPUs, which make detection about
[twice as fast](#x86-cpus). To use them, add this to your own project:

```toml
# .cargo/config.toml
[target.'cfg(target_arch = "x86_64")']
rustflags = ["-C", "target-cpu=x86-64-v3"]
```

Your program then only runs on x86 CPUs that have these instructions. Most of those since about 2015 do, but some budget
models do not. Other CPUs, such as those of recent Macs, do not need this.

If the environment variable `RUSTFLAGS` is set, which is common in CI, Cargo ignores these flags. Add them to that variable
instead.

Without this, detection is still 2.6 to 10 times as fast as in version 0.1.7, but slower than in 0.2.0.

### Debug builds

Without optimizations, detection takes hundreds of times as long. To optimize this crate in debug builds as well, add
this to your `Cargo.toml`:

```toml
[profile.dev.package.rustface]
opt-level = 3
```

## Demo

[`examples/image_demo.rs`](https://github.com/atomashpolskiy/rustface/blob/master/examples/image_demo.rs) draws a rectangle around each face, and saves the result to `faces.png`. Run it from a clone of this repository:

```sh
cargo run --release --example image_demo assets/test/scientists.jpg
```

## Accuracy

Average precision (in %) on the [WIDER FACE](http://shuoyang1213.me/WIDERFACE/) validation set, and the time and memory
per image on an Apple M1 Pro. These images are 1024 pixels wide.

| | Smallest faces | Easy | Medium | Hard | 1 thread | 8 threads | Memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rustface 0.1.7 (SeetaFace) | 40 pixels | 69.5 | 59.3 | 27.2 | 180 ms | 390 ms | 15 MB |
| Rustface 0.2 (SeetaFace) | 40 pixels | 69.4 | 59.3 | 27.2 | 33 ms | 7 ms | 5 MB |
| Rustface, `set_min_face_size(40)` | 40 pixels | 93.2 | 68.8 | 28.8 | 28 ms | 6 ms | 8 MB |
| **Rustface, default** | 10 to 20 pixels | 90.8 | 89.3 | 81.1 | 44 ms | 10 ms | 13 MB |

The first three rows are for faces of the same size, so compare those to see the difference between the models. Most of
the faces in the hard subset are smaller than 40 pixels, so only the default finds them.

The memory is the most that detection uses at the same time with 8 threads, in addition to the image itself. Your
operating system may show more, as programs often keep memory that they no longer use.

On x86 CPUs, the [build settings](#x86-cpus) determine whether this version is faster than version 0.2.

There is a [comparison with other detectors](https://github.com/atomashpolskiy/rustface/tree/master/benchmarks/widerface).

## Performance

The most effective way to make detection faster is to set the minimum size of the faces, using `set_min_face_size`. These
are the time and memory for a photo of 12 megapixels on an Apple M1 Pro:

| | Minimum size | 1 thread | 8 threads | Memory |
| --- | ---: | ---: | ---: | ---: |
| Rustface | none (default) | 610 ms | 115 ms | 74 MB |
| Rustface | 40 pixels | 400 ms | 76 ms | 51 MB |
| Rustface 0.2 | 40 pixels | 430 ms | 88 ms | 64 MB |
| Rustface 0.1.7 | 40 pixels | 2230 ms | 4390 ms | 194 MB |
| Rustface | 60 pixels | 180 ms | 36 ms | 28 MB |
| Rustface | 120 pixels | 48 ms | 11 ms | 11 MB |
| Rustface | 240 pixels | 13 ms | 4 ms | 4 MB |

Fewer threads need less memory: with a single one, it is 15 MB without a minimum.

Values up to 30 only leave out smaller faces. With higher ones, some of the faces that are not much larger than the
minimum are not found: for a minimum of 60 pixels, 79% of the faces of at least that size in WIDER FACE are found, instead
of 82%.

By default, there is a thread for each CPU core, except for small images. Use `set_max_threads` to limit their number. If
you handle many images at the same time, a single thread for each of them is the most efficient.

Run the benchmarks using `cargo bench`.

### x86 CPUs

Detection is about twice as fast if you [compile your program](#make-it-twice-as-fast-on-x86-cpus) for `x86-64-v3`. These
are the times for a photo of 12 megapixels on an AMD EPYC 7763:

| | Minimum size | 1 thread | 4 threads | 1 thread, `x86-64-v3` | 4 threads, `x86-64-v3` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rustface | none (default) | 1560 ms | 750 ms | 720 ms | 340 ms |
| Rustface | 40 pixels | 960 ms | 480 ms | 480 ms | 230 ms |
| Rustface 0.2 | 40 pixels | 920 ms | 410 ms | 850 ms | 360 ms |
| Rustface 0.1.7 | 40 pixels | 5400 ms | 5900 ms | 5200 ms | 5600 ms |

This is how many times as fast detection is as in earlier versions, for 2 photos at 4 sizes on 4 (0.1.7) and 6
(0.2.0) types of CPUs:

| | Minimum size | 0.1.7 | 0.2.0 |
| --- | ---: | ---: | ---: |
| Default build settings | none (default) | 2.6 to 10 | 0.4 to 0.8 |
| Default build settings | 40 pixels | 4.5 to 20 | 0.7 to 1.7 |
| `x86-64-v3` | none (default) | 6 to 22 | 0.8 to 1.7 |
| `x86-64-v3` | 40 pixels | 9 to 40 | 1.3 to 3.2 |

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
