# WIDER FACE benchmark

Compares the accuracy and speed of Rustface with those of other face detectors, on the 3226 images of the
[WIDER FACE](http://shuoyang1213.me/WIDERFACE/) validation set.

## Results

Average precision (AP, in %) at an overlap of at least 0.5, and the time per image on the CPU of an Apple M1 Pro.
Images are 1024 pixels wide. They are used at that size, or resized to fit in 640x640 pixels.

| Detector | Parameters | Image size | Easy | Medium | Hard | 1 thread | 8 threads |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| **Rustface** | 0.07 M | 640 | 90.3 | 87.3 | 70.1 | 11 ms | 3 ms |
| **Rustface** | 0.07 M | original | 90.8 | 89.3 | 81.1 | 44 ms | 10 ms |
| **Rustface**, faces from 40 pixels | 0.07 M | original | 93.2 | 68.8 | 28.8 | 28 ms | 6 ms |
| Rustface 0.2 (SeetaFace) | | 640 | 61.3 | 40.0 | 16.7 | 11 ms | 3 ms |
| Rustface 0.2 (SeetaFace) | | original | 69.4 | 59.3 | 27.2 | 33 ms | 7 ms |
| Rustface 0.2 (SeetaFace) | | enlarged 2x | 69.2 | 65.6 | 40.7 | 130 ms | 28 ms |
| YuNet-n, OpenCV | 0.07 M | 640 | 90.2 | 87.2 | 70.4 | 19 ms | 9 ms |
| YuNet-n, OpenCV | 0.07 M | original | 89.3 | 88.5 | 81.6 | 60 ms | 23 ms |
| YuNet-s, OpenCV | 0.05 M | 640 | 87.7 | 83.8 | 60.5 | 14 ms | 8 ms |
| YuNet-s, OpenCV | 0.05 M | original | 88.8 | 87.2 | 77.4 | 45 ms | 18 ms |
| OpenCV Haar cascade | | original | 42.9 | 38.3 | 19.0 | 230 ms | 52 ms |
| SCRFD-500M | 0.6 M | 640 | 90.5 | 88.1 | 68.3 | 33 ms | |
| RetinaFace MobileNet-0.25 | 0.4 M | 640 | 89.2 | 83.0 | 54.4 | 37 ms | |
| SCRFD-1G | 0.6 M | 640 | 92.4 | 90.6 | 74.6 | 57 ms | |
| YOLO11n | 2.6 M | 640 | 93.8 | 91.7 | 80.2 | 105 ms | |
| SCRFD-2.5G | 0.8 M | 640 | 93.3 | 91.6 | 76.8 | 117 ms | |

Too slow for most uses on a CPU:

| Detector | Parameters | Image size | Easy | Medium | Hard | 1 thread |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| SCRFD-10G | 4.2 M | 640 | 95.0 | 93.6 | 82.4 | 0.35 s |
| RetinaFace ResNet-50 | 27.3 M | 640 | 94.2 | 90.8 | 66.5 | 1.0 s |
| SCRFD-34G | 9.8 M | 640 | 96.1 | 94.9 | 85.3 | 1.1 s |
| YOLO11x | 56.8 M | 640 | 96.2 | 95.2 | 87.9 | 2.3 s |

The highest AP for hard on the [official leaderboard](http://shuoyang1213.me/WIDERFACE/WiderFace_Results.html) is that of
MogFace: 97.1 / 96.6 / 93.8.

Times exclude decoding and resizing the image, and vary by about 10%. YuNet and the Haar cascade run on OpenCV, and the
others on ONNX Runtime. Times of the latter with 8 threads varied too much to include them.

Version 0.2 does not look for faces smaller than 40 pixels. Most faces of the hard subset are smaller, so the row with the
same minimum is the one to compare it with.

Rustface uses the weights of YuNet-n. Unlike OpenCV, it also searches larger images at half the size. This makes no
difference for most of the images of 640 pixels.

### Recall by size of the face

The part of the faces of the hard subset that is found, with one false positive in 10 images:

| Height in pixels | 10-20 | 20-40 | 40-80 | 80-160 | 160 and up |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rustface, original | 27% | 61% | 79% | 85% | 91% |
| Rustface 0.2, original | 0% | 15% | 54% | 67% | 75% |
| YuNet-n, OpenCV, original | 30% | 62% | 78% | 84% | 87% |

With the default threshold of 0.8, Rustface has a precision of 97% and a recall of 59% for the hard subset, at the
original size. Those of version 0.2 are 98% and 19%.

### Minimum size of the faces

The effect of `set_min_face_size` at the original size of the images, with the default threshold. The recall and precision
are those for faces of at least the minimum size, in the hard subset. Without a minimum, smaller faces are left out
afterwards.

| Minimum | Recall | Precision | Recall without minimum | 1 thread | 8 threads |
| ---: | ---: | ---: | ---: | ---: | ---: |
| none | | | | 44 ms | 10 ms |
| 40 | 78.7% | 98.0% | 79.9% | 28 ms | 6 ms |
| 60 | 79.1% | 98.5% | 81.7% | 11 ms | 3 ms |
| 120 | 78.5% | 99.3% | 83.9% | 3 ms | 1.3 ms |

## Comparison with published results

| Detector | Measured | Published |
| --- | --- | --- |
| SCRFD-500M | 90.5 / 88.1 / 68.3 | [90.6 / 88.1 / 68.5](https://github.com/deepinsight/insightface/tree/master/detection/scrfd) |
| SCRFD-34G | 96.1 / 94.9 / 85.3 | [96.1 / 94.9 / 85.3](https://github.com/deepinsight/insightface/tree/master/detection/scrfd) |
| YOLO11x | 96.2 / 95.2 / 87.9 | [96.3 / 95.2 / 88.0](https://huggingface.co/AdamCodd/YOLOv11x-face-detection) |
| YuNet-s, original | 88.8 / 87.2 / 77.4 | [88.4 / 86.6 / 75.0](https://huggingface.co/opencv/face_detection_yunet), image size not stated |
| YuNet-n, original | 89.3 / 88.5 / 81.6 | [89.2 / 88.3 / 81.1](https://github.com/ShiqiYu/YuNet.train) |

Published results are often for multiple scales, which can not be compared with the ones above. For example, SCRFD-10G is
listed with an AP for hard of [90.8](https://arxiv.org/abs/2610.05865) in that case, instead of 83 at 640 pixels.

## Licenses

`download.sh` downloads the following files, which are not part of this repository or the crate:

| | License |
| --- | --- |
| WIDER FACE | CC BY-NC-ND 4.0 |
| YuNet | BSD 3-Clause |
| RetinaFace | MIT |
| SCRFD | Non-commercial research only, according to its [authors](https://github.com/deepinsight/insightface#license). The repository with the ONNX files says Apache 2.0. |
| YOLO | AGPL 3.0, according to the ONNX files. The repositories say Apache 2.0 (YOLO11x) and GPL 3.0 (YOLO11n). |

All weights were trained on WIDER FACE, which is for non-commercial use. It is not clear if that affects their license.

## Usage

Requires [uv](https://docs.astral.sh/uv/). From the root of the repository:

```sh
benchmarks/widerface/download.sh

IMAGES=benchmarks/widerface/data/val/WIDER_val/images
PREDICTIONS=benchmarks/widerface/data/predictions
cargo run --release --example widerface $IMAGES $PREDICTIONS/rustface@original
uv run benchmarks/widerface/detect_onnx.py yunet_n@original scrfd_500m@640
uv run benchmarks/widerface/evaluate.py $PREDICTIONS/*
```

For a minimum size of the faces:

```sh
cargo run --release --example widerface $IMAGES $PREDICTIONS/rustface@min60 min60
uv run benchmarks/widerface/evaluate.py --min-size 60 --threshold 0.8 $PREDICTIONS/rustface@{original,min60}
```

To measure the time per image:

```sh
THREADS=1 cargo run --release --example widerface -- --time $IMAGES 60
uv run benchmarks/widerface/detect_onnx.py --threads 1 --time 60 yunet_n@original
```
