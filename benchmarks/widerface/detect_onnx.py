# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy==2.*", "onnxruntime==1.*", "opencv-python-headless>=4.10,<5"]
# ///
"""Runs other face detectors on the WIDER FACE validation set, for comparison with rustface.

    uv run detect_onnx.py scrfd_10g@640            write predictions for evaluate.py
    uv run detect_onnx.py --time 50 scrfd_10g@640  measure the time per image on the CPU

The suffix is the size of the longest side in pixels, or `original` for models that support any size.
"""

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

DATA = Path(__file__).parent / "data"
IMAGES = DATA / "val/WIDER_val/images"
MIN_SCORE = 0.02


def nms(boxes, scores, max_overlap):
    """Expects boxes as left, top, right, bottom. Returns x, y, width, height, score."""
    keep = scores > MIN_SCORE
    boxes, scores = boxes[keep], scores[keep]
    boxes = np.concatenate([boxes[:, :2], boxes[:, 2:4] - boxes[:, :2]], axis=1)
    if len(boxes) == 0:
        return np.zeros((0, 5))
    indices = np.asarray(cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), MIN_SCORE, max_overlap), int).ravel()
    return np.concatenate([boxes[indices], scores[indices, None]], axis=1)


class Onnx:
    fill = 0

    def __init__(self, path, threads, coreml):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.log_severity_level = 3
        providers = ["CPUExecutionProvider"]
        if coreml:
            providers.insert(0, ("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU"}))
        self.session = ort.InferenceSession(str(path), options, providers=providers)
        self.input = self.session.get_inputs()[0].name

    def __call__(self, image, size):
        height, width = image.shape[:2]
        scale = 1.0
        if size == "original":
            shape = [-(-side // 32) * 32 for side in (height, width)]
        else:
            scale = size / max(height, width)
            image = cv2.resize(image, (round(width * scale), round(height * scale)))
            shape = (size, size)
        padded = np.full((*shape, 3), self.fill, np.uint8)
        padded[: image.shape[0], : image.shape[1]] = image
        tensor = self.preprocess(padded).transpose(2, 0, 1)[None].astype(np.float32)
        faces = self.decode(self.session.run(None, {self.input: tensor}), shape)
        faces[:, :4] /= scale
        return faces


class Scrfd(Onnx):
    def preprocess(self, image):
        return (image[..., ::-1] - np.float32(127.5)) / 128

    def decode(self, outputs, shape):
        outputs = [o.reshape(-1, o.shape[-1]) for o in outputs]
        boxes, scores = [], []
        for stride in (8, 16, 32):
            rows, columns = shape[0] // stride, shape[1] // stride
            # There are two anchors for each location.
            y, x = np.mgrid[:rows, :columns].reshape(2, -1).repeat(2, axis=1)
            score = next(o for o in outputs if o.shape == (len(x), 1))
            left, top, right, bottom = next(o for o in outputs if o.shape == (len(x), 4)).T
            boxes.append(np.stack([x - left, y - top, x + right, y + bottom], axis=1) * stride)
            scores.append(score[:, 0])
        return nms(np.concatenate(boxes), np.concatenate(scores), 0.45)


class RetinaFace(Onnx):
    def preprocess(self, image):
        return image - np.float32([104, 117, 123])

    def decode(self, outputs, shape):
        priors = []
        for stride, sizes in ((8, (16, 32)), (16, (64, 128)), (32, (256, 512))):
            y, x = np.mgrid[: -(-shape[0] // stride), : -(-shape[1] // stride)].reshape(2, -1).repeat(2, axis=1)
            priors.append(np.stack([(x + 0.5) * stride, (y + 0.5) * stride, np.resize(sizes, len(x))], axis=1))
        priors = np.concatenate(priors)
        offsets, scores = outputs[0][0], outputs[1][0, :, 1]
        centers = priors[:, :2] + offsets[:, :2] * 0.1 * priors[:, 2:]
        sizes = priors[:, 2:] * np.exp(offsets[:, 2:] * 0.2)
        return nms(np.concatenate([centers - sizes / 2, centers + sizes / 2], axis=1), scores, 0.4)


class Yolo(Onnx):
    fill = 114

    def preprocess(self, image):
        return image[..., ::-1] / np.float32(255)

    def decode(self, outputs, shape):
        output = outputs[0][0].T
        centers, sizes = output[:, :2], output[:, 2:4]
        return nms(np.concatenate([centers - sizes / 2, centers + sizes / 2], axis=1), output[:, 4], 0.6)


class YuNet:
    """OpenCV has its own implementation of the pre- and postprocessing."""

    def __init__(self, path, threads, coreml):
        self.detector = cv2.FaceDetectorYN.create(str(path), "", (320, 320), MIN_SCORE, 0.45, 5000)

    def __call__(self, image, size):
        scale = 1.0 if size == "original" else size / max(image.shape[:2])
        if scale != 1.0:
            image = cv2.resize(image, None, fx=scale, fy=scale)
        self.detector.setInputSize((image.shape[1], image.shape[0]))
        faces = self.detector.detect(image)[1]
        if faces is None:
            return np.zeros((0, 5))
        return np.concatenate([faces[:, :4] / scale, faces[:, 14:]], axis=1)


class Haar:
    """The frontal face cascade of OpenCV."""

    def __init__(self, path, threads, coreml):
        self.cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    def __call__(self, image, size):
        scale = 1.0 if size == "original" else size / max(image.shape[:2])
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if scale != 1.0:
            gray = cv2.resize(gray, None, fx=scale, fy=scale)
        boxes, _, scores = self.cascade.detectMultiScale3(gray, 1.1, 3, outputRejectLevels=True)
        if len(boxes) == 0:
            return np.zeros((0, 5))
        return np.concatenate([boxes / scale, np.reshape(scores, (-1, 1))], axis=1)


DETECTORS = {
    "scrfd_500m": (Scrfd, "scrfd_500m.onnx"),
    "scrfd_1g": (Scrfd, "scrfd_1g.onnx"),
    "scrfd_2.5g": (Scrfd, "scrfd_2.5g_bnkps.onnx"),
    "scrfd_10g": (Scrfd, "scrfd_10g_bnkps.onnx"),
    "scrfd_34g": (Scrfd, "scrfd_34g.onnx"),
    "retinaface_mnet025": (RetinaFace, "retinaface_mnet025.onnx"),
    "retinaface_r50": (RetinaFace, "retinaface_r50.onnx"),
    "yolov11n": (Yolo, "yolov11n-face.onnx"),
    "yolov11x": (Yolo, "yolov11x_adamcodd.onnx"),
    "yunet_n": (YuNet, "yunet_n.onnx"),
    "yunet_s": (YuNet, "yunet_s.onnx"),
    "haar": (Haar, ""),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("detectors", nargs="+", metavar="detector@size", help=", ".join(DETECTORS))
    parser.add_argument("--coreml", action="store_true", help="use the GPU of a Mac (wrong results for retinaface_r50)")
    parser.add_argument("--threads", type=int, default=os.cpu_count())
    parser.add_argument("--time", type=int, metavar="N", help="measure the time for N images")
    parser.add_argument("--limit", type=int, help="only use the first N images")
    args = parser.parse_args()

    paths = sorted(IMAGES.glob("*/*.jpg"))
    assert len(paths) == 3226, f"expected 3226 images in {IMAGES}"
    for spec in args.detectors:
        name, size = spec.split("@")
        size = size if size == "original" else int(size)
        create, weights = DETECTORS[name]
        load = lambda threads: create(DATA / "weights" / weights, threads, args.coreml)

        if args.time:
            cv2.setNumThreads(args.threads)
            detector, total = load(args.threads), 0
            sample = [cv2.imread(str(p)) for p in paths[:: len(paths) // args.time][: args.time]]
            if size != "original":
                # Resize in advance, as the time for rustface does not include it either.
                sample = [cv2.resize(i, None, fx=size / max(i.shape), fy=size / max(i.shape)) for i in sample]
            detector(sample[0], size)
            for image in sample:
                start = time.perf_counter()
                detector(image, size)
                total += time.perf_counter() - start
            print(f"{spec}, {args.threads} threads: {1000 * total / len(sample):.1f} ms per image", flush=True)
            continue

        # One detector for each worker, as those of OpenCV can not be shared.
        cv2.setNumThreads(1)
        workers = 1 if args.coreml else args.threads
        detectors = [load(1) for _ in range(workers)]

        def work(worker):
            for path in paths[: args.limit][worker::workers]:
                faces = detectors[worker](cv2.imread(str(path)), size)
                output = DATA / "predictions" / spec / path.parent.name / f"{path.stem}.txt"
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text("".join(" ".join(f"{v:.6g}" for v in face) + "\n" for face in faces))

        start = time.perf_counter()
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(work, range(workers)))
        print(f"{spec}: done in {time.perf_counter() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
