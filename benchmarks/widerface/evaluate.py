# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy==2.*", "scipy==1.*", "h5py==3.*"]
# ///
"""Average precision on the WIDER FACE validation set.

A port of the official Matlab evaluation. Predictions are read from `<predictions>/<event>/<image>.txt`, with a line
"x y width height score" for each face. Also shows the recall by height of the face, for the hard subset.

    uv run evaluate.py data/predictions/*      evaluate detectors
    uv run evaluate.py --leaderboard           AP of the official precision-recall curves of published detectors
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat

DATA = Path(__file__).parent / "data"
TOOLS = DATA / "eval_tools/eval_tools"
SUBSETS = ["easy", "medium", "hard"]
# Of a detection and a face
MIN_OVERLAP = 0.5
# Heights of faces in pixels, in the original images, which are 1024 pixels wide.
SIZES = [(10, 20), (20, 40), (40, 80), (80, 160), (160, 10000)]
# Determines the score threshold for the recall by height.
FALSE_POSITIVES_PER_IMAGE = 0.1


def load_ground_truth(min_size):
    """Returns a list of (event, image, boxes, {subset: mask of the faces that count})."""
    mats = {s: loadmat(TOOLS / f"ground_truth/wider_{s}_val.mat") for s in SUBSETS}
    mat = mats["hard"]
    images = []
    for e, event in enumerate(mat["event_list"][:, 0]):
        for i, name in enumerate(mat["file_list"][e, 0][:, 0]):
            boxes = mat["face_bbx_list"][e, 0][i, 0].astype(float).reshape(-1, 4)
            masks = {}
            for subset in SUBSETS:
                masks[subset] = np.zeros(len(boxes), bool)
                # Indices start at 1.
                masks[subset][mats[subset]["gt_list"][e, 0][i, 0].ravel().astype(int) - 1] = True
                masks[subset] &= boxes[:, 2:].max(axis=1, initial=0) >= min_size
            images.append((str(event[0]), str(name[0]), boxes, masks))
    return images


def load_predictions(directory, images, min_size):
    predictions = []
    for event, name, _, _ in images:
        # A missing file is an error, as it means that the detector did not process all images.
        values = np.array((directory / event / f"{name}.txt").read_text().split(), float).reshape(-1, 5)
        values = values[values[:, 2:4].max(axis=1, initial=0) >= min_size]
        predictions.append(values[np.argsort(-values[:, 4], kind="stable")])
    return predictions


def overlaps(a, b):
    """Intersection over union of all pairs of boxes. Like the official code, it includes the last pixel."""
    a, b = a[:, None], b[None]
    size = np.minimum(a[..., :2] + a[..., 2:], b[..., :2] + b[..., 2:]) - np.maximum(a[..., :2], b[..., :2]) + 1
    intersection = np.prod(np.maximum(size, 0), axis=-1)
    return intersection / (np.prod(a[..., 2:4] + 1, axis=-1) + np.prod(b[..., 2:4] + 1, axis=-1) - intersection)


def voc_ap(recall, precision):
    recall = np.concatenate([[0], recall, [1]])
    precision = np.concatenate([[0], np.nan_to_num(precision), [0]])  # some published curves have NaN
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(np.diff(recall) * precision[1:]))


def evaluate(images, predictions, thresholds):
    """Returns the AP for each subset, the recall by height, and the precision and recall at the thresholds."""
    scores = np.concatenate([p[:, 4] for p in predictions])
    order = np.argsort(-scores, kind="stable")
    scores = scores[order]
    # The official evaluation uses 1000 thresholds, which are evenly distributed over the range of scores.
    steps = scores[-1] + (1 - np.arange(1, 1001) / 1000) * (scores[0] - scores[-1])
    ends = np.searchsorted(-scores, -steps, side="right")

    # The index of the face that each detection overlaps with, or -1.
    matches = []
    for (_, _, boxes, _), predicted in zip(images, predictions):
        if len(boxes) == 0 or len(predicted) == 0:
            matches.append(np.full(len(predicted), -1))
            continue
        iou = overlaps(predicted[:, :4], boxes)
        best = iou.argmax(axis=1)
        matches.append(np.where(iou[np.arange(len(best)), best] >= MIN_OVERLAP, best, -1))

    ap, at_threshold = {}, {}
    for subset in SUBSETS:
        found, counted, face_scores, heights = [], [], [], []
        for (_, _, boxes, masks), predicted, match in zip(images, predictions, matches):
            mask = masks[subset]
            # Detections of faces that are not part of the subset are ignored.
            hit = np.zeros(len(match), bool)
            hit[match >= 0] = mask[match[match >= 0]]
            # Only the detection with the highest score counts as finding the face.
            first = np.zeros(len(match), bool)
            first[np.unique(match, return_index=True)[1]] = True
            first &= hit
            found.append(first)
            # The official code skips images without any faces, including the false positives.
            counted.append(((match < 0) | hit) & (len(boxes) > 0))
            score = np.full(len(boxes), -np.inf)
            score[match[first]] = predicted[first, 4]
            face_scores.append(score[mask])
            heights.append(boxes[mask, 3])
        face_scores, heights = np.concatenate(face_scores), np.concatenate(heights)
        tp = np.concatenate([[0], np.cumsum(np.concatenate(found)[order])])
        total = np.concatenate([[0], np.cumsum(np.concatenate(counted)[order])])
        recall, precision = tp / len(face_scores), tp / np.maximum(total, 1)
        ap[subset] = voc_ap(recall[ends], precision[ends])
        at_threshold[subset] = [(precision[i], recall[i]) for i in np.searchsorted(-scores, -np.array(thresholds), side="right")]

    # This uses the last subset, which has all of the faces that are part of the others.
    end = np.searchsorted(total - tp, FALSE_POSITIVES_PER_IMAGE * len(images), side="right") - 1
    by_height = []
    for low, high in SIZES:
        found = face_scores[(heights >= low) & (heights < high)] >= scores[end - 1]
        by_height.append(found.mean() if len(found) else np.nan)
    return ap, by_height, at_threshold


def leaderboard():
    import h5py

    rows = {}
    for directory in (TOOLS / "plot/baselines/Val/setting_int").iterdir():
        for subset in SUBSETS:
            for path in directory.glob(f"*_{subset}_val.mat"):
                try:
                    curve = loadmat(path)["pr_cruve"]
                except NotImplementedError:  # a newer version of the file format
                    with h5py.File(path) as file:
                        # Some files have a different name for it.
                        curve = next(np.array(v).T for k, v in file.items() if k.startswith("pr_") and v.size == 2000)
                rows.setdefault(directory.name, {})[subset] = voc_ap(curve[:, 1], curve[:, 0])
    print("| Detector | Easy | Medium | Hard |\n| --- | ---: | ---: | ---: |")
    for name, row in sorted(rows.items(), key=lambda item: -item[1].get("hard", 0)):
        print(f"| {name} | " + " | ".join(f"{100 * row.get(s, np.nan):.1f}" for s in SUBSETS) + " |")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", nargs="*", type=Path)
    parser.add_argument("--min-size", type=int, default=0, help="only use faces of which the largest side is at least this")
    parser.add_argument("--threshold", type=float, action="append", default=[], help="show precision and recall")
    parser.add_argument("--leaderboard", action="store_true")
    args = parser.parse_args()
    if args.leaderboard:
        return leaderboard()

    images = load_ground_truth(args.min_size)
    print("| Detector | Easy | Medium | Hard | " + " | ".join(f"{a}-{b if b < 10000 else ''} px" for a, b in SIZES) + " |")
    print("| --- |" + " ---: |" * (3 + len(SIZES)))
    for directory in args.predictions:
        predictions = load_predictions(directory, images, args.min_size)
        ap, by_height, at_threshold = evaluate(images, predictions, args.threshold)
        print(f"| {directory.name} | " + " | ".join(f"{100 * v:.1f}" for v in [*ap.values(), *by_height]) + " |", flush=True)
        for i, threshold in enumerate(args.threshold):
            for subset in SUBSETS:
                precision, recall = at_threshold[subset][i]
                print(f"    threshold {threshold}, {subset}: precision {100 * precision:.1f}, recall {100 * recall:.1f}")


if __name__ == "__main__":
    main()
