# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy==2.*", "onnx==1.*"]
# ///
"""Converts YuNet-n from ONNX to `yunet_n.bin`, which has the weights as little-endian 32-bit floats.

    curl -LO https://raw.githubusercontent.com/ShiqiYu/YuNet.train/3e238d4f3653cfcc0e17ec8f744146a845967a00/onnx/yunet_n_640_640.onnx
    uv run model/convert.py yunet_n_640_640.onnx

The first layer is a 3x3 convolution. All others consist of a pointwise (1x1) and a depthwise (3x3) convolution. The
weights of a convolution have the shape (outputs, inputs, height, width), and are followed by the biases.
"""

import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

graph = onnx.load(sys.argv[1]).graph
tensors = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
convolutions = [[tensors[name] for name in node.input[1:]] for node in graph.node if node.op_type == "Conv"]
first, rest = convolutions[0], convolutions[1:]
layers = [pointwise + depthwise for pointwise, depthwise in zip(rest[::2], rest[1::2], strict=True)]

# There are 4 heads (class, box, objectness and landmarks) for each of the 3 scales. Those of a scale are combined into
# a single layer with 16 outputs.
layers, heads = layers[:-12], layers[-12:]
classes, boxes, objectness, landmarks = (heads[i : i + 3] for i in range(0, 12, 3))
for parts in zip(classes, objectness, boxes, landmarks):
    layers.append([np.concatenate(tensors) for tensors in zip(*parts)])

shapes = [layer[0].shape[:2] for layer in layers]
assert shapes == [(16, 16)] * 2 + [(64, 16)] + [(64, 64)] * 14 + [(16, 64)] * 3, shapes
weights = np.concatenate([t.ravel() for layer in [first, *layers] for t in layer])
Path(__file__).with_name("yunet_n.bin").write_bytes(weights.astype("<f4").tobytes())
