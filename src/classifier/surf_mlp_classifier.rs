// This file is part of the open-source port of SeetaFace engine, which originally includes three modules:
//      SeetaFace Detection, SeetaFace Alignment, and SeetaFace Identification.
//
// This file is part of the SeetaFace Detection module, containing codes implementing the face detection method described in the following paper:
//
//      Funnel-structured cascade for multi-view face detection with alignment awareness,
//      Shuzhe Wu, Meina Kan, Zhenliang He, Shiguang Shan, Xilin Chen.
//      In Neurocomputing (under review)
//
// Copyright (C) 2016, Visual Information Processing and Learning (VIPL) group,
// Institute of Computing Technology, Chinese Academy of Sciences, Beijing, China.
//
// As an open-source face recognition engine: you can redistribute SeetaFace source codes
// and/or modify it under the terms of the BSD 2-Clause License.
//
// You should have received a copy of the BSD 2-Clause License along with the software.
// If not, see < https://opensource.org/licenses/BSD-2-Clause>.

use crate::common::WINDOW_SIZE;
use crate::feat::{Rows, SurfFeature, SurfMlpFeatureMap};

/// A multilayer perceptron with SURF features as input.
pub struct SurfMlpClassifier {
    features: Vec<SurfFeature>,
    /// The rows of the feature map that are needed for these features.
    rows: Rows,
    thresh: f32,
    hidden_layers: Vec<Layer>,
    output_layer: Layer,
}

/// The outcome of a classifier for a window that may be a face.
/// The position and size of the face are encoded as numbers from 0 to 1, where 0.5 means no difference.
pub struct Prediction {
    pub score: f32,
    /// Offset of the face from its window.
    pub x: f32,
    pub y: f32,
    /// Difference in size between the face and its window.
    pub size: f32,
}

/// Reusable memory for intermediate results.
pub struct SurfMlpBuffers {
    feature_map: SurfMlpFeatureMap,
    input: Vec<f32>,
    output: Vec<f32>,
}

impl SurfMlpBuffers {
    pub fn new() -> Self {
        SurfMlpBuffers {
            feature_map: SurfMlpFeatureMap::new(),
            input: Vec::new(),
            output: Vec::new(),
        }
    }
}

impl SurfMlpClassifier {
    /// The number of outputs, which correspond to the fields of `Prediction`.
    pub const OUTPUT_DIM: usize = 4;

    /// Create a classifier. The dimensions of the layers have to be compatible.
    pub fn new(
        features: Vec<SurfFeature>,
        thresh: f32,
        hidden_layers: Vec<Layer>,
        output_layer: Layer,
    ) -> Self {
        let mut dim = features.len() * SurfFeature::DIM;
        for layer in hidden_layers.iter().chain([&output_layer]) {
            assert_eq!(layer.input_dim(), dim);
            dim = layer.biases.len();
        }
        assert_eq!(dim, Self::OUTPUT_DIM);

        SurfMlpClassifier {
            rows: Rows::of(&features),
            features,
            thresh,
            hidden_layers,
            output_layer,
        }
    }

    /// Classify a window. Returns `None` if it is not a face.
    pub fn classify(
        &self,
        window: &[[u8; WINDOW_SIZE]; WINDOW_SIZE],
        buffers: &mut SurfMlpBuffers,
    ) -> Option<Prediction> {
        let SurfMlpBuffers {
            feature_map,
            input,
            output,
        } = buffers;
        feature_map.compute(window, self.rows);
        input.clear();
        for feature in &self.features {
            input.extend_from_slice(&feature_map.feature_vector(feature));
        }

        for layer in &self.hidden_layers {
            layer.compute(input, output);
            for value in output.iter_mut() {
                *value = relu(*value);
            }
            std::mem::swap(input, output);
        }

        self.output_layer.compute(input, output);
        let &[score, x, y, size] = output.as_slice() else {
            unreachable!("size of the output layer is checked on construction");
        };
        let score = sigmoid(score);
        (score > self.thresh).then(|| Prediction {
            score,
            x: sigmoid(x),
            y: sigmoid(y),
            size: sigmoid(size),
        })
    }
}

#[inline]
fn relu(x: f32) -> f32 {
    if x > 0.0 { x } else { 0.0 }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// A fully connected layer, without its activation function.
pub struct Layer {
    /// The weights of all outputs for the first input, followed by those for the second input, etc.
    weights: Vec<f32>,
    biases: Vec<f32>,
}

impl Layer {
    /// Create a layer from the weights of all inputs for the first output, followed by those for the second output,
    /// etc. There is one bias for each output.
    pub fn new(weights: &[f32], biases: Vec<f32>) -> Self {
        let output_dim = biases.len();
        assert!(output_dim > 0 && weights.len().is_multiple_of(output_dim));
        let input_dim = weights.len() / output_dim;

        let mut transposed = Vec::with_capacity(weights.len());
        for input in 0..input_dim {
            transposed.extend(weights.iter().skip(input).step_by(input_dim));
        }
        Layer {
            weights: transposed,
            biases,
        }
    }

    fn input_dim(&self) -> usize {
        self.weights.len() / self.biases.len()
    }

    /// Multiply the input by the weights and add the biases.
    ///
    /// The order of the weights makes it possible to compute multiple outputs at once with SIMD instructions, while
    /// still adding up the terms of each output one by one. A loop that computes the inner products one after the
    /// other can not be vectorized by the compiler, as changing the order of the additions affects the outcome.
    fn compute(&self, input: &[f32], output: &mut Vec<f32>) {
        let output_dim = self.biases.len();
        output.clear();
        output.resize(output_dim, 0.0);

        // Many of the inputs are zero due to the activation function of the previous layer.
        let mut terms = input
            .iter()
            .zip(self.weights.chunks_exact(output_dim))
            .filter(|&(&x, _)| x != 0.0);

        // Handle a few inputs at a time, to avoid loading and storing the output for each of them.
        loop {
            match [terms.next(), terms.next(), terms.next(), terms.next()] {
                [
                    Some((x0, w0)),
                    Some((x1, w1)),
                    Some((x2, w2)),
                    Some((x3, w3)),
                ] => {
                    let weights = w0.iter().zip(w1).zip(w2).zip(w3);
                    for (sum, (((w0, w1), w2), w3)) in output.iter_mut().zip(weights) {
                        *sum = *sum + x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
                    }
                }
                rest => {
                    for (x, weights) in rest.into_iter().flatten() {
                        for (sum, weight) in output.iter_mut().zip(weights) {
                            *sum += x * weight;
                        }
                    }
                    break;
                }
            }
        }

        for (sum, bias) in output.iter_mut().zip(&self.biases) {
            *sum += bias;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_multiplies_by_weights_and_adds_biases() {
        // Cover all remainders of the number of (nonzero) inputs that are handled at a time.
        for input_dim in 1..12 {
            for num_zeros in 0..input_dim {
                let input: Vec<f32> = (0..input_dim)
                    .map(|i| if i < num_zeros { 0.0 } else { i as f32 + 1.5 })
                    .collect();
                let weights: Vec<f32> = (0..3 * input_dim).map(|i| (i % 7) as f32 - 2.5).collect();
                let biases = vec![1.0, -2.0, 0.5];
                let expected: Vec<f32> = weights
                    .chunks(input_dim)
                    .zip(&biases)
                    .map(|(w, bias)| w.iter().zip(&input).map(|(w, x)| w * x).sum::<f32>() + bias)
                    .collect();

                let mut output = vec![42.0; 5];
                Layer::new(&weights, biases).compute(&input, &mut output);
                assert_eq!(output, expected);
            }
        }
    }
}
