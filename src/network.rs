//! The YuNet neural network.

use crate::ImageData;
use crate::parallel::for_each_chunk;

/// The size of the image is rounded up to a multiple of this.
const MAX_STRIDE: usize = 32;

/// The numbers of channels are multiples of this, which allows the compiler to generate SIMD instructions.
const LANES: usize = 16;

type Block = [f32; LANES];

/// The number of multiplications that is worth involving another thread for, which takes in the order of 50 microseconds.
const MIN_WORK_PER_THREAD: usize = 1 << 20;

/// The number of rows that a layer handles at once. Two more rows have to be computed for each of these groups.
const ROWS_PER_CHUNK: usize = 16;

static WEIGHTS: &[u8] = include_bytes!("../model/yunet_n.bin");

/// The output of a layer. All channels of a pixel are adjacent.
pub struct FeatureMap {
    data: Vec<Block>,
    width: usize,
    height: usize,
    /// The number of blocks for each pixel.
    depth: usize,
}

impl FeatureMap {
    fn new(width: usize, height: usize, depth: usize) -> Self {
        FeatureMap {
            data: vec![[0.0; LANES]; width * height * depth],
            width,
            height,
            depth,
        }
    }

    /// The number of blocks in a row.
    fn stride(&self) -> usize {
        self.width * self.depth
    }

    fn row(&self, y: usize) -> &[Block] {
        &self.data[y * self.stride()..][..self.stride()]
    }

    pub fn rows(&self) -> impl Iterator<Item = &[Block]> {
        self.data.chunks_exact(self.stride())
    }

    /// Call a function for each row. `work` is the number of multiplications per pixel.
    fn for_each_row_mut(&mut self, work: usize, f: impl Fn(usize, &mut [Block]) + Send + Sync) {
        let stride = self.stride();
        let min_rows = MIN_WORK_PER_THREAD.div_ceil(self.width * work);
        for_each_chunk(&mut self.data, stride, min_rows, f);
    }

    /// Halve the size, by taking the maximum of each group of 2x2 pixels.
    fn max_pool(&self) -> FeatureMap {
        let depth = self.depth;
        let mut output = FeatureMap::new(self.width / 2, self.height / 2, depth);
        output.for_each_row_mut(4 * LANES * depth, |y, row| {
            let (top, bottom) = (self.row(2 * y), self.row(2 * y + 1));
            for ((out, top), bottom) in row
                .chunks_exact_mut(depth)
                .zip(top.chunks_exact(2 * depth))
                .zip(bottom.chunks_exact(2 * depth))
            {
                for (i, out) in out.iter_mut().enumerate() {
                    let pixels = [&top[i], &top[i + depth], &bottom[i], &bottom[i + depth]];
                    *out = std::array::from_fn(|lane| {
                        let [a, b, c, d] = pixels.map(|pixel| pixel[lane]);
                        max(max(a, b), max(c, d))
                    });
                }
            }
        });
        output
    }

    /// Add a map of half the size, after doubling its size by repeating the pixels.
    fn add_upsampled(&mut self, other: &FeatureMap) {
        let depth = self.depth;
        self.for_each_row_mut(LANES * depth, |y, row| {
            let other = other.row(y / 2).chunks_exact(depth);
            for (pixels, other) in row.chunks_exact_mut(2 * depth).zip(other) {
                for pixel in pixels.chunks_exact_mut(depth) {
                    for (block, other) in pixel.iter_mut().zip(other) {
                        for (value, other) in block.iter_mut().zip(other) {
                            *value += other;
                        }
                    }
                }
            }
        });
    }
}

/// Unlike `f32::max` this does not handle NaN, which makes it a single instruction on all platforms.
#[inline(always)]
fn max(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

/// Add the product of a number and a block to another block.
#[inline(always)]
fn add_product(sum: &mut Block, factor: f32, block: &Block) {
    for (sum, value) in sum.iter_mut().zip(block) {
        *sum = multiply_add(factor, *value, *sum);
    }
}

/// Without support by the CPU, `f32::mul_add` is a slow function call.
#[inline(always)]
fn multiply_add(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// Reads the weights in the order in which `model/convert.py` wrote them.
struct WeightReader<'a>(std::slice::Iter<'a, [u8; 4]>);

impl WeightReader<'_> {
    fn next(&mut self) -> f32 {
        f32::from_le_bytes(*self.0.next().expect("the model is incomplete"))
    }

    /// Read a table with a row for each output. Returns the blocks of outputs, with for each input the weights of all
    /// outputs in a block.
    fn transposed(&mut self, outputs: usize, inputs: usize) -> Vec<Vec<Block>> {
        let mut blocks = vec![vec![[0.0; LANES]; inputs]; outputs / LANES];
        for output in 0..outputs {
            for weights in &mut blocks[output / LANES] {
                weights[output % LANES] = self.next();
            }
        }
        blocks
    }

    fn biases(&mut self, outputs: usize) -> Vec<Block> {
        self.transposed(outputs, 1).concat()
    }
}

/// The first layer: a 3x3 convolution of the image that halves its size.
struct ImageConvolution {
    /// For each of the 9 pixels, the weights of its 3 colors.
    weights: [[Block; 3]; 9],
    bias: Block,
}

impl ImageConvolution {
    fn read(reader: &mut WeightReader) -> Self {
        let weights = reader.transposed(LANES, 3 * 9).concat();
        ImageConvolution {
            weights: std::array::from_fn(|pixel| {
                std::array::from_fn(|color| weights[color * 9 + pixel])
            }),
            bias: reader.biases(LANES)[0],
        }
    }

    fn apply(&self, image: &ImageData<'_>) -> FeatureMap {
        let width = (image.width() as usize).next_multiple_of(MAX_STRIDE);
        let height = (image.height() as usize).next_multiple_of(MAX_STRIDE);
        let mut output = FeatureMap::new(width / 2, height / 2, 1);
        output.for_each_row_mut(3 * 9 * LANES, |y, row| {
            // Everything outside of the image is black.
            let mut pixels = vec![[[0.0; 3]; 3]; width + 1];
            for i in 0..3 {
                if let Some(y) = (2 * y + i).checked_sub(1)
                    && y < image.height() as usize
                {
                    image.read_row(y, pixels[1..].iter_mut().map(|column| &mut column[i]));
                }
            }
            for (out, columns) in row.iter_mut().zip(pixels.windows(3).step_by(2)) {
                let mut sum = self.bias;
                for (x, column) in columns.iter().enumerate() {
                    for (y, pixel) in column.iter().enumerate() {
                        for (value, weights) in pixel.iter().zip(&self.weights[y * 3 + x]) {
                            add_product(&mut sum, *value, weights);
                        }
                    }
                }
                *out = sum.map(|value| max(value, 0.0));
            }
        });
        output
    }
}

/// A pointwise convolution, which combines the channels of a pixel, followed by a depthwise one, which combines the
/// 3x3 pixels around it for each channel.
struct Layer {
    inputs: usize,
    pointwise: Vec<Vec<Block>>,
    pointwise_bias: Vec<Block>,
    /// For each block of channels, the weights of the 9 pixels.
    depthwise: Vec<[Block; 9]>,
    depthwise_bias: Vec<Block>,
    /// Whether to replace negative outputs by zero.
    relu: bool,
}

impl Layer {
    fn read(reader: &mut WeightReader, inputs: usize, outputs: usize, relu: bool) -> Self {
        Layer {
            inputs,
            pointwise: reader.transposed(outputs, inputs),
            pointwise_bias: reader.biases(outputs),
            depthwise: reader
                .transposed(outputs, 9)
                .into_iter()
                .map(|weights| weights.try_into().expect("there are 9 pixels"))
                .collect(),
            depthwise_bias: reader.biases(outputs),
            relu,
        }
    }

    fn apply(&self, input: &FeatureMap) -> FeatureMap {
        assert_eq!(input.depth * LANES, self.inputs);
        let mut output = FeatureMap::new(input.width, input.height, self.pointwise.len());
        let stride = output.stride();
        let work = (self.inputs + 9) * stride * LANES * ROWS_PER_CHUNK;
        for_each_chunk(
            &mut output.data,
            stride * ROWS_PER_CHUNK,
            MIN_WORK_PER_THREAD.div_ceil(work),
            |chunk, rows| self.apply_to_rows(input, chunk * ROWS_PER_CHUNK, rows),
        );
        output
    }

    /// Compute some rows of the output, starting at `first`.
    fn apply_to_rows(&self, input: &FeatureMap, first: usize, output: &mut [Block]) {
        let depth = self.pointwise.len();
        let stride = input.width * depth;
        // The results of the pointwise convolution for three rows, as the depthwise one does not need the others.
        // They have a border of one pixel, which is always zero.
        let mut combined = [(); 3].map(|()| vec![[0.0; LANES]; stride + 2 * depth]);
        let combine = |y: Option<usize>, row: &mut [Block]| {
            let row = &mut row[depth..][..stride];
            match y {
                Some(y) if y < input.height => self.pointwise_row(input.row(y), row),
                _ => row.fill([0.0; LANES]),
            }
        };
        combine(first.checked_sub(1), &mut combined[1]);
        combine(Some(first), &mut combined[2]);
        for (y, output) in (first..).zip(output.chunks_exact_mut(stride)) {
            combined.rotate_left(1);
            combine(Some(y + 1), &mut combined[2]);
            self.depthwise_row(combined.each_ref().map(Vec::as_slice), output);
        }
    }

    fn pointwise_row(&self, input: &[Block], output: &mut [Block]) {
        // Handling several pixels at once keeps the CPU busy while it waits for the results of earlier additions.
        const PIXELS: usize = 4;
        let (depth_in, depth_out) = (self.inputs / LANES, self.pointwise.len());
        let mut inputs = input.chunks_exact(PIXELS * depth_in);
        let mut outputs = output.chunks_exact_mut(PIXELS * depth_out);
        for (input, output) in (&mut inputs).zip(&mut outputs) {
            self.pointwise_pixels::<PIXELS>(input, output);
        }
        for (input, output) in inputs
            .remainder()
            .chunks_exact(depth_in)
            .zip(outputs.into_remainder().chunks_exact_mut(depth_out))
        {
            self.pointwise_pixels::<1>(input, output);
        }
    }

    #[inline(always)]
    fn pointwise_pixels<const N: usize>(&self, input: &[Block], output: &mut [Block]) {
        let depth = input.len() / N;
        let input: [&[Block]; N] = std::array::from_fn(|pixel| &input[pixel * depth..][..depth]);
        for (i, (weights, bias)) in self.pointwise.iter().zip(&self.pointwise_bias).enumerate() {
            let mut sums = [*bias; N];
            for (j, weights) in weights.as_chunks::<LANES>().0.iter().enumerate() {
                let values: [&Block; N] = std::array::from_fn(|pixel| &input[pixel][j]);
                for (lane, weights) in weights.iter().enumerate() {
                    for (sum, values) in sums.iter_mut().zip(values) {
                        add_product(sum, values[lane], weights);
                    }
                }
            }
            for (pixel, sum) in sums.into_iter().enumerate() {
                output[pixel * self.pointwise.len() + i] = sum;
            }
        }
    }

    fn depthwise_row(&self, input: [&[Block]; 3], output: &mut [Block]) {
        let depth = self.depthwise.len();
        for (x, output) in output.chunks_exact_mut(depth).enumerate() {
            let input = input.map(|row| &row[x * depth..][..3 * depth]);
            for (i, (output, (weights, bias))) in output
                .iter_mut()
                .zip(self.depthwise.iter().zip(&self.depthwise_bias))
                .enumerate()
            {
                let mut sum = *bias;
                for (row, weights) in input.iter().zip(weights.as_chunks::<3>().0) {
                    for (pixel, weights) in weights.iter().enumerate() {
                        let values = &row[pixel * depth + i];
                        for ((sum, value), weight) in sum.iter_mut().zip(values).zip(weights) {
                            *sum = multiply_add(*value, *weight, *sum);
                        }
                    }
                }
                *output = if self.relu {
                    sum.map(|value| max(value, 0.0))
                } else {
                    sum
                };
            }
        }
    }
}

pub struct Network {
    first: ImageConvolution,
    /// The numbers are the strides of the outputs: the distance in the image between adjacent pixels.
    backbone_2: [Layer; 1],
    backbone_4: [Layer; 4],
    backbone_8: [Layer; 2],
    backbone_16: [Layer; 2],
    backbone_32: [Layer; 2],
    neck_32: Layer,
    neck_16: Layer,
    neck_8: Layer,
    /// For each of the strides 8, 16 and 32.
    shared: [Layer; 3],
    heads: [Layer; 3],
}

impl Network {
    pub fn new() -> Self {
        let mut reader = WeightReader(WEIGHTS.as_chunks().0.iter());
        let first = ImageConvolution::read(&mut reader);
        let mut layer = |inputs, outputs| Layer::read(&mut reader, inputs, outputs, true);
        let network = Network {
            first,
            backbone_2: [layer(16, 16)],
            backbone_4: [layer(16, 16), layer(16, 64), layer(64, 64), layer(64, 64)],
            backbone_8: [layer(64, 64), layer(64, 64)],
            backbone_16: [layer(64, 64), layer(64, 64)],
            backbone_32: [layer(64, 64), layer(64, 64)],
            neck_32: layer(64, 64),
            neck_16: layer(64, 64),
            neck_8: layer(64, 64),
            shared: [layer(64, 64), layer(64, 64), layer(64, 64)],
            heads: [(); 3].map(|()| Layer::read(&mut reader, 64, LANES, false)),
        };
        assert!(reader.0.next().is_none(), "the model has unused weights");
        network
    }

    /// Returns the outputs for the strides 8, 16 and 32. For each pixel, these are the class, the objectness, the 4
    /// numbers of the box and the 10 numbers of the landmarks.
    pub fn apply(&self, image: &ImageData<'_>) -> [FeatureMap; 3] {
        let apply = |layers: &[Layer], input: FeatureMap| {
            layers
                .iter()
                .fold(input, |input, layer| layer.apply(&input))
        };
        // The first maps are by far the largest, so do not keep them in memory.
        let input = apply(&self.backbone_2, self.first.apply(image)).max_pool();
        let input = apply(&self.backbone_4, input).max_pool();
        let mut stride_8 = apply(&self.backbone_8, input);
        let mut stride_16 = apply(&self.backbone_16, stride_8.max_pool());
        let stride_32 = apply(&self.backbone_32, stride_16.max_pool());

        let stride_32 = self.neck_32.apply(&stride_32);
        stride_16.add_upsampled(&stride_32);
        let stride_16 = self.neck_16.apply(&stride_16);
        stride_8.add_upsampled(&stride_16);
        let stride_8 = self.neck_8.apply(&stride_8);

        let mut layers = self.shared.iter().zip(&self.heads);
        [stride_8, stride_16, stride_32].map(|input| {
            let (shared, head) = layers.next().expect("there are 3 strides");
            head.apply(&shared.apply(&input))
        })
    }
}
