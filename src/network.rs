//! The YuNet neural network.

use std::sync::{Mutex, MutexGuard, PoisonError};

use crate::ImageData;
use crate::parallel::{for_each_chunk, join, num_chunks};

/// The size of the image is rounded up to a multiple of this.
const MAX_STRIDE: usize = 32;

/// The numbers of channels are multiples of this, which allows the compiler to generate SIMD instructions.
const LANES: usize = 16;

type Block = [f32; LANES];

/// Depthwise convolutions handle this number of channels at once, as the values of more channels do not fit in the
/// registers of the CPU.
const HALF_LANES: usize = LANES / 2;

type HalfBlock = [f32; HALF_LANES];

/// The largest number of channels.
const MAX_CHANNELS: usize = 64;

/// The number of adjacent pixels to handle at once. This keeps the CPU busy while it waits for the results of earlier
/// additions.
const PIXELS: usize = 4;

/// The number of multiplications that is worth involving another thread for, which takes in the order of 20 microseconds.
const MIN_WORK_PER_THREAD: usize = 1 << 19;

/// The minimum number of rows that a layer handles at once. Two more rows have to be computed for each of these groups.
const MIN_ROWS_PER_CHUNK: usize = 8;

static WEIGHTS: &[u8] = include_bytes!("../model/yunet_n.bin");

/// The memory of maps that are not needed anymore. Using it again is faster than getting memory from the system.
#[derive(Default)]
struct Buffers(Mutex<Vec<Vec<Block>>>);

impl Buffers {
    /// Returns a map with unspecified values.
    fn map(&self, width: usize, height: usize, depth: usize) -> FeatureMap {
        let len = width * height * depth;
        // Many maps have the same size. Using larger buffers would only increase the memory use, as those are needed for
        // later maps.
        let buffer = {
            let mut buffers = self.lock();
            let index = buffers.iter().position(|buffer| buffer.len() == len);
            index.map(|index| buffers.swap_remove(index))
        };
        FeatureMap {
            data: buffer.unwrap_or_else(|| vec![[0.0; LANES]; len]),
            width,
            height,
            depth,
        }
    }

    fn recycle(&self, map: FeatureMap) {
        self.lock().push(map.data);
    }

    fn lock(&self) -> MutexGuard<'_, Vec<Vec<Block>>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The output of a layer. All channels of a pixel are adjacent.
pub struct FeatureMap {
    data: Vec<Block>,
    width: usize,
    height: usize,
    /// The number of blocks for each pixel.
    depth: usize,
}

impl FeatureMap {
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
    fn max_pool(&self, buffers: &Buffers) -> FeatureMap {
        let depth = self.depth;
        let mut output = buffers.map(self.width / 2, self.height / 2, depth);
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
///
/// With iterators instead of `from_fn`, the compiler does not use SIMD instructions for some build settings, which makes
/// detection up to 4 times slower.
#[inline(always)]
fn add_product(sum: &mut Block, factor: f32, block: &Block) {
    *sum = std::array::from_fn(|lane| multiply_add(factor, block[lane], sum[lane]));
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

#[inline(always)]
fn halves(block: &Block) -> [HalfBlock; 2] {
    std::array::from_fn(|half| std::array::from_fn(|lane| block[half * HALF_LANES + lane]))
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
    /// For each of the 3 rows, the weights of the 3 colors of the 3 pixels.
    weights: [[Block; 9]; 3],
    bias: Block,
}

impl ImageConvolution {
    fn read(reader: &mut WeightReader) -> Self {
        let weights = reader.transposed(LANES, 3 * 9).concat();
        // The colors of the model are blue, green and red.
        let weight = |x, y, color| weights[(2 - color) * 9 + y * 3 + x];
        ImageConvolution {
            weights: std::array::from_fn(|y| std::array::from_fn(|i| weight(i / 3, y, i % 3))),
            bias: reader.biases(LANES)[0],
        }
    }

    fn apply(&self, image: &ImageData<'_>, buffers: &Buffers) -> FeatureMap {
        let width = (image.width() as usize).next_multiple_of(MAX_STRIDE);
        let height = (image.height() as usize).next_multiple_of(MAX_STRIDE);
        let mut output = buffers.map(width / 2, height / 2, 1);
        output.for_each_row_mut(3 * 9 * LANES, |y, output| {
            // Everything outside of the image is black, including one pixel on the left.
            let mut rows = [(); 3].map(|()| vec![0.0; 3 * (1 + width)]);
            for (i, row) in rows.iter_mut().enumerate() {
                if let Some(y) = (2 * y + i).checked_sub(1)
                    && y < image.height() as usize
                {
                    image.read_row(y, &mut row[3..]);
                }
            }
            self.apply_to_row(rows.each_ref().map(Vec::as_slice), output);
        });
        output
    }

    fn apply_to_row(&self, input: [&[f32]; 3], output: &mut [Block]) {
        // The distance between the pixels of the output is 2 pixels of 3 colors.
        const STEP: usize = 2 * 3;
        // The width is a multiple of `MAX_STRIDE / 2`, so there is no remainder.
        for (i, output) in output.as_chunks_mut::<PIXELS>().0.iter_mut().enumerate() {
            let mut sums = [self.bias; PIXELS];
            for (row, weights) in input.iter().zip(&self.weights) {
                let row = &row[i * PIXELS * STEP..][..(PIXELS - 1) * STEP + 9];
                for (j, weights) in weights.iter().enumerate() {
                    for (pixel, sum) in sums.iter_mut().enumerate() {
                        add_product(sum, row[pixel * STEP + j], weights);
                    }
                }
            }
            for (output, sum) in output.iter_mut().zip(&sums) {
                for (output, sum) in output.iter_mut().zip(sum) {
                    *output = max(*sum, 0.0);
                }
            }
        }
    }
}

/// A pointwise convolution, which combines the channels of a pixel, followed by a depthwise one, which combines the
/// 3x3 pixels around it for each channel.
struct Layer {
    inputs: usize,
    /// For each block of outputs, the weights of the inputs.
    pointwise: Vec<Vec<Block>>,
    pointwise_bias: Vec<Block>,
    /// For each half block of channels, the weights of the 3 rows of 3 pixels.
    depthwise: Vec<Vec<[HalfBlock; 3]>>,
    depthwise_bias: Vec<HalfBlock>,
    /// Lower outputs are replaced by this.
    min_output: f32,
}

impl Layer {
    fn read(reader: &mut WeightReader, inputs: usize, outputs: usize, min_output: f32) -> Self {
        Layer {
            inputs,
            pointwise: reader.transposed(outputs, inputs),
            pointwise_bias: reader.biases(outputs),
            depthwise: reader
                .transposed(outputs, 9)
                .iter()
                .flat_map(|weights| {
                    let rows = weights.as_chunks::<3>().0;
                    [0, 1].map(|half| {
                        rows.iter()
                            .map(|row| row.each_ref().map(|weights| halves(weights)[half]))
                            .collect()
                    })
                })
                .collect(),
            depthwise_bias: reader.biases(outputs).iter().flat_map(halves).collect(),
            min_output,
        }
    }

    fn apply(&self, input: &FeatureMap, buffers: &Buffers) -> FeatureMap {
        assert_eq!(input.depth * LANES, self.inputs);
        let mut output = buffers.map(input.width, input.height, self.pointwise.len());
        let stride = output.stride();
        let rows_per_chunk = input.height.div_ceil(num_chunks()).max(MIN_ROWS_PER_CHUNK);
        let work = (self.inputs + 9) * stride * LANES * rows_per_chunk;
        for_each_chunk(
            &mut output.data,
            stride * rows_per_chunk,
            MIN_WORK_PER_THREAD.div_ceil(work),
            |chunk, rows| self.apply_to_rows(input, chunk * rows_per_chunk, rows),
        );
        output
    }

    /// Compute some rows of the output, starting at `first`.
    fn apply_to_rows(&self, input: &FeatureMap, first: usize, output: &mut [Block]) {
        // The results of the pointwise convolution for three rows, as the depthwise one does not need the others.
        // Each half block of channels has its own part, with a border of one pixel that is always zero.
        let len = self.depthwise.len() * (input.width + 2);
        let mut combined = [(); 3].map(|()| vec![[0.0; HALF_LANES]; len]);
        let combine = |y: Option<usize>, row: &mut [HalfBlock]| match y {
            Some(y) if y < input.height => match self.inputs {
                LANES => self.pointwise_row::<LANES>(input.row(y), row),
                MAX_CHANNELS => self.pointwise_row::<MAX_CHANNELS>(input.row(y), row),
                inputs => unreachable!("{inputs} inputs"),
            },
            _ => row.fill([0.0; HALF_LANES]),
        };
        combine(first.checked_sub(1), &mut combined[1]);
        combine(Some(first), &mut combined[2]);
        let stride = input.width * self.pointwise.len();
        for (y, output) in (first..).zip(output.chunks_exact_mut(stride)) {
            combined.rotate_left(1);
            combine(Some(y + 1), &mut combined[2]);
            self.depthwise_row(&combined, output);
        }
    }

    /// `C` is the number of channels of the input. As a constant, it allows the compiler to leave out bounds checks.
    fn pointwise_row<const C: usize>(&self, input: &[Block], output: &mut [HalfBlock]) {
        let input = input.as_flattened().as_chunks::<C>().0;
        let end = input.len() - input.len() % PIXELS;
        for x in (0..end).step_by(PIXELS) {
            self.pointwise_pixels::<C, PIXELS>(input, output, x);
        }
        for x in end..input.len() {
            self.pointwise_pixels::<C, 1>(input, output, x);
        }
    }

    #[inline(always)]
    fn pointwise_pixels<const C: usize, const N: usize>(
        &self,
        input: &[[f32; C]],
        output: &mut [HalfBlock],
        x: usize,
    ) {
        let pixels: &[[f32; C]; N] = input[x..].first_chunk().expect("there are N pixels");

        // Many inputs are zero, because of the previous layer. Skip those that are zero for all of the pixels.
        let mut nonzero = [0; C];
        let mut count = 0;
        for channel in 0..C {
            nonzero[count % C] = channel as u8;
            let bits = pixels
                .iter()
                .fold(0, |bits, pixel| bits | pixel[channel].to_bits());
            count += usize::from(bits != 0);
        }

        let stride = output.len() / self.depthwise.len();
        for ((weights, bias), output) in self
            .pointwise
            .iter()
            .zip(&self.pointwise_bias)
            .zip(output.chunks_exact_mut(2 * stride))
        {
            let weights: &[Block; C] = weights.as_array().expect("there are C inputs");
            let mut sums = [*bias; N];
            for &channel in &nonzero[..count] {
                let channel = usize::from(channel) % C;
                for (sum, pixel) in sums.iter_mut().zip(pixels) {
                    add_product(sum, pixel[channel], &weights[channel]);
                }
            }
            for (half, output) in output.chunks_exact_mut(stride).enumerate() {
                for (output, sum) in output[x + 1..][..N].iter_mut().zip(&sums) {
                    *output = halves(sum)[half];
                }
            }
        }
    }

    /// For some build settings, the compiler generates code that is up to 3 times slower if it knows that there are 3 rows.
    /// That is why the rows of the input and weights are not in arrays, and why this is not inlined.
    #[inline(never)]
    fn depthwise_row(&self, input: &[Vec<HalfBlock>], output: &mut [Block]) {
        let width = output.len() / self.pointwise.len();
        let end = width - width % PIXELS;
        for half_block in 0..self.depthwise.len() {
            for x in (0..end).step_by(PIXELS) {
                self.depthwise_pixels::<PIXELS>(half_block, input, output, x, width);
            }
            for x in end..width {
                self.depthwise_pixels::<1>(half_block, input, output, x, width);
            }
        }
    }

    /// Compute half a block of channels for `N` pixels.
    #[inline(always)]
    fn depthwise_pixels<const N: usize>(
        &self,
        half_block: usize,
        input: &[Vec<HalfBlock>],
        output: &mut [Block],
        x: usize,
        width: usize,
    ) {
        let mut sums = [self.depthwise_bias[half_block]; N];
        for (row, weights) in input.iter().zip(&self.depthwise[half_block]) {
            let row = &row[half_block * (width + 2) + x..][..N + 2];
            for (pixel, sum) in sums.iter_mut().enumerate() {
                for (values, weights) in row[pixel..][..3].iter().zip(weights) {
                    for ((sum, value), weight) in sum.iter_mut().zip(values).zip(weights) {
                        *sum = multiply_add(*value, *weight, *sum);
                    }
                }
            }
        }
        let depth = self.pointwise.len();
        for (pixel, sum) in sums.iter().enumerate() {
            let block = &mut output[(x + pixel) * depth + half_block / 2];
            let output = &mut block.as_chunks_mut::<HALF_LANES>().0[half_block % 2];
            for (output, sum) in output.iter_mut().zip(sum) {
                *output = max(*sum, self.min_output);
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
    neck_32: [Layer; 1],
    neck_16: [Layer; 1],
    neck_8: [Layer; 1],
    /// For each of the strides 8, 16 and 32.
    heads: [[Layer; 2]; 3],
}

impl Network {
    pub fn new() -> Self {
        let mut reader = WeightReader(WEIGHTS.as_chunks().0.iter());
        let first = ImageConvolution::read(&mut reader);
        let mut layer = |inputs, outputs| Layer::read(&mut reader, inputs, outputs, 0.0);
        let network = Network {
            first,
            backbone_2: [layer(16, 16)],
            backbone_4: [layer(16, 16), layer(16, 64), layer(64, 64), layer(64, 64)],
            backbone_8: [layer(64, 64), layer(64, 64)],
            backbone_16: [layer(64, 64), layer(64, 64)],
            backbone_32: [layer(64, 64), layer(64, 64)],
            neck_32: [layer(64, 64)],
            neck_16: [layer(64, 64)],
            neck_8: [layer(64, 64)],
            heads: [layer(64, 64), layer(64, 64), layer(64, 64)].map(|first| {
                [
                    first,
                    Layer::read(&mut reader, 64, LANES, f32::NEG_INFINITY),
                ]
            }),
        };
        assert!(reader.0.next().is_none(), "the model has unused weights");
        network
    }

    /// Returns the outputs for the strides 8, 16 and 32. For each pixel, these are the class, the objectness, the 4
    /// numbers of the box and the 10 numbers of the landmarks.
    pub fn apply(&self, image: &ImageData<'_>) -> [FeatureMap; 3] {
        let buffers = &Buffers::default();
        let apply = |layers: &[Layer], input: FeatureMap| {
            layers.iter().fold(input, |input, layer| {
                let output = layer.apply(&input, buffers);
                buffers.recycle(input);
                output
            })
        };
        let max_pool = |input: FeatureMap| {
            let output = input.max_pool(buffers);
            buffers.recycle(input);
            output
        };
        let stride_2 = apply(&self.backbone_2, self.first.apply(image, buffers));
        let stride_4 = apply(&self.backbone_4, max_pool(stride_2));
        let mut stride_8 = apply(&self.backbone_8, max_pool(stride_4));
        let mut stride_16 = apply(&self.backbone_16, stride_8.max_pool(buffers));
        let stride_32 = apply(&self.backbone_32, stride_16.max_pool(buffers));

        let stride_32 = apply(&self.neck_32, stride_32);
        stride_16.add_upsampled(&stride_32);
        let stride_16 = apply(&self.neck_16, stride_16);
        stride_8.add_upsampled(&stride_16);
        let stride_8 = apply(&self.neck_8, stride_8);

        let [head_8, head_16, head_32] = &self.heads;
        let (output_8, (output_16, output_32)) = join(
            || apply(head_8, stride_8),
            || join(|| apply(head_16, stride_16), || apply(head_32, stride_32)),
        );
        [output_8, output_16, output_32]
    }
}
