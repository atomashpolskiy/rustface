//! The YuNet neural network.

use std::ops::Range;
use std::sync::{Arc, LazyLock, Mutex};

use crate::FaceInfo;
use crate::image_data::Image;
use crate::tasks::{Inputs, Rows, Tasks};

/// The size of the image is rounded up to a multiple of this.
const MAX_STRIDE: usize = 32;

/// The numbers of channels are multiples of this, which allows the compiler to generate SIMD instructions.
const LANES: usize = 16;

pub type Block = [f32; LANES];

/// Depthwise convolutions handle this number of channels at once, as the values of more channels do not fit in the
/// registers of the CPU.
const HALF_LANES: usize = LANES / 2;

type HalfBlock = [f32; HALF_LANES];

/// The largest number of channels.
const MAX_CHANNELS: usize = 64;

/// The number of adjacent pixels to handle at once. This keeps the CPU busy while it waits for the results of earlier
/// additions.
const PIXELS: usize = 4;

/// The same for pointwise convolutions. Without AVX, the sums for 4 pixels need all 16 registers of x86 CPUs.
const POINTWISE_PIXELS: usize = if cfg!(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "avx")
)) {
    2
} else {
    PIXELS
};

static WEIGHTS: &[u8] = include_bytes!("../model/yunet_n.bin");

/// The result of a task.
pub enum TaskResult {
    /// Some rows of an image.
    Pixels(Vec<u8>),
    /// Some rows of a feature map.
    Features(Vec<Block>),
    Faces(Vec<FaceInfo>),
}

/// The output of a layer. All channels of a pixel are adjacent.
#[derive(Clone)]
struct FeatureMap {
    rows: Rows,
    width: usize,
    /// The number of blocks for each pixel.
    depth: usize,
}

impl FeatureMap {
    /// Returns row `y`, given the result of its task.
    fn row<'r>(&self, results: &'r Inputs<TaskResult>, y: usize) -> &'r [Block] {
        let (TaskResult::Features(data), y) = self.rows.find(results, y) else {
            unreachable!("the task computes something else");
        };
        let stride = self.width * self.depth;
        &data[y * stride..][..stride]
    }
}

/// Some rows of the output of the network. For each pixel, these are the class, the objectness, the 4 numbers of the
/// box and the 10 numbers of the landmarks.
pub struct NetworkOutput {
    pub data: Vec<Block>,
    pub width: usize,
    pub first_row: usize,
    /// The distance in the image between adjacent pixels.
    pub stride: usize,
}

/// Unlike `f32::max` this does not handle NaN, which makes it a single instruction on all platforms.
#[inline(always)]
fn max(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

/// Add the product of a number and a block to another block.
///
/// With iterators instead of `from_fn`, the compiler does not use SIMD instructions for some build settings, which
/// makes detection up to 4 times slower.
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

    /// Compute a row of the output.
    fn apply(
        &self,
        image: &Image<'_>,
        results: &Inputs<TaskResult>,
        y: usize,
        output: &mut [Block],
    ) {
        // Everything outside of the image is black, including one pixel on the left.
        let mut input = [(); 3].map(|()| vec![0.0; 3 * (1 + 2 * output.len())]);
        for (i, row) in input.iter_mut().enumerate() {
            if let Some(y) = (2 * y + i).checked_sub(1)
                && y < image.height()
            {
                image.read_row(results, y, &mut row[3..]);
            }
        }
        self.apply_to_row(input.each_ref().map(Vec::as_slice), output);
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

    fn pointwise_row(&self, input: &[Block], output: &mut [HalfBlock]) {
        match self.inputs {
            LANES => self.pointwise_channels::<LANES>(input, output),
            MAX_CHANNELS => self.pointwise_channels::<MAX_CHANNELS>(input, output),
            inputs => unreachable!("{inputs} inputs"),
        }
    }

    /// `C` is the number of channels of the input. As a constant, it allows the compiler to leave out bounds checks.
    fn pointwise_channels<const C: usize>(&self, input: &[Block], output: &mut [HalfBlock]) {
        let input = input.as_flattened().as_chunks::<C>().0;
        let end = input.len() - input.len() % POINTWISE_PIXELS;
        for x in (0..end).step_by(POINTWISE_PIXELS) {
            self.pointwise_pixels::<C, POINTWISE_PIXELS>(input, output, x);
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

    /// For some build settings, the compiler generates code that is up to 3 times slower if it knows that there are 3
    /// rows. That is why the rows of the input and weights are not in arrays, and why this is not inlined.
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

/// The input of a series of steps.
#[derive(Clone)]
enum Source<'a> {
    Image(&'a ImageConvolution, Image<'a>),
    Map(FeatureMap),
    /// The sum of a map and one of half the size, of which the pixels are repeated.
    Sum(FeatureMap, FeatureMap),
}

impl Source<'_> {
    /// The width, height and depth.
    fn size(&self) -> [usize; 3] {
        match self {
            Source::Image(_, image) => {
                let size = |length: usize| length.next_multiple_of(MAX_STRIDE) / 2;
                [size(image.width()), size(image.height()), 1]
            }
            Source::Map(map) | Source::Sum(map, _) => [map.width, map.rows.count(), map.depth],
        }
    }

    /// The rows of the image, or of the map that has the same size.
    fn rows(&self) -> &Rows {
        match self {
            Source::Image(_, image) => image.rows(),
            Source::Map(map) | Source::Sum(map, _) => &map.rows,
        }
    }

    /// Which of these are needed for some rows.
    fn input_rows(&self, rows: Range<usize>) -> Range<usize> {
        match self {
            Source::Image(_, image) => {
                // The rows below the image are black.
                let end = (2 * rows.end).min(image.height());
                (2 * rows.start).saturating_sub(1).min(end)..end
            }
            Source::Map(_) | Source::Sum(..) => rows,
        }
    }

    /// The tasks that compute what is needed for some rows.
    fn tasks(&self, rows: Range<usize>) -> impl Iterator<Item = usize> + use<> {
        let input_rows = self.input_rows(rows.clone());
        let (tasks, other_tasks) = match self {
            Source::Image(_, image) => (image.tasks(input_rows), 0..0),
            Source::Map(map) => (map.rows.tasks(input_rows), 0..0),
            Source::Sum(map, smaller) => (
                map.rows.tasks(input_rows),
                smaller.rows.tasks(rows.start / 2..rows.end.div_ceil(2)),
            ),
        };
        tasks.chain(other_tasks)
    }

    /// Returns a row, which may be stored in the buffer.
    fn row<'r>(
        &self,
        results: &'r Inputs<TaskResult>,
        y: usize,
        buffer: &'r mut Vec<Block>,
    ) -> &'r [Block] {
        match self {
            Source::Image(layer, image) => {
                buffer.resize(self.size()[0], [0.0; LANES]);
                layer.apply(image, results, y, buffer);
                buffer
            }
            Source::Map(map) => map.row(results, y),
            Source::Sum(map, smaller) => {
                buffer.clear();
                buffer.extend_from_slice(map.row(results, y));
                let depth = map.depth;
                let smaller = smaller.row(results, y / 2).chunks_exact(depth);
                for (pixels, other) in buffer.chunks_exact_mut(2 * depth).zip(smaller) {
                    for pixel in pixels.chunks_exact_mut(depth) {
                        for (block, other) in pixel.iter_mut().zip(other) {
                            for (value, other) in block.iter_mut().zip(other) {
                                *value += other;
                            }
                        }
                    }
                }
                buffer
            }
        }
    }
}

enum Step {
    Layer(Layer),
    /// Halve the size, by taking the maximum of each group of 2x2 pixels.
    MaxPool,
}

impl Step {
    /// The rows of the input that are needed for some rows of the output.
    fn input_rows(&self, rows: &Range<usize>, height: usize) -> Range<usize> {
        match self {
            Step::Layer(_) => rows.start.saturating_sub(1)..(rows.end + 1).min(height),
            Step::MaxPool => 2 * rows.start..2 * rows.end,
        }
    }

    /// The size of the output for an input of a certain size.
    fn output_size(&self, [width, height, depth]: [usize; 3]) -> [usize; 3] {
        match self {
            Step::Layer(layer) => [width, height, layer.pointwise.len()],
            Step::MaxPool => [width / 2, height / 2, depth],
        }
    }
}

/// A step that computes a row of the output as soon as it has the rows of the input that are needed for it.
struct RunningStep<'a> {
    step: &'a Step,
    /// For layers, the results of the pointwise convolution for the last three rows, as the depthwise one does not need
    /// the others. Each half block of channels has its own part, with a border of one pixel that is always zero.
    combined: [Vec<HalfBlock>; 3],
    output: Vec<Block>,
    depth: usize,
    /// The number of rows of the input that are available for the next row of the output.
    count: usize,
    /// Whether the last row of the output is that of the image, which has a border of zeros below it.
    ends_at_border: bool,
}

impl<'a> RunningStep<'a> {
    fn new(step: &'a Step, input_size: [usize; 3], rows: &Range<usize>) -> Self {
        let [width, height, depth] = step.output_size(input_size);
        let (len, count, ends_at_border) = match step {
            // There is a border of zeros above the first row.
            Step::Layer(layer) => (
                layer.depthwise.len() * (width + 2),
                usize::from(rows.start == 0),
                rows.end == height,
            ),
            Step::MaxPool => (0, 0, false),
        };
        RunningStep {
            step,
            combined: [(); 3].map(|()| vec![[0.0; HALF_LANES]; len]),
            output: vec![[0.0; LANES]; width * depth],
            depth,
            count,
            ends_at_border,
        }
    }

    /// Handle a row of the input, or the border below the last one. Returns whether there is a row of the output.
    fn add(&mut self, row: Option<&[Block]>) -> bool {
        match self.step {
            Step::Layer(layer) => {
                self.combined.rotate_left(1);
                match row {
                    Some(row) => layer.pointwise_row(row, &mut self.combined[2]),
                    None => self.combined[2].fill([0.0; HALF_LANES]),
                }
                self.count = (self.count + 1).min(3);
                self.count == 3
            }
            Step::MaxPool => {
                let row = row.expect("only layers have a border");
                let is_first = self.count == 0;
                for (output, pixels) in self
                    .output
                    .chunks_exact_mut(self.depth)
                    .zip(row.chunks_exact(2 * self.depth))
                {
                    let (left, right) = pixels.split_at(self.depth);
                    for ((output, left), right) in output.iter_mut().zip(left).zip(right) {
                        *output = std::array::from_fn(|lane| {
                            let value = max(left[lane], right[lane]);
                            if is_first {
                                value
                            } else {
                                max(output[lane], value)
                            }
                        });
                    }
                }
                self.count = (self.count + 1) % 2;
                self.count == 0
            }
        }
    }
}

/// Let the first of some steps handle a row, and the others the results of that. The last step writes to `output`.
fn add_row<'a>(
    steps: &mut [RunningStep],
    row: Option<&[Block]>,
    output: &mut impl Iterator<Item = &'a mut [Block]>,
) {
    let Some((step, next_steps)) = steps.split_first_mut() else {
        return;
    };
    if !step.add(row) {
        return;
    }
    if next_steps.is_empty() {
        let output = output.next().expect("there are no more rows than needed");
        match &step.step {
            Step::Layer(layer) => layer.depthwise_row(&step.combined, output),
            Step::MaxPool => output.copy_from_slice(&step.output),
        }
    } else {
        if let Step::Layer(layer) = step.step {
            layer.depthwise_row(&step.combined, &mut step.output);
        }
        add_row(next_steps, Some(&step.output), output);
    }
}

/// Add tasks that each apply some steps to some rows. Only the results of the last step are stored. The rows of the
/// others are used right away, which needs far less memory. `finish` gets the results, with the index of the first row.
fn add_tasks<'a>(
    tasks: &mut Tasks<'a, TaskResult>,
    source: Source<'a>,
    steps: &'a [Step],
    finish: impl Fn(Vec<Block>, usize) -> TaskResult + Copy + Send + 'a,
) -> FeatureMap {
    let mut sizes = vec![source.size()];
    for step in steps {
        sizes.push(step.output_size(sizes[sizes.len() - 1]));
    }
    let [width, height, depth] = sizes[steps.len()];
    // The rows of the source that are needed for some rows of the output
    let source_rows = |rows| {
        let steps = steps.iter().zip(&sizes).rev();
        steps.fold(rows, |rows, (step, size)| step.input_rows(&rows, size[1]))
    };
    let rows = source
        .rows()
        .divide_output(height, tasks.next_index(), |rows| {
            source.input_rows(source_rows(rows))
        });
    let stride = width * depth;
    for band in rows.bands() {
        let band_rows = band[0].start..band[band.len() - 1].end;
        let mut next_source_row = source_rows(band_rows.clone()).start;

        // For each step, the size of the input and the rows of the output
        let mut plan = Vec::new();
        let mut step_rows = band_rows.clone();
        for (step, size) in steps.iter().zip(&sizes).rev() {
            let input_rows = step.input_rows(&step_rows, size[1]);
            plan.push((step, *size, step_rows));
            step_rows = input_rows;
        }
        // The tasks of the band use these one after the other.
        let running = Arc::new(LazyLock::new(move || {
            let steps = plan.iter().rev();
            let steps = steps.map(|(step, size, rows)| RunningStep::new(step, *size, rows));
            Mutex::new(steps.collect::<Vec<_>>())
        }));

        let mut previous = None;
        for output_rows in band {
            let rows = next_source_row..source_rows(output_rows.clone()).end;
            next_source_row = rows.end;
            let inputs = source.tasks(rows.clone());
            let source = source.clone();
            let running = Arc::clone(&running);
            let is_last = output_rows.end == band_rows.end;
            let index = tasks.next_index();
            tasks.add(previous, inputs, move |results| {
                let mut running = running.lock().unwrap();
                let mut data = vec![[0.0; LANES]; stride * output_rows.len()];
                let mut output = data.chunks_exact_mut(stride);
                let mut buffer = Vec::new();
                for y in rows {
                    let row = source.row(results, y, &mut buffer);
                    add_row(&mut running, Some(row), &mut output);
                }
                if is_last {
                    for i in 0..running.len() {
                        if running[i].ends_at_border {
                            add_row(&mut running[i..], None, &mut output);
                        }
                    }
                }
                finish(data, output_rows.start)
            });
            previous = Some(index);
        }
    }
    FeatureMap { rows, width, depth }
}

pub struct Network {
    first: ImageConvolution,
    /// The numbers are the strides of the outputs: the distance in the image between adjacent pixels.
    backbone_4: Vec<Step>,
    /// These are two groups of steps, as adjacent bands would compute more of the same rows if they did all of them at
    /// once.
    backbone_8: [Vec<Step>; 2],
    backbone_16: Vec<Step>,
    backbone_32: Vec<Step>,
    neck_32: Vec<Step>,
    neck_16: Vec<Step>,
    neck_and_head_8: Vec<Step>,
    head_16: Vec<Step>,
    head_32: Vec<Step>,
}

impl Network {
    pub fn new() -> Self {
        let mut reader = WeightReader(WEIGHTS.as_chunks().0.iter());
        let first = ImageConvolution::read(&mut reader);
        let mut layer =
            |inputs, outputs| Step::Layer(Layer::read(&mut reader, inputs, outputs, 0.0));
        let backbone_4 = vec![layer(16, 16), Step::MaxPool];
        let backbone_8 = [
            vec![
                layer(16, 16),
                layer(16, 64),
                layer(64, 64),
                layer(64, 64),
                Step::MaxPool,
            ],
            vec![layer(64, 64), layer(64, 64)],
        ];
        let backbone_16 = vec![Step::MaxPool, layer(64, 64), layer(64, 64)];
        let backbone_32 = vec![Step::MaxPool, layer(64, 64), layer(64, 64)];
        let neck_32 = vec![layer(64, 64)];
        let neck_16 = vec![layer(64, 64)];
        let mut neck_and_head_8 = vec![layer(64, 64), layer(64, 64)];
        let mut head_16 = vec![layer(64, 64)];
        let mut head_32 = vec![layer(64, 64)];
        for steps in [&mut neck_and_head_8, &mut head_16, &mut head_32] {
            let last = Layer::read(&mut reader, 64, LANES, f32::NEG_INFINITY);
            steps.push(Step::Layer(last));
        }
        assert!(reader.0.next().is_none(), "the model has unused weights");
        Network {
            first,
            backbone_4,
            backbone_8,
            backbone_16,
            backbone_32,
            neck_32,
            neck_16,
            neck_and_head_8,
            head_16,
            head_32,
        }
    }

    /// Add tasks that apply the network to an image. `find_faces` handles the output.
    pub fn add_tasks<'a>(
        &'a self,
        tasks: &mut Tasks<'a, TaskResult>,
        image: Image<'a>,
        find_faces: impl Fn(NetworkOutput) -> Vec<FaceInfo> + Copy + Send + 'a,
    ) {
        let mut add =
            |source, steps| add_tasks(tasks, source, steps, |data, _| TaskResult::Features(data));
        let stride_4 = add(Source::Image(&self.first, image), &self.backbone_4);
        let stride_8 = add(Source::Map(stride_4), &self.backbone_8[0]);
        let stride_8 = add(Source::Map(stride_8), &self.backbone_8[1]);
        let stride_16 = add(Source::Map(stride_8.clone()), &self.backbone_16);
        let stride_32 = add(Source::Map(stride_16.clone()), &self.backbone_32);
        let stride_32 = add(Source::Map(stride_32), &self.neck_32);
        let stride_16 = add(Source::Sum(stride_16, stride_32.clone()), &self.neck_16);

        let stride_8 = Source::Sum(stride_8, stride_16.clone());
        for (source, steps, stride) in [
            (stride_8, &self.neck_and_head_8, 8),
            (Source::Map(stride_16), &self.head_16, 16),
            (Source::Map(stride_32), &self.head_32, 32),
        ] {
            let width = source.size()[0];
            add_tasks(tasks, source, steps, move |data, first_row| {
                TaskResult::Faces(find_faces(NetworkOutput {
                    data,
                    width,
                    first_row,
                    stride,
                }))
            });
        }
    }
}
