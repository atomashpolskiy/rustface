//! Compares a pointwise convolution of 64 to 64 channels for 2 pixels, with floats and with pairs of 16-bit integers.
//! The numbers of channels that are not skipped are those that were measured: 70% of them, or 90% of the pairs.
use std::hint::black_box;
use std::time::Instant;

const N: usize = 2;

#[inline(never)]
fn float(input: &[[f32; 64]; N], weights: &[Vec<[f32; 16]>], channels: &[u8], output: &mut [[f32; 16]]) {
    for (weights, output) in weights.iter().zip(output.as_chunks_mut::<N>().0) {
        let weights: &[[f32; 16]; 64] = weights.as_array().unwrap();
        let mut sums = [[0.5f32; 16]; N];
        for &c in channels {
            let c = c as usize % 64;
            for (sum, pixel) in sums.iter_mut().zip(input) {
                let (x, w) = (pixel[c], &weights[c]);
                *sum = std::array::from_fn(|i| if cfg!(target_feature = "fma") { x.mul_add(w[i], sum[i]) } else { x * w[i] + sum[i] });
            }
        }
        *output = sums;
    }
}

/// Several ways to write the same thing, as the compiler may not recognize that there is an instruction for it.
#[inline(always)]
fn add<const L: usize, const F: usize>(sum: &mut [i32; L], a: i16, b: i16, w: &[[i16; 2]; L]) {
    let mul = |x: i16, y: i16| i32::from(x) * i32::from(y);
    match F {
        0 => *sum = std::array::from_fn(|i| sum[i].wrapping_add(mul(a, w[i][0]).wrapping_add(mul(b, w[i][1])))),
        1 => {
            let products: [[i32; 2]; L] = std::array::from_fn(|i| [mul(a, w[i][0]), mul(b, w[i][1])]);
            *sum = std::array::from_fn(|i| sum[i].wrapping_add(products[i][0].wrapping_add(products[i][1])));
        }
        2 => {
            for (sum, w) in sum.iter_mut().zip(w) {
                *sum = sum.wrapping_add(mul(a, w[0]).wrapping_add(mul(b, w[1])));
            }
        }
        3 => {
            let first: [i16; L] = std::array::from_fn(|i| w[i][0]);
            let second: [i16; L] = std::array::from_fn(|i| w[i][1]);
            let first: [i32; L] = std::array::from_fn(|i| mul(a, first[i]));
            let second: [i32; L] = std::array::from_fn(|i| mul(b, second[i]));
            let both: [i32; L] = std::array::from_fn(|i| first[i].wrapping_add(second[i]));
            *sum = std::array::from_fn(|i| sum[i].wrapping_add(both[i]));
        }
        _ => unreachable!(),
    }
}

/// `L` outputs at once
#[inline(never)]
fn int<const L: usize, const F: usize>(input: &[[[i16; 2]; 32]; N], weights: &[Vec<[[i16; 2]; L]>], pairs: &[u8], output: &mut [[f32; L]]) {
    for (weights, output) in weights.iter().zip(output.as_chunks_mut::<N>().0) {
        let weights: &[[[i16; 2]; L]; 32] = weights.as_array().unwrap();
        let mut sums = [[1i32; L]; N];
        for &c in pairs {
            let c = c as usize % 32;
            for (sum, pixel) in sums.iter_mut().zip(input) {
                let ([a, b], w) = (pixel[c], &weights[c]);
                add::<L, F>(sum, a, b, w);
            }
        }
        for (output, sum) in output.iter_mut().zip(&sums) {
            *output = std::array::from_fn(|i| sum[i] as f32 * 0.001);
        }
    }
}

fn time(name: &str, mut f: impl FnMut()) {
    let mut best = f64::MAX;
    for _ in 0..60 {
        let t = Instant::now();
        for _ in 0..2000 { f(); }
        best = best.min(t.elapsed().as_secs_f64() * 1e9 / 2000.0 / N as f64);
    }
    println!("kernel {name}: {best:.1} ns per pixel");
}

fn main() {
    let singles: Vec<u8> = (0..64).filter(|c| c * 45 / 64 != (c + 1) * 45 / 64).collect();
    let pairs: Vec<u8> = (0..32).filter(|c| c * 29 / 32 != (c + 1) * 29 / 32).collect();
    assert_eq!((singles.len(), pairs.len()), (45, 29));
    let input = [[0.7f32; 64]; N];
    let weights = vec![vec![[0.3f32; 16]; 64]; 4];
    let mut output = vec![[0f32; 16]; 4 * N];
    time("float", || float(black_box(&input), black_box(&weights), black_box(&singles), black_box(&mut output)));
    let input = [[[70i16, 71]; 32]; N];
    let weights = vec![vec![[[30i16, -20]; 16]; 32]; 4];
    time("int16x16 form 0", || int::<16, 0>(black_box(&input), black_box(&weights), black_box(&pairs), black_box(&mut output)));
    time("int16x16 form 1", || int::<16, 1>(black_box(&input), black_box(&weights), black_box(&pairs), black_box(&mut output)));
    time("int16x16 form 2", || int::<16, 2>(black_box(&input), black_box(&weights), black_box(&pairs), black_box(&mut output)));
    time("int16x16 form 3", || int::<16, 3>(black_box(&input), black_box(&weights), black_box(&pairs), black_box(&mut output)));
    let weights = vec![vec![[[30i16, -20]; 8]; 32]; 8];
    let mut output = vec![[0f32; 8]; 8 * N];
    time("int16x8 form 0", || int::<8, 0>(black_box(&input), black_box(&weights), black_box(&pairs), black_box(&mut output)));
    time("int16x8 form 1", || int::<8, 1>(black_box(&input), black_box(&weights), black_box(&pairs), black_box(&mut output)));
    time("int16x8 form 2", || int::<8, 2>(black_box(&input), black_box(&weights), black_box(&pairs), black_box(&mut output)));
    time("int16x8 form 3", || int::<8, 3>(black_box(&input), black_box(&weights), black_box(&pairs), black_box(&mut output)));
    let weights = vec![vec![[[30i16, -20]; 4]; 32]; 16];
    let mut output = vec![[0f32; 4]; 16 * N];
    time("int16x4 form 0", || int::<4, 0>(black_box(&input), black_box(&weights), black_box(&pairs), black_box(&mut output)));
    time("int16x4 form 1", || int::<4, 1>(black_box(&input), black_box(&weights), black_box(&pairs), black_box(&mut output)));
    time("int16x4 form 2", || int::<4, 2>(black_box(&input), black_box(&weights), black_box(&pairs), black_box(&mut output)));
    time("int16x4 form 3", || int::<4, 3>(black_box(&input), black_box(&weights), black_box(&pairs), black_box(&mut output)));
}
