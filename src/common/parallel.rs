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

#[cfg(feature = "rayon")]
use rayon::prelude::*;

/// Apply a function to all items, in parallel if the `rayon` feature is enabled.
/// The results are in the same order as the items.
///
/// Each thread has its own state, which it can reuse for multiple items. `min_len` is the number of items that is worth
/// involving another thread for.
#[cfg(feature = "rayon")]
pub fn map_with<T: Sync, S, R: Send>(
    items: &[T],
    min_len: usize,
    state: impl Fn() -> S + Send + Sync,
    f: impl Fn(&mut S, &T) -> R + Send + Sync,
) -> Vec<R> {
    items
        .par_iter()
        .with_min_len(min_len)
        .map_init(state, f)
        .collect()
}

#[cfg(not(feature = "rayon"))]
pub fn map_with<T, S, R>(
    items: &[T],
    _min_len: usize,
    state: impl Fn() -> S,
    f: impl Fn(&mut S, &T) -> R,
) -> Vec<R> {
    let mut state = state();
    items.iter().map(|item| f(&mut state, item)).collect()
}
