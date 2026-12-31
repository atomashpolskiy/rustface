/// Call a function for each chunk of `size` items, with its index. The last one may be smaller. `min_chunks` is the
/// number of chunks that is worth involving another thread for.
#[cfg(feature = "rayon")]
pub fn for_each_chunk<T: Send>(
    items: &mut [T],
    size: usize,
    min_chunks: usize,
    f: impl Fn(usize, &mut [T]) + Send + Sync,
) {
    use rayon::prelude::*;

    items
        .par_chunks_mut(size)
        .with_min_len(min_chunks)
        .enumerate()
        .for_each(|(i, chunk)| f(i, chunk));
}

#[cfg(not(feature = "rayon"))]
pub fn for_each_chunk<T>(
    items: &mut [T],
    size: usize,
    _min_chunks: usize,
    f: impl Fn(usize, &mut [T]),
) {
    for (i, chunk) in items.chunks_mut(size).enumerate() {
        f(i, chunk);
    }
}
