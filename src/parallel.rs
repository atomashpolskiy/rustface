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

/// Call two functions, possibly at the same time.
#[cfg(feature = "rayon")]
pub fn join<A: Send, B: Send>(
    a: impl FnOnce() -> A + Send,
    b: impl FnOnce() -> B + Send,
) -> (A, B) {
    rayon::join(a, b)
}

#[cfg(not(feature = "rayon"))]
pub fn join<A, B>(a: impl FnOnce() -> A, b: impl FnOnce() -> B) -> (A, B) {
    (a(), b())
}

/// The number of chunks to divide work into. This is more than the number of threads, as some may be slower than others.
#[cfg(feature = "rayon")]
pub fn num_chunks() -> usize {
    match rayon::current_num_threads() {
        1 => 1,
        threads => 2 * threads,
    }
}

#[cfg(not(feature = "rayon"))]
pub fn num_chunks() -> usize {
    1
}
