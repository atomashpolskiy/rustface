use std::time::Instant;
fn main() {
    let mut v: Vec<(f64, f64, f64)> = (0..3000).map(|_| {
        let t = Instant::now();
        let mut started = 0.0; let mut last = 0f64;
        std::thread::scope(|s| {
            let h: Vec<_> = (0..7).map(|_| s.spawn(|| t.elapsed().as_secs_f64() * 1e6)).collect();
            started = t.elapsed().as_secs_f64() * 1e6;
            for h in h { last = last.max(h.join().unwrap()); }
        });
        (started, last, t.elapsed().as_secs_f64() * 1e6)
    }).collect();
    for (n, f) in [("calls to start 7 threads", 0), ("last thread runs", 1), ("all finished", 2)] {
        let g = |x: &(f64, f64, f64)| [x.0, x.1, x.2][f];
        v.sort_by(|a, b| g(a).total_cmp(&g(b)));
        println!("{n}: median {:.0} us, 90% {:.0} us", g(&v[1500]), g(&v[2700]));
    }
    let t = Instant::now(); for _ in 0..1000 { std::hint::black_box(std::thread::available_parallelism().unwrap()); }
    println!("available_parallelism: {:.2} us", t.elapsed().as_secs_f64() * 1e3);
}
