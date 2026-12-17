//! Reproducible wall-clock comparisons on the public API shared with c0958b9.
use rstorch::Tensor;
use std::{hint::black_box, time::Instant};

fn measure<T>(name: &str, iterations: u32, f: impl Fn() -> T) {
    let warmup = Instant::now();
    black_box(f());
    // Give cheap handle operations enough repetitions to exceed timer resolution.
    let iterations = if warmup.elapsed().as_micros() < 10 {
        iterations.max(10_000)
    } else {
        iterations
    };
    let mut samples = [0f64; 7];
    for sample in &mut samples {
        let start = Instant::now();
        for _ in 0..iterations {
            black_box(f());
        }
        *sample = start.elapsed().as_secs_f64() * 1e6 / iterations as f64;
    }
    samples.sort_by(f64::total_cmp);
    println!("{name:26} {:11.3} us", samples[3]);
}

fn matrix(m: usize, n: usize) -> Tensor {
    Tensor::from_vec((0..m * n).map(x_value).collect(), &[m, n]).unwrap()
}

fn main() {
    // Keep the total allocations bounded: the old C++ backend leaks output buffers.
    let a = matrix(1024, 1024);
    let b = matrix(1024, 1024);
    measure("clone 1024x1024", 3, || a.clone());
    measure("add 1024x1024", 2, || a.add(&b));
    measure("relu 1024x1024", 2, || a.relu());
    measure("sum 1024x1024", 10, || a.sum(-1, false));
    measure("transpose 1024x1024", 2, || a.transpose());
    measure("transpose + to_vec", 2, || a.transpose().to_vec());
    let large = std::env::var_os("RSTORCH_LARGE_BENCH").is_some();
    for (m, k, n, iterations) in [
        (16, 16, 16, 1000),
        (64, 784, 128, 5),
        (256, 256, 256, 2),
        (512, 512, 512, 1),
        (1024, 1024, 1024, 1),
        (512, 1024, 2048, 1),
        (512, 4096, 2048, 1),
    ] {
        if k > 1024 && !large {
            continue;
        }
        let x = matrix(m, k);
        let w = matrix(k, n);
        let y = x.matmul(&w);
        let values = y.to_vec();
        for (r, c) in [(0, 0), (m / 2, n / 2), (m - 1, n - 1)] {
            let expected: f64 = (0..k)
                .map(|i| x_value(r * k + i) as f64 * x_value(i * n + c) as f64)
                .sum();
            assert!((values[r * n + c] as f64 - expected).abs() < 1e-3 + expected.abs() * 1e-4);
        }
        measure(&format!("matmul {m}x{k}x{n}"), iterations, || x.matmul(&w));
    }
}
fn x_value(i: usize) -> f32 {
    ((i % 37) as f32 - 18.) / 37.
}
