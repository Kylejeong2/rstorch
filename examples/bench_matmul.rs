//! Time resident f32 matrix products. The optional directory is for the
//! full-output comparison in scripts/compare_matmul.py.
use rstorch::{Device, Tensor};
use serde_json::json;
use std::{fs::File, hint::black_box, io::Write, path::PathBuf, time::Instant};

fn matrix(rows: usize, cols: usize, device: Device) -> Result<Tensor, String> {
    let values = (0..rows * cols)
        .map(|i| ((i % 37) as f32 - 18.) / 37.)
        .collect();
    Tensor::from_vec(values, &[rows, cols])?.to(device)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let device: Device = args.next().ok_or("expected cpu, metal or cuda")?.parse()?;
    device.check()?;
    let directory = args.next().map(PathBuf::from);
    for (m, k, n, iterations) in [
        (16, 16, 16, 100),
        (64, 784, 128, 100),
        (256, 256, 256, 100),
        (512, 512, 512, 50),
        (1024, 1024, 1024, 10),
        (512, 1024, 2048, 10),
        (512, 4096, 2048, 5),
    ] {
        let iterations = if device == Device::Cpu && m == 16 {
            10_000
        } else {
            iterations
        };
        let a = matrix(m, k, device)?;
        let b = matrix(k, n, device)?;
        let run = || {
            for _ in 0..iterations {
                black_box(a.matmul(&b));
            }
            device.synchronize()
        };
        run()?;
        let mut samples = [0.; 7];
        for us in &mut samples {
            let start = Instant::now();
            run()?;
            *us = start.elapsed().as_secs_f64() * 1e6 / f64::from(iterations);
        }
        samples.sort_by(f64::total_cmp);
        if let Some(dir) = &directory {
            let values = a.matmul(&b).to_vec();
            let bytes: Vec<_> = values.into_iter().flat_map(f32::to_ne_bytes).collect();
            File::create_new(dir.join(format!("{m}x{k}x{n}.f32")))?.write_all(&bytes)?;
        }
        println!(
            "{}",
            json!({
                "device":device.name(), "shape":[m,k,n], "iterations": iterations, "median_us": samples[3]
            })
        );
    }
    Ok(())
}
