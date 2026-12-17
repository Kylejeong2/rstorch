//! Time a complete CPU training step on one fixed, synthetic mini-batch.
//! An optional output path saves the initial model for scripts/torch_bench.py.
use rstorch::prelude::*;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    manual_seed(42);
    let model = nn::Sequential::new()
        .add(nn::Linear::new(784, 128, true))
        .add(nn::ReLU::new())
        .add(nn::Linear::new(128, 10, true));
    let checkpoint = std::env::args().nth(1);
    if let Some(path) = &checkpoint {
        model.save(path)?;
    }
    let x = Tensor::from_vec(
        (0..128 * 784u64)
            .map(|i| (i * i % 65537) as f32 / 32768. - 1.)
            .collect(),
        &[128, 784],
    )?;
    let y = Tensor::from_vec((0..128).map(|i| (i % 10) as f32).collect(), &[128])?;
    let mut optimizer = optim::Adam::new(model.parameters(), 0.001);
    let mut step = || {
        optimizer.zero_grad();
        let value = {
            let logits = model.apply(&x)?;
            let loss = nn::functional::cross_entropy_loss(&logits, &y);
            loss.backward();
            loss.item()
        };
        optimizer.step();
        Ok::<_, String>(value)
    };

    let first = step()?;
    let mut last = first;
    let mut samples = [0.; 7];
    for sample in &mut samples {
        let start = Instant::now();
        for _ in 0..20 {
            last = step()?;
        }
        *sample = start.elapsed().as_secs_f64() * 1e6 / 20.;
    }
    samples.sort_by(f64::total_cmp);
    assert!(last.is_finite() && last < first);
    if checkpoint.is_some() {
        println!(
            "{}",
            serde_json::json!({
                "step_us": samples[3], "initial_loss": first, "last_loss": last,
            })
        );
    } else {
        println!(
            "Adam step {:.3} us, loss {first:.8} -> {last:.8}",
            samples[3]
        );
    }
    Ok(())
}
