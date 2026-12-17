//! Run with `cargo run --release --example train`. No dataset download required.
mod common;
use rstorch::prelude::*;

fn main() -> Result<(), String> {
    let device = common::device()?;
    manual_seed(42);
    let x = Tensor::randn(&[128, 2]);
    let coefficients = Tensor::of_slice(&[2.0, -3.0]).reshape(&[2, 1]);
    let y = x.matmul(&coefficients).scalar_add(0.5);

    let (x, y) = (x.to(device)?, y.to(device)?);
    let mut model = nn::Linear::new(2, 1, true);
    model.to(device)?;
    let mut optimizer = optim::Adam::new(model.parameters(), 0.1);
    let mut schedule = optim::StepLR::new(100, 0.5);
    for epoch in 0..200 {
        optimizer.zero_grad();
        // Drop the graph before the update so its saved weights can be reused.
        let mse = {
            let prediction = model.apply(&x)?;
            let loss = nn::functional::mse_loss(&prediction, &y);
            loss.backward();
            loss.item()
        };
        optimizer.step();
        schedule.step(&mut optimizer);
        if epoch % 25 == 0 {
            println!("epoch {epoch:3}  mse {mse:.6}");
        }
    }

    let test = Tensor::of_slice(&[4.0, 1.0]).to(device)?;
    let prediction = no_grad(|| model.apply(&test))?;
    println!(
        "prediction for [4, 1] = {:.4} (expected 5.5)",
        prediction.item()
    );
    Ok(())
}
