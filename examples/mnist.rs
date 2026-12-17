//! Run with --features download once to populate the local dataset cache.
mod common;
use rstorch::{prelude::*, torchvision::datasets::MNIST, utils::data::TensorDataset};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let device = common::device()?;
    manual_seed(42);
    let root = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "target/data".into());
    let (train, test) = MNIST::splits(&root)?;
    let (x, y) = train.tensors()?;
    let train = TensorDataset::new(&[&x, &y])?;
    let (x, y) = test.tensors()?;
    let test = TensorDataset::new(&[&x, &y])?;
    let mut model = nn::Sequential::new()
        .add(nn::Flatten::new())
        .add(nn::Linear::new(784, 128, true))
        .add(nn::ReLU::new())
        .add(nn::Linear::new(128, 10, true));
    model.to(device)?;
    let mut optimizer = optim::Adam::new(model.parameters(), 0.001);
    for epoch in 1..=3 {
        model.train();
        let start = Instant::now();
        let mut loss = 0.;
        for batch in train.batches(128, Some(epoch), false) {
            optimizer.zero_grad();
            {
                let logits = model.apply(&batch[0].to(device)?)?;
                let ce = nn::functional::cross_entropy_loss(&logits, &batch[1].to(device)?);
                ce.backward();
                loss += ce.item() * batch[1].numel as f32;
            }
            optimizer.step();
        }
        device.synchronize()?;
        let elapsed = start.elapsed();
        model.eval();
        let mut correct = 0;
        for batch in test.batches(256, None, false) {
            let ids = no_grad(|| model.apply(&batch[0].to(device)?))?.argmax(1);
            correct += ids
                .iter()
                .zip(batch[1].data().iter())
                .filter(|(i, y)| **i == **y as usize)
                .count();
        }
        println!(
            "epoch {epoch}   loss {:.4}   training {:.2?}   test {correct}/{} ({:.2}%)",
            loss / train.len() as f32,
            elapsed,
            test.len(),
            100. * correct as f32 / test.len() as f32
        );
    }
    Ok(())
}
