//! Train a small CNN to classify noisy horizontal and vertical lines.
//! Run with `cargo run --release --example vision`.
mod common;
use rstorch::prelude::*;

fn images() -> (Tensor, Tensor) {
    let x = Tensor::randn(&[16, 1, 8, 8]) * 0.1;
    x.update_data(|data| {
        for (i, image) in data.as_chunks_mut::<64>().0.iter_mut().enumerate() {
            let offset = i / 2;
            for j in 0..8 {
                let pixel = if i % 2 == 0 {
                    8 * offset + j
                } else {
                    8 * j + offset
                };
                image[pixel] += 1.;
            }
        }
    });
    let labels = (0..16).map(|i| (i % 2) as f32).collect();
    (x, Tensor::from_vec(labels, &[16]).unwrap())
}

fn main() -> Result<(), String> {
    let device = common::device()?;
    manual_seed(7);
    let mut model = nn::Sequential::new()
        .add(nn::Conv2d::new(1, 8, 3).padding(1))
        .add(nn::BatchNorm2d::new(8))
        .add(nn::ReLU::new())
        .add(nn::MaxPool2d::new(2))
        .add(nn::Flatten::new())
        .add(nn::Linear::new(8 * 4 * 4, 2, true));
    model.to(device)?;
    let mut optimizer = optim::Adam::new(model.parameters(), 0.02);
    for step in 0..40 {
        let (x, labels) = images();
        let logits = model.apply(&x.to(device)?)?;
        let loss = nn::functional::cross_entropy_loss(&logits, &labels.to(device)?);
        optimizer.zero_grad();
        loss.backward();
        optimizer.step();
        if step % 10 == 0 {
            println!("step {step:2}  cross entropy {:.5}", loss.item());
        }
    }

    model.eval();
    let (x, labels) = images();
    let scores = no_grad(|| model.apply(&x.to(device)?))?;
    let correct = scores
        .argmax(-1)
        .into_iter()
        .zip(labels.data().iter().copied())
        .filter(|&(prediction, label)| prediction == label as usize)
        .count();
    println!("{correct}/16 correct on new noisy images");
    Ok(())
}
