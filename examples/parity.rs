//! Rust half of the optional PyTorch comparison in scripts/parity.py.
mod common;
use rstorch::prelude::*;
use serde_json::json;
use std::collections::BTreeMap;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let device = common::device()?;
    let mut args = std::env::args().skip(1);
    let input = args.next().ok_or("expected input checkpoint")?;
    let output = args.next().ok_or("expected output checkpoint")?;
    let mut model = nn::Sequential::new()
        .add(nn::Linear::new(8, 16, true))
        .add(nn::GELU::new())
        .add(nn::LayerNorm::new(16))
        .add(nn::Linear::new(16, 4, true));
    model.load(&input)?;
    model.to(device)?;
    let mut opt = optim::AdamW::new(model.parameters(), 0.003);
    for step in 0..5 {
        opt.zero_grad();
        let x = ((Tensor::arange(96) + step as f32) / 13.)
            .sin()
            .reshape(&[12, 8])
            .to(device)?
            .with_grad();
        let labels = Tensor::from_vec((0..12).map(|i| ((i + step) % 4) as f32).collect(), &[12])?
            .to(device)?;
        let logits = model.apply(&x)?;
        let loss = nn::functional::cross_entropy_loss(&logits, &labels);
        loss.backward();
        let grads: BTreeMap<_, _> = model
            .named_parameters()
            .into_iter()
            .map(|(name, p)| (name, p.data().grad().unwrap().to_vec()))
            .collect();
        println!(
            "{}",
            json!({"logits":logits.to_vec(),"loss":loss.item(),"grad":grads,"input_grad":x.grad().unwrap().to_vec()})
        );
        opt.step();
    }
    model.save(&output)?;
    Ok(())
}
