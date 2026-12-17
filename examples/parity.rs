//! Rust half of the optional PyTorch comparison in scripts/parity.py.
mod common;
use rstorch::prelude::*;
use rstorch::{
    amp::{autocast, Precision},
    autograd::hessian_vector_product,
    inference::{Session, SessionConfig},
};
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
        let direction = Tensor::arange(x.numel).reshape(x.shape()) / 96.;
        let hvp = hessian_vector_product(&loss, &[&x], &[&direction])?
            .remove(0)
            .ok_or("missing input Hessian")?;
        loss.backward();
        let grads: BTreeMap<_, _> = model
            .named_parameters()
            .into_iter()
            .map(|(name, p)| (name, p.data().grad().unwrap().to_vec()))
            .collect();
        println!(
            "{}",
            json!({"input_hvp":hvp.to_vec(),"logits":logits.to_vec(),"loss":loss.item(),"grad":grads,"input_grad":x.grad().unwrap().to_vec()})
        );
        opt.step();
    }
    model.save(&output)?;
    let mut config = SessionConfig::new(&[8], &[4], 32, 4);
    config.device = device;
    let session = Session::new(model, config)?;
    let request = (Tensor::arange(256) / 128. - 1.).to_vec();
    println!("{}", json!({"scores": session.predict(&request)?}));
    if args.next().as_deref() == Some("--mixed") {
        for precision in [Precision::F16, Precision::BF16] {
            device.check_precision(precision)?;
            let matrix = |m, n| {
                let values = (0..m * n).map(|i| ((i % 37) as f32 - 18.) / 37.).collect();
                Tensor::from_vec(values, &[m, n])?.to(device)
            };
            let x = matrix(19, 33)?.with_grad();
            let w = matrix(17, 33)?.with_grad();
            let g = matrix(19, 17)?;
            let y = autocast(precision, || x.matmul_t(&w));
            y.backward_with_grad(&g);
            let z = Tensor::of_slice(&[-1.1726, 0.1348, 0.7942, 2.0158, 3.71, -4.021])
                .reshape(&[2, 3])
                .to(device)?
                .with_grad();
            let bias = Tensor::of_slice(&[1.391, 0.1728, 1.066])
                .to(device)?
                .with_grad();
            let activated = autocast(precision, || ((&z + &bias).silu() * &bias).gelu());
            activated.sum_all().backward();
            println!(
                "{}",
                json!({
                    "product": y.to_vec(), "dx": x.grad().unwrap().to_vec(), "dw": w.grad().unwrap().to_vec(),
                    "activated": activated.to_vec(), "dz": z.grad().unwrap().to_vec(), "db": bias.grad().unwrap().to_vec()
                })
            );
        }
    }
    Ok(())
}
