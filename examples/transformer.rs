//! Fit one word character by character with a small causal decoder.
//! Run with `cargo run --release --example transformer`.
mod common;
use rstorch::prelude::*;

const WIDTH: usize = 16;
const VOCAB: &[u8] = b"abrcd";
const CONTEXT: usize = 11;

fn main() -> Result<(), String> {
    let device = common::device()?;
    manual_seed(42);
    let mut tokens = nn::Embedding::new(VOCAB.len(), WIDTH);
    let mut positions = nn::Embedding::new(CONTEXT, WIDTH);
    let mut attention = nn::MultiheadAttention::new(WIDTH, 4).causal(true);
    let mut head = nn::Sequential::new()
        .add(nn::LayerNorm::new(WIDTH))
        .add(nn::Linear::new(WIDTH, VOCAB.len(), true));

    tokens.to(device)?;
    positions.to(device)?;
    attention.to(device)?;
    head.to(device)?;
    let mut parameters = tokens.parameters();
    parameters.extend(positions.parameters());
    parameters.extend(attention.parameters());
    parameters.extend(head.parameters());
    let mut optimizer = optim::AdamW::new(parameters, 0.02);
    let forward = |input: &[usize]| -> Result<Tensor, String> {
        let x = tokens.lookup(input)? + positions.apply(&Tensor::arange(input.len()))?;
        head.apply(&(&x + attention.apply(&x)?))
    };

    // Offset each target by one. The causal mask prevents reading future tokens.
    let sequence: Vec<_> = b"abracadabraa"
        .iter()
        .map(|c| VOCAB.iter().position(|v| v == c).unwrap())
        .collect();
    let targets = Tensor::from_vec(
        sequence[1..].iter().map(|&i| i as f32).collect(),
        &[CONTEXT],
    )?
    .to(device)?;
    for step in 0..80 {
        let logits = forward(&sequence[..CONTEXT])?;
        let loss = nn::functional::cross_entropy_loss(&logits, &targets);
        optimizer.zero_grad();
        loss.backward();
        optimizer.clip_grad_norm(1.);
        optimizer.step();
        if step % 20 == 0 {
            println!("step {step:2}  cross entropy {:.5}", loss.item());
        }
    }

    no_grad(|| -> Result<(), String> {
        let mut ids = vec![sequence[0]];
        while ids.len() < CONTEXT {
            let logits = forward(&ids)?;
            ids.push(logits.narrow(0, ids.len() - 1, 1).argmax(-1)[0]);
        }
        let text: String = ids.iter().map(|&id| VOCAB[id] as char).collect();
        println!("generated from 'a'  {text}");
        Ok(())
    })
}
