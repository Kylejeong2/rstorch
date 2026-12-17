//! Train two independent processes on one machine.
//! cargo run --release --example multi_process
//! cargo run --release --features metal --example multi_process -- metal
//! cargo run --release --features cuda --example multi_process -- cuda
//! cargo run --release --features nccl --example multi_process -- nccl

#[cfg(unix)]
fn main() -> Result<(), String> {
    use rstorch::distributed::LocalRendezvous;
    use std::env;

    let mut args = env::args().skip(1);
    let mode = args.next().unwrap_or_else(|| "cpu".to_owned());
    if mode == "--worker" {
        return train(&args.next().ok_or("missing backend")?);
    }
    let executable = env::current_exe().map_err(|e| e.to_string())?;
    let rendezvous = LocalRendezvous::new()?;
    let launch = |rank| {
        rendezvous
            .command(&executable, rank, 2)
            .args(["--worker", &mode])
            .spawn()
            .map_err(|e| e.to_string())
    };
    let mut first = launch(0)?;
    let mut second = launch(1).inspect_err(|_| {
        let _ = first.kill();
        let _ = first.wait();
    })?;
    let results = [first.wait(), second.wait()];
    for result in results {
        if !result.map_err(|e| e.to_string())?.success() {
            return Err("a training process failed".into());
        }
    }
    Ok(())
}

#[cfg(unix)]
fn train(mode: &str) -> Result<(), String> {
    use rstorch::{
        distributed::{get_rank, Backend, ProcessGroup},
        nn::{functional::mse_loss, DistributedDataParallel, Linear, Module},
        optim::{Optimizer, SGD},
        Device, Tensor,
    };
    use std::time::Duration;

    let rank = get_rank()?;
    let (device, backend) = match mode {
        "cpu" => (Device::Cpu, Backend::Host),
        "metal" => ([Device::Cpu, Device::Metal][rank], Backend::Host),
        "cuda" => (Device::cuda(rank), Backend::Host),
        "nccl" => (Device::cuda(rank), Backend::Nccl),
        _ => return Err("expected cpu, metal, cuda or nccl".into()),
    };
    let group = ProcessGroup::from_env(device, backend, Duration::from_secs(30))?;
    rstorch::manual_seed(17 + rank as u64);
    let layer = Linear::new(1, 1, true);
    let mut model = DistributedDataParallel::with_group(Box::new(layer), group)?;
    let mut optimizer = SGD::new(model.parameters(), 0.2, 0.);
    // Uneven shards use different local means. Weight each by its batch size.
    let batch: &[f32] = if rank == 0 { &[-1., 0.] } else { &[1., 2., 3.] };
    let x = Tensor::of_slice(batch)
        .reshape(&[batch.len(), 1])
        .to(device)?;
    let y = x.scalar_mul(2.) + 1.;
    for _ in 0..50 {
        optimizer.zero_grad();
        mse_loss(&model.apply(&x)?, &y).backward();
        model.sync_gradients_weighted(batch.len())?;
        optimizer.step();
    }
    let parameters = model.parameters();
    let weight = parameters[0].data().item();
    let bias = parameters[1].data().item();
    println!(
        "rank {rank} on {device}, PID {}  y = {weight:.5} x + {bias:.5}",
        std::process::id()
    );
    if !((weight - 2.).abs() < 0.001 && (bias - 1.).abs() < 0.001) {
        return Err(format!("rank {rank} failed to converge"));
    }
    Ok(())
}

#[cfg(not(unix))]
fn main() -> Result<(), String> {
    Err("multi_process requires Unix sockets".into())
}
