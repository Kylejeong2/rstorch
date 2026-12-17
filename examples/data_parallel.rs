//! Train one replica per device with mixed-precision projections.
//! cargo run --release --features nccl --example data_parallel -- nccl cuda:0 cuda:1
use rstorch::{
    amp::{autocast, GradScaler, Precision},
    distributed::{run_on_devices, Backend},
    nn::{functional::mse_loss, DistributedDataParallel, Linear, Module},
    optim::{Optimizer, SGD},
    Device, Tensor,
};
use std::time::Duration;

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let backend = match args.next().as_deref() {
        Some("nccl") => Backend::Nccl,
        Some("host") | None => Backend::Host,
        _ => return Err("expected host or nccl followed by device names".into()),
    };
    let mut devices = args
        .map(|s| s.parse::<Device>())
        .collect::<Result<Vec<_>, _>>()?;
    if devices.is_empty() {
        devices = match backend {
            Backend::Host => vec![Device::Cpu; 2],
            Backend::Nccl => (0..Device::cuda_count()?).map(Device::cuda).collect(),
        };
    }
    if devices.len() < 2 {
        return Err("select at least two workers".into());
    }
    let results = run_on_devices(
        &devices,
        backend,
        Duration::from_secs(60),
        |device, group| {
            device.check_precision(Precision::F16)?;
            let rank = group.rank();
            rstorch::manual_seed(42 + rank as u64);
            let layer = Linear::new(1, 1, true);
            let mut model = DistributedDataParallel::with_group(Box::new(layer), group)?;
            let mut optimizer = SGD::new(model.parameters(), 0.1, 0.);
            let mut scaler = GradScaler::new(128., 100)?;
            // Shard 257 samples round-robin. Weight each mean by its shard size.
            let shard: Vec<_> = (rank..257)
                .step_by(devices.len())
                .map(|i| i as f32 / 128. - 1.)
                .collect();
            let x = Tensor::of_slice(&shard)
                .reshape(&[shard.len(), 1])
                .to(device)?;
            let y = x.scalar_mul(3.) + 0.5;
            for _ in 0..100 {
                optimizer.zero_grad();
                let output = autocast(Precision::F16, || model.apply(&x))?;
                scaler.scale(&mse_loss(&output, &y)).backward();
                model.sync_gradients_weighted(shard.len())?;
                scaler.step(&mut optimizer);
            }
            let params = model.parameters();
            Ok((params[0].data().item(), params[1].data().item()))
        },
    )?;
    for (i, (weight, bias)) in results.into_iter().enumerate() {
        println!("rank {i} ({})  y = {weight:.5} x + {bias:.5}", devices[i]);
        if (weight - 3.).abs() > 0.01
            || (bias - 0.5).abs() > 0.01
            || !weight.is_finite()
            || !bias.is_finite()
        {
            return Err(format!("rank {i} failed to converge"));
        }
    }
    Ok(())
}
