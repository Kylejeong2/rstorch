use rstorch::{
    amp::{autocast, GradScaler, Precision},
    device::readback_bytes,
    distributed::{run_on_devices, Backend, ProcessGroup},
    nn::{functional::mse_loss, DistributedDataParallel, Linear, Module, Parameter},
    optim::{Optimizer, SGD},
    Device, Tensor,
};
use std::time::Duration;

const TIMEOUT: Duration = Duration::from_secs(30);

#[test]
fn validate_devices_and_transport() {
    for i in [0, 1, 10] {
        let name = format!("cuda:{i}");
        assert_eq!(name.parse::<Device>().unwrap(), Device::cuda(i));
        assert_eq!(Device::cuda(i).to_string(), name);
    }
    for name in ["cuda:", "cuda:-1", "cuda:+0", "cuda: 1", "cuda:0:1"] {
        assert!(name.parse::<Device>().is_err());
    }
    assert!(ProcessGroup::for_devices(&[Device::Cpu], Backend::Nccl, TIMEOUT).is_err());
    assert!(ProcessGroup::for_devices(&[Device::Metal; 2], Backend::Host, TIMEOUT).is_err());
    assert!(ProcessGroup::for_devices(&[Device::Cuda; 2], Backend::Nccl, TIMEOUT).is_err());
    assert!(Device::cuda(usize::MAX).check().is_err());
    if let Ok(count) = Device::cuda_count() {
        assert!(!Device::cuda(count).is_available());
    }
}

#[test]
fn failed_workers_wake_peers() {
    let result = run_on_devices(&[Device::Cpu; 2], Backend::Host, TIMEOUT, |_, mut group| {
        if group.rank() == 1 {
            return Err("lost worker".to_owned());
        }
        group.all_reduce_sum(&Tensor::scalar(1.))
    });
    assert_eq!(result, Err("lost worker".into()));
}

fn layer(weight: f32) -> Linear {
    let model = Linear::new(1, 1, true);
    model.weight.data().set_data(vec![weight]).unwrap();
    model
        .bias
        .as_ref()
        .unwrap()
        .data()
        .set_data(vec![0.])
        .unwrap();
    model
}

fn training(devices: &[Device], backend: Backend) -> Result<(), String> {
    let result = run_on_devices(devices, backend, TIMEOUT, |device, mut group| {
        let rank = group.rank();
        let value = Tensor::of_slice(&[rank as f32, 2.]).to(device)?;
        let before = readback_bytes();
        group.broadcast(&value, 1)?;
        group.all_reduce_sum(&value)?;
        if backend == Backend::Nccl {
            assert_eq!(readback_bytes(), before);
        }
        assert_eq!(value.to_vec(), [2., 4.]);
        group.all_reduce_mean(&Tensor::zeros(&[0])?.to(device)?)?;
        let mut model =
            DistributedDataParallel::with_group(Box::new(layer(1. + rank as f32)), group)?;
        assert!(model
            .parameters()
            .iter()
            .all(|p| p.data().device_type() == device));
        assert_eq!(model.parameters()[0].data().item(), 1.);
        let mut opt = SGD::new(model.parameters(), 0.01, 0.);
        let mut scaler = GradScaler::new(128., 4)?;
        let batch: &[f32] = if rank == 0 { &[1.] } else { &[2., 4.] };
        let x = Tensor::of_slice(batch)
            .reshape(&[batch.len(), 1])
            .to(device)?;
        let target = x.scalar_mul(2.);
        let loss = autocast(Precision::F16, || {
            model.apply(&x).map(|y| mse_loss(&y, &target))
        })?;
        scaler.scale(&loss).backward();
        let before = readback_bytes();
        model.sync_gradients_weighted(batch.len())?;
        if backend == Backend::Nccl {
            assert_eq!(readback_bytes(), before);
        }
        assert!(scaler.step(&mut opt));
        let trained = model.state_dict();

        // One rank overflows. Both ranks must skip the update.
        opt.zero_grad();
        let factor = if rank == 0 { 1. } else { f32::INFINITY };
        scaler
            .scale(&model.apply(&x)?.sum_all().scalar_mul(factor))
            .backward();
        model.sync_gradients()?;
        assert!(!scaler.step(&mut opt));
        assert_eq!(scaler.get_scale(), 64.);
        assert_eq!(model.state_dict(), trained);
        Ok(trained)
    })?;
    assert_eq!(result[0], result[1]);
    let reference = layer(1.);
    let mut opt = SGD::new(reference.parameters(), 0.01, 0.);
    let combined = Tensor::of_slice(&[1., 2., 4.]).reshape(&[3, 1]);
    mse_loss(&reference.apply(&combined)?, &combined.scalar_mul(2.)).backward();
    opt.step();
    for (key, expected) in reference.state_dict() {
        assert!((expected[0] - result[0][&key][0]).abs() < 1e-6);
    }
    Ok(())
}

#[test]
fn cpu_workers_match_combined_batch() -> Result<(), String> {
    training(&[Device::Cpu; 2], Backend::Host)
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
#[ignore = "requires a Metal GPU"]
fn metal_and_cpu_workers() -> Result<(), String> {
    training(&[Device::Cpu, Device::Metal], Backend::Host)
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires two NVIDIA GPUs"]
fn two_cuda_workers() -> Result<(), String> {
    training(&[Device::Cuda, Device::cuda(1)], Backend::Host)
}

#[cfg(feature = "nccl")]
#[test]
#[ignore = "requires two NVIDIA GPUs and NCCL"]
fn nccl_workers() -> Result<(), String> {
    training(&[Device::cuda(1), Device::Cuda], Backend::Nccl)
}

#[test]
fn rank_zero_buffers_can_be_refreshed_before_evaluation() -> Result<(), String> {
    let stats = run_on_devices(&[Device::Cpu; 2], Backend::Host, TIMEOUT, |_, group| {
        let rank = group.rank();
        let layer = rstorch::nn::BatchNorm1d::new(1);
        let mut model = DistributedDataParallel::with_group(Box::new(layer), group)?;
        model.apply(&Tensor::full(&[2, 1], rank as f32 + 1.))?;
        model.broadcast_buffers()?;
        Ok(model
            .named_buffers()
            .into_iter()
            .map(|(_, b)| b.to_vec())
            .collect::<Vec<_>>())
    })?;
    assert!(!stats[0].is_empty());
    assert_eq!(stats[0], stats[1]);
    Ok(())
}
