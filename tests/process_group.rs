#![cfg(unix)]

use rstorch::{
    device::readback_bytes,
    distributed::{get_rank, get_world_size, Backend, LocalRendezvous, ProcessGroup},
    nn::{functional::mse_loss, DistributedDataParallel, Linear, Module, Parameter},
    optim::{Optimizer, SGD},
    Device, Tensor,
};
use std::{
    env,
    time::{Duration, Instant},
};

const TIMEOUT: Duration = Duration::from_secs(20);

fn spawn_workers(case: &str, world_size: usize) {
    let session = LocalRendezvous::new().unwrap();
    let executable = env::current_exe().unwrap();
    // Starting the coordinator last also exercises connection retries.
    let children: Vec<_> = (0..world_size)
        .rev()
        .map(|rank| {
            session
                .command(&executable, rank, world_size)
                .env("RSTORCH_TEST_CASE", case)
                .args(["--exact", "process_worker", "--ignored", "--nocapture"])
                .stdout(std::process::Stdio::null())
                .spawn()
                .unwrap()
        })
        .collect();
    let results: Vec<_> = children
        .into_iter()
        .map(|mut child| child.wait().unwrap())
        .collect();
    assert!(
        results.iter().all(|status| status.success()),
        "{case} {results:?}"
    );
}

#[test]
fn host_processes() {
    spawn_workers("host", 3);
}

#[test]
fn failed_collectives_disconnect_every_rank() {
    for case in ["mismatch", "invalid", "disconnect"] {
        spawn_workers(case, 2);
    }
}

#[test]
fn rendezvous_is_private_and_bounded() {
    use std::os::unix::fs::PermissionsExt;
    let socket;
    {
        let session = LocalRendezvous::new().unwrap();
        socket = session.path().to_owned();
        let dir = socket.parent().unwrap();
        assert_eq!(dir.metadata().unwrap().permissions().mode() & 0o777, 0o700);
        let join = |rank, n, timeout| {
            ProcessGroup::connect(&socket, rank, n, Device::Cpu, Backend::Host, timeout)
        };
        assert!(join(1, 1, TIMEOUT).is_err());
        assert!(join(0, usize::MAX, TIMEOUT).is_err());
        assert!(join(0, 1, Duration::ZERO).is_err());
        for rank in 0..2 {
            let start = Instant::now();
            let err = join(rank, 2, Duration::from_millis(40)).err().unwrap();
            assert!(err.contains("timed out"), "{err}");
            assert!(start.elapsed() < Duration::from_secs(2));
        }
        let mut solo = join(0, 1, TIMEOUT).unwrap();
        solo.barrier().unwrap();
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o750)).unwrap();
        assert!(join(0, 1, TIMEOUT).is_err());
    }
    assert!(!socket.parent().unwrap().exists());
}

#[test]
#[cfg(all(feature = "metal", target_os = "macos"))]
#[ignore = "requires a Metal GPU"]
fn metal_processes() {
    spawn_workers("metal", 2);
}

#[test]
#[cfg(feature = "cuda")]
#[ignore = "requires two NVIDIA GPUs"]
fn cuda_processes() {
    spawn_workers("cuda", 2);
}

#[test]
#[cfg(feature = "nccl")]
#[ignore = "requires two NVIDIA GPUs and NCCL"]
fn nccl_processes() {
    spawn_workers("nccl", 2);
    spawn_workers("same-gpu", 2);
}

#[test]
#[ignore = "subprocess entry point"]
fn process_worker() -> Result<(), String> {
    let Ok(case) = env::var("RSTORCH_TEST_CASE") else {
        return Ok(());
    };
    let rank = get_rank()?;
    let n = get_world_size()?;
    let (device, backend) = match case.as_str() {
        "metal" => ([Device::Cpu, Device::Metal][rank], Backend::Host),
        "cuda" => (Device::cuda(rank), Backend::Host),
        "nccl" => (Device::cuda(1 - rank), Backend::Nccl),
        "same-gpu" => (Device::Cuda, Backend::Nccl),
        _ => (Device::Cpu, Backend::Host),
    };
    let result = ProcessGroup::from_env(device, backend, TIMEOUT);
    if case == "same-gpu" {
        let error = result.err().expect("two ranks sharing a GPU");
        assert!(!error.contains("timed out"), "{error}");
        return Ok(());
    }
    let mut group = result?;
    assert_eq!(
        (group.rank(), group.world_size(), group.device()),
        (rank, n, Some(device))
    );
    if matches!(case.as_str(), "mismatch" | "invalid" | "disconnect") {
        if case == "disconnect" && rank == 1 {
            return Ok(());
        }
        let tensor = Tensor::ones(&[2]);
        let error = match (case.as_str(), rank) {
            ("mismatch", 1) => group.all_reduce_sum(&tensor.reshape(&[1, 2])),
            ("invalid", 1) => group.broadcast(&tensor, n),
            _ => group.all_reduce_sum(&tensor),
        }
        .unwrap_err();
        assert!(!error.contains("timed out"), "{error}");
        assert_eq!(tensor.to_vec(), [1., 1.]);
        assert_eq!(group.barrier(), Err(error));
        return Ok(());
    }
    group.barrier()?;
    let input = Tensor::of_slice(&[rank as f32, 0.5]).to(device)?;
    let before = readback_bytes();
    group.broadcast(&input, n - 1)?;
    group.all_reduce_sum(&input)?;
    group.all_reduce_mean(&input)?;
    group.all_reduce_sum(&Tensor::zeros(&[0])?.to(device)?)?;
    if backend == Backend::Nccl {
        assert_eq!(readback_bytes(), before);
    }
    assert_eq!(input.to_vec(), [(n * (n - 1)) as f32, n as f32 * 0.5]);

    if case == "host" {
        // More than a socket buffer, with a partial final block.
        let large = Tensor::of_slice(&vec![rank as f32; 262_147]);
        group.all_reduce_sum(&large)?;
        assert!(large.data().iter().all(|&x| x == 3.));
    }
    train(group, device, backend)
}

fn linear(weight: f32) -> Result<Linear, String> {
    let layer = Linear::new(1, 1, true);
    layer.weight.data().set_data(vec![weight])?;
    layer.bias.as_ref().unwrap().data().set_data(vec![0.])?;
    Ok(layer)
}

fn train(group: ProcessGroup, device: Device, backend: Backend) -> Result<(), String> {
    let rank = group.rank();
    let combined: Vec<_> = (0..group.world_size())
        .flat_map(|i| vec![(i + 1) as f32; i + 1])
        .collect();
    let batch = vec![(rank + 1) as f32; rank + 1];
    let x = Tensor::of_slice(&batch)
        .reshape(&[batch.len(), 1])
        .to(device)?;
    let y = x.scalar_mul(2.);
    let all = Tensor::of_slice(&combined).reshape(&[combined.len(), 1]);
    let reference = linear(1.)?;
    let mut dense = SGD::new(reference.parameters(), 0.01, 0.);
    let mut model =
        DistributedDataParallel::with_group(Box::new(linear((rank + 1) as f32)?), group)?;
    assert_eq!(model.parameters()[0].data().item(), 1.);
    let mut distributed = SGD::new(model.parameters(), 0.01, 0.);
    for _ in 0..5 {
        distributed.zero_grad();
        mse_loss(&model.apply(&x)?, &y).backward();
        let before = readback_bytes();
        model.sync_gradients_weighted(batch.len())?;
        if backend == Backend::Nccl {
            assert_eq!(readback_bytes(), before);
        }
        distributed.step();
        dense.zero_grad();
        mse_loss(&reference.apply(&all)?, &all.scalar_mul(2.)).backward();
        dense.step();
        for (a, b) in model.parameters().iter().zip(reference.parameters()) {
            assert!((a.data().item() - b.data().item()).abs() < 1e-5);
        }
    }
    Ok(())
}
