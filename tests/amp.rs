use rstorch::{
    amp::{autocast, current_precision, GradScaler, Precision},
    device::readback_bytes,
    optim::{Optimizer, SGD},
    Device, Tensor,
};

#[test]
fn scope_restores_on_panic_and_is_thread_local() {
    assert_eq!(current_precision(), Precision::F32);
    autocast(Precision::F16, || {
        let sibling = std::thread::spawn(current_precision);
        let result = std::panic::catch_unwind(|| {
            autocast(Precision::BF16, || {
                assert_eq!(current_precision(), Precision::BF16);
                panic!("unwind");
            })
        });
        assert!(result.is_err());
        assert_eq!(sibling.join().unwrap(), Precision::F32);
        assert_eq!(current_precision(), Precision::F16);
    });
    assert_eq!(current_precision(), Precision::F32);
}

fn close(actual: &Tensor, expected: &Tensor) {
    assert_eq!(actual.shape(), expected.shape());
    for (&a, &b) in actual.data().iter().zip(expected.data().iter()) {
        assert!((a - b).abs() < 2e-6 + 1e-6 * b.abs(), "{a} vs {b}");
    }
}

fn products(device: Device, precision: Precision) -> Result<(), String> {
    let x = Tensor::from_vec(vec![0.311, -1.018, 2.34, 0.51, -0.88, 1.11], &[2, 3])?;
    let w = Tensor::from_vec(vec![-1.173, 1.036, 0.18, 2.43, -3.45, 0.77], &[2, 3])?;
    let b = Tensor::of_slice(&[1.121, -0.181]);
    let g = Tensor::from_vec(vec![1.112, -0.131, 0.878, 0.05], &[2, 2])?;
    let round = |input: &Tensor| {
        let values = input
            .data()
            .iter()
            .map(|&v| match precision {
                Precision::F16 => half::f16::from_f32(v).to_f32(),
                Precision::BF16 => half::bf16::from_f32(v).to_f32(),
                Precision::F32 => v,
            })
            .collect();
        Tensor::from_vec(values, input.shape()).unwrap()
    };
    let (xr, wr, gr) = (round(&x), round(&w), round(&g));
    let expected = xr.linear(&wr, Some(&b));
    let x = x.to(device)?.with_grad();
    let w = w.to(device)?.with_grad();
    let b = b.to(device)?.with_grad();
    let g = g.to(device)?;
    let before = readback_bytes();
    let cast = x.round_to(precision);
    let y = autocast(precision, || x.linear(&w, Some(&b)));
    y.backward_with_grad(&g);
    assert_eq!(readback_bytes(), before);
    close(&cast, &xr);
    close(&y, &expected);
    close(&x.grad().unwrap(), &gr.matmul(&wr));
    close(&w.grad().unwrap(), &gr.transpose_dims(0, 1).matmul(&xr));
    close(&b.grad().unwrap(), &g.cpu().sum_dim(0, false));
    x.zero_grad();
    cast.sum_all().backward();
    close(&x.grad().unwrap(), &Tensor::ones(&[2, 3]));
    Ok(())
}

fn scaled_training(device: Device) -> Result<(), String> {
    let a = Tensor::of_slice(&[1., 2.]).to(device)?.with_grad();
    let b = Tensor::scalar(0.).to(device)?.with_grad();
    let mut opt = SGD::new(vec![a.clone(), b.clone()], 0.25, 0.5);
    let mut scaler = GradScaler::new(128., 2)?;
    assert!(!scaler.step(&mut opt));
    for step in 0..2 {
        opt.zero_grad();
        scaler.scale(&a.sum_all()).backward();
        assert!(scaler.step_with(&mut opt, |opt| {
            assert!((opt.clip_grad_norm(5.) - 2f32.sqrt()).abs() < 1e-5);
        }));
        if step == 0 {
            assert_eq!(scaler.get_scale(), 128.);
            scaler = serde_json::from_str(&serde_json::to_string(&scaler).unwrap()).unwrap();
        }
    }
    assert_eq!(scaler.get_scale(), 256.);
    assert_eq!(a.to_vec(), [0.375, 1.375]);
    for bad in [f32::INFINITY, f32::NAN] {
        opt.zero_grad();
        let loss = a.sum_all() + b.scalar_mul(bad);
        scaler.scale(&loss).backward();
        let before = readback_bytes();
        assert!(!scaler.step_with(&mut opt, |_| panic!("overflow must skip clipping")));
        assert!(readback_bytes() - before <= 4);
        assert_eq!(a.to_vec(), [0.375, 1.375]);
        assert_eq!(b.item(), 0.);
        assert_eq!(opt.velocity_cache[0].to_vec(), [1.5, 1.5]);
    }
    assert_eq!(scaler.get_scale(), 64.);
    // A finite FP32 loss can have an overflowing FP16 backward product.
    let x = Tensor::ones(&[1, 1]).to(device)?;
    let w = x.detach().with_grad();
    let mut opt = SGD::new(vec![w.clone()], 0.1, 0.);
    let mut scaler = GradScaler::default();
    let loss = autocast(Precision::F16, || x.matmul(&w).sum_all());
    scaler.scale(&loss).backward();
    assert!(!scaler.step(&mut opt));
    assert_eq!(scaler.get_scale(), 32768.);
    opt.zero_grad();
    scaler.scale(&loss).backward();
    assert!(scaler.step(&mut opt));
    assert_eq!(w.item(), 0.9);
    Ok(())
}

fn exercise(device: Device) -> Result<(), String> {
    for precision in [Precision::F16, Precision::BF16] {
        device.check_precision(precision)?;
        products(device, precision)?;
    }
    scaled_training(device)
}

#[test]
fn cpu_mixed_precision() -> Result<(), String> {
    assert!(GradScaler::new(0., 2).is_err());
    assert!(GradScaler::new(f32::INFINITY, 2).is_err());
    assert!(GradScaler::new(1., 0).is_err());
    assert!(
        serde_json::from_str::<GradScaler>(r#"{"scale":1,"growth_interval":2,"successes":2}"#)
            .is_err()
    );
    exercise(Device::Cpu)
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
#[ignore = "requires a Metal GPU with bfloat support"]
fn metal_mixed_precision() -> Result<(), String> {
    exercise(Device::Metal)
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA with BF16 GEMM support"]
fn cuda_mixed_precision() -> Result<(), String> {
    exercise(Device::Cuda)
}
