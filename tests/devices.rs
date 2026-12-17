use rstorch::prelude::*;

fn close(a: &Tensor, b: &Tensor) {
    assert_eq!(a.shape(), b.shape());
    for (i, (&x, &y)) in a.data().iter().zip(b.data().iter()).enumerate() {
        assert!(
            (x - y).abs() <= 3e-4 + 1e-4 * x.abs(),
            "element {i} expected {x} got {y}"
        );
    }
}

#[test]
fn unavailable_devices_fail_explicitly() {
    assert_eq!("mps".parse::<Device>().unwrap(), Device::Metal);
    assert_eq!("cuda:0".parse::<Device>().unwrap(), Device::Cuda);
    for device in [Device::Metal, Device::Cuda] {
        if !device.is_available() {
            assert!(Tensor::ones(&[1]).to(device).is_err());
            let mut model = nn::Linear::new(3, 4, true);
            let before = model.state_dict();
            assert!(model.to(device).is_err());
            assert_eq!(before, model.state_dict());
        }
    }
}

fn values(shape: &[usize]) -> Tensor {
    (Tensor::arange(shape.iter().product()) * 0.2)
        .sin()
        .reshape(shape)
}

fn compare_graph(device: Device, inputs: &[Tensor], f: impl Fn(&[Tensor]) -> Tensor) {
    let cpu: Vec<_> = inputs.iter().map(|t| t.detach().with_grad()).collect();
    let gpu: Vec<_> = inputs
        .iter()
        .map(|t| t.to(device).unwrap().with_grad())
        .collect();
    let a = f(&cpu);
    let b = f(&gpu);
    assert_eq!(b.device_type(), device);
    close(&a, &b);
    let g = values(a.shape()) + 0.137;
    a.backward_with_grad(&g);
    b.backward_with_grad(&g.to(device).unwrap());
    for (x, y) in cpu.iter().zip(gpu) {
        let dx = x.grad().unwrap();
        let dy = y.grad().unwrap();
        assert_eq!(dy.device_type(), device);
        close(&dx, &dy);
    }
}

fn products(device: Device) {
    for (a, b) in [
        (vec![7], vec![7]),
        (vec![2, 3, 7], vec![7]),
        (vec![7], vec![2, 7, 5]),
        (vec![10], vec![5, 5, 10, 5]),
        (vec![5, 3, 7], vec![5, 7, 11]),
        (vec![1, 3, 7], vec![5, 7, 11]),
        (vec![5, 3, 7], vec![1, 7, 11]),
        (vec![3, 7], vec![5, 7, 11]),
        (vec![2, 1, 3, 7], vec![1, 5, 7, 11]),
        (vec![2, 0], vec![0, 5]),
    ] {
        compare_graph(device, &[values(&a), values(&b)], |t| t[0].matmul(&t[1]));
    }
    compare_graph(device, &[values(&[2, 7, 3]), values(&[2, 5, 7])], |t| {
        t[0].transpose_dims(-1, -2)
            .matmul(&t[1].transpose_dims(-1, -2))
    });
    compare_graph(device, &[values(&[4, 3, 7]), values(&[1, 5, 7])], |t| {
        t[0].matmul_t(&t[1])
    });
    compare_graph(
        device,
        &[values(&[4, 3, 7]), values(&[5, 7]), values(&[5])],
        |t| t[0].linear(&t[1], Some(&t[2])),
    );
}

fn operations(device: Device) {
    compare_graph(device, &[values(&[5, 19]), values(&[19]) + 2.], |t| {
        let x = &t[0];
        let y = &t[1];
        let z = (x + y) * (x - y) + x / y;
        z.sigmoid()
            + z.tanh()
            + x.relu()
            + x.exp()
            + x.square()
            + x.abs()
            + x.sin()
            + x.cos()
            + y.sqrt()
            + y.log()
            + 1.5 / y
    });
    for dim in [0, 1, 2] {
        compare_graph(device, &[values(&[7, 11, 13])], |t| {
            t[0].mean_dim(dim, true) + t[0].sum_dim(dim, true)
        });
    }
    compare_graph(device, &[values(&[17, 513]) * 10.], |t| {
        t[0].softmax(-1) + t[0].log_softmax(-1)
    });
    compare_graph(device, &[values(&[4, 6])], |t| {
        t[0].transpose().narrow(0, 1, 3).gelu().square().mean_all()
    });
    compare_graph(device, &[values(&[3, 11]), values(&[3, 11])], |t| {
        nn::functional::mse_loss(&t[0], &t[1])
    });
    let host = Tensor::of_slice(&[1., 2., 3.]).with_grad();
    let x = host.to(device).unwrap();
    let snapshot = x.square();
    host.set_data(vec![9.; 3]).unwrap();
    snapshot.cpu().sum_all().backward();
    close(&host.grad().unwrap(), &Tensor::of_slice(&[2., 4., 6.]));
    let leaf = values(&[4, 7]).to(device).unwrap().with_grad();
    let loss = leaf.square().sum_all();
    let grad = rstorch::autograd::grad(&loss, &[&leaf], None);
    close(grad[0].as_ref().unwrap(), &(&leaf * 2.));
    loss.backward();
    loss.backward();
    close(&leaf.grad().unwrap(), &(&leaf * 4.));
}

fn train(device: Device, adam: bool) -> Vec<Tensor> {
    manual_seed(9);
    let mut model = nn::Sequential::new()
        .add(nn::Linear::new(7, 17, true))
        .add(nn::ReLU::new())
        .add(nn::Linear::new(17, 5, true));
    model.to(device).unwrap();
    let optimizer = || -> Box<dyn Optimizer> {
        if adam {
            Box::new(optim::AdamW::new(model.parameters(), 0.003))
        } else {
            Box::new(optim::SGD::new(model.parameters(), 0.02, 0.7).with_nesterov(true))
        }
    };
    let mut opt = optimizer();
    let mut outputs = Vec::new();
    let y = Tensor::of_slice(&[1., 3., 4., 2., 0., -100.])
        .to(device)
        .unwrap();
    for i in 0..5 {
        let x = (values(&[6, 7]) + 0.02 * i as f32).to(device).unwrap();
        opt.zero_grad();
        let logits = model.apply(&x).unwrap();
        let loss = nn::functional::cross_entropy_loss(&logits, &y);
        assert_eq!(loss.device_type(), device);
        loss.backward();
        outputs.push(loss.detach().cpu());
        for p in model.parameters() {
            let g = p.data().grad().unwrap();
            assert_eq!(g.device_type(), device);
            outputs.push(g.cpu());
        }
        opt.step();
        if i == 2 {
            let state = opt.state_dict();
            opt = optimizer();
            opt.load_state_dict(state).unwrap();
        }
    }
    model.to(Device::Cpu).unwrap();
    outputs.extend(model.parameters().iter().map(|p| p.data().clone()));
    outputs
}

fn resident_step(device: Device) {
    use rstorch::device::readback_bytes;
    let mut model = nn::Sequential::new()
        .add(nn::Linear::new(6, 11, true))
        .add(nn::ReLU::new())
        .add(nn::Linear::new(11, 3, true));
    model.to(device).unwrap();
    let mut opt = optim::Adam::new(model.parameters(), 0.001).with_weight_decay(0.01);
    let x = values(&[5, 6]).to(device).unwrap();
    let y = Tensor::full(&[5, 3], 1. / 3.).to(device).unwrap();
    let before = readback_bytes();
    for _ in 0..3 {
        opt.zero_grad();
        let pred = model.apply(&x).unwrap();
        nn::functional::cross_entropy_loss(&pred, &y).backward();
        opt.step();
    }
    device.synchronize().unwrap();
    assert_eq!(
        readback_bytes(),
        before,
        "unexpected host copy during training"
    );
    assert_eq!(x.to_vec().len(), 30);
    assert_eq!(
        readback_bytes() - before,
        if device == Device::Cpu { 0 } else { 120 }
    );
}

fn numerical_edges(device: Device) {
    let x = Tensor::scalar(1e20).to(device).unwrap().with_grad();
    let y = Tensor::scalar(1e20).to(device).unwrap().with_grad();
    (&x / &y).backward_with_grad(&Tensor::scalar(1e20));
    close(&y.grad().unwrap(), &Tensor::scalar(-1.));
    let nan = Tensor::scalar(f32::NAN).to(device).unwrap().with_grad();
    nan.relu().backward();
    assert_eq!(nan.grad().unwrap().item(), 1.);
    nan.zero_grad();
    nan.abs().backward();
    assert_eq!(nan.grad().unwrap().item(), 0.);
}

fn exercise(device: Device) {
    device.check().unwrap();
    numerical_edges(device);
    resident_step(device);
    products(device);
    operations(device);
    for adam in [false, true] {
        for (a, b) in train(Device::Cpu, adam).iter().zip(train(device, adam)) {
            close(a, &b);
        }
    }
    let mut model = nn::Sequential::new()
        .add(nn::BatchNorm1d::new(7))
        .add(nn::Dropout::new(0.1));
    model.to(device).unwrap();
    assert!(model
        .named_buffers()
        .iter()
        .all(|(_, b)| b.device_type() == device));
    let x = values(&[3, 7]).to(device).unwrap().with_grad();
    let y = model.apply(&x).unwrap();
    assert_eq!(y.device_type(), device);
    y.sum_all().backward();
    assert_eq!(x.grad().unwrap().device_type(), device);
    device.synchronize().unwrap();
}

#[test]
fn cpu_reference() {
    exercise(Device::Cpu)
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
#[ignore = "requires a Metal GPU"]
fn metal_backend() {
    exercise(Device::Metal)
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an NVIDIA GPU with cuBLAS and NVRTC"]
fn cuda_backend() {
    exercise(Device::Cuda)
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an NVIDIA GPU with NVRTC"]
fn tiny_batched_products_keep_fp32_contraction_order() -> Result<(), String> {
    for (m, k, n) in [(3, 5, 7), (1, 10, 5), (7, 32, 1)] {
        for mask in 0..12 {
            let matrix = |rows, cols, single, transpose| -> Result<Tensor, String> {
                let b = if single { 1 } else { 4 };
                if transpose {
                    Ok((values(&[b, cols, rows]) * 8.5)
                        .to(Device::Cuda)?
                        .transpose_dims(1, 2))
                } else {
                    (values(&[b, rows, cols]) * 8.5).to(Device::Cuda)
                }
            };
            let x = matrix(m, k, mask & 4 != 0, mask & 1 != 0)?;
            let y = matrix(k, n, mask & 8 != 0, mask & 2 != 0)?;
            let product = x.matmul(&y).to_vec();
            let (x, y) = (x.to_vec(), y.to_vec());
            for (idx, &actual) in product.iter().enumerate() {
                let (batch, row, col) = (idx / (m * n), idx / n % m, idx % n);
                let expected = (0..k).fold(0f32, |sum, j| {
                    sum + x[((batch * m + row) * k + j) % x.len()]
                        * y[((batch * k + j) * n + col) % y.len()]
                });
                assert_eq!(actual, expected, "layout {mask}, element {idx}");
            }
        }
    }
    Ok(())
}
