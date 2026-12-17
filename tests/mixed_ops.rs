use rstorch::{
    amp::{autocast, Precision},
    autograd::{grad, grad_create_graph},
    device::readback_bytes,
    nn::{self, functional, Module, Parameter},
    Device, Tensor,
};

fn close(a: &Tensor, b: &Tensor, tolerance: f32) {
    assert_eq!(a.shape(), b.shape());
    for (&x, &y) in a.data().iter().zip(b.data().iter()) {
        assert!((x - y).abs() <= tolerance * (1. + y.abs()), "{x} vs {y}");
    }
}

fn check_pointwise(device: Device) -> Result<(), String> {
    let source =
        Tensor::of_slice(&[-1.1726, 0.1348, 0.7942, 2.0158, 3.71, -4.021]).reshape(&[2, 3]);
    let bias = Tensor::of_slice(&[1.391, 0.1728, 1.066]);
    for p in [Precision::F16, Precision::BF16] {
        let x = source.to(device)?.with_grad();
        let y = bias.to(device)?.with_grad();
        let xr = source.round_to(p).with_grad();
        let yr = bias.round_to(p).with_grad();
        let before = readback_bytes();
        let actual = autocast(p, || ((&x + &y).silu() * &y).gelu());
        let loss = actual.sum_all();
        let derivatives = grad(&loss, &[&x, &y], None);
        assert_eq!(before, readback_bytes());
        let sum = (&xr + &yr).round_to(p);
        let product = (sum.silu().round_to(p) * &yr).round_to(p);
        let expected = product.gelu().round_to(p);
        let reference = grad(&expected.sum_all(), &[&xr, &yr], None);
        close(&actual, &expected, 2e-6);
        for (a, b) in derivatives.iter().zip(&reference) {
            close(a.as_ref().unwrap(), b.as_ref().unwrap(), 2e-6);
        }
        let graph = grad_create_graph(&loss, &[&x], None)?.remove(0).unwrap();
        close(&graph, reference[0].as_ref().unwrap(), 2e-6);
        for f in [
            Tensor::relu,
            Tensor::sigmoid,
            Tensor::tanh,
            Tensor::gelu_tanh,
        ] {
            let output = autocast(p, || f(&x));
            close(&output, &f(&xr).round_to(p), 2e-6);
        }
        let pool = nn::AvgPool2d::new(2);
        let pooled = autocast(p, || pool.apply(&x.reshape(&[1, 2, 3])))?;
        close(
            &pooled,
            &pool.apply(&xr.reshape(&[1, 2, 3]))?.round_to(p),
            0.,
        );
        let table = nn::Embedding::new(2, 3);
        table.weight.data().set_data(source.to_vec())?;
        let emb = autocast(p, || table.lookup(&[1, 0, 1]))?;
        close(&emb, &xr.index_select(0, &[1, 0, 1]), 0.);
        emb.sum_all().backward();
        assert_eq!(
            table.weight.data().grad().unwrap().to_vec(),
            [1., 1., 1., 2., 2., 2.]
        );
        // A large unscaled FP32 residual must not overflow in a loss or reduction.
        let high = Tensor::of_slice(&[70000., 70001.]).to(device)?;
        let target = Tensor::of_slice(&[69999.]).to(device)?;
        let mse = autocast(p, || functional::mse_loss(&high, &target));
        assert_eq!(mse.item(), 2.5);
        let norm = autocast(p, || high.softmax(0));
        close(&norm, &high.softmax(0), 0.);
        assert_eq!(autocast(p, || high.var_dim(0, 0, false)).item(), 0.25);
    }
    Ok(())
}

#[test]
fn pointwise_cpu() -> Result<(), String> {
    check_pointwise(Device::Cpu)
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
#[ignore = "requires Metal with BF16"]
fn pointwise_metal() -> Result<(), String> {
    check_pointwise(Device::Metal)
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA with BF16"]
fn pointwise_cuda() -> Result<(), String> {
    check_pointwise(Device::Cuda)
}

#[test]
fn vector_linear_and_real_correction() {
    let x = Tensor::of_slice(&[1., 2., 3., 4.])
        .reshape(&[2, 2])
        .with_grad();
    let w = Tensor::of_slice(&[1., 2.]).with_grad();
    let b = Tensor::scalar(3.).with_grad();
    let y = x.linear(&w, Some(&b));
    assert_eq!(y.to_vec(), [8., 14.]);
    y.sum_all().backward();
    assert_eq!(b.grad().unwrap().item(), 2.);
    assert_eq!(w.grad().unwrap().to_vec(), [4., 6.]);
    assert_eq!(x.var_with_correction(0, -0.5, false).to_vec(), [0.8; 2]);
    close(
        &x.std_with_correction(1, 0.5, true),
        &Tensor::full(&[2, 1], (1f32 / 3.).sqrt()),
        1e-6,
    );
    let sp = x.softplus_with(3., 0.2);
    assert_eq!(sp.to_vec(), x.to_vec());
    let dx = grad_create_graph(&sp.sum_all(), &[&x], None)
        .unwrap()
        .remove(0)
        .unwrap();
    assert_eq!(dx.to_vec(), [1.; 4]);
}
