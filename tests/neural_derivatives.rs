//! Check the differentiable reverse rules against the fused first backward.
use rstorch::{
    autograd::{grad, grad_create_graph, hessian_vector_product},
    nn::{
        scaled_dot_product_attention, AvgPool2d, BatchNorm2d, Conv2d, Embedding, LayerNorm,
        MaxPool2d, Module, Parameter,
    },
    Tensor,
};

fn compare(a: &Tensor, b: &Tensor, tolerance: f32) {
    assert_eq!(a.shape(), b.shape());
    for (&x, &y) in a.data().iter().zip(b.data().iter()) {
        assert!((x - y).abs() <= tolerance * (1. + y.abs()), "{x} vs {y}");
    }
}

fn check(x: &Tensor, f: impl Fn(&Tensor) -> Tensor) {
    let direction = (Tensor::arange(x.numel) * 1.7 + 0.32)
        .cos()
        .reshape(x.shape());
    let objective = |x: &Tensor| {
        let y = f(x);
        let scale = (Tensor::arange(y.numel) * 1.31).cos().reshape(y.shape());
        y.mul(&scale).sin().sum_all()
    };
    let loss = objective(x);
    let first = grad_create_graph(&loss, &[x], None)
        .unwrap()
        .remove(0)
        .unwrap();
    compare(&first, &grad(&loss, &[x], None).remove(0).unwrap(), 1e-5);
    let product = hessian_vector_product(&loss, &[x], &[&direction])
        .unwrap()
        .remove(0)
        .unwrap();
    let derivative = |delta| {
        let z = (x.detach() + direction.scalar_mul(delta)).with_grad();
        grad(&objective(&z), &[&z], None).remove(0).unwrap()
    };
    let difference = derivative(0.001).sub(&derivative(-0.001)).scalar_mul(500.);
    compare(&product, &difference, 1e-3);
}

#[test]
fn normalization_training_and_eval() {
    let x = (Tensor::arange(48) * 0.51)
        .sin()
        .reshape(&[2, 2, 3, 4])
        .with_grad();
    let layer = LayerNorm::with_shape(&[3, 4]);
    check(&x, |v| layer.apply(v).unwrap());
    let mut batch = BatchNorm2d::new(2);
    batch.weight.data().set_data(vec![0.25, 1.75]).unwrap();
    check(&x, |v| batch.apply(v).unwrap());
    batch.eval();
    check(&x, |v| batch.apply(v).unwrap());
    let loss = batch.apply(&x).unwrap().square().sum_all();
    let params = [&x, batch.weight.data(), batch.bias.data()];
    let first = grad_create_graph(&loss, &params, None).unwrap();
    for (a, b) in first.into_iter().zip(grad(&loss, &params, None)) {
        compare(&a.unwrap(), &b.unwrap(), 1e-5);
    }
}

#[test]
fn overlapping_windows_and_convolution() {
    let x = (Tensor::arange(16) * 0.13)
        .reshape(&[1, 1, 4, 4])
        .with_grad();
    let conv = Conv2d::new(1, 1, 2);
    conv.weight
        .data()
        .set_data(vec![0.8, -0.3, 0.4, 0.2])
        .unwrap();
    let max = MaxPool2d::new(2).stride(1);
    let avg = AvgPool2d::new(2).stride(1);
    check(&x, |v| conv.apply(v).unwrap());
    check(&x, |v| max.apply(v).unwrap());
    check(&x, |v| avg.apply(v).unwrap());
}

#[test]
fn causal_attention_and_padded_embeddings() {
    let x = (Tensor::arange(12) * 0.17)
        .sin()
        .reshape(&[2, 3, 2])
        .with_grad();
    check(&x, |v| scaled_dot_product_attention(v, v, v, true).unwrap());
    let table = Embedding::new(4, 2).padding_idx(0);
    let w = table.weight.data();
    let loss = table.lookup(&[1, 0, 2, 1]).unwrap().square().sum_all();
    let product = hessian_vector_product(&loss, &[w], &[&Tensor::ones(w.shape())])
        .unwrap()
        .remove(0)
        .unwrap();
    assert_eq!(product.to_vec(), [0., 0., 4., 4., 2., 2., 0., 0.]);
}
