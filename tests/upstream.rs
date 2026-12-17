//! Regressions found by scripts/upstream.py. These run without Python.
use rstorch::{
    autograd::{grad_create_graph, hessian_vector_product},
    linalg::{batched_cholesky, batched_det, batched_inv, batched_solve},
    Tensor,
};

#[test]
fn scalar_selection_and_empty_gather_preserve_shapes_and_gradients() {
    let x = Tensor::scalar(4.).with_grad();
    let picked = x.index_select(-1, &[0]);
    assert_eq!(picked.ndim, 0);
    let repeated = x.gather(0, &[0, 0], &[2]);
    assert_eq!(repeated.to_vec(), [4., 4.]);
    (picked + repeated.sum_all()).backward();
    assert_eq!(x.grad().unwrap().item(), 3.);

    let y = Tensor::arange(3).with_grad();
    let scalar = y.gather(0, &[2], &[]);
    assert_eq!(scalar.item(), 2.);
    let empty = y.gather(0, &[], &[2, 0]);
    assert_eq!(empty.shape(), &[2, 0]);
    (scalar + empty.sum_all()).backward();
    assert_eq!(y.grad().unwrap().to_vec(), [0., 0., 1.]);
}

#[test]
fn cat_preserves_empty_vector_edges_among_ranked_tensors() {
    let empty = Tensor::of_slice(&[]).with_grad();
    let x = Tensor::arange(6).reshape(&[2, 3]).with_grad();
    let cat = Tensor::cat(&[&empty, &x, &empty], 1);
    assert_eq!(cat.shape(), x.shape());
    assert_eq!(cat.to_vec(), x.to_vec());
    let y = cat.square().sum_all();
    let g = grad_create_graph(&y, &[&empty, &x], None).unwrap();
    assert_eq!(g[0].as_ref().unwrap().shape(), &[0]);
    g[1].as_ref().unwrap().sum_all().backward();
    assert_eq!(x.grad().unwrap().to_vec(), [2.; 6]);
    y.backward();
    assert_eq!(empty.grad().unwrap().shape(), &[0]);
}

#[test]
fn logsumexp_derivative_uses_the_rounded_forward_value() {
    let x = Tensor::of_slice(&[8192., 8184.]).with_grad();
    let y = x.logsumexp(0, false);
    assert_eq!(y.item(), 8192.);
    x.set_data(vec![0., 0.]).unwrap();
    y.backward();
    let expected = [1., (-8f32).exp()];
    assert_eq!(x.grad().unwrap().to_vec(), expected);
    let g = grad_create_graph(&y, &[&x], None).unwrap();
    assert_eq!(g[0].as_ref().unwrap().to_vec(), expected);
}

#[test]
fn batched_systems_preserve_independent_derivatives() {
    let a = Tensor::of_slice(&[4., 0., 0., 9.])
        .expand(&[6, 4])
        .reshape(&[2, 3, 2, 2])
        .with_grad();
    let b = Tensor::ones(&[2, 3, 2]).with_grad();
    let y = batched_solve(&a, &b).unwrap();
    assert_eq!(y.shape(), b.shape());
    assert_eq!(y.to_vec(), [0.25, 1. / 9.].repeat(6));
    y.sum_all().backward();
    assert_eq!(b.grad().unwrap().to_vec(), y.to_vec());
    assert_eq!(
        batched_solve(&a, &a).unwrap().to_vec(),
        Tensor::eye(2).to_vec().repeat(6)
    );
    assert_eq!(
        batched_inv(&a).unwrap().to_vec(),
        [0.25, 0., 0., 1. / 9.].repeat(6)
    );
    assert_eq!(
        batched_cholesky(&a).unwrap().to_vec(),
        [2., 0., 0., 3.].repeat(6)
    );

    let d = batched_det(&a).unwrap();
    assert_eq!(d.shape(), &[2, 3]);
    assert_eq!(d.to_vec(), [36.; 6]);
    let hv = hessian_vector_product(&d.sum_all(), &[&a], &[&Tensor::ones(a.shape())]).unwrap();
    for (&x, target) in hv[0]
        .as_ref()
        .unwrap()
        .data()
        .iter()
        .zip([1., -1., -1., 1.].repeat(6))
    {
        assert!((x - target).abs() < 1e-6);
    }
}

#[test]
fn batched_linear_algebra_empty_and_invalid_inputs() {
    let a = Tensor::zeros(&[3, 0, 0]).unwrap().with_grad();
    let b = Tensor::zeros(&[3, 0, 2]).unwrap().with_grad();
    assert_eq!(batched_det(&a).unwrap().to_vec(), [1.; 3]);
    batched_solve(&a, &b).unwrap().sum_all().backward();
    assert_eq!(a.grad().unwrap().shape(), a.shape());
    assert_eq!(b.grad().unwrap().shape(), b.shape());
    assert_eq!(
        batched_det(&Tensor::zeros(&[0, 3, 3]).unwrap())
            .unwrap()
            .shape(),
        &[0]
    );

    assert!(batched_solve(&Tensor::eye(2), &Tensor::ones(&[2, 2, 1])).is_err());
    assert!(batched_inv(&Tensor::ones(&[3, 2, 1])).is_err());
    let bad = Tensor::stack(&[&Tensor::eye(2), &Tensor::ones(&[2, 2])], 0);
    assert!(batched_inv(&bad).unwrap_err().contains("matrix 1 in batch"));
}

#[test]
fn cholesky_allows_fp32_gram_roundoff_at_different_scales() {
    for scale in [1e-9, 1., 1e9] {
        let nearly =
            Tensor::of_slice(&[4., 2. + 2. * f32::EPSILON, 2., 5.]).reshape(&[2, 2]) * scale;
        let lower = batched_cholesky(&nearly).unwrap();
        let expected = Tensor::of_slice(&[2., 0., 1., 2.]).reshape(&[2, 2]) * scale.sqrt();
        for (x, y) in lower.to_vec().into_iter().zip(expected.to_vec()) {
            assert!((x - y).abs() <= 1e-6 * y.abs());
        }
        let asymmetric = Tensor::of_slice(&[4., 2.01, 2., 5.]).reshape(&[2, 2]) * scale;
        assert!(batched_cholesky(&asymmetric).is_err());
    }
}
