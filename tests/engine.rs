use rstorch::{is_grad_enabled, manual_seed, no_grad, with_grad, Tensor};
use std::sync::Arc;

fn close(t: &Tensor, expected: &[f32]) {
    assert_eq!(t.numel, expected.len());
    for (i, (&a, &b)) in t.data().iter().zip(expected).enumerate() {
        assert!((a - b).abs() < 2e-5, "element {i} got {a}, expected {b}");
    }
}

// Independent central differences of a scalar objective over every input.
fn check_grad(args: &[&Tensor], f: impl Fn() -> Tensor) {
    for t in args {
        t.zero_grad();
    }
    f().backward();
    let eps = 0.002;
    for t in args {
        let grad = t.grad().unwrap().to_vec();
        let base = t.to_vec();
        for (i, &g) in grad.iter().enumerate() {
            let eval = |delta: f32| {
                t.update_data(|v| v[i] = base[i] + delta);
                no_grad(|| f().item())
            };
            let numerical = (eval(eps) - eval(-eps)) / (2. * eps);
            t.update_data(|v| v[i] = base[i]);
            assert!(
                (g - numerical).abs() < 0.001 + g.abs() * 0.002,
                "{:?}[{i}]: autograd {g}, finite differences {numerical}",
                t.shape()
            );
        }
    }
}

#[test]
fn graph_fanout_aliases_and_saved_inputs() {
    let x = Tensor::of_slice(&[1., 2., 3.]).with_grad();
    let other = x.clone();
    assert!(x.is_same(&other));
    let saved = other.data();
    let a = &x * &other;
    a.retain_grad();
    let result = (&a * 3. + &a + &x).sum_all();
    other.update_data(|v| v.fill(7.));
    assert_eq!(&*saved, &[1., 2., 3.]);
    assert_eq!(x.to_vec(), vec![7.; 3]);
    result.backward();
    close(&x.grad().unwrap(), &[9., 17., 25.]);
    close(&a.grad().unwrap(), &[4.; 3]);
    assert!(result.grad().is_none());
    result.backward();
    close(&other.grad().unwrap(), &[18., 34., 50.]);
    other.zero_grad();
    assert!(x.grad().is_none());
    assert!(!x.detach().requires_grad);
}

#[test]
fn no_grad_nests_and_restores_during_unwind() {
    assert!(is_grad_enabled());
    let result = std::panic::catch_unwind(|| {
        no_grad(|| {
            let a = Tensor::scalar(1.).with_grad();
            assert!(!a.square().requires_grad);
            assert!(with_grad(|| a.square().requires_grad));
            assert!(!is_grad_enabled());
            assert!(std::thread::spawn(is_grad_enabled).join().unwrap());
            panic!("intentional unwind");
        })
    });
    assert!(result.is_err());
    assert!(is_grad_enabled());
}

#[test]
fn deep_graph_can_backpropagate_and_drop_on_a_small_stack() {
    std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(|| {
            let x = Tensor::scalar(3.).with_grad();
            let mut y = x.clone();
            for _ in 0..20_000 {
                y = y.scalar_add(1.);
            }
            y.backward();
            assert_eq!(x.grad().unwrap().item(), 1.);
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn broadcast_over_missing_and_singleton_dimensions() {
    let x = Tensor::of_slice(&[1., 2., 3., 4.])
        .reshape(&[2, 1, 2])
        .with_grad();
    let y = Tensor::of_slice(&[0.5, 1., 1.5])
        .reshape(&[3, 1])
        .with_grad();
    let z = &x * &y;
    assert_eq!(z.shape(), &[2, 3, 2]);
    z.sum_all().backward();
    close(&x.grad().unwrap(), &[3.; 4]);
    close(&y.grad().unwrap(), &[10.; 3]);
    check_grad(&[&x, &y], || {
        ((&x - &y) / (&y + 2.) + &y * &x).tanh().mean_all()
    });
    check_grad(&[&x, &y], || {
        (&y + &x).pow_tensor(&Tensor::scalar(1.2)).mean_all()
    });
    let zero = Tensor::scalar(0.).with_grad();
    let exponent = Tensor::scalar(2.).with_grad();
    zero.pow_tensor(&exponent).backward();
    assert_eq!(exponent.grad().unwrap().item(), 0.);
}

#[test]
fn matrix_vectors_and_broadcast_batches() {
    let v = Tensor::of_slice(&[2., -1., 1.]).with_grad();
    let w = Tensor::arange(6).reshape(&[2, 3]).with_grad();
    assert!(v.matmul(&v).shape().is_empty());
    assert_eq!(v.matmul(&v).item(), 6.);
    close(&w.matmul(&v), &[1., 7.]);
    close(&v.matmul_t(&w), &[1., 7.]);
    check_grad(&[&w, &v], || (v.matmul_t(&w) + w.matmul(&v)).mean_all());
    manual_seed(712);
    let a = Tensor::randn(&[2, 1, 2, 3]).with_grad();
    let b = Tensor::randn(&[1, 3, 3, 4]).with_grad();
    let c = a.matmul(&b);
    assert_eq!(c.shape(), &[2, 3, 2, 4]);
    check_grad(&[&a, &b], || a.matmul(&b).square().mean_all());
    check_grad(&[&a, &b], || {
        a.matmul_t(&b.transpose_dims(-1, -2)).cos().mean_all()
    });
}

#[test]
fn matrix_transpose_views_in_gemm_and_backward() {
    manual_seed(34);
    let a = Tensor::randn(&[2, 3, 4]).with_grad();
    let b = Tensor::randn(&[5, 3]).with_grad();
    let product = || a.transpose_dims(-1, -2).matmul(&b.transpose());
    let expected = a.transpose_dims(-1, -2).contiguous().matmul_t(&b);
    close(&product(), &expected.data());
    check_grad(&[&a, &b], || product().sin().mean_all());
    let bias = Tensor::randn(&[5]).with_grad();
    check_grad(&[&a, &b, &bias], || {
        a.transpose_dims(1, 2)
            .linear(&b, Some(&bias))
            .square()
            .mean_all()
    });
}

#[test]
fn permutation_views_are_composable_and_alias_updates() {
    let x = Tensor::arange(24).reshape(&[2, 3, 4]);
    let y = x.permute(&[2, 0, 1]);
    assert_eq!(y.strides(), vec![1, 12, 4]);
    let z = y.permute(&[1, 2, 0]);
    assert!(z.is_contiguous());
    assert!(Arc::ptr_eq(&x.data(), &z.data()));
    let copy = y.contiguous();
    y.update_data(|v| v[1] = 29.);
    assert_eq!(x.data()[4], 29.);
    assert_eq!(copy.data()[1], 4.);
    y.set_data(copy.to_vec()).unwrap();
    assert_eq!(x.to_vec(), (0..24).map(|i| i as f32).collect::<Vec<_>>());
    let w = x.with_grad();
    check_grad(&[&w], || {
        w.permute(&[2, 0, 1]).view(&[-1, 4]).sin().mean_all()
    });
}

#[test]
fn indexing_repeats_scatter_add_and_concatenation() {
    let x = Tensor::arange(6).reshape(&[2, 3]).with_grad();
    let y = x.gather(1, &[1, 1, 0, 2], &[2, 2]);
    close(&y, &[1., 1., 3., 5.]);
    y.sum_all().backward();
    close(&x.grad().unwrap(), &[0., 2., 0., 1., 0., 1.]);
    let a = x.index_select(0, &[1, 1, 0]);
    let b = x.narrow(0, 0, 1).expand(&[3, 3]);
    let z = Tensor::stack(&[&a, &b], -1);
    let chunks = z.split(2, 1);
    let result = Tensor::cat(&[&chunks[0], &chunks[1]], 1);
    assert_eq!(result.to_vec(), z.to_vec());
    x.zero_grad();
    result.sum_all().backward();
    close(&x.grad().unwrap(), &[4., 4., 4., 2., 2., 2.]);
}

#[test]
fn nonlinear_gradients_middle_axes_and_keepdim() {
    manual_seed(12);
    let x = Tensor::rand(&[2, 3, 2]).with_grad();
    check_grad(&[&x], || x.softmax(-2).square().sum_dim(1, true).mean_all());
    check_grad(&[&x], || x.log_softmax(1).square().mean_all());
    check_grad(&[&x], || x.gelu().silu().log1p().cos().sigmoid().mean_all());
    check_grad(&[&x], || {
        x.softplus()
            .sqrt()
            .exp()
            .log()
            .var_dim(-1, 1, false)
            .mean_all()
    });
    let a = Tensor::of_slice(&[2., 2., 1., 4.])
        .reshape(&[2, 2])
        .with_grad();
    let (m, idx) = a.max_dim(-1, true);
    assert_eq!(m.shape(), &[2, 1]);
    assert_eq!(idx, vec![0, 1]);
    m.sum_all().backward();
    close(&a.grad().unwrap(), &[1., 0., 0., 1.]);
}

#[test]
fn empty_dimensions_scalars_and_legacy_sum() {
    let x = Tensor::ones(&[3, 0]).with_grad();
    let y = Tensor::ones(&[0, 2]).with_grad();
    let z = x.matmul(&y);
    close(&z, &[0.; 6]);
    z.sum_all().backward();
    assert_eq!(x.grad().unwrap().shape(), x.shape());
    assert_eq!(y.grad().unwrap().shape(), y.shape());
    assert!(x.mean_all().item().is_nan());
    assert_eq!(x.sum_dim(-1, false).to_vec(), vec![0.; 3]);
    assert_eq!(x.softmax(-1).numel, 0);
    assert_eq!((&x + Tensor::ones(&[1])).shape(), &[3, 0]);
    assert_eq!(z.sum(-1, false).shape(), &[1]);
    assert_eq!(z.sum_dim(-1, false).shape(), &[3]);
    assert_eq!(z.sum(-1, true).shape(), &[1, 1]);
    assert_eq!(Tensor::scalar(4.).softmax(-1).item(), 1.);
}

#[test]
#[should_panic(expected = "cannot broadcast")]
fn incompatible_broadcast_panics_before_reading_values() {
    Tensor::ones(&[3, 2]).add(&Tensor::ones(&[3]));
}

#[test]
#[should_panic(expected = "non-scalar")]
fn implicit_seed_requires_one_element() {
    Tensor::ones(&[3]).with_grad().backward();
}

#[test]
fn seed_replays_tensor_initialization() {
    manual_seed(123);
    let x = Tensor::randn(&[256]);
    manual_seed(123);
    assert_eq!(x.to_vec(), Tensor::randn(&[256]).to_vec());
}

#[test]
fn spatial_channel_broadcast_accumulates_each_plane() {
    let x = Tensor::arange(48).reshape(&[2, 3, 2, 4]).with_grad();
    let b = Tensor::of_slice(&[0.5, 2., 3.])
        .reshape(&[1, 3, 1, 1])
        .with_grad();
    let y = &b * &x + &b;
    for (i, &v) in y.data().iter().enumerate() {
        assert_eq!(v, (i + 1) as f32 * b.data()[(i / 8) % 3]);
    }
    y.sum_all().backward();
    close(&b.grad().unwrap(), &[264., 392., 520.]);
}

#[test]
fn vector_jacobian_product_does_not_pollute_leaf_gradients() {
    let x = Tensor::of_slice(&[1., 2.]).with_grad();
    let unused = Tensor::ones(&[2]).with_grad();
    let y = x.square();
    let z = &y * &x;
    let g = rstorch::autograd::grad(&z, &[&x, &y, &unused], Some(&Tensor::of_slice(&[3., -1.])));
    close(g[0].as_ref().unwrap(), &[9., -12.]);
    close(g[1].as_ref().unwrap(), &[3., -2.]);
    assert!(g[2].is_none() && x.grad().is_none() && y.grad().is_none());
}

#[test]
fn products_scans_extrema_and_logsumexp() {
    let x = Tensor::of_slice(&[2., 0., 3., 0., 0., 4.])
        .reshape(&[2, 3])
        .with_grad();
    x.prod_dim(1, false).sum_all().backward();
    close(&x.grad().unwrap(), &[0., 6., 0., 0., 0., 0.]);
    x.zero_grad();
    x.min_all().backward();
    close(&x.grad().unwrap(), &[0., 1. / 3., 0., 1. / 3., 1. / 3., 0.]);
    x.zero_grad();
    close(&x.cumsum(1), &[2., 2., 5., 0., 0., 4.]);
    x.cumsum(1).sum_all().backward();
    close(&x.grad().unwrap(), &[3., 2., 1., 3., 2., 1.]);
    check_grad(&[&x], || x.logsumexp(0, false).mean_all());
    assert_eq!(
        Tensor::of_slice(&[1000., 1000.]).logsumexp(0, false).item(),
        1000. + std::f32::consts::LN_2
    );
}

#[test]
fn sorted_topk_indices_route_gradients_back_to_selected_values() {
    let x = Tensor::of_slice(&[2., 6., 5., 3., 5., 4.])
        .reshape(&[3, 2])
        .with_grad();
    let (v, ids) = x.topk(2, 0, true);
    assert_eq!(ids, vec![1, 0, 2, 2]);
    close(&v, &[5., 6., 5., 4.]);
    v.sum_all().backward();
    close(&x.grad().unwrap(), &[0., 1., 1., 0., 1., 1.]);
    close(&x.sort(1, false).0, &[2., 6., 3., 5., 4., 5.]);
}

#[test]
fn std_is_flat_on_constant_lanes_and_scalar_dimensions_work() {
    let x = Tensor::full(&[3, 2], 2.).with_grad();
    x.std_dim(0, 1, false).sum_all().backward();
    close(&x.grad().unwrap(), &[0.; 6]);
    let scalar = Tensor::scalar(3.).squeeze_dim(0).transpose_dims(-1, 0);
    assert_eq!(scalar.std_dim(-1, 0, false).item(), 0.);
    assert!(scalar.var_dim(0, 1, true).item().is_nan());
}

#[test]
fn strided_index_selection_and_empty_slices() {
    let x = Tensor::arange(12).reshape(&[3, 4]).with_grad();
    let view = x.transpose();
    let selected = view.index_select(0, &[3, 0, 0]);
    close(&selected, &[3., 7., 11., 0., 4., 8., 0., 4., 8.]);
    selected.sum_all().backward();
    close(
        &x.grad().unwrap(),
        &[2., 0., 0., 1., 2., 0., 0., 1., 2., 0., 0., 1.],
    );
    close(&view.narrow(1, 1, 1), &[4., 5., 6., 7.]);
    let empty = Tensor::ones(&[100_000_000, 0]);
    assert_eq!(empty.narrow(1, 0, 0).numel, 0);
    assert_eq!(empty.index_select(1, &[]).numel, 0);
}
