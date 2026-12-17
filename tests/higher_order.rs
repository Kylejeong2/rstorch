//! Nontrivial derivative fixtures were evaluated with PyTorch 2.15.0 CPU,
//! torch.autograd.grad(create_graph=True), using the f32 inputs below.
use rstorch::{
    autograd::{grad, grad_create_graph, hessian_vector_product},
    nn::functional as f,
    no_grad, Tensor,
};

fn close(t: &Tensor, expected: &[f32]) {
    assert_eq!(t.numel, expected.len());
    for (i, (&x, &want)) in t.data().iter().zip(expected).enumerate() {
        assert!(
            (x - want).abs() <= 3e-6 + want.abs() * 3e-6,
            "element {i} got {x} expected {want}"
        );
    }
}

fn derivative(output: &Tensor, input: &Tensor) -> Tensor {
    grad_create_graph(output, &[input], None)
        .unwrap()
        .remove(0)
        .unwrap()
}

#[test]
fn repeated_derivatives_reuse_saved_values_and_preserve_leaf_gradients() {
    let x = Tensor::scalar(2.).with_grad();
    let factor = Tensor::scalar(3.);
    x.square().backward();
    let a = x.pow(4.);
    let loss = &a * &factor + &a;
    x.set_data(vec![5.]).unwrap();
    factor.update_data(|w| w[0] = 10.);
    let mut y = loss;
    for expected in [128., 192., 192., 96., 0., 0.] {
        y = no_grad(|| derivative(&y, &x));
        assert_eq!(y.item(), expected);
    }
    assert_eq!(x.grad().unwrap().item(), 4.);
    assert!(a.grad().is_none());
}

#[test]
fn activation_derivatives_through_third_order() {
    let x = Tensor::of_slice(&[-0.9, -0.2, 0.1, 0.7, 1.3]).with_grad();
    let mut y = x.gelu()
        + x.silu()
        + x.sigmoid()
        + x.tanh()
        + x.sin() * x.cos()
        + x.softplus()
        + (&x + 1.5).log1p()
        + (1. + x.square()).sqrt()
        + 2. / (&x + 1.5);
    for expected in [
        [-4.7965703, 2.3782156, 3.576797, 3.9673476, 3.2859595],
        [22.125614, 5.2614336, 2.7434835, -0.90045214, -0.7983195],
        [-88.95182, -8.562559, -8.195628, -2.974424, 2.6690078],
    ] {
        y = derivative(&y.sum_all(), &x);
        close(&y, &expected);
    }
}

#[test]
fn linear_cross_entropy_hessian_and_third_derivative() {
    let x = Tensor::of_slice(&[1., -0.5, 2., 0.1, -0.4, 0.7])
        .reshape(&[3, 2])
        .with_grad();
    let w = Tensor::of_slice(&[0.1, 0.2, -1., 0.5, 0.4, -0.2])
        .reshape(&[3, 2])
        .with_grad();
    let b = Tensor::of_slice(&[0.2, -0.1, 0.4]).with_grad();
    let loss = f::cross_entropy_loss(&x.linear(&w, Some(&b)), &Tensor::of_slice(&[2., -100., 1.]));
    let v = (Tensor::arange(6) * 0.13 + 0.3).reshape(&[3, 2]);
    let vb = Tensor::arange(3) * 0.13 + 0.3;
    let hv = hessian_vector_product(&loss, &[&x, &w, &b], &[&v, &v, &vb]).unwrap();
    let [hx, hw, hb] = std::array::from_fn(|i| hv[i].as_ref().unwrap());
    close(
        hx,
        &[-0.06620141, -0.11136608, 0., 0., 0.08008251, -0.046790864],
    );
    close(
        hw,
        &[
            0.12348065,
            0.24650855,
            -0.2012276,
            -0.29526103,
            0.07774696,
            0.04875246,
        ],
    );
    close(hb, &[-0.026307665, -0.073153645, 0.099461324]);
    let projected = (hx * &v + hw * &v).sum_all() + (hb * &vb).sum_all();
    projected.backward();
    close(
        &x.grad().unwrap(),
        &[0.07534006, 0.01695543, 0., 0., 0.04194318, -0.03176939],
    );
    close(
        &w.grad().unwrap(),
        &[
            -0.012530186,
            -0.07074863,
            -0.12157123,
            -0.12037303,
            0.1341014,
            0.19112176,
        ],
    );
    close(&b.grad().unwrap(), &[-0.21708867, 0.0094594825, 0.20762925]);
}

#[test]
fn broadcast_reductions_and_permuted_views() {
    let x = Tensor::of_slice(&[0.1, 0.7, 0.2, 0.3, 0.1, 0.6])
        .reshape(&[2, 3])
        .with_grad();
    let w = Tensor::of_slice(&[0.5, 2., 3.]).with_grad();
    let loss = (&x * &w)
        .log_softmax(-1)
        .transpose()
        .square()
        .mean_dim(0, false)
        .logsumexp(0, false);
    let gs = grad_create_graph(&loss, &[&x, &w], None).unwrap();
    let gx = gs[0].as_ref().unwrap();
    let gw = gs[1].as_ref().unwrap();
    close(
        gx,
        &[
            -0.1440334,
            0.7283668,
            -0.22834982,
            -0.31274378,
            -1.1793455,
            3.6454806,
        ],
    );
    close(gw, &[-0.21645297, 0.1959611, 0.71387285]);
    let gg = grad(&(gx.sum_all() + gw.sum_all()), &[&x, &w], None);
    close(
        gg[0].as_ref().unwrap(),
        &[
            -0.3869083, -0.1830962, 1.3378521, -1.5540686, -2.4155455, 9.525455,
        ],
    );
    close(
        gg[1].as_ref().unwrap(),
        &[-1.4904714, -0.5083308, 2.8953676],
    );
}

#[test]
fn vector_products_and_arbitrary_batched_broadcasts() {
    let a = Tensor::arange(12).reshape(&[2, 1, 2, 3]).with_grad();
    let b = Tensor::arange(36).reshape(&[1, 4, 3, 3]).with_grad();
    let loss = a.matmul(&b).sum_all();
    let hv = hessian_vector_product(
        &loss,
        &[&a, &b],
        &[&a.ones_like().unwrap(), &b.ones_like().unwrap()],
    )
    .unwrap();
    close(hv[0].as_ref().unwrap(), &[12.; 12]);
    close(hv[1].as_ref().unwrap(), &[4.; 36]);
    let v = Tensor::of_slice(&[1., 2., 3.]).with_grad();
    let inner = v.matmul(&v);
    let g = derivative(&inner, &v);
    close(&g, &[2., 4., 6.]);
    close(&derivative(&g.sum_all(), &v), &[2.; 3]);
    for y in [a.matmul(&v), v.matmul(&b), b.matmul_t(&v)] {
        let loss = y.square().sum_all();
        let first = grad(&loss, &[&v], None);
        close(&derivative(&loss, &v), &first[0].as_ref().unwrap().data());
    }
}

#[test]
fn prefix_and_suffix_gradients_at_exact_zeros() {
    let x = Tensor::of_slice(&[0., 0.7, -0.3, 1., -0.8, 0.])
        .reshape(&[2, 3])
        .with_grad();
    let mut z = x.prod_dim(-1, false);
    for expected in [
        [-0.21, 0., 0., 0., 0., -0.8],
        [0.4, -0.3, 0.7, -0.8, 1., 0.2],
        [2.; 6],
    ] {
        z = derivative(&z.sum_all(), &x);
        close(&z, &expected);
    }
}

#[test]
fn repeated_indices_and_differentiable_upstream() {
    let x = Tensor::of_slice(&[1., 2., 3.]).with_grad();
    let v = Tensor::of_slice(&[2., 3., 4.]).with_grad();
    let y = x.index_select(0, &[2, 0, 2]).square();
    let g = grad_create_graph(&y, &[&x, &x], Some(&v)).unwrap();
    let gx = g[0].as_ref().unwrap();
    assert!(gx.is_same(g[1].as_ref().unwrap()));
    close(gx, &[6., 0., 36.]);
    let mixed = grad_create_graph(&gx.sum_all(), &[&x, &v], None).unwrap();
    close(mixed[0].as_ref().unwrap(), &[6., 0., 12.]);
    close(mixed[1].as_ref().unwrap(), &[6., 2., 6.]);
    let third = derivative(&mixed[0].as_ref().unwrap().sum_all(), &v);
    close(&third, &[2.; 3]);
}

#[test]
fn disconnected_inputs_unsupported_branches_and_invalid_seeds() {
    let a = Tensor::scalar(1.).with_grad();
    let b = Tensor::scalar(3.).with_grad();
    let c = Tensor::scalar(2.).with_grad();
    let opaque = Tensor::from_op(vec![1.], &[], &[&a], |g| vec![g.to_vec()]);
    let y = &opaque + b.square();
    let g = grad_create_graph(&y, &[&b, &c], None).unwrap();
    assert_eq!(g[0].as_ref().unwrap().item(), 6.);
    assert!(g[1].is_none());
    assert!(grad_create_graph(&y, &[&a], None)
        .unwrap_err()
        .contains("unsupported"));
    assert!(grad_create_graph(&y, &[&b], Some(&Tensor::ones(&[1]))).is_err());
    assert!(grad_create_graph(&b.expand(&[2]), &[&b], None).is_err());
    assert!(grad_create_graph(&y, &[&c.detach()], None).is_err());
    assert!(hessian_vector_product(&y, &[&b], &[]).is_err());
}

#[test]
fn pointwise_losses_have_correct_mixed_partials() {
    let x = Tensor::of_slice(&[0., 1.]).with_grad();
    let y = Tensor::of_slice(&[1., 0.]).with_grad();
    for (loss, expected) in [
        (f::binary_cross_entropy_with_logits(&x, &y), [-0.5; 2]),
        (f::mse_loss(&x, &y), [-1.; 2]),
    ] {
        let dx = derivative(&loss, &x);
        close(&derivative(&dx.sum_all(), &y), &expected);
    }
}

#[test]
fn captured_autocast_precision_survives_nested_scopes() {
    use rstorch::amp::{autocast, current_precision, Precision};
    let x = Tensor::of_slice(&[0.34375, 1.0017, -0.1007, 0.1799])
        .reshape(&[2, 2])
        .with_grad();
    let w = Tensor::of_slice(&[0.1123, 1.1234])
        .reshape(&[2, 1])
        .with_grad();
    for precision in [Precision::F32, Precision::F16, Precision::BF16] {
        let loss = autocast(precision, || x.matmul(&w).square().sum_all());
        let reference = grad(&loss, &[&x, &w], None);
        autocast(Precision::BF16, || {
            let actual = grad_create_graph(&loss, &[&x, &w], None).unwrap();
            for (a, b) in actual.iter().zip(&reference) {
                close(a.as_ref().unwrap(), &b.as_ref().unwrap().data());
            }
            let dx = actual[0].as_ref().unwrap();
            let hx = derivative(&dx.sum_all(), &x);
            let expected = grad(&dx.sum_all(), &[&x], None);
            close(&hx, &expected[0].as_ref().unwrap().data());
            assert_eq!(current_precision(), Precision::BF16);
        });
    }
}

#[test]
fn empty_shapes_scalars_and_explicit_zero_curvature() {
    let x = Tensor::zeros(&[2, 0]).unwrap().with_grad();
    let loss = x.prod_dim(1, false).sum_all();
    assert_eq!(derivative(&loss, &x).shape(), &[2, 0]);
    let x = Tensor::scalar(2.).with_grad();
    let loss = x.expand(&[2, 3]).square().mean_dim(-1, false).sum_all();
    let h = hessian_vector_product(&loss, &[&x], &[&Tensor::scalar(1.)]).unwrap();
    assert_eq!(h[0].as_ref().unwrap().item(), 4.);
    let y = (&x * 3. + 1.).relu().abs();
    assert_eq!(derivative(&derivative(&y, &x), &x).item(), 0.);
    let t = Tensor::scalar(1.);
    let y = f::l1_loss(&x, &t);
    assert_eq!(derivative(&derivative(&y, &x), &x).item(), 0.);
}

#[test]
fn seeded_values_freezing_and_view_snapshots() {
    let mut coefficient = Tensor::scalar(2.).with_grad();
    let x = Tensor::arange(6).reshape(&[2, 3]).with_grad();
    let view = x.transpose();
    let loss = (view.pow(3.) * &coefficient).sum_all();
    x.update_data(|v| v.fill(-1.));
    coefficient.set_requires_grad(false);
    let g = derivative(&loss, &x);
    close(&g, &[0., 6., 24., 54., 96., 150.]);
    close(
        &derivative(&g.sum_all(), &x),
        &[0., 12., 24., 36., 48., 60.],
    );
    assert!(grad_create_graph(&loss, &[&coefficient], None).is_err());
    assert!(coefficient.grad().is_none());

    // A frozen alias is constant on edges recorded during the freeze, even
    // if its other handle starts tracking gradients again before backward.
    let mut alias = coefficient.clone();
    alias.set_requires_grad(true);
    coefficient.set_requires_grad(false);
    let y = x.square() * &alias;
    coefficient.set_requires_grad(true);
    let g = grad_create_graph(&y.sum_all(), &[&coefficient, &x], None).unwrap();
    assert!(g[0].is_none());
    let dx = g[1].as_ref().unwrap();
    close(dx, &[-4.; 6]);
    assert!(grad_create_graph(&dx.sum_all(), &[&coefficient], None).unwrap()[0].is_none());
}

#[cfg(any(all(feature = "metal", target_os = "macos"), feature = "cuda"))]
#[test]
fn device_resident_hessian_matches_cpu() {
    use rstorch::{device::readback_bytes, Device};
    let compute = |device: Device| {
        let x = (Tensor::arange(12) / 7.)
            .reshape(&[4, 3])
            .to(device)
            .unwrap()
            .with_grad();
        let v = (Tensor::arange(12) / 3.)
            .reshape(&[4, 3])
            .to(device)
            .unwrap();
        let w = ((Tensor::arange(9) - 4.) / 7.)
            .reshape(&[3, 3])
            .to(device)
            .unwrap();
        let before = readback_bytes();
        let loss = x
            .matmul(&w)
            .relu()
            .abs()
            .tanh()
            .log_softmax(-1)
            .square()
            .mean_all();
        let hv = hessian_vector_product(&loss, &[&x], &[&v])
            .unwrap()
            .remove(0)
            .unwrap();
        assert_eq!(hv.device_type(), device);
        assert_eq!(before, readback_bytes());
        hv
    };
    let reference = compute(Device::Cpu).to_vec();
    for device in [Device::Metal, Device::Cuda] {
        if device.is_available() {
            close(&compute(device), &reference);
        }
    }
}

#[test]
fn custom_vjp_preserves_saved_operands_and_reports_failures() {
    let x = Tensor::scalar(2.).with_grad();
    let weight = Tensor::scalar(3.);
    let y = Tensor::from_op_with_vjp(
        vec![24.],
        &[],
        &[&x, &weight],
        |g| vec![vec![36. * g[0]], vec![]],
        |inputs, g| {
            let x = &inputs[0];
            let w = &inputs[1];
            Ok(vec![g * x.square() * w * 3., g * x.pow(3.)])
        },
    );
    x.set_data(vec![7.]).unwrap();
    weight.set_data(vec![11.]).unwrap();
    let dx = derivative(&y, &x);
    assert_eq!(dx.item(), 36.);
    assert_eq!(derivative(&dx, &x).item(), 36.);
    assert_eq!(derivative(&derivative(&dx, &x), &x).item(), 18.);
    y.backward();
    assert_eq!(x.grad().unwrap().item(), 36.);

    for (kind, expected) in [(0, "number"), (1, "shape"), (2, "undefined at zero")] {
        let op = Tensor::from_op_with_vjp(
            vec![1.],
            &[],
            &[&x, &weight],
            |_| unreachable!(),
            move |_, _| match kind {
                0 => Ok(vec![]),
                1 => Ok(vec![Tensor::scalar(1.), Tensor::ones(&[1])]),
                _ => Err("undefined at zero".into()),
            },
        );
        let err = grad_create_graph(&op, &[&x], None).unwrap_err();
        assert!(err.contains(expected), "{err}");
    }
}

#[test]
fn differentiable_linalg_matches_torch_through_third_order() {
    use rstorch::linalg::{cholesky, det, inv, solve, vector_norm};
    let a = Tensor::of_slice(&[3., 1., 1., 2.])
        .reshape(&[2, 2])
        .with_grad();
    let v = Tensor::of_slice(&[1., 0.7, 0.7, -0.5]).reshape(&[2, 2]);
    let b = Tensor::of_slice(&[0.3, -0.5]).with_grad();
    let vb = Tensor::of_slice(&[0.4, 0.2]);
    let y = solve(&a, &b).unwrap().square().sum_all();
    let hv = hessian_vector_product(&y, &[&a, &b], &[&v, &vb]).unwrap();
    let (ha, hb) = (hv[0].as_ref().unwrap(), hv[1].as_ref().unwrap());
    close(ha, &[-0.13884802, 0.17606401, 0.23121603, -0.29524803]);
    close(hb, &[0.34080002, -0.5792]);
    let third = grad_create_graph(
        &((ha * &v).sum_all() + (hb * &vb).sum_all()),
        &[&a, &b],
        None,
    )
    .unwrap();
    close(
        third[0].as_ref().unwrap(),
        &[-0.2259437, 0.32383746, 0.45224518, -0.6573498],
    );
    close(third[1].as_ref().unwrap(), &[0.37520003, -0.95036805]);

    for (y, second, third) in [
        (
            inv(&a).unwrap().square().sum_all(),
            [-0.19040005, 0.4912001, 0.49120012, -0.9376002],
            [-0.60185623, 1.0202882, 1.0202882, -2.0496645],
        ),
        (
            det(&a).unwrap().square(),
            [-8.600001, -5.2, -5.199999, 4.5999985],
            [-6.119998, 6.48, 6.48, -15.48],
        ),
        (
            cholesky(&a).unwrap().sum_all(),
            [-0.024754696, -0.1285845, -0.1285845, 0.09940657],
            [0.0677142, 0.002328822, 0.002328821, 0.0869571],
        ),
        (
            vector_norm(&a),
            [0.08262366, 0.12221413, 0.12221413, -0.2461496],
            [-0.11281571, -0.080523625, -0.080523625, 0.061348043],
        ),
    ] {
        let hv = hessian_vector_product(&y, &[&a], &[&v])
            .unwrap()
            .remove(0)
            .unwrap();
        close(&hv, &second);
        close(&derivative(&(hv * &v).sum_all(), &a), &third);
    }
}

#[test]
fn singular_determinant_preserves_mixed_partials_and_norm_rejects_origin() {
    use rstorch::linalg::{det, vector_norm};
    for data in [[0.; 4], [1., 2., 3., 6.]] {
        let x = Tensor::of_slice(&data).reshape(&[2, 2]).with_grad();
        let v = Tensor::arange(4).reshape(&[2, 2]);
        let y = det(&x).unwrap();
        assert_eq!(y.item(), 0.);
        close(&derivative(&y, &x), &[data[3], -data[2], -data[1], data[0]]);
        let hv = hessian_vector_product(&y, &[&x], &[&v])
            .unwrap()
            .remove(0)
            .unwrap();
        close(&hv, &[3., -2., -1., 0.]);
    }
    // det(t I) = t³, so the third directional partial at zero is six.
    let zero = Tensor::zeros(&[3, 3]).unwrap().with_grad();
    let eye = Tensor::eye(3);
    let hv = hessian_vector_product(&det(&zero).unwrap(), &[&zero], &[&eye])
        .unwrap()
        .remove(0)
        .unwrap();
    close(&hv, &[0.; 9]);
    close(
        &derivative(&(hv * &eye).sum_all(), &zero),
        &(&eye * 2.).data(),
    );
    let norm = vector_norm(&zero);
    let err = grad_create_graph(&norm, &[&zero], None).unwrap_err();
    assert!(err.contains("nonzero norm"), "{err}");
    let large = Tensor::of_slice(&[3e25, 4e25]).with_grad();
    close(&derivative(&vector_norm(&large), &large), &[0.6, 0.8]);
}
