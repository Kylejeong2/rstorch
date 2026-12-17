//! Hardware regressions. Run with `cargo test --features metal --test metal_kernels -- --ignored`.
#![cfg(all(feature = "metal", target_os = "macos"))]

use rstorch::{
    amp::{autocast, Precision},
    Device, Tensor,
};

fn input(shape: &[usize], offset: usize) -> Tensor {
    let data = (0..shape.iter().product())
        .map(|i| ((i * 13 + offset) % 43) as f32 / 37. - 0.5)
        .collect();
    Tensor::from_vec(data, shape).unwrap()
}

fn compare(expected: &Tensor, actual: &Tensor) {
    assert_eq!(expected.shape(), actual.shape());
    assert_eq!(actual.device_type(), Device::Metal);
    for (i, (&a, &b)) in expected.data().iter().zip(actual.data().iter()).enumerate() {
        assert!(
            (a - b).abs() <= 2e-5 * (1. + a.abs()),
            "at {i}, expected {a} but got {b}"
        );
    }
}

#[test]
#[ignore = "requires an Apple GPU with SIMD-group matrix support"]
fn complete_tiles_and_recycled_outputs_do_not_alias() {
    for (m, k, n) in [
        (16, 16, 16),
        (48, 80, 32),
        (48, 272, 144),
        (128, 64, 160),
        (512, 32, 128),
        (1024, 16, 512),
    ] {
        let a = input(&[2, m, k], 7);
        let b = input(&[1, k, n], 17);
        let expected = a.matmul(&b);
        let x = a.to(Device::Metal).unwrap();
        let y = b.to(Device::Metal).unwrap();
        let saved = x.matmul(&y);
        let neg = y.scalar_mul(-1.);
        // Release intermediate results while they are still in flight. Keep
        // saved alive across several explicit queue drains and reuses.
        for _ in 0..3 {
            for _ in 0..8 {
                drop(x.matmul(&neg));
            }
            Device::Metal.synchronize().unwrap();
            compare(&expected.scalar_mul(-1.), &x.matmul(&neg));
            compare(&expected, &saved);
        }
    }
}

#[test]
#[ignore = "requires Apple SIMD-group matrices and Metal language 3.1 or newer"]
fn half_inputs_handle_unaligned_batches_transposes_and_fp32_gradients() {
    for precision in [Precision::F16, Precision::BF16] {
        let a = input(&[1, 19, 35], 3).with_grad();
        let b = input(&[3, 37, 19], 13).with_grad();
        let x = a.detach().to(Device::Metal).unwrap().with_grad();
        let y = b.detach().to(Device::Metal).unwrap().with_grad();
        assert_eq!(
            a.round_to(precision).to_vec(),
            x.round_to(precision).to_vec()
        );
        let product =
            |a: &Tensor, b: &Tensor| autocast(precision, || a.transpose_dims(-1, -2).matmul_t(b));
        let expected = product(&a, &b);
        let actual = product(&x, &y);
        compare(&expected, &actual);
        let g = input(expected.shape(), 9);
        expected.backward_with_grad(&g);
        actual.backward_with_grad(&g.to(Device::Metal).unwrap());
        compare(&a.grad().unwrap(), &x.grad().unwrap());
        compare(&b.grad().unwrap(), &y.grad().unwrap());
    }
}

#[test]
#[ignore = "requires an Apple GPU with SIMD-group matrix support"]
fn long_inner_dimensions_cover_every_panel() {
    // Exact binary fractions make a missing or misplaced tile distinguishable
    // from noise. The second shape also exercises partial groups of tiles.
    let matrix = |shape: &[usize], stride: usize| {
        let values = (0..shape.iter().product())
            .map(|i| (((i * stride + i / 17) % 29) as f32 - 14.) / 64.)
            .collect();
        Tensor::from_vec(values, shape).unwrap()
    };
    for (lhs, rhs) in [
        ([1, 1024, 2064], [2, 2064, 512]),
        ([2, 576, 2112], [1, 2112, 640]),
    ] {
        let a = matrix(&lhs, 5);
        let b = matrix(&rhs, 3);
        let x = a.to(Device::Metal).unwrap();
        let y = b.to(Device::Metal).unwrap();
        let expected = a.matmul(&b);
        compare(&expected, &x.matmul(&y));
        // Reusing a completed destination must overwrite its previous contents.
        compare(&expected.scalar_mul(-1.), &x.matmul(&y.scalar_mul(-1.)));
    }
}
