//! Numerical kernel regressions. Wall-clock measurements live in examples/bench.rs.
use rstorch::Tensor;

#[test]
fn cpu_storage_and_invalid_devices() {
    for n in [4, 1_000, 10_000, 50_000, 100_000, 200_000] {
        let values: Vec<_> = (0..n).map(|i| i as f32).collect();
        let t = Tensor::from_vec_device(values.clone(), &[n / 4, 4], "cpu").unwrap();
        assert_eq!(t.device, "cpu");
        assert_eq!(t.to_vec(), values);
        let z = &t + &t * 2.;
        for (&x, &y) in z.data().iter().zip(&values) {
            assert_eq!(x, 3. * y);
        }
    }
    for name in ["cuda:-1", "unsupported", "mps:4", ""] {
        assert!(Tensor::from_vec_device(vec![1.], &[1], name).is_err());
    }
    assert!(Tensor::zeros(&[usize::MAX, 2]).is_err());
}

#[test]
fn arithmetic_and_activations() {
    let a = Tensor::arange(8192).sin();
    let b = Tensor::arange(8192).cos();
    let z = &a + &b;
    let p = &a * &b;
    let scaled = &a * std::f32::consts::PI;
    let relu = a.relu();
    let sigmoid = b.sigmoid();
    for (i, (&x, &y)) in a.data().iter().zip(b.data().iter()).enumerate() {
        assert_eq!(z.data()[i], x + y);
        assert_eq!(p.data()[i], x * y);
        assert_eq!(scaled.data()[i], x * std::f32::consts::PI);
        assert_eq!(relu.data()[i], x.max(0.));
        assert!((sigmoid.data()[i] - 1. / (1. + (-y).exp())).abs() < 1e-6);
    }
}

#[test]
fn matrix_products_match_scalar_reference() {
    for (batch, m, k, n) in [(10, 20, 15, 20), (1, 100, 50, 100), (2, 135, 141, 121)] {
        let x = Tensor::arange(batch * m * k).sin().reshape(&[batch, m, k]);
        let w = Tensor::arange(k * n).cos().reshape(&[k, n]);
        let z = x.matmul(&w);
        assert_eq!(z.shape(), &[batch, m, n]);
        let (a, b) = (x.data(), w.data());
        for (i, &v) in z.data().iter().enumerate() {
            let reference = (0..k)
                .map(|j| a[i / n * k + j] as f64 * b[j * n + i % n] as f64)
                .sum::<f64>();
            assert!((v - reference as f32).abs() < 1e-4);
        }
    }
}

#[test]
fn stable_batched_softmax_and_reductions() {
    let a = Tensor::arange(65536).reshape(&[256, 256]);
    assert_eq!(a.sum_all().item(), 65535. * 32768.);
    let rows = a.softmax(1).sum_dim(1, true);
    assert_eq!(rows.shape(), &[256, 1]);
    assert!(rows.data().iter().all(|x| (x - 1.).abs() < 1e-6));
    assert_eq!(a.sum_dim(0, false).data()[1], 256. * (1. + 127.5 * 256.));
    let logits = Tensor::of_slice(&[1000., -1000., 0., -500.]).reshape(&[2, 2]);
    assert_eq!(logits.log_softmax(-1).to_vec(), vec![0., -2000., 0., -500.]);
}

#[test]
fn parallel_linear_handles_partial_tiles_and_accumulates_gradients() {
    let (m, k, n) = (211, 271, 317);
    let x = Tensor::ones(&[m, k]).with_grad();
    let w = Tensor::ones(&[n, k]).with_grad();
    let bias = Tensor::full(&[n], 2.).with_grad();
    let logits = x.linear(&w, Some(&bias));
    assert_eq!(logits.shape(), &[m, n]);
    assert!(logits.data().iter().all(|&v| v == k as f32 + 2.));
    logits.sum_all().backward();
    assert!(x.grad().unwrap().data().iter().all(|&v| v == n as f32));
    assert!(w.grad().unwrap().data().iter().all(|&v| v == m as f32));
    assert!(bias.grad().unwrap().data().iter().all(|&v| v == m as f32));
}

#[test]
fn parallel_products_preserve_row_offsets_and_transposed_gradients() {
    let (m, k, n) = (211, 271, 317);
    let matrix = |rows: usize, cols: usize, period: usize| {
        let data = (0..rows * cols)
            .map(|i| (i % period) as f32 - (period / 2) as f32)
            .collect();
        Tensor::from_vec(data, &[rows, cols]).unwrap()
    };
    let x = matrix(m, k, 17).with_grad();
    let w = matrix(n, k, 13).with_grad();
    let upstream = matrix(m, n, 19);
    let y = x.matmul_t(&w);
    y.backward_with_grad(&upstream);
    let (a, b, g) = (x.data(), w.data(), upstream.data());
    let (dx, dw) = (x.grad().unwrap().data(), w.grad().unwrap().data());
    let out = y.data();
    // Integer entries keep the sums exact. Sample every row, including tile edges.
    for i in 0..m {
        for j in [0, 31, 32, 63, 64, n - 1] {
            let expected: f32 = (0..k).map(|t| a[i * k + t] * b[j * k + t]).sum();
            assert_eq!(out[i * n + j], expected);
        }
        for t in [0, 31, 64, k - 1] {
            let expected: f32 = (0..n).map(|j| g[i * n + j] * b[j * k + t]).sum();
            assert_eq!(dx[i * k + t], expected);
        }
    }
    for j in 0..n {
        for t in [0, 31, 64, k - 1] {
            let expected: f32 = (0..m).map(|i| g[i * n + j] * a[i * k + t]).sum();
            assert_eq!(dw[j * k + t], expected);
        }
    }
}

#[test]
fn matrix_panels_tail_stripes_and_strided_fallbacks() {
    // Sparse selection of matrix shapes covers 16 x 64 tiles, depth panel
    // remainders, uneven worker stripes and one-element tails on each axis.
    for (m, k, n) in [
        (16, 512, 64),
        (32, 784, 128),
        (48, 1552, 192),
        (144, 1040, 256),
        (49, 512, 128),
        (48, 513, 128),
        (48, 512, 129),
    ] {
        let values = |len: usize, step: usize| {
            (0..len)
                .map(|i| (((i * step + i / 5) % 29) as f32 - 14.) / 16.)
                .collect()
        };
        let a = Tensor::from_vec(values(m * k, 7), &[m, k]).unwrap();
        let b = Tensor::from_vec(values(k * n, 11), &[k, n]).unwrap();
        let out = a.matmul(&b);
        let x = a.data();
        let w = b.data();
        let y = out.data();
        for r in 0..m {
            for c in 0..n {
                let reference: f32 = (0..k).map(|j| x[r * k + j] * w[j * n + c]).sum();
                assert_eq!(y[r * n + c], reference, "shape {m}x{k}x{n}, cell {r}x{c}");
            }
        }
        // A physically transposed input is routed to the strided kernel.
        // These binary fractions make every multiply and sum exact in f32.
        let strided = a.transpose().contiguous().transpose();
        assert_eq!(*strided.matmul(&b).data(), *y);
        let transposed = b.transpose().contiguous();
        assert_eq!(*a.matmul_t(&transposed).data(), *y);
        assert_eq!(*a.matmul_t(&b.transpose()).data(), *y);
    }
}
