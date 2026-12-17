use rstorch::{
    linalg::{cholesky, det, inv, solve, vector_norm},
    Tensor,
};

fn matrix(a: &[f32], n: usize) -> Tensor {
    Tensor::from_vec(a.to_vec(), &[n, n]).unwrap().with_grad()
}

fn close(actual: &Tensor, expected: &[f32]) {
    assert_eq!(actual.numel, expected.len());
    for (&a, &b) in actual.data().iter().zip(expected) {
        assert!(
            (a - b).abs() <= 2e-6 * (1. + b.abs()),
            "{actual} vs {expected:?}"
        );
    }
}

fn pivoted() -> Tensor {
    matrix(&[0., 2., -1., 1., -3., 2., 4., 1., -2.], 3)
}

// Reference values generated with torch.linalg on CPU, evaluated in float64.
#[test]
fn solve_matrix_rhs_reuses_pivots_for_both_gradients() {
    let a = pivoted();
    let b = Tensor::from_vec(vec![2., -1., 3., 5., 1., 1.], &[3, 2])
        .unwrap()
        .with_grad();
    let x = solve(&a, &b).unwrap();
    assert_eq!(x.shape(), b.shape());
    close(
        &x,
        &[
            2.5714286,
            1.7142857,
            31. / 7.,
            1.2857143,
            6.857143,
            3.5714285,
        ],
    );
    close(&a.matmul(&x), &b.data());

    // Backward must use the forward factorization even after a parameter update.
    a.set_data(vec![0.; 9]).unwrap();
    x.backward_with_grad(&(Tensor::arange(6).reshape(&[3, 2]) - 1.));
    close(
        &a.grad().unwrap(),
        &[
            -34.163265, -41.69388, -80.81633, -18.979591, -23.163265, -44.89796, 5.387755,
            6.897959, 12.938776,
        ],
    );
    close(
        &b.grad().unwrap(),
        &[
            6.428571, 10.285714, 3.5714285, 5.714286, -1.1428572, -1.4285715,
        ],
    );
}

#[test]
fn solve_vector_rhs_and_inverse() {
    let a = pivoted();
    let b = Tensor::of_slice(&[2., 3., 1.]).with_grad();
    let x = solve(&a, &b).unwrap();
    assert_eq!(x.shape(), [3]);
    close(&x, &[2.5714286, 31. / 7., 6.857143]);
    x.backward_with_grad(&Tensor::of_slice(&[-1., 0., 1.]));
    close(
        &a.grad().unwrap(),
        &[
            -3.3061223, -5.6938777, -8.816326, -1.8367347, -3.1632652, -4.897959, 1.1020408,
            1.8979592, 2.9387755,
        ],
    );
    close(&b.grad().unwrap(), &[1.2857143, 0.7142857, -0.4285714]);

    a.zero_grad();
    let inverse = inv(&a).unwrap();
    close(&a.matmul(&inverse), &Tensor::eye(3).data());
    inverse.square().sum_all().backward();
    close(
        &a.grad().unwrap(),
        &[
            -9.189505, -20.44315, -29.253645, -5.09621, -11.271137, -16.174927, 1.0087464,
            2.2973762, 3.2886298,
        ],
    );
}

#[test]
fn determinant_sign_and_gradient() {
    let a = pivoted();
    let d = det(&a).unwrap();
    assert_eq!(d.ndim, 0);
    close(&d, &[7.]);
    d.backward();
    close(
        &a.grad().unwrap(),
        &[4., 10., 13., 3., 4., 8., 1., -1., -2.],
    );
    assert_eq!(det(&matrix(&[0., 1., 1., 0.], 2)).unwrap().item(), -1.);
}

#[test]
fn singular_determinant_gradient_is_the_cofactor_matrix() {
    // Rank two with a dependent first, second or last column, or rank one.
    for data in [
        [0., 2., 3., 0., 4., 6., 0., 8., 3.],
        [1., 2., 3., 2., 4., 6., 4., 8., 3.],
        [1., 2., 3., 4., 5., 6., 7., 8., 9.],
        [1., 2., 3., 2., 4., 6., 4., 8., 12.],
    ] {
        let a = matrix(&data, 3);
        assert!(inv(&a).is_err());
        assert!(solve(&a, &Tensor::ones(&[3])).is_err());
        let determinant = det(&a).unwrap();
        assert_eq!(determinant.item(), 0.);
        determinant.backward();
        let mut expected = Vec::new();
        for i in 0..3 {
            for j in 0..3 {
                let minor: Vec<_> = (0..9)
                    .filter(|k| k / 3 != i && k % 3 != j)
                    .map(|k| data[k])
                    .collect();
                let sign = if (i + j) % 2 == 0 { 1. } else { -1. };
                expected.push(sign * (minor[0] * minor[3] - minor[1] * minor[2]));
            }
        }
        close(&a.grad().unwrap(), &expected);
    }
    // A dependent column with structural zeros can leave a tiny nonzero
    // residual after pivoting. It must never be treated as invertible.
    let singular = matrix(
        &[
            4., 1., 1., 0., -2., 7., 4., 3., 1., 0., 0., 0., 1., -5., -3., -2.,
        ],
        4,
    );
    assert!(inv(&singular).is_err());
    assert_eq!(det(&singular).unwrap().item(), 0.);
    let zero = matrix(&[0.], 1);
    det(&zero).unwrap().backward();
    assert_eq!(zero.grad().unwrap().item(), 1.);
}

#[test]
fn cholesky_lower_triangle_and_symmetric_backward() {
    let a = matrix(&[4., 2., -2., 2., 5., 1., -2., 1., 6.], 3);
    let l = cholesky(&a).unwrap();
    close(&l, &[2., 0., 0., 1., 2., 0., -1., 1., 2.]);
    close(&l.matmul_t(&l), &a.data());
    l.backward_with_grad(&(Tensor::arange(9).reshape(&[3, 3]) - 1.));
    close(
        &a.grad().unwrap(),
        &[
            0.359375, 0.59375, 1.8125, 0.59375, 0.4375, 0.625, 1.8125, 0.625, 1.75,
        ],
    );
}

#[test]
fn reject_invalid_shapes_nonfinite_and_non_spd_inputs() {
    let nonsquare = Tensor::ones(&[2, 3]);
    assert!(solve(&nonsquare, &Tensor::ones(&[2])).is_err());
    assert!(det(&nonsquare).is_err());
    assert!(inv(&Tensor::ones(&[2, 3, 3])).is_err());
    assert!(solve(&Tensor::eye(3), &Tensor::ones(&[2, 3])).is_err());
    assert!(solve(&Tensor::eye(1), &Tensor::of_slice(&[f32::NAN])).is_err());
    assert!(det(&matrix(&[f32::INFINITY], 1)).is_err());
    assert!(cholesky(&matrix(&[1., 2., 2., 1.], 2)).is_err());
    assert!(cholesky(&matrix(&[2., 0., 1., 2.], 2)).is_err());
    assert!(cholesky(&Tensor::ones(&[2, 2])).is_err());
}

#[test]
fn empty_and_small_scale_matrices() {
    assert_eq!(det(&Tensor::eye(0)).unwrap().item(), 1.);
    assert_eq!(inv(&Tensor::eye(0)).unwrap().shape(), [0, 0]);
    assert_eq!(cholesky(&Tensor::eye(0)).unwrap().shape(), [0, 0]);
    let a = matrix(&[1e-25, 0., 0., 1e25], 2);
    close(&det(&a).unwrap(), &[1.]);
    close(
        &solve(&a, &Tensor::of_slice(&[1e-25, 1e25])).unwrap(),
        &[1., 1.],
    );
}

#[test]
fn vector_norm_handles_zero_and_avoids_squaring_overflow() {
    let x = Tensor::of_slice(&[-3e25, 4e25]).with_grad();
    let norm = vector_norm(&x);
    close(&norm, &[5e25]);
    norm.backward();
    close(&x.grad().unwrap(), &[-0.6, 0.8]);
    let zeros = Tensor::zeros(&[2, 2]).unwrap().with_grad();
    vector_norm(&zeros).backward();
    close(&zeros.grad().unwrap(), &[0.; 4]);
}
