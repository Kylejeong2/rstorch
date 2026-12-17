use rstorch::{sparse::SparseMatrix, Tensor};

fn example() -> (SparseMatrix, Tensor) {
    let v = Tensor::of_slice(&[1., 2., -1., 3., -2., 4., -0.5]).with_grad();
    let a = SparseMatrix::coo(&[2, 0, 2, 0, 2, 3, 0], &[0, 3, 0, 1, 2, 4, 3], &v, [4, 5]).unwrap();
    (a, v)
}

#[test]
fn canonical_order_preserves_explicit_zeros_and_empty_rows() {
    let (a, _) = example();
    assert_eq!(a.nnz(), 7);
    assert!(!a.is_coalesced());
    let merged = a.coalesce();
    assert!(merged.is_coalesced());
    assert_eq!(merged.row_indices().unwrap(), [0, 0, 2, 2, 3]);
    assert_eq!(merged.col_indices(), [1, 3, 0, 2, 4]);
    assert_eq!(merged.values().to_vec(), [3., 1.5, 0., -2., 4.]);
    let csr = a.to_csr().unwrap();
    assert_eq!(csr.crow_indices().unwrap(), [0, 2, 2, 4, 5]);
    assert_eq!(csr.to_coo().row_indices(), merged.row_indices());
    assert_eq!(
        csr.to_dense().unwrap().to_vec(),
        a.to_dense().unwrap().to_vec()
    );
}

// Reference outputs from torch.sparse.mm on f32 CPU for COO and CSR.
#[test]
fn sparse_matmul_matches_pytorch_with_a_strided_rhs_and_both_gradients() {
    for compressed in [false, true] {
        let (a, v) = example();
        let a = if compressed { a.to_csr().unwrap() } else { a };
        let x = Tensor::arange(10).reshape(&[2, 5]).transpose().with_grad();
        let y = a.matmul(&x).unwrap();
        assert_eq!(y.shape(), [4, 2]);
        assert_eq!(y.to_vec(), [7.5, 30., 0., 0., -4., -14., 16., 36.]);
        // Updates between forward and backward must preserve the saved inputs.
        v.set_data(vec![0.; 7]).unwrap();
        x.set_data(vec![0.; 10]).unwrap();
        let g = Tensor::of_slice(&[1., -2., 0., 3., 1., 4., 0.5, -0.5]).reshape(&[4, 2]);
        y.backward_with_grad(&g);
        assert_eq!(
            v.grad().unwrap().to_vec(),
            [20., -13., 20., -11., 30., -2.5, -13.]
        );
        assert_eq!(
            x.grad().unwrap().to_vec(),
            [0., 0., 3., -6., -2., -8., 1.5, -3., 2., -2.]
        );
    }
}

#[test]
fn transpose_and_scatter_route_gradients_to_duplicate_coordinates() {
    let (a, v) = example();
    let dense = a.to_dense().unwrap();
    let t = a.to_csr().unwrap().transpose();
    assert_eq!(t.shape(), [5, 4]);
    let via_csr = t.to_dense().unwrap();
    assert_eq!(via_csr.to_vec(), dense.transpose().to_vec());
    let loss = (via_csr + dense.transpose()) * Tensor::arange(20).reshape(&[5, 4]);
    loss.sum_all().backward();
    assert_eq!(v.grad().unwrap().to_vec(), [4., 24., 4., 8., 20., 38., 24.]);
}

#[test]
fn large_sparse_vector_product_only_needs_linear_storage() {
    let n = 100_000;
    let v = Tensor::of_slice(&[2., -1.]).with_grad();
    let a = SparseMatrix::coo(&[n - 1, 3], &[2, n - 1], &v, [n, n]).unwrap();
    let y = a.matmul(&Tensor::arange(n)).unwrap();
    assert_eq!(y.shape(), [n]);
    assert_eq!(y.data()[n - 1], 4.);
    assert_eq!(y.data()[3], -99999.);
    y.sum_all().backward();
    assert_eq!(v.grad().unwrap().to_vec(), [2., 99999.]);
}

#[test]
fn empty_rows_and_empty_dimensions_still_have_correct_gradient_shapes() {
    let v = Tensor::of_slice(&[]).with_grad();
    let a = SparseMatrix::csr(&[0, 0, 0], &[], &v, [2, 0]).unwrap();
    let x = Tensor::ones(&[0, 4]).with_grad();
    let y = a.matmul(&x).unwrap();
    assert_eq!(y.shape(), [2, 4]);
    assert_eq!(y.to_vec(), [0.; 8]);
    y.sum_all().backward();
    assert_eq!(x.grad().unwrap().shape(), [0, 4]);
    assert_eq!(v.grad().unwrap().shape(), [0]);
    let b = a.transpose().to_csr().unwrap();
    assert_eq!(b.crow_indices().unwrap(), [0]);
    assert_eq!(b.matmul(&Tensor::ones(&[2])).unwrap().shape(), [0]);
}

#[test]
fn invalid_sparse_layouts_and_shapes_are_rejected() {
    let v = Tensor::ones(&[2]);
    assert!(SparseMatrix::coo(&[0, 2], &[0, 1], &v, [2, 2]).is_err());
    assert!(SparseMatrix::coo(&[0], &[0, 1], &v, [2, 2]).is_err());
    assert!(SparseMatrix::coo(&[0, 0], &[0, 2], &v, [2, 2]).is_err());
    assert!(SparseMatrix::coo(&[0, 0], &[0, 1], &v.unsqueeze(1), [2, 2]).is_err());
    for offsets in [&[0, 3, 2], &[1, 1, 2], &[0, 0, 1]] {
        assert!(SparseMatrix::csr(offsets, &[0, 1], &v, [2, 2]).is_err());
    }
    assert!(SparseMatrix::csr(&[0, 2, 2], &[1, 1], &v, [2, 2]).is_err());
    let a = SparseMatrix::coo(&[0, 1], &[0, 1], &v, [usize::MAX, 2]).unwrap();
    assert!(a.to_csr().is_err());
    assert!(a.to_dense().is_err());
    assert!(a.matmul(&Tensor::ones(&[2])).is_err());
    assert!(a.matmul(&Tensor::ones(&[3])).is_err());
}

#[test]
fn sparse_hessian_matches_materialized_product_with_duplicates() -> Result<(), String> {
    let (matrix, v) = example();
    let x = (Tensor::arange(10) * 0.125).reshape(&[5, 2]).with_grad();
    let csr = matrix.to_csr()?;
    let second = |out: Tensor| {
        rstorch::autograd::hessian_vector_product(
            &out.square().sum_all(),
            &[&v, &x],
            &[&Tensor::ones(v.shape()), &Tensor::ones(x.shape())],
        )
    };
    let dense = second(matrix.to_dense()?.matmul(&x))?;
    for sparse in [matrix, csr] {
        let actual = second(sparse.matmul(&x)?)?;
        for (a, b) in actual.iter().zip(&dense) {
            assert_eq!(a.as_ref().unwrap().to_vec(), b.as_ref().unwrap().to_vec());
        }
    }
    Ok(())
}
