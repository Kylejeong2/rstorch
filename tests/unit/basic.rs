use rstorch::Tensor;

#[test]
fn test_tensor_creation() {
    let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    assert_eq!(a.shape(), &[2, 2]);
    assert_eq!(a.ndim, 2);
    assert_eq!(a.numel, 4);
    assert_eq!(a.device, "cpu");
}

#[test]
fn test_add_interface() {
    let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let b = Tensor::from_vec(vec![4.0, 3.0, 2.0, 1.0], &[2, 2]).unwrap();
    let c = &a + &b;

    assert_eq!(c.to_vec(), vec![5.; 4]);
    assert_eq!(c.shape(), &[2, 2]);
    assert_eq!(c.ndim, 2);
}

#[test]
fn test_matmul_interface() {
    let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let b = Tensor::from_vec(vec![4.0, 3.0, 2.0, 1.0], &[2, 2]).unwrap();
    let c = a.matmul(&b);

    assert_eq!(c.to_vec(), vec![8., 5., 20., 13.]);
    assert_eq!(c.shape(), &[2, 2]);
    assert_eq!(c.ndim, 2);
}

#[test]
fn test_sum_interface() {
    let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let s = a.sum(-1, false); // Sum all elements (axis=-1 means all)

    // Sum should produce a scalar (1D tensor with 1 element)
    assert_eq!(s.shape(), &[1]);
    assert_eq!(s.ndim, 1);
}
