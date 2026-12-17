//! Graph-building derivatives for fused neural network operations.
use crate::Tensor;
use std::sync::Arc;

type Map = Arc<dyn Fn(&[f32]) -> Vec<f32> + Send + Sync>;

/// A fixed linear operator (or a fixed selection of winners for max pooling).
/// Differentiating its transpose applies the original map again. Neither
/// direction needs a dense Jacobian or a captured tensor graph.
pub(super) fn linearized(
    values: Vec<f32>,
    shape: &[usize],
    input: &Tensor,
    forward: impl Fn(&[f32]) -> Vec<f32> + Send + Sync + 'static,
    transpose: impl Fn(&[f32]) -> Vec<f32> + Send + Sync + 'static,
) -> Tensor {
    linear_op(values, shape, input, Arc::new(forward), Arc::new(transpose))
}

fn linear_op(
    values: Vec<f32>,
    shape: &[usize],
    input: &Tensor,
    forward: Map,
    transpose: Map,
) -> Tensor {
    let backward = transpose.clone();
    Tensor::from_op_with_vjp(
        values,
        shape,
        &[input],
        move |g| vec![backward(g)],
        move |args, g| {
            Ok(vec![linear_op(
                transpose(&g.data()),
                args[0].shape(),
                g,
                transpose.clone(),
                forward.clone(),
            )])
        },
    )
}

pub(super) enum Normalization {
    Layer,
    Batch,
    FrozenBatch { mean: Vec<f32>, inv: Vec<f32> },
}

/// Work in [observations, features] order. LayerNorm reduces across
/// features, BatchNorm across observations, and both share the affine VJP.
pub(super) fn norm_grad(
    args: &[Tensor],
    grad: &Tensor,
    eps: f32,
    mode: &Normalization,
) -> Result<Vec<Tensor>, String> {
    let x = &args[0];
    let w = &args[1];
    let rows = x.numel / w.numel;
    let layer = matches!(mode, Normalization::Layer);
    let matrix = |value: &Tensor| {
        if layer {
            value.reshape(&[rows, w.numel])
        } else {
            value.transpose_dims(1, -1).reshape(&[rows, w.numel])
        }
    };
    let input = matrix(x);
    let g = matrix(grad);
    let dz = g.mul(&w.reshape(&[w.numel]));
    let (dx, z) = if let Normalization::FrozenBatch { mean, inv } = mode {
        // Use the running statistics seen at forward, even if the module
        // subsequently changes mode or updates its buffers.
        let mean = Tensor::of_slice(mean).to(x.device_type())?;
        let inv = Tensor::of_slice(inv).to(x.device_type())?;
        (dz.mul(&inv), input.sub(&mean).mul(&inv))
    } else {
        let axis = i32::from(layer);
        let mean = |t: &Tensor| t.mean_dim(axis, true);
        let centered = input.sub(&mean(&input));
        let inv = (mean(&centered.square()) + eps).pow(-0.5);
        let z = centered.mul(&inv);
        let dx = dz.sub(&mean(&dz)).sub(&z.mul(&mean(&dz.mul(&z)))).mul(&inv);
        (dx, z)
    };
    let dx = if layer {
        dx.reshape(x.shape())
    } else {
        let mut shape = x.shape().to_vec();
        shape.swap(1, x.ndim - 1);
        dx.reshape(&shape).transpose_dims(1, -1)
    };
    let dw = g.mul(&z).sum_dim(0, false).reshape(w.shape());
    let db = g.sum_dim(0, false).reshape(w.shape());
    Ok(vec![dx, dw, db])
}
