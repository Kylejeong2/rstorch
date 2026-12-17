//! Compatibility adapters for callers that supply `ndarray` values directly.
//! Normal training records operations on [Tensor] and never enters these adapters.

use crate::{nn::functional, with_grad, Tensor};
use ndarray::{ArrayD, Axis, IxDyn};

pub trait Backward {
    /// Return one gradient per input, in input order.
    fn backward(&self, gradient: &ArrayD<f32>) -> Vec<ArrayD<f32>>;
}

fn tensor(array: &ArrayD<f32>) -> Tensor {
    // ndarray views and owned arrays may have nonstandard strides.
    Tensor::from_vec(array.iter().copied().collect(), array.shape()).expect("invalid array shape")
}

/// Delegate value-dependent derivatives and broadcast accumulation to the
/// native graph. Local leaves keep these calls independent of surrounding code.
fn differentiate<const N: usize>(
    inputs: [&ArrayD<f32>; N],
    seed: &ArrayD<f32>,
    forward: impl FnOnce(&[Tensor; N]) -> Tensor,
) -> Vec<ArrayD<f32>> {
    let leaves = inputs.map(|x| tensor(x).with_grad());
    let output = with_grad(|| forward(&leaves));
    output.backward_with_grad(&tensor(seed));
    leaves
        .iter()
        .map(|x| {
            let grad = x.grad().expect("input was unused");
            ArrayD::from_shape_vec(IxDyn(x.shape()), grad.to_vec()).expect("invalid gradient shape")
        })
        .collect()
}

/// Addition and subtraction only have input shapes. Avoid allocating operands.
fn sum_to(gradient: &ArrayD<f32>, shape: &[usize]) -> ArrayD<f32> {
    assert!(gradient.ndim() >= shape.len(), "invalid broadcast rank");
    let mut result = gradient.clone();
    while result.ndim() > shape.len() {
        result = result.sum_axis(Axis(0));
    }
    for (axis, &dim) in shape.iter().enumerate() {
        if dim == 1 && result.shape()[axis] != 1 {
            result = result.sum_axis(Axis(axis)).insert_axis(Axis(axis));
        }
    }
    assert_eq!(result.shape(), shape, "invalid broadcast shape");
    result
}

#[derive(Debug, Default, Clone, Copy)]
pub struct AddBackward;

impl Backward for AddBackward {
    fn backward(&self, gradient: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
        vec![gradient.clone(), gradient.clone()]
    }
}

#[derive(Debug, Clone)]
pub struct AddBroadcastedBackward {
    pub x_shape: Vec<usize>,
    pub y_shape: Vec<usize>,
}

impl Backward for AddBroadcastedBackward {
    fn backward(&self, gradient: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
        vec![
            sum_to(gradient, &self.x_shape),
            sum_to(gradient, &self.y_shape),
        ]
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct SubBackward;

impl Backward for SubBackward {
    fn backward(&self, gradient: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
        vec![gradient.clone(), -gradient]
    }
}

#[derive(Debug, Clone)]
pub struct SubBroadcastedBackward {
    pub x_shape: Vec<usize>,
    pub y_shape: Vec<usize>,
}

impl Backward for SubBroadcastedBackward {
    fn backward(&self, gradient: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
        vec![
            sum_to(gradient, &self.x_shape),
            -sum_to(gradient, &self.y_shape),
        ]
    }
}

#[derive(Debug, Clone)]
pub struct ScalarMulBackward {
    pub scalar: f32,
}

impl Backward for ScalarMulBackward {
    fn backward(&self, gradient: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
        vec![gradient * self.scalar]
    }
}

#[derive(Debug, Clone)]
pub struct ElementwiseMulBackward {
    pub x: ArrayD<f32>,
    pub y: ArrayD<f32>,
}

impl Backward for ElementwiseMulBackward {
    fn backward(&self, gradient: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
        differentiate([&self.x, &self.y], gradient, |[x, y]| x.mul(y))
    }
}

#[derive(Debug, Clone)]
pub struct MatmulBackward {
    pub x: ArrayD<f32>,
    pub y: ArrayD<f32>,
}

impl Backward for MatmulBackward {
    fn backward(&self, gradient: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
        differentiate([&self.x, &self.y], gradient, |[x, y]| x.matmul(y))
    }
}

#[derive(Debug, Clone)]
pub struct PowBackward {
    pub base: ArrayD<f32>,
    pub exponent: ArrayD<f32>,
}

impl Backward for PowBackward {
    fn backward(&self, gradient: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
        differentiate([&self.base, &self.exponent], gradient, |[x, y]| {
            x.pow_tensor(y)
        })
    }
}

#[derive(Debug, Clone)]
pub struct LogBackward {
    pub x: ArrayD<f32>,
}

impl Backward for LogBackward {
    fn backward(&self, gradient: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
        vec![gradient / &self.x]
    }
}

#[derive(Debug, Clone)]
pub struct SumBackward {
    pub input_shape: Vec<usize>,
    pub axis: Option<usize>,
    pub keepdim: bool,
}

fn scalar(gradient: &ArrayD<f32>) -> f32 {
    assert_eq!(gradient.len(), 1, "expected a scalar gradient");
    *gradient.first().unwrap()
}

impl Backward for SumBackward {
    fn backward(&self, gradient: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
        let Some(axis) = self.axis else {
            return vec![ArrayD::from_elem(
                IxDyn(&self.input_shape),
                scalar(gradient),
            )];
        };
        let mut shape = self.input_shape.clone();
        shape[axis] = 1;
        let expanded = if self.keepdim {
            gradient.view()
        } else {
            gradient.view().insert_axis(Axis(axis))
        };
        assert_eq!(expanded.shape(), shape, "invalid sum gradient shape");
        vec![expanded
            .broadcast(IxDyn(&self.input_shape))
            .unwrap()
            .to_owned()]
    }
}

#[derive(Debug, Clone)]
pub struct ReshapeBackward {
    pub input_shape: Vec<usize>,
}

impl Backward for ReshapeBackward {
    fn backward(&self, gradient: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
        vec![
            ArrayD::from_shape_vec(IxDyn(&self.input_shape), gradient.iter().copied().collect())
                .expect("invalid reshape gradient shape"),
        ]
    }
}

#[derive(Debug, Clone)]
pub struct TransposeBackward {
    pub axis1: usize,
    pub axis2: usize,
}

impl Backward for TransposeBackward {
    fn backward(&self, gradient: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
        let mut result = gradient.clone();
        result.swap_axes(self.axis1, self.axis2);
        vec![result]
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct TBackward;

impl Backward for TBackward {
    fn backward(&self, gradient: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
        vec![gradient.clone().reversed_axes()]
    }
}

#[derive(Debug, Clone)]
pub struct DivisionBackward {
    pub x: ArrayD<f32>,
    pub y: ArrayD<f32>,
}

impl Backward for DivisionBackward {
    fn backward(&self, gradient: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
        differentiate([&self.x, &self.y], gradient, |[x, y]| x.div(y))
    }
}

#[derive(Debug, Clone)]
pub struct SinBackward {
    pub x: ArrayD<f32>,
}

impl Backward for SinBackward {
    fn backward(&self, gradient: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
        vec![gradient * self.x.mapv(f32::cos)]
    }
}

#[derive(Debug, Clone)]
pub struct CosBackward {
    pub x: ArrayD<f32>,
}

impl Backward for CosBackward {
    fn backward(&self, gradient: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
        vec![-gradient * self.x.mapv(f32::sin)]
    }
}

/// Indexed extrema select the first occurrence. A global value-only reduction
/// splits its incoming gradient evenly across all exact ties.
fn extrema(
    input: &ArrayD<f32>,
    gradient: &ArrayD<f32>,
    axis: Option<usize>,
    keepdim: bool,
    max: bool,
) -> Vec<ArrayD<f32>> {
    if let Some(axis) = axis {
        let dim = i32::try_from(axis).expect("invalid dimension");
        return differentiate([input], gradient, |[x]| {
            if max {
                x.max_dim(dim, keepdim).0
            } else {
                x.min_dim(dim, keepdim).0
            }
        });
    }
    let best = input
        .iter()
        .copied()
        .reduce(|a, b| {
            if b.is_nan() || if max { b > a } else { b < a } {
                b
            } else {
                a
            }
        })
        .expect("empty reduction");
    let selected = |x: f32| x == best || (x.is_nan() && best.is_nan());
    let count = input.iter().filter(|&&x| selected(x)).count();
    let share = scalar(gradient) / count as f32;
    vec![input.mapv(|x| if selected(x) { share } else { 0.0 })]
}

#[derive(Debug, Clone)]
pub struct MaxBackward {
    pub input: ArrayD<f32>,
    pub axis: Option<usize>,
    pub keepdim: bool,
}

impl Backward for MaxBackward {
    fn backward(&self, gradient: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
        extrema(&self.input, gradient, self.axis, self.keepdim, true)
    }
}

#[derive(Debug, Clone)]
pub struct MinBackward {
    pub input: ArrayD<f32>,
    pub axis: Option<usize>,
    pub keepdim: bool,
}

impl Backward for MinBackward {
    fn backward(&self, gradient: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
        extrema(&self.input, gradient, self.axis, self.keepdim, false)
    }
}

/// Mean cross entropy. This legacy adapter treats targets as constants and
/// accepts either one upstream scalar or one scale per example.
#[derive(Debug, Clone)]
pub struct CrossEntropyLossBackward {
    pub logits: ArrayD<f32>,
    pub targets: ArrayD<f32>,
}

impl Backward for CrossEntropyLossBackward {
    fn backward(&self, gradient: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
        let targets = tensor(&self.targets);
        let seed = ArrayD::from_elem(
            IxDyn(&[1]),
            if gradient.len() == 1 {
                scalar(gradient)
            } else {
                1.
            },
        );
        let mut gradients = differentiate([&self.logits], &seed, |[x]| {
            functional::cross_entropy_loss(x, &targets)
        });
        if gradient.len() != 1 {
            assert!(
                self.logits.ndim() >= 2 && gradient.len() == self.logits.shape()[0],
                "expected one scale per example"
            );
            for (mut row, scale) in gradients[0].axis_iter_mut(Axis(0)).zip(gradient.iter()) {
                row *= *scale;
            }
        }
        gradients.push(ArrayD::zeros(self.targets.raw_dim()));
        gradients
    }
}

#[derive(Debug, Clone)]
pub struct SigmoidBackward {
    pub input: ArrayD<f32>,
}

impl Backward for SigmoidBackward {
    fn backward(&self, gradient: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
        differentiate([&self.input], gradient, |[x]| x.sigmoid())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{arr0, array};

    #[test]
    fn sum_restores_the_middle_axis() {
        let op = SumBackward {
            input_shape: vec![2, 3, 2],
            axis: Some(1),
            keepdim: false,
        };
        let seed = array![[1., 2.], [3., 4.]].into_dyn();
        let dx = op.backward(&seed);
        for slice in dx[0].axis_iter(Axis(1)) {
            assert_eq!(slice, seed);
        }
        let kept = SumBackward {
            keepdim: true,
            ..op
        };
        assert_eq!(kept.backward(&seed.insert_axis(Axis(1))), dx);
    }

    #[test]
    fn shared_matrix_gradient_sums_across_batches() {
        let op = MatmulBackward {
            x: array![[[1., 2.]], [[3., 4.]]].into_dyn(),
            y: array![[1.], [2.]].into_dyn(),
        };
        let grads = crate::no_grad(|| op.backward(&array![[[1.]], [[2.]]].into_dyn()));
        assert_eq!(grads[0], array![[[1., 2.]], [[2., 4.]]].into_dyn());
        assert_eq!(grads[1], array![[7.], [10.]].into_dyn());
    }

    #[test]
    fn cross_entropy_scales_by_the_incoming_gradient() {
        let op = CrossEntropyLossBackward {
            logits: ArrayD::zeros(IxDyn(&[2, 2])),
            targets: array![0., 1.].into_dyn(),
        };
        let grads = op.backward(&array![2., -4.].into_dyn());
        assert_eq!(grads[0], array![[-0.5, 0.5], [-1., 1.]].into_dyn());
        let grads = op.backward(&arr0(-2.).into_dyn());
        assert_eq!(grads[0], array![[0.5, -0.5], [-0.5, 0.5]].into_dyn());
    }

    #[test]
    fn global_extrema_split_ties_and_indexed_extrema_pick_first() {
        let input = array![[f32::INFINITY, f32::INFINITY], [1., 1.]].into_dyn();
        let max = MaxBackward {
            input: input.clone(),
            axis: None,
            keepdim: false,
        };
        let min = MinBackward {
            input,
            axis: Some(1),
            keepdim: false,
        };
        assert_eq!(
            max.backward(&arr0(6.).into_dyn())[0],
            array![[3., 3.], [0., 0.]].into_dyn()
        );
        assert_eq!(
            min.backward(&array![1., 4.].into_dyn())[0],
            array![[1., 0.], [4., 0.]].into_dyn()
        );
    }
}
