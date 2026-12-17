//! Functional activations, dropout and mean-reduced losses.
//! Losses return a single value with shape `[1]` for API compatibility.
use crate::{is_grad_enabled, Tensor};

pub fn linear(input: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Tensor {
    input.linear(weight, bias)
}

pub fn sigmoid(input: &Tensor) -> Tensor {
    input.sigmoid()
}

pub fn softmax(input: &Tensor, dim: i32) -> Tensor {
    input.softmax(dim)
}

pub fn relu(input: &Tensor) -> Tensor {
    input.relu()
}

pub fn gelu(input: &Tensor) -> Tensor {
    input.gelu()
}

pub fn silu(input: &Tensor) -> Tensor {
    input.silu()
}

pub fn tanh(input: &Tensor) -> Tensor {
    input.tanh()
}

pub fn log_softmax(input: &Tensor, dim: i32) -> Tensor {
    input.log_softmax(dim)
}

pub fn dropout(input: &Tensor, p: f32, training: bool) -> Tensor {
    assert!(
        (0.0..=1.0).contains(&p),
        "dropout probability must be in [0, 1]"
    );
    if !training || p == 0. {
        return input.clone();
    }
    if p == 1. {
        return input.scalar_mul(0.);
    }

    let keep = 1. - p;
    let mask = Tensor::bernoulli(input.shape(), keep);
    mask.update_data(|values| {
        for x in values {
            *x /= keep;
        }
    });
    input.mul(&mask.to(input.device_type()).unwrap())
}

// Fuse the reduction and avoid constructing an elementwise loss tensor.
// Only compute the derivatives actually requested by the graph.
fn pointwise_mean(
    input: &Tensor,
    target: &Tensor,
    value: impl Fn(f32, f32) -> f32,
    dx: impl Fn(f32, f32) -> f32 + Send + Sync + 'static,
    dy: impl Fn(f32, f32) -> f32 + Send + Sync + 'static,
) -> Tensor {
    let (x, y) = (input.data(), target.data());
    let loss = x
        .iter()
        .zip(y.iter())
        .map(|(&a, &b)| value(a, b) as f64)
        .sum::<f64>()
        / x.len() as f64;
    let (gx, gy) = (input.requires_grad(), target.requires_grad());
    Tensor::from_op(vec![loss as f32], &[1], &[input, target], move |grad| {
        let scale = grad[0] / x.len() as f32;
        let mut input_grad = Vec::new();
        let mut target_grad = Vec::new();
        if gx {
            input_grad = x
                .iter()
                .zip(y.iter())
                .map(|(&a, &b)| scale * dx(a, b))
                .collect();
        }
        if gy {
            target_grad = x
                .iter()
                .zip(y.iter())
                .map(|(&a, &b)| scale * dy(a, b))
                .collect();
        }
        vec![input_grad, target_grad]
    })
}

fn broadcast_difference(input: &Tensor, target: &Tensor) -> Result<Tensor, String> {
    if input
        .shape()
        .iter()
        .rev()
        .zip(target.shape().iter().rev())
        .any(|(&a, &b)| a != b && a != 1 && b != 1)
    {
        return Err(format!(
            "cannot broadcast {:?} and {:?}",
            input.shape(),
            target.shape()
        ));
    }
    Ok(crate::amp::full_precision(|| input.sub(target)))
}

pub(super) fn try_mse_loss(input: &Tensor, target: &Tensor) -> Result<Tensor, String> {
    if input.device != "cpu" || input.shape() != target.shape() {
        return Ok(broadcast_difference(input, target)?
            .square()
            .mean_all()
            .reshape(&[1]));
    }
    Ok(pointwise_mean(
        input,
        target,
        |x, y| (x - y).powi(2),
        |x, y| 2. * (x - y),
        |x, y| 2. * (y - x),
    )
    .with_rule(crate::autograd::Rule::Mse))
}

pub fn mse_loss(input: &Tensor, target: &Tensor) -> Tensor {
    try_mse_loss(input, target).unwrap_or_else(|e| panic!("{e}"))
}

pub(super) fn try_l1_loss(input: &Tensor, target: &Tensor) -> Result<Tensor, String> {
    if input.device != "cpu" || input.shape() != target.shape() {
        return Ok(broadcast_difference(input, target)?
            .abs()
            .mean_all()
            .reshape(&[1]));
    }
    fn sign(x: f32, y: f32) -> f32 {
        if x == y {
            0.
        } else {
            (x - y).signum()
        }
    }
    Ok(
        pointwise_mean(input, target, |x, y| (x - y).abs(), sign, |x, y| sign(y, x))
            .with_rule(crate::autograd::Rule::L1),
    )
}

pub fn l1_loss(input: &Tensor, target: &Tensor) -> Tensor {
    try_l1_loss(input, target).unwrap_or_else(|e| panic!("{e}"))
}

pub(super) fn try_binary_cross_entropy_with_logits(
    input: &Tensor,
    target: &Tensor,
) -> Result<Tensor, String> {
    if input.shape() != target.shape() {
        return Err("BCEWithLogitsLoss requires matching input and target shapes".into());
    }
    Ok(pointwise_mean(
        input,
        target,
        |x, y| x.max(0.) - x * y + (-x.abs()).exp().ln_1p(),
        |x, y| 1. / (1. + (-x).exp()) - y,
        |x, _| -x,
    )
    .with_rule(crate::autograd::Rule::BceLogits))
}

pub fn binary_cross_entropy_with_logits(input: &Tensor, target: &Tensor) -> Tensor {
    try_binary_cross_entropy_with_logits(input, target).unwrap_or_else(|e| panic!("{e}"))
}

/// Mean cross entropy on raw logits of shape `[C]` or `[N, C, ...]`.
/// Targets can be class probabilities with the same shape, or integer class
/// indices (stored as f32) with the class axis removed. Index -100 is ignored.
pub fn cross_entropy_loss(input: &Tensor, target: &Tensor) -> Tensor {
    try_cross_entropy_loss(input, target).unwrap_or_else(|e| panic!("{e}"))
}

pub(super) fn try_cross_entropy_loss(input: &Tensor, target: &Tensor) -> Result<Tensor, String> {
    let axis = usize::from(input.ndim > 1);
    let Some(&classes) = input.shape().get(axis).filter(|&&n| n > 0) else {
        return Err("cross entropy requires a nonempty class axis".into());
    };
    let soft = input.shape() == target.shape();
    if !soft {
        let mut expected = input.shape().to_vec();
        expected.remove(axis);
        if target.shape() != expected && !(input.ndim == 1 && target.shape() == [1]) {
            return Err(format!(
                "expected class indices {expected:?} or probabilities {:?}, got {:?}",
                input.shape(),
                target.shape()
            ));
        }
        if target.requires_grad() {
            return Err("class indices cannot require gradients".into());
        }
    }

    if input.device != target.device {
        return Err("cross entropy inputs must be on the same device".into());
    }
    if input.device != "cpu" && input.ndim <= 2 && input.numel > 0 {
        // Keep logits, probabilities, the reduction and backward on device.
        // Index targets are validated on the host before building a dense mask.
        let rows = input.numel / classes;
        let (distribution, count) = if soft {
            (target.clone(), rows)
        } else {
            let mut weights = vec![0.; input.numel];
            let mut valid = 0;
            for (i, &y) in target.data().iter().enumerate() {
                if y == -100. {
                    continue;
                }
                if y.fract() != 0. || y < 0. || y as usize >= classes {
                    return Err(format!(
                        "invalid class index {y} at position {i} for {classes} classes"
                    ));
                }
                weights[i * classes + y as usize] = 1.;
                valid += 1;
            }
            (
                Tensor::from_vec_device(weights, input.shape(), &input.device.name())?,
                valid,
            )
        };
        if count > 0 {
            return Ok(crate::amp::full_precision(|| {
                ((input.log_softmax(-1) * distribution).sum_all() / -(count as f32)).reshape(&[1])
            }));
        }
    }
    let (logits, labels) = (input.data(), target.data());
    let stride: usize = input.shape()[axis + 1..].iter().product();
    let mut count = 0usize;
    let mut loss = 0f64;
    let mut dx = if is_grad_enabled() && input.requires_grad() {
        vec![0.; input.numel]
    } else {
        Vec::new()
    };
    let mut dy = if is_grad_enabled() && target.requires_grad() {
        vec![0.; target.numel]
    } else {
        Vec::new()
    };

    for row in 0..input.numel / classes {
        let base = (row / stride) * classes * stride + row % stride;
        let indices = (0..classes).map(|class| base + class * stride);
        let label = if soft {
            None
        } else {
            let y = labels[row];
            if y == -100. {
                continue;
            }
            if y.fract() != 0. || y < 0. || y as usize >= classes {
                return Err(format!(
                    "invalid class index {y} at position {row} for {classes} classes"
                ));
            }
            Some(base + (y as usize) * stride)
        };
        count += 1;
        let max = indices
            .clone()
            .map(|i| logits[i])
            .fold(f32::NEG_INFINITY, f32::max);
        let mut total = 0f64;
        for i in indices.clone() {
            let exp = (logits[i] - max).exp();
            total += exp as f64;
            if !dx.is_empty() {
                dx[i] = exp;
            }
        }
        let log_total = total.ln() as f32;
        if let Some(index) = label {
            loss += (log_total - (logits[index] - max)) as f64;
            if !dx.is_empty() {
                let scale = (total as f32).recip();
                for i in indices {
                    dx[i] *= scale;
                }
                dx[index] -= 1.;
            }
        } else {
            // Targets need not sum to one. Account for their mass in dlogits.
            let scale = if dx.is_empty() {
                0.
            } else {
                indices.clone().map(|i| labels[i]).sum::<f32>() / total as f32
            };
            for i in indices {
                let nll = log_total - (logits[i] - max);
                loss += (labels[i] * nll) as f64;
                if !dx.is_empty() {
                    dx[i] = dx[i] * scale - labels[i];
                }
                if !dy.is_empty() {
                    dy[i] = nll;
                }
            }
        }
    }

    let mean = (loss / count as f64) as f32;
    Ok(
        Tensor::from_op(vec![mean], &[1], &[input, target], move |grad| {
            // An all-ignored batch has a NaN mean but zero gradients.
            let scale = grad[0] / count.max(1) as f32;
            vec![
                dx.iter().map(|x| scale * x).collect(),
                dy.iter().map(|y| scale * y).collect(),
            ]
        })
        .with_rule(crate::autograd::Rule::CrossEntropy),
    )
}
