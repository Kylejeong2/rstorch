//! Differentiable reverse rules. The ordinary backward path keeps its fused
//! numerical closures and constructs no derivative graph.
use super::{postorder, with_grad, Node};
use crate::{
    amp::{autocast, Precision},
    device::Op,
    Tensor,
};
use std::{
    collections::{HashMap, HashSet},
    f32::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI, PI},
    sync::Arc,
};

type CustomVjp = dyn Fn(&[Tensor], &Tensor) -> Result<Vec<Tensor>, String> + Send + Sync;

pub(crate) enum Rule {
    Custom(Box<CustomVjp>),
    Unsupported(&'static std::panic::Location<'static>),
    Identity,
    Zero,
    Reshape,
    Permute(Arc<[usize]>),
    Expand,
    Select(Arc<[usize]>, usize),
    Scatter(Arc<[usize]>, usize),
    Cat(i32),
    Add,
    Sub,
    Mul,
    Div,
    PowTensor,
    Scale(f32),
    ReverseDiv(f32),
    Abs,
    Pow(f32),
    StdSqrt,
    Log,
    Log1p,
    Exp,
    Sin,
    Cos,
    Tanh,
    Relu,
    LeakyRelu(f32),
    Clamp(f32, f32),
    Sigmoid,
    Silu,
    Softplus(f32, f32),
    Gelu,
    Erf,
    Reduce(Option<i32>, f32),
    Softmax(i32, bool),
    Logsumexp(i32),
    Cumsum(i32),
    Prod(i32),
    Extreme(f32),
    Matmul(bool, Precision),
    Mse,
    L1,
    BceLogits,
    CrossEntropy,
}

impl Tensor {
    /// Define a custom operation with both a fast numerical backward pass and
    /// a differentiable vector-Jacobian product for [`grad_create_graph`].
    ///
    /// The first four arguments have the same contract as [`Tensor::from_op`].
    /// The VJP receives the saved forward operands and the upstream gradient.
    /// Use tensor operations on these operands to preserve higher derivatives.
    /// Return one tensor per operand in order, matching its shape and device,
    /// including any operands that do not require gradients.
    ///
    /// ```
    /// use rstorch::{Tensor, autograd::grad_create_graph};
    /// let x = Tensor::scalar(3.).with_grad();
    /// let a = x.item();
    /// let square = Tensor::from_op_with_vjp(
    ///     vec![a * a], &[], &[&x],
    ///     move |g| vec![vec![2. * a * g[0]]],
    ///     |inputs, g| Ok(vec![2. * &inputs[0] * g]),
    /// );
    /// let dx = grad_create_graph(&square, &[&x], None)?.remove(0).unwrap();
    /// dx.backward();
    /// assert_eq!(x.grad().unwrap().item(), 2.);
    /// # Ok::<(), String>(())
    /// ```
    pub fn from_op_with_vjp(
        data: Vec<f32>,
        shape: &[usize],
        parents: &[&Self],
        backward: impl Fn(&[f32]) -> Vec<Vec<f32>> + Send + Sync + 'static,
        vjp: impl Fn(&[Tensor], &Tensor) -> Result<Vec<Tensor>, String> + Send + Sync + 'static,
    ) -> Self {
        let out = Self::from_op(data, shape, parents, backward);
        if out.node.is_some() {
            out.with_rule(Rule::Custom(Box::new(vjp)))
        } else {
            out
        }
    }
}

fn record_derivative<T>(f: impl FnOnce() -> T) -> T {
    autocast(Precision::F32, || with_grad(f))
}

/// Compute vector-Jacobian products as differentiable tensors, without
/// modifying leaf gradient buffers. Supply an upstream gradient for
/// non-scalar outputs. An unused input returns `None`. Only operations on
/// paths from the requested inputs to the output need higher-order rules.
///
/// ```
/// use rstorch::{Tensor, autograd::grad_create_graph};
/// let x = Tensor::scalar(2.).with_grad();
/// let dx = grad_create_graph(&x.pow(3.), &[&x], None)?.remove(0).unwrap();
/// dx.backward();
/// assert_eq!(x.grad().unwrap().item(), 12.);
/// # Ok::<(), String>(())
/// ```
pub fn grad_create_graph(
    output: &Tensor,
    inputs: &[&Tensor],
    grad_output: Option<&Tensor>,
) -> Result<Vec<Option<Tensor>>, String> {
    if !output.requires_grad() {
        return Err("output does not track gradients".into());
    }
    if inputs.iter().any(|t| !t.requires_grad()) {
        return Err("input does not track gradients".into());
    }
    record_derivative(|| {
        let seed = match grad_output {
            Some(g) if g.shape() == output.shape() => g.to(output.device_type())?,
            Some(_) => return Err("gradient shape mismatch".into()),
            None if output.numel == 1 => output.ones_like()?,
            None => return Err("non-scalar outputs need grad_output".into()),
        };
        let requested: HashSet<_> = inputs.iter().map(|t| t.id()).collect();
        let mut needed = requested.clone();
        let order = postorder(output);
        for t in &order {
            if t.node.as_ref().is_some_and(|node| {
                node.parents
                    .iter()
                    .any(|edge| edge.tensor.requires_grad() && needed.contains(&edge.tensor.id()))
            }) {
                needed.insert(t.id());
            }
        }
        let mut pending = HashMap::from([(output.id(), seed)]);
        let mut results = HashMap::new();
        for t in order.into_iter().rev() {
            let Some(grad) = pending.remove(&t.id()) else {
                continue;
            };
            if requested.contains(&t.id()) {
                // Keep constant derivatives differentiable so the next pass
                // yields an explicit zero, even when an input contains NaNs.
                let value = if grad.requires_grad() {
                    grad.clone()
                } else {
                    &grad + zero(t)
                };
                results.insert(t.id(), value);
            }
            let Some(node) = &t.node else { continue };
            let active = |x: &Tensor| x.requires_grad() && needed.contains(&x.id());
            if !node.parents.iter().any(|edge| active(&edge.tensor)) {
                continue;
            }
            let parts = node.vjp(&grad)?;
            if parts.len() != node.parents.len() {
                return Err("higher-order rule returned the wrong number of gradients".into());
            }
            for (index, (edge, value)) in node.parents.iter().zip(parts).enumerate() {
                let parent = &edge.tensor;
                if parent.shape() != value.shape() {
                    return Err(format!(
                        "higher-order gradient shape mismatch at input {index}: {:?} vs {:?}",
                        value.shape(),
                        parent.shape()
                    ));
                }
                if matches!(node.rule, Rule::Custom(_))
                    && value.device_type() != parent.device_type()
                {
                    return Err(format!("custom VJP device mismatch at input {index}"));
                }
                if !active(parent) {
                    continue;
                }
                let value = value.to(parent.device_type())?;
                pending
                    .entry(parent.id())
                    .and_modify(|v| *v = &*v + &value)
                    .or_insert(value);
            }
        }
        Ok(inputs
            .iter()
            .map(|t| results.get(&t.id()).cloned())
            .collect())
    })
}

/// Compute the Hessian of a scalar objective applied to a direction without
/// materializing a Hessian matrix. Vectors are treated as fixed directions.
/// Returns differentiable products in input order, with `None` for unused inputs.
pub fn hessian_vector_product(
    output: &Tensor,
    inputs: &[&Tensor],
    vectors: &[&Tensor],
) -> Result<Vec<Option<Tensor>>, String> {
    if inputs.len() != vectors.len()
        || inputs
            .iter()
            .zip(vectors)
            .any(|(a, b)| a.shape() != b.shape())
    {
        return Err("expected one matching direction per input".into());
    }
    record_derivative(|| {
        let first = grad_create_graph(output, inputs, None)?;
        let mut dot: Option<Tensor> = None;
        for (g, v) in first.iter().zip(vectors) {
            if let Some(g) = g {
                let term = (g * v.detach().to(g.device_type())?)
                    .sum_all()
                    .to(output.device_type())?;
                dot = Some(match dot {
                    Some(prev) => prev + term,
                    None => term,
                });
            }
        }
        let Some(dot) = dot else { return Ok(first) };
        let mut second = grad_create_graph(&dot, inputs, None)?;
        for ((value, g), x) in second.iter_mut().zip(first).zip(inputs) {
            if value.is_none() && g.is_some() {
                *value = Some(zero(x));
            }
        }
        Ok(second)
    })
}

fn zero(x: &Tensor) -> Tensor {
    let len = x.numel;
    Tensor::from_op(vec![0.; len], x.shape(), &[x], move |_| vec![vec![0.; len]])
        .with_rule(Rule::Zero)
}

/// Invert broadcasting, first removing added leading axes and then reducing
/// dimensions expanded from one. The reduction itself remains differentiable.
fn sum_to(mut g: Tensor, shape: &[usize]) -> Tensor {
    while g.ndim > shape.len() {
        g = g.sum_dim(0, false);
    }
    for (d, &len) in shape.iter().enumerate() {
        if len == 1 && g.shape[d] != 1 {
            g = g.sum_dim(d as i32, true);
        }
    }
    g
}

fn restore(g: &Tensor, x: &Tensor, dim: i32) -> Tensor {
    if g.ndim < x.ndim {
        g.unsqueeze(dim)
    } else {
        g.clone()
    }
}

// Reverse a reduction by repeating its scaled seed. Device kernels need
// only the original buffer's length and the post-reduction inner stride.
fn expand_reduction(g: &Tensor, x: &Tensor, dim: Option<i32>) -> Tensor {
    let v = dim.map_or_else(|| g.clone(), |d| restore(g, x, d));
    if x.numel == v.numel {
        return v.reshape(x.shape());
    }
    let inner = match dim {
        Some(d) if x.ndim > 0 => {
            let d = if d < 0 {
                (x.ndim as i32 + d) as usize
            } else {
                d as usize
            };
            x.shape[d + 1..].iter().product::<usize>()
        }
        _ => 1,
    };
    if x.device == "cpu" || x.numel == 0 || inner > 1 << 24 {
        return v.expand(x.shape());
    }
    let width = x.numel / v.numel;
    let outer = v.numel / inner;
    let out = x
        .raw_storage()
        .map(Some(&v.logical_storage()), Op::Expand, inner as f32);
    let node = Node::native(&[&v], move |dy| vec![dy.sum(outer, width, inner)]);
    Tensor::from_storage(out, x.shape(), node).with_rule(Rule::Expand)
}

fn mask(x: &Tensor, f: impl Fn(f32) -> f32) -> Tensor {
    Tensor::from_vec_device(
        x.data().iter().copied().map(f).collect(),
        x.shape(),
        &x.device.name(),
    )
    .expect("mask has the same shape and device as its input")
}

fn sign(x: &Tensor) -> Tensor {
    if x.device != "cpu" {
        return Tensor::from_storage(x.logical_storage().scalar(Op::Sign, 0.), x.shape(), None);
    }
    mask(x, |v| {
        if v == 0. || v.is_nan() {
            0.
        } else {
            v.signum()
        }
    })
}

impl Node {
    fn vjp(&self, g: &Tensor) -> Result<Vec<Tensor>, String> {
        use Rule::*;
        let operand = |i: usize| {
            let edge = &self.parents[i];
            edge.tensor.saved_operand(edge.saved.clone())
        };
        let x = &self.parents[0].tensor;
        let a = || operand(0);
        let binary = |left: Tensor, right: Tensor| {
            Ok(vec![
                sum_to(left, x.shape()),
                sum_to(right, self.parents[1].tensor.shape()),
            ])
        };
        let dx = match &self.rule {
            Custom(vjp) => {
                let inputs: Vec<_> = (0..self.parents.len()).map(operand).collect();
                return vjp(&inputs, g);
            }
            Unsupported(site) => {
                return Err(format!(
                    "higher-order derivative unsupported for operation recorded at {site}"
                ))
            }
            Identity => g.clone(),
            Zero => zero(x),
            Reshape => g.reshape(x.shape()),
            Permute(order) => g.permute(order),
            Expand => sum_to(g.clone(), x.shape()),
            Select(offsets, block) => reindex(g, x.shape(), offsets, *block, true),
            Scatter(offsets, block) => reindex(g, x.shape(), offsets, *block, false),
            Cat(dim) => {
                let mut start = 0;
                return Ok(self
                    .parents
                    .iter()
                    .map(|edge| {
                        if edge.tensor.shape() == [0] {
                            return g.narrow(*dim, start, 0).reshape(&[0]);
                        }
                        let len = edge.tensor.size(*dim);
                        let part = g.narrow(*dim, start, len);
                        start += len;
                        part
                    })
                    .collect());
            }
            Add => return binary(g.clone(), g.clone()),
            Sub => return binary(g.clone(), -g),
            Mul => return binary(g * operand(1), g * a()),
            Div => {
                let b = operand(1);
                return binary(g / &b, -g * (a() / &b / b));
            }
            PowTensor => {
                let a = a();
                let b = operand(1);
                let zero_base = mask(&a, |x| f32::from(x == 0.));
                let at_zero = &zero_base * mask(&b, |x| f32::from(x == 0.));
                let safe_log = &a + zero_base * mask(&b, |x| f32::from(x >= 0.));
                return binary(
                    g * &b * (&a + at_zero).pow_tensor(&(&b - 1.)),
                    g * a.pow_tensor(&b) * safe_log.log(),
                );
            }
            Scale(s) => g * *s,
            ReverseDiv(s) => g * -*s / a().square(),
            Abs => g * sign(&a()),
            Pow(0.) => zero(x),
            Pow(1.) => g.clone(),
            Pow(0.5) => g * 0.5 / a().sqrt(),
            Pow(p) => g * *p * a().pow(*p - 1.),
            StdSqrt => {
                let a = a();
                let z = mask(&a, |v| f32::from(v == 0.));
                g * 0.5 * (1. - &z) / (a + z).sqrt()
            }
            Log => g / a(),
            Log1p => g / (a() + 1.),
            Exp => g * a().exp(),
            Sin => g * a().cos(),
            Cos => -g * a().sin(),
            Tanh => g * (1. - a().tanh().square()),
            Relu if x.device != "cpu" => {
                let values = a().logical_storage().scalar(Op::ReluGrad, 1.);
                g * Tensor::from_storage(values, x.shape(), None)
            }
            Relu => g * mask(&a(), |v| if v <= 0. { 0. } else { 1. }),
            LeakyRelu(s) => g * mask(&a(), |v| if v > 0. { 1. } else { *s }),
            Clamp(min, max) => g * mask(&a(), |v| f32::from((*min..=*max).contains(&v))),
            Sigmoid => {
                let s = a().sigmoid();
                g * &s * (1. - s)
            }
            Silu => {
                let x = a();
                let s = x.sigmoid();
                g * &s * (1. + x * (1. - s))
            }
            Softplus(beta, threshold) => {
                let z = a() * *beta;
                let linear = mask(&z, |v| f32::from(v > *threshold));
                g * (&linear + (1. - &linear) * z.sigmoid())
            }
            Gelu => {
                let x = a();
                let cdf = ((&x * FRAC_1_SQRT_2).erf() + 1.) * 0.5;
                let pdf = (x.square() * -0.5).exp() / (2. * PI).sqrt();
                g * (cdf + x * pdf)
            }
            Erf => g * FRAC_2_SQRT_PI * (-a().square()).exp(),
            Reduce(dim, scale) => {
                let v = if *scale == 1. { g.clone() } else { g * *scale };
                expand_reduction(&v, x, *dim)
            }
            Softmax(dim, log) => {
                let s = a().softmax(*dim);
                if *log {
                    g - expand_reduction(&g.sum_dim(*dim, true), x, Some(*dim)) * s
                } else {
                    (g - expand_reduction(&(g * &s).sum_dim(*dim, true), x, Some(*dim))) * s
                }
            }
            Logsumexp(dim) => {
                let a = a();
                let lse = a.logsumexp(*dim, true);
                expand_reduction(g, x, Some(*dim)) * (a - lse).exp()
            }
            Cumsum(dim) => {
                if x.ndim == 0 {
                    g.clone()
                } else {
                    let reverse: Vec<_> = (0..x.size(*dim)).rev().collect();
                    g.index_select(*dim, &reverse)
                        .cumsum(*dim)
                        .index_select(*dim, &reverse)
                }
            }
            Prod(dim) => product_grad(&a(), g, *dim)?,
            Extreme(value) => {
                let tied = mask(&a(), |v| {
                    f32::from(v == *value || (v.is_nan() && value.is_nan()))
                });
                g * &tied / tied.sum_all()
            }
            Matmul(transpose, precision) => {
                return Ok(autocast(*precision, || {
                    matmul_grad(&a(), &operand(1), g, *transpose, self.parents.len() == 3)
                }));
            }
            Mse | L1 | BceLogits => {
                let (a, b) = (a(), operand(1));
                let scale = g.reshape(&[]) / x.numel as f32;
                let dx = match self.rule {
                    Mse => &scale * 2. * (&a - &b),
                    L1 => &scale * sign(&(&a - &b)),
                    _ => &scale * (a.sigmoid() - &b),
                };
                let dy = if matches!(self.rule, BceLogits) {
                    -scale * a
                } else {
                    -&dx
                };
                return Ok(vec![dx, dy]);
            }
            CrossEntropy => return cross_entropy_grad(&a(), &operand(1), g),
        };
        Ok(vec![dx])
    }
}

fn matmul_grad(a: &Tensor, b: &Tensor, g: &Tensor, transpose: bool, bias: bool) -> Vec<Tensor> {
    // Promote vector operands, normalize the right-hand orientation and
    // reverse any batch broadcasting before undoing vector promotion.
    let left = if a.ndim == 1 {
        a.unsqueeze(0)
    } else {
        a.clone()
    };
    let right = if b.ndim == 1 {
        b.unsqueeze(1)
    } else if transpose {
        b.transpose_dims(-1, -2)
    } else {
        b.clone()
    };
    let mut upstream = g.clone();
    if b.ndim == 1 {
        upstream = upstream.unsqueeze(-1);
    }
    if a.ndim == 1 {
        upstream = upstream.unsqueeze(-2);
    }
    let da = sum_to(upstream.matmul_t(&right), left.shape()).reshape(a.shape());
    let db = if transpose && b.ndim > 1 {
        sum_to(upstream.transpose_dims(-1, -2).matmul(&left), b.shape())
    } else {
        sum_to(left.transpose_dims(-1, -2).matmul(&upstream), right.shape())
    };
    let mut grads = vec![da, db.reshape(b.shape())];
    if bias {
        grads.push(sum_to(g.clone(), &[b.shape[0]]));
    }
    grads
}

fn cross_entropy_grad(x: &Tensor, t: &Tensor, g: &Tensor) -> Result<Vec<Tensor>, String> {
    let dim = usize::from(x.ndim > 1);
    let classes = x.shape[dim];
    let (distribution, count) = if x.shape() == t.shape() {
        (t.clone(), x.numel / classes)
    } else {
        let mut weights = vec![0.; x.numel];
        let stride: usize = x.shape[dim + 1..].iter().product();
        let mut valid = 0usize;
        for (row, &label) in t.data().iter().enumerate() {
            if label == -100. {
                continue;
            }
            weights[(row / stride * classes + label as usize) * stride + row % stride] = 1.;
            valid += 1;
        }
        (
            Tensor::from_vec_device(weights, x.shape(), &x.device.name())?,
            valid,
        )
    };
    let scale = g.reshape(&[]) / (count.max(1) as f32);
    let dim = dim as i32;
    let dx = &scale * (x.softmax(dim) * distribution.sum_dim(dim, true) - distribution);
    let dy = if x.shape() == t.shape() {
        -scale * x.log_softmax(dim)
    } else {
        t.zeros_like()?
    };
    Ok(vec![dx, dy])
}

fn product_grad(x: &Tensor, g: &Tensor, dim: i32) -> Result<Tensor, String> {
    if x.ndim == 0 || x.numel == 0 {
        return Ok(restore(g, x, dim).expand(x.shape()));
    }
    // Exclusive prefix and suffix products avoid division, so exact zeros
    // still have the correct mixed derivatives.
    let parts = x.split(1, dim);
    let mut prefix = Vec::with_capacity(parts.len());
    let mut value = restore(g, x, dim);
    for part in &parts {
        prefix.push(value.clone());
        value = &value * part;
    }
    let mut suffix = parts[0].ones_like()?;
    for (grad, part) in prefix.iter_mut().zip(parts).rev() {
        *grad = &*grad * &suffix;
        suffix = suffix * part;
    }
    Ok(Tensor::cat(&prefix.iter().collect::<Vec<_>>(), dim))
}

fn remap(values: &[f32], len: usize, offsets: &[usize], block: usize, scatter: bool) -> Vec<f32> {
    let mut out = vec![0.; len];
    for (i, &offset) in offsets.iter().enumerate() {
        let selected = offset..offset + block;
        let packed = i * block..(i + 1) * block;
        if scatter {
            super::accumulate(&mut out[selected], &values[packed]);
        } else {
            out[packed].copy_from_slice(&values[selected]);
        }
    }
    out
}

// Selection and scatter-add are each other's adjoints. Reusing the offsets
// retains repeated indices at every derivative order.
fn reindex(
    g: &Tensor,
    shape: &[usize],
    offsets: &Arc<[usize]>,
    block: usize,
    scatter: bool,
) -> Tensor {
    let out = remap(&g.data(), shape.iter().product(), offsets, block, scatter);
    let saved = offsets.clone();
    let len = g.numel;
    Tensor::from_op(out, shape, &[g], move |grad| {
        vec![remap(grad, len, &saved, block, !scatter)]
    })
    .with_rule(if scatter {
        Rule::Scatter(offsets.clone(), block)
    } else {
        Rule::Select(offsets.clone(), block)
    })
}
