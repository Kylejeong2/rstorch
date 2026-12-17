use super::{axis, numel, Node, Tensor};
use crate::autograd::Rule;
use std::sync::Arc;

// Independent lanes allow SIMD and keep long sums accurate.
fn sum(x: &[f32]) -> f32 {
    let mut sums = [0f64; 8];
    let (chunks, remainder) = x.as_chunks::<8>();
    for chunk in chunks {
        for i in 0..8 {
            sums[i] += chunk[i] as f64;
        }
    }
    (sums.iter().sum::<f64>() + remainder.iter().map(|&v| v as f64).sum::<f64>()) as f32
}

#[derive(Clone, Copy)]
struct Lanes {
    outer: usize,
    width: usize,
    inner: usize,
}

impl Lanes {
    fn new(shape: &[usize], d: usize) -> Self {
        Self {
            outer: numel(&shape[..d]),
            width: shape[d],
            inner: numel(&shape[d + 1..]),
        }
    }
    fn each(self, mut f: impl FnMut(usize, usize)) {
        if self.inner == 0 {
            return;
        }
        for row in 0..self.outer {
            for col in 0..self.inner {
                f(row * self.inner + col, row * self.width * self.inner + col);
            }
        }
    }
}

impl Tensor {
    /// Legacy compatibility: `sum(-1, false)` reduces all dimensions to shape `[1]`.
    /// Use `sum_dim(-1, false)` to sum only the last axis.
    pub fn sum(&self, dim: i32, keepdim: bool) -> Self {
        if dim == -1 {
            self.sum_all()
                .reshape(&vec![1; if keepdim { self.ndim } else { 1 }])
        } else {
            self.sum_dim(dim, keepdim)
        }
    }
    pub fn sum_all(&self) -> Self {
        self.total(1.)
    }
    pub fn mean_all(&self) -> Self {
        self.total(1. / self.numel as f32)
    }
    fn total(&self, scale: f32) -> Self {
        if self.device != "cpu" && self.numel > 0 {
            return self
                .gpu_reduce(&[], 1, self.numel, 1, scale)
                .with_rule(Rule::Reduce(None, scale));
        }
        let len = self.numel;
        Self::from_op(vec![sum(&self.data()) * scale], &[], &[self], move |g| {
            vec![vec![g[0] * scale; len]]
        })
        .with_rule(Rule::Reduce(None, scale))
    }
    pub fn mean(&self, dim: Option<i32>) -> Self {
        dim.map_or_else(|| self.mean_all(), |i| self.mean_dim(i, false))
    }
    pub fn sum_dim(&self, dim: i32, keepdim: bool) -> Self {
        self.reduce(dim, keepdim, false)
    }
    pub fn mean_dim(&self, dim: i32, keepdim: bool) -> Self {
        self.reduce(dim, keepdim, true)
    }
    fn reduction(&self, dim: i32, keepdim: bool) -> (Vec<usize>, Lanes) {
        if self.ndim == 0 {
            axis(dim, 1);
            return (vec![], Lanes::new(&[1], 0));
        }
        let d = axis(dim, self.ndim);
        let mut shape = self.shape.clone();
        if keepdim {
            shape[d] = 1;
        } else {
            shape.remove(d);
        }
        (shape, Lanes::new(self.shape(), d))
    }
    fn reduce(&self, dim: i32, keepdim: bool, mean: bool) -> Self {
        let (shape, lanes) = self.reduction(dim, keepdim);
        if self.device != "cpu" && self.numel > 0 && lanes.inner <= 1 << 24 {
            let scale = if mean { 1. / lanes.width as f32 } else { 1. };
            return self
                .gpu_reduce(&shape, lanes.outer, lanes.width, lanes.inner, scale)
                .with_rule(Rule::Reduce(Some(dim), scale));
        }
        let x = self.data();
        let len = x.len();
        let scale = if mean { 1. / lanes.width as f32 } else { 1. };
        let mut out = vec![0.; numel(&shape)];
        lanes.each(|i, start| {
            let s = if lanes.inner == 1 {
                sum(&x[start..start + lanes.width])
            } else {
                (0..lanes.width)
                    .map(|j| x[start + j * lanes.inner] as f64)
                    .sum::<f64>() as f32
            };
            out[i] = s * scale;
        });
        Self::from_op(out, &shape, &[self], move |g| {
            let mut dx = vec![0.; len];
            lanes.each(|i, start| {
                let v = g[i] * scale;
                for j in 0..lanes.width {
                    dx[start + j * lanes.inner] = v;
                }
            });
            vec![dx]
        })
        .with_rule(Rule::Reduce(Some(dim), scale))
    }

    /// Values and indices. Indices follow row-major output order, ties select the first.
    pub fn max_dim(&self, dim: i32, keepdim: bool) -> (Self, Vec<usize>) {
        self.extrema(dim, keepdim, true)
    }
    pub fn min_dim(&self, dim: i32, keepdim: bool) -> (Self, Vec<usize>) {
        self.extrema(dim, keepdim, false)
    }
    pub fn argmax(&self, dim: i32) -> Vec<usize> {
        self.max_dim(dim, false).1
    }
    pub fn argmin(&self, dim: i32) -> Vec<usize> {
        self.min_dim(dim, false).1
    }
    fn extrema(&self, dim: i32, keepdim: bool, max: bool) -> (Self, Vec<usize>) {
        let (shape, lanes) = self.reduction(dim, keepdim);
        assert!(lanes.width > 0, "empty reduction axis");
        let x = self.data();
        let mut ids = vec![0; numel(&shape)];
        let mut out = vec![0.; ids.len()];
        lanes.each(|i, start| {
            let mut best = x[start];
            for j in 1..lanes.width {
                let candidate = x[start + j * lanes.inner];
                if !best.is_nan()
                    && (candidate.is_nan()
                        || if max {
                            candidate > best
                        } else {
                            candidate < best
                        })
                {
                    best = candidate;
                    ids[i] = j;
                }
            }
            out[i] = best;
        });
        let len = x.len();
        let mut offsets = ids.clone();
        lanes.each(|i, start| offsets[i] = start + ids[i] * lanes.inner);
        let offsets: Arc<[usize]> = offsets.into();
        let saved = offsets.clone();
        let values = Self::from_op(out, &shape, &[self], move |g| {
            let mut dx = vec![0.; len];
            for (&index, &value) in saved.iter().zip(g) {
                dx[index] = value;
            }
            vec![dx]
        })
        .with_rule(Rule::Select(offsets, 1));
        (values, ids)
    }

    pub fn var_dim(&self, dim: i32, correction: usize, keepdim: bool) -> Self {
        self.var_with_correction(dim, correction as f32, keepdim)
    }

    /// Variance with a real-valued degrees-of-freedom correction.
    pub fn var_with_correction(&self, dim: i32, correction: f32, keepdim: bool) -> Self {
        let width = self.reduction(dim, keepdim).1.width;
        let divisor = (width as f32 - correction).max(0.);
        crate::amp::full_precision(|| {
            self.sub(&self.mean_dim(dim, true))
                .square()
                .sum_dim(dim, keepdim)
                / divisor
        })
    }

    pub fn std_dim(&self, dim: i32, correction: usize, keepdim: bool) -> Self {
        self.std_with_correction(dim, correction as f32, keepdim)
    }

    pub fn std_with_correction(&self, dim: i32, correction: f32, keepdim: bool) -> Self {
        // Standard deviation has zero subgradient on constant lanes.
        self.var_with_correction(dim, correction, keepdim)
            .unary(f32::sqrt, |x| if x == 0. { 0. } else { 0.5 / x.sqrt() })
            .with_rule(Rule::StdSqrt)
    }

    pub fn softmax(&self, dim: i32) -> Self {
        self.normalized_exp(dim, false)
    }
    pub fn log_softmax(&self, dim: i32) -> Self {
        self.normalized_exp(dim, true)
    }
    fn normalized_exp(&self, dim: i32, log: bool) -> Self {
        let (_, lanes) = self.reduction(dim, true);
        if self.device != "cpu" && self.numel > 0 && lanes.inner == 1 {
            return self
                .gpu_softmax(lanes.width, log)
                .with_rule(Rule::Softmax(dim, log));
        }
        let x = self.data();
        let mut out = vec![0.; self.numel];
        if !out.is_empty() {
            lanes.each(|_, start| {
                let indices = (0..lanes.width).map(|j| start + j * lanes.inner);
                let m = indices
                    .clone()
                    .map(|i| x[i])
                    .fold(f32::NEG_INFINITY, f32::max);
                let mut denom = 0f64;
                for i in indices.clone() {
                    let v = x[i] - m;
                    let exp = v.exp();
                    out[i] = if log { v } else { exp };
                    denom += exp as f64;
                }
                if log {
                    let z = (denom as f32).ln();
                    for i in indices {
                        out[i] -= z;
                    }
                } else {
                    let s = (denom as f32).recip();
                    for i in indices {
                        out[i] *= s;
                    }
                }
            });
        }
        let data = Arc::new(out);
        let y = data.clone();
        let node = Node::record(&[self], move |g| {
            let mut dx = vec![0.; g.len()];
            lanes.each(|_, start| {
                let indices = (0..lanes.width).map(|j| start + j * lanes.inner);
                let total = indices
                    .clone()
                    .map(|i| if log { g[i] } else { g[i] * y[i] })
                    .sum::<f32>();
                for i in indices {
                    dx[i] = if log {
                        g[i] - total * y[i].exp()
                    } else {
                        y[i] * (g[i] - total)
                    };
                }
            });
            vec![dx]
        });
        Self::from_storage(
            crate::device::Storage::Cpu(data)
                .on(self.device_type())
                .unwrap(),
            self.shape(),
            node,
        )
        .with_rule(Rule::Softmax(dim, log))
    }
}

impl Tensor {
    /// Global extrema divide the incoming gradient equally between tied elements.
    pub fn max_all(&self) -> Self {
        self.global_extreme(true)
    }
    pub fn min_all(&self) -> Self {
        self.global_extreme(false)
    }
    fn global_extreme(&self, max: bool) -> Self {
        let x = self.data();
        let v = x
            .iter()
            .copied()
            .reduce(|a, b| {
                if a.is_nan() || b.is_nan() {
                    f32::NAN
                } else if max {
                    a.max(b)
                } else {
                    a.min(b)
                }
            })
            .expect("empty extrema reduction");
        Self::from_op(vec![v], &[], &[self], move |g| {
            let tied = |x: f32| x == v || (x.is_nan() && v.is_nan());
            let scale = g[0] / x.iter().filter(|&&x| tied(x)).count() as f32;
            vec![x
                .iter()
                .map(|&x| if tied(x) { scale } else { 0. })
                .collect()]
        })
        .with_rule(Rule::Extreme(v))
    }

    pub fn logsumexp(&self, dim: i32, keepdim: bool) -> Self {
        let (shape, lanes) = self.reduction(dim, keepdim);
        let x = self.data();
        let mut out = vec![f32::NEG_INFINITY; numel(&shape)];
        lanes.each(|i, offset| {
            let indices = (0..lanes.width).map(|j| offset + j * lanes.inner);
            let max = indices
                .clone()
                .map(|j| x[j])
                .fold(f32::NEG_INFINITY, f32::max);
            let shift = if max.is_finite() { max } else { 0. };
            let total = indices.map(|j| (x[j] - shift).exp() as f64).sum::<f64>();
            out[i] = shift + total.ln() as f32;
        });
        // PyTorch differentiates the rounded forward result. Recomputing a
        // softmax gives different gradients when the logits have large offsets.
        let out = Arc::new(out);
        let saved = out.clone();
        let node = Node::record(&[self], move |g| {
            let mut dx = vec![0.; x.len()];
            lanes.each(|i, offset| {
                for j in 0..lanes.width {
                    let index = offset + j * lanes.inner;
                    dx[index] = (x[index] - saved[i]).exp() * g[i];
                }
            });
            vec![dx]
        });
        Self::from_storage(
            crate::device::Storage::Cpu(out)
                .on(self.device_type())
                .unwrap(),
            &shape,
            node,
        )
        .with_rule(Rule::Logsumexp(dim))
    }

    pub fn cumsum(&self, dim: i32) -> Self {
        let (_, lanes) = self.reduction(dim, true);
        let scan = move |x: &[f32], reverse: bool| {
            let mut out = vec![0.; x.len()];
            lanes.each(|_, offset| {
                let mut sum = 0f64;
                for i in 0..lanes.width {
                    let j = if reverse { lanes.width - 1 - i } else { i };
                    let k = offset + j * lanes.inner;
                    sum += x[k] as f64;
                    out[k] = sum as f32;
                }
            });
            out
        };
        Self::from_op(scan(&self.data(), false), self.shape(), &[self], move |g| {
            vec![scan(g, true)]
        })
        .with_rule(Rule::Cumsum(dim))
    }

    /// Product along one axis. Prefix and suffix products keep derivatives
    /// valid even when one or more inputs are zero.
    pub fn prod_dim(&self, dim: i32, keepdim: bool) -> Self {
        let (shape, lanes) = self.reduction(dim, keepdim);
        let x = self.data();
        let mut out = vec![1.; numel(&shape)];
        lanes.each(|i, offset| {
            for j in 0..lanes.width {
                out[i] *= x[offset + j * lanes.inner];
            }
        });
        Self::from_op(out, &shape, &[self], move |g| {
            let mut dx = vec![0.; x.len()];
            lanes.each(|i, offset| {
                let mut prefix = g[i];
                for j in 0..lanes.width {
                    let k = offset + j * lanes.inner;
                    dx[k] = prefix;
                    prefix *= x[k];
                }
                let mut suffix = 1.;
                for j in (0..lanes.width).rev() {
                    let k = offset + j * lanes.inner;
                    dx[k] *= suffix;
                    suffix *= x[k];
                }
            });
            vec![dx]
        })
        .with_rule(Rule::Prod(dim))
    }

    /// Return the best k values in sorted order and their indices within each lane.
    pub fn topk(&self, k: usize, dim: i32, largest: bool) -> (Self, Vec<usize>) {
        let d = super::axis(dim, self.ndim);
        let lanes = Lanes::new(self.shape(), d);
        assert!(k <= lanes.width, "k exceeds dimension size");
        let mut shape = self.shape.clone();
        shape[d] = k;
        let x = self.data();
        let mut ids = vec![0; numel(&shape)];
        if !ids.is_empty() {
            let mut row = Vec::with_capacity(lanes.width);
            lanes.each(|i, start| {
                row.clear();
                row.extend(0..lanes.width);
                let cmp = |&a: &usize, &b: &usize| {
                    let ax = x[start + a * lanes.inner];
                    let bx = x[start + b * lanes.inner];
                    let order = ax
                        .partial_cmp(&bx)
                        .unwrap_or_else(|| ax.is_nan().cmp(&bx.is_nan()));
                    (if largest { order.reverse() } else { order }).then(a.cmp(&b))
                };
                if k < row.len() {
                    row.select_nth_unstable_by(k, cmp);
                }
                row[..k].sort_unstable_by(cmp);
                let offset = (i / lanes.inner) * k * lanes.inner + i % lanes.inner;
                for j in 0..k {
                    ids[offset + j * lanes.inner] = row[j];
                }
            });
        }
        (self.gather(dim, &ids, &shape), ids)
    }
    pub fn sort(&self, dim: i32, descending: bool) -> (Self, Vec<usize>) {
        self.topk(self.size(dim), dim, descending)
    }
}
