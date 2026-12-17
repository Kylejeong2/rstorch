//! Convolution, pooling, and batch normalization for channel-first tensors.

use super::derivatives::{linearized, norm_grad, Normalization};
use super::{Module, Parameter, ParameterTensor};
use crate::Tensor;
use std::fmt;

#[derive(Clone, Copy, Debug)]
pub struct Conv2dConfig {
    pub stride: usize,
    pub padding: usize,
    pub dilation: usize,
    pub groups: usize,
    pub bias: bool,
}

impl Default for Conv2dConfig {
    fn default() -> Self {
        Self {
            stride: 1,
            padding: 0,
            dilation: 1,
            groups: 1,
            bias: true,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Window {
    kernel: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
}

impl Window {
    fn output_len(self, input: usize) -> Result<usize, String> {
        let padded = input
            .checked_add(self.padding)
            .and_then(|n| n.checked_add(self.padding));
        let extent = (self.kernel - 1)
            .checked_mul(self.dilation)
            .and_then(|n| n.checked_add(1));
        padded
            .zip(extent)
            .and_then(|(n, k)| n.checked_sub(k))
            .map(|n| n / self.stride + 1)
            .ok_or_else(|| "kernel does not fit padded input or shape overflows".into())
    }

    fn layout(self, x: &Tensor) -> Result<Layout, String> {
        let (n, c, h, w) = match *x.shape() {
            [n, c, h, w] => (n, c, h, w),
            [c, h, w] => (1, c, h, w),
            _ => return Err("expected [N,C,H,W] or [C,H,W] input".into()),
        };
        if c == 0 || h == 0 || w == 0 {
            return Err("channels, height and width must be nonzero".into());
        }
        Ok(Layout {
            n,
            c,
            h,
            w,
            oh: self.output_len(h)?,
            ow: self.output_len(w)?,
        })
    }
}

#[derive(Clone, Copy)]
struct Layout {
    n: usize,
    c: usize,
    h: usize,
    w: usize,
    oh: usize,
    ow: usize,
}

impl Layout {
    // Every callback maps one valid horizontal run to a contiguous im2col row.
    // The inverse map uses exactly the same offsets for overlapping gradients.
    fn runs(self, win: Window, mut f: impl FnMut(usize, usize, usize)) {
        let Window {
            kernel,
            stride,
            padding,
            dilation,
        } = win;
        let Self { n, c, h, w, oh, ow } = self;
        for plane in 0..n * c {
            for ky in 0..kernel {
                for kx in 0..kernel {
                    let dx = kx * dilation;
                    let left = padding.saturating_sub(dx).div_ceil(stride);
                    let right = (padding + w).saturating_sub(dx).div_ceil(stride).min(ow);
                    if left >= right {
                        continue;
                    }
                    let ix = dx + left * stride - padding;
                    let row = ((plane * kernel + ky) * kernel + kx) * oh;
                    for oy in 0..oh {
                        let y = ky * dilation + oy * stride;
                        if (padding..padding + h).contains(&y) {
                            let start = (plane * h + y - padding) * w + ix;
                            f(start, (row + oy) * ow + left, right - left);
                        }
                    }
                }
            }
        }
    }

    fn columns(self, x: &Tensor, win: Window, groups: usize) -> Result<Tensor, String> {
        let Window {
            kernel,
            stride,
            padding,
            ..
        } = win;
        let depth = (self.c / groups)
            .checked_mul(kernel)
            .and_then(|v| v.checked_mul(kernel))
            .ok_or("convolution kernel size overflows")?;
        let positions = self
            .oh
            .checked_mul(self.ow)
            .ok_or("convolution output size overflows")?;
        let shape = [self.n, groups, depth, positions];
        if kernel == 1 && stride == 1 && padding == 0 {
            return Ok(x.reshape(&shape));
        }

        let count = shape
            .iter()
            .try_fold(1usize, |a, &b| a.checked_mul(b))
            .ok_or("convolution workspace size overflows")?;
        let unfold = move |data: &[f32]| {
            let mut cols = vec![0.; count];
            self.runs(win, |i, j, len| {
                let row = &mut cols[j..j + len];
                if stride == 1 {
                    row.copy_from_slice(&data[i..i + len]);
                } else {
                    for (k, elt) in row.iter_mut().enumerate() {
                        *elt = data[i + k * stride];
                    }
                }
            });
            cols
        };
        let size = x.numel;
        Ok(linearized(unfold(&x.data()), &shape, x, unfold, move |g| {
            let mut dx = vec![0.; size];
            self.runs(win, |i, j, len| {
                let row = &g[j..j + len];
                if stride == 1 {
                    for (d, &v) in dx[i..i + len].iter_mut().zip(row) {
                        *d += v;
                    }
                } else {
                    for (k, &v) in row.iter().enumerate() {
                        dx[i + k * stride] += v;
                    }
                }
            });
            dx
        }))
    }

    fn pool_windows(
        self,
        win: Window,
        mut f: impl FnMut(usize, usize, usize, usize, usize, usize),
    ) {
        let Self { n, c, h, w, oh, ow } = self;
        let Window {
            kernel,
            stride,
            padding,
            ..
        } = win;
        let bounds = |pos: usize, limit| {
            let start = pos * stride;
            (
                start.saturating_sub(padding),
                (start + kernel - padding).min(limit),
            )
        };
        for plane in 0..n * c {
            for y in 0..oh {
                let (top, bottom) = bounds(y, h);
                for x in 0..ow {
                    let (left, right) = bounds(x, w);
                    f(
                        (plane * oh + y) * ow + x,
                        plane * h * w,
                        top,
                        bottom,
                        left,
                        right,
                    );
                }
            }
        }
    }
}

/// Square-kernel cross-correlation on NCHW or CHW inputs. Weights use the
/// PyTorch layout `[out_channels, in_channels / groups, kernel, kernel]`.
pub struct Conv2d {
    pub weight: ParameterTensor,
    pub bias: Option<ParameterTensor>,
    window: Window,
    groups: usize,
    training: bool,
}

impl Conv2d {
    pub fn new(in_channels: usize, out_channels: usize, kernel: usize) -> Self {
        Self::with_config(in_channels, out_channels, kernel, Conv2dConfig::default())
    }

    pub fn with_config(
        in_channels: usize,
        out_channels: usize,
        kernel: usize,
        config: Conv2dConfig,
    ) -> Self {
        let Conv2dConfig {
            stride,
            padding,
            dilation,
            groups,
            bias,
        } = config;
        assert!(kernel > 0 && stride > 0 && dilation > 0 && groups > 0);
        assert!(
            in_channels > 0
                && out_channels > 0
                && in_channels.is_multiple_of(groups)
                && out_channels.is_multiple_of(groups)
        );
        let depth = in_channels / groups;
        let fan_in = depth
            .checked_mul(kernel)
            .and_then(|v| v.checked_mul(kernel))
            .expect("kernel size overflows");
        let bound = (fan_in as f32).sqrt().recip();
        Self {
            weight: ParameterTensor::uniform(&[out_channels, depth, kernel, kernel], bound),
            bias: bias.then(|| ParameterTensor::uniform(&[out_channels], bound)),
            window: Window {
                kernel,
                stride,
                padding,
                dilation,
            },
            groups,
            training: true,
        }
    }

    pub fn stride(mut self, stride: usize) -> Self {
        assert!(stride > 0);
        self.window.stride = stride;
        self
    }

    pub fn padding(mut self, padding: usize) -> Self {
        self.window.padding = padding;
        self
    }

    pub fn dilation(mut self, dilation: usize) -> Self {
        assert!(dilation > 0);
        self.window.dilation = dilation;
        self
    }
}

impl Module for Conv2d {
    fn forward(&self, inputs: &[&Tensor]) -> Result<Tensor, String> {
        let [x] = *inputs else {
            return Err("Conv2d expects one input".into());
        };
        let layout = self.window.layout(x)?;
        let Layout { n, c, oh, ow, .. } = layout;
        let groups = self.groups;
        let out = self.weight.shape()[0];
        if c != groups * self.weight.shape()[1] {
            return Err("Conv2d input channel mismatch".into());
        }
        let columns = layout.columns(x, self.window, groups)?;
        let filters = self
            .weight
            .data()
            .reshape(&[groups, out / groups, columns.shape()[2]]);
        let mut result = filters.matmul(&columns).reshape(&[n, out, oh, ow]);
        if let Some(bias) = &self.bias {
            result = result.add(&bias.data().reshape(&[1, out, 1, 1]));
        }
        Ok(if x.ndim == 3 {
            result.reshape(&[out, oh, ow])
        } else {
            result
        })
    }

    fn parameters(&self) -> Vec<&dyn Parameter> {
        let mut params: Vec<&dyn Parameter> = vec![&self.weight];
        if let Some(b) = &self.bias {
            params.push(b);
        }
        params
    }

    fn parameters_mut(&mut self) -> Vec<&mut dyn Parameter> {
        let mut params: Vec<&mut dyn Parameter> = vec![&mut self.weight];
        if let Some(b) = &mut self.bias {
            params.push(b);
        }
        params
    }

    fn named_parameters(&self) -> Vec<(String, &dyn Parameter)> {
        let mut params: Vec<(String, &dyn Parameter)> = vec![("weight".into(), &self.weight)];
        if let Some(b) = &self.bias {
            params.push(("bias".into(), b));
        }
        params
    }

    fn is_training(&self) -> bool {
        self.training
    }
    fn set_training(&mut self, training: bool) {
        self.training = training;
    }
}

impl fmt::Display for Conv2d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Window {
            kernel,
            stride,
            padding,
            dilation,
        } = self.window;
        write!(f, "Conv2d({}, {}, kernel_size={kernel}, stride={stride}, padding={padding}, dilation={dilation}, groups={}, bias={})", self.weight.shape()[1]*self.groups,self.weight.shape()[0],self.groups,self.bias.is_some())
    }
}

/// Maximum over each square window. Tied maxima route gradients to the first element.
pub type MaxPool2d = Pool2d<true>;
/// Mean of each square window. Zero padding counts toward the divisor by default.
pub type AvgPool2d = Pool2d<false>;

pub struct Pool2d<const MAX: bool> {
    window: Window,
    include_pad: bool,
    training: bool,
}

impl<const MAX: bool> Pool2d<MAX> {
    pub fn new(kernel: usize) -> Self {
        assert!(kernel > 0);
        Self {
            window: Window {
                kernel,
                stride: kernel,
                padding: 0,
                dilation: 1,
            },
            include_pad: true,
            training: true,
        }
    }

    pub fn stride(mut self, stride: usize) -> Self {
        assert!(stride > 0);
        self.window.stride = stride;
        self
    }

    pub fn padding(mut self, padding: usize) -> Self {
        assert!(padding <= self.window.kernel / 2);
        self.window.padding = padding;
        self
    }
}

impl Pool2d<false> {
    pub fn count_include_pad(mut self, include: bool) -> Self {
        self.include_pad = include;
        self
    }
}

impl<const MAX: bool> Module for Pool2d<MAX> {
    fn forward(&self, inputs: &[&Tensor]) -> Result<Tensor, String> {
        let [x] = *inputs else {
            return Err("Pool2d expects one input".into());
        };
        let precision = crate::amp::current_precision();
        if precision != crate::amp::Precision::F32 {
            return crate::amp::full_precision(|| {
                self.apply(&x.round_to(precision))
                    .map(|y| y.round_to(precision))
            });
        }
        let win = self.window;
        let layout = win.layout(x)?;
        let Layout {
            n, c, w, oh, ow, ..
        } = layout;
        let shape = [n, c, oh, ow];
        let shape = &shape[4 - x.ndim..];
        let data = x.data();
        let size = x.numel;
        let mut values = vec![0.; n * c * oh * ow];
        let record_indices = MAX && x.requires_grad() && crate::is_grad_enabled();
        let mut indices = Vec::with_capacity(if record_indices { values.len() } else { 0 });
        let include_pad = self.include_pad;
        let divisor = move |valid| {
            if include_pad {
                win.kernel as f32 * win.kernel as f32
            } else {
                valid as f32
            }
        };
        layout.pool_windows(win, |out, base, top, bottom, left, right| {
            let mut best = base + top * w + left;
            let mut sum = 0.;
            for y in top..bottom {
                let start = base + y * w + left;
                let row = &data[start..start + right - left];
                if MAX {
                    for (i, &v) in row.iter().enumerate() {
                        if v > data[best] || v.is_nan() {
                            best = start + i;
                        }
                    }
                } else {
                    sum += row.iter().sum::<f32>();
                }
            }
            if MAX {
                values[out] = data[best];
                if record_indices {
                    indices.push(best);
                }
            } else {
                values[out] = sum / divisor((right - left) * (bottom - top));
            }
        });
        let indices = std::sync::Arc::new(indices);
        let selected = indices.clone();
        Ok(linearized(
            values,
            shape,
            x,
            move |g| {
                if MAX {
                    return selected.iter().map(|&index| g[index]).collect();
                }
                let mut out = vec![0.; n * c * oh * ow];
                layout.pool_windows(win, |i, base, top, bottom, left, right| {
                    for y in top..bottom {
                        out[i] += g[base + y * w + left..base + y * w + right]
                            .iter()
                            .sum::<f32>();
                    }
                    out[i] /= divisor((right - left) * (bottom - top));
                });
                out
            },
            move |g| {
                let mut dx = vec![0.; size];
                if MAX {
                    for (&i, &v) in indices.iter().zip(g) {
                        dx[i] += v;
                    }
                } else {
                    layout.pool_windows(win, |out, base, top, bottom, left, right| {
                        let part = g[out] / divisor((right - left) * (bottom - top));
                        for y in top..bottom {
                            for d in &mut dx[base + y * w + left..base + y * w + right] {
                                *d += part;
                            }
                        }
                    });
                }
                dx
            },
        ))
    }
    fn is_training(&self) -> bool {
        self.training
    }
    fn set_training(&mut self, training: bool) {
        self.training = training;
    }
    fn module_name(&self) -> &'static str {
        if MAX {
            "MaxPool2d"
        } else {
            "AvgPool2d"
        }
    }
}

impl<const MAX: bool> fmt::Display for Pool2d<MAX> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}(kernel_size={}, stride={}, padding={})",
            self.module_name(),
            self.window.kernel,
            self.window.stride,
            self.window.padding
        )
    }
}

/// Batch normalization for `[N,C]` and `[N,C,L]` inputs.
pub type BatchNorm1d = BatchNorm<1>;
/// Batch normalization for `[N,C,H,W]` inputs.
pub type BatchNorm2d = BatchNorm<2>;

pub struct BatchNorm<const D: usize> {
    pub weight: ParameterTensor,
    pub bias: ParameterTensor,
    pub running_mean: Tensor,
    pub running_var: Tensor,
    pub num_batches_tracked: Tensor,
    eps: f32,
    momentum: f32,
    training: bool,
}

impl<const D: usize> BatchNorm<D> {
    pub fn new(features: usize) -> Self {
        assert!(features > 0);
        let ones = || Tensor::ones(&[features]);
        let zeros = || Tensor::full(&[features], 0.);
        Self {
            weight: ParameterTensor::from_tensor(ones()),
            bias: ParameterTensor::from_tensor(zeros()),
            running_mean: zeros(),
            running_var: ones(),
            num_batches_tracked: Tensor::scalar(0.),
            eps: 1e-5,
            momentum: 0.1,
            training: true,
        }
    }

    pub fn eps(mut self, eps: f32) -> Self {
        assert!(eps.is_finite() && eps > 0.);
        self.eps = eps;
        self
    }

    pub fn momentum(mut self, momentum: f32) -> Self {
        assert!((0.0..=1.).contains(&momentum));
        self.momentum = momentum;
        self
    }
}

impl<const D: usize> Module for BatchNorm<D> {
    fn forward(&self, inputs: &[&Tensor]) -> Result<Tensor, String> {
        let [input] = *inputs else {
            return Err("BatchNorm expects one input".into());
        };
        if !(input.ndim == D + 2 || D == 1 && input.ndim == 2)
            || input.shape()[1] != self.weight.shape()[0]
        {
            return Err(format!("invalid input shape for {self}"));
        }
        let channels = input.size(1);
        let count = input.numel / channels;
        if self.training && count == 1 {
            return Err("BatchNorm training needs multiple samples per channel".into());
        }
        if self.training {
            self.num_batches_tracked.update_data(|v| v[0] += 1.);
        }

        // Each contiguous plane belongs to one channel. Accumulate the mean
        // and centered variance in f64 without storing any image-sized temporaries.
        let plane = input.shape()[2..].iter().product::<usize>().max(1);
        let x = input.data();
        let training = self.training && count > 0;
        let (mean, var) = if training {
            let mut mean = vec![0.; channels];
            let mut var = vec![0.; channels];
            for (i, row) in x.chunks_exact(plane).enumerate() {
                mean[i % channels] += row.iter().map(|&v| v as f64).sum::<f64>();
            }
            for v in &mut mean {
                *v /= count as f64;
            }
            for (i, row) in x.chunks_exact(plane).enumerate() {
                let c = i % channels;
                var[c] += row
                    .iter()
                    .map(|&v| (v as f64 - mean[c]).powi(2))
                    .sum::<f64>();
            }
            for v in &mut var {
                *v /= count as f64;
            }
            let update = |buffer: &Tensor, values: &[f64], correction: f64| {
                buffer.update_data(|old| {
                    for (a, &b) in old.iter_mut().zip(values) {
                        *a = (1. - self.momentum) * *a + self.momentum * (b * correction) as f32;
                    }
                });
            };
            // Only the running variance uses the unbiased estimator.
            update(&self.running_mean, &mean, 1.);
            update(&self.running_var, &var, count as f64 / (count - 1) as f64);
            (mean, var)
        } else {
            let read =
                |buffer: &Tensor| buffer.data().iter().map(|&v| v as f64).collect::<Vec<_>>();
            (read(&self.running_mean), read(&self.running_var))
        };
        let inv: Vec<_> = var
            .into_iter()
            .map(|v| (v + self.eps as f64).sqrt().recip())
            .collect();
        let (weight, bias) = (self.weight.data(), self.bias.data());
        let (w, b) = (weight.data(), bias.data());
        let mut output = Vec::with_capacity(x.len());
        for (i, row) in x.chunks_exact(plane).enumerate() {
            let c = i % channels;
            let scale = inv[c] * w[c] as f64;
            output.extend(
                row.iter()
                    .map(|&v| ((v as f64 - mean[c]) * scale) as f32 + b[c]),
            );
        }
        let need_dx = input.requires_grad();
        let eps = self.eps;
        let mode = if training {
            Normalization::Batch
        } else {
            Normalization::FrozenBatch {
                mean: mean.iter().map(|&v| v as f32).collect(),
                inv: inv.iter().map(|&v| v as f32).collect(),
            }
        };
        Ok(Tensor::from_op_with_vjp(
            output,
            input.shape(),
            &[input, weight, bias],
            move |grad| {
                let mut dw = vec![0.; channels];
                let mut db = vec![0.; channels];
                let rows = || {
                    x.chunks_exact(plane)
                        .zip(grad.chunks_exact(plane))
                        .enumerate()
                };
                for (i, (row, g)) in rows() {
                    let c = i % channels;
                    let mut sum = 0.;
                    let mut dot = 0.;
                    for (&v, &d) in row.iter().zip(g) {
                        sum += d as f64;
                        dot += (v as f64 - mean[c]) * d as f64;
                    }
                    db[c] += sum;
                    dw[c] += dot * inv[c];
                }
                let mut dx = Vec::new();
                if need_dx {
                    dx.reserve(x.len());
                    for (i, (row, g)) in rows() {
                        let c = i % channels;
                        let scale = inv[c] * w[c] as f64;
                        if training {
                            let shift = db[c] / count as f64;
                            let slope = inv[c] * dw[c] / count as f64;
                            dx.extend(row.iter().zip(g).map(|(&v, &d)| {
                                (scale * (d as f64 - shift - slope * (v as f64 - mean[c]))) as f32
                            }));
                        } else {
                            dx.extend(g.iter().map(|&d| (scale * d as f64) as f32));
                        }
                    }
                }
                vec![
                    dx,
                    dw.into_iter().map(|v| v as f32).collect(),
                    db.into_iter().map(|v| v as f32).collect(),
                ]
            },
            move |args, g| norm_grad(args, g, eps, &mode),
        ))
    }

    fn parameters(&self) -> Vec<&dyn Parameter> {
        vec![&self.weight, &self.bias]
    }
    fn parameters_mut(&mut self) -> Vec<&mut dyn Parameter> {
        vec![&mut self.weight, &mut self.bias]
    }
    fn named_parameters(&self) -> Vec<(String, &dyn Parameter)> {
        vec![("weight".into(), &self.weight), ("bias".into(), &self.bias)]
    }
    fn buffers_mut(&mut self) -> Vec<&mut Tensor> {
        vec![
            &mut self.running_mean,
            &mut self.running_var,
            &mut self.num_batches_tracked,
        ]
    }

    fn named_buffers(&self) -> Vec<(String, &Tensor)> {
        vec![
            ("running_mean".into(), &self.running_mean),
            ("running_var".into(), &self.running_var),
            ("num_batches_tracked".into(), &self.num_batches_tracked),
        ]
    }
    fn is_training(&self) -> bool {
        self.training
    }
    fn set_training(&mut self, training: bool) {
        self.training = training;
    }
    fn module_name(&self) -> &'static str {
        if D == 1 {
            "BatchNorm1d"
        } else {
            "BatchNorm2d"
        }
    }
}

impl<const D: usize> fmt::Display for BatchNorm<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}({}, eps={}, momentum={})",
            self.module_name(),
            self.weight.shape()[0],
            self.eps,
            self.momentum
        )
    }
}
