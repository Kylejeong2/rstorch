use super::{numel, Tensor};
use crate::{autograd::Rule, device::Op};
use std::f32::consts::{FRAC_1_SQRT_2, PI};

/// Equal trailing dimensions form a contiguous inner loop. Leading dimensions
/// use zero strides for expanded axes, without materializing repeated operands.
pub(super) struct Broadcast {
    pub shape: Vec<usize>,
    strides: Vec<(usize, usize)>,
    block: usize,
}

impl Broadcast {
    pub fn new(a: &[usize], b: &[usize]) -> Self {
        let rank = a.len().max(b.len());
        let mut shape = vec![0; rank];
        let mut strides = vec![(0, 0); rank];
        let (mut sa, mut sb) = (1, 1);
        let mut prefix = rank;
        for i in (0..rank).rev() {
            let x = a.get(i.wrapping_sub(rank - a.len())).copied().unwrap_or(1);
            let y = b.get(i.wrapping_sub(rank - b.len())).copied().unwrap_or(1);
            assert!(
                x == y || x == 1 || y == 1,
                "cannot broadcast {a:?} with {b:?}"
            );
            shape[i] = if x == 1 { y } else { x };
            strides[i] = (if x == 1 { 0 } else { sa }, if y == 1 { 0 } else { sb });
            sa *= x;
            sb *= y;
            if i + 1 == prefix && x == y {
                prefix = i;
            }
        }
        numel(&shape);
        strides.truncate(prefix);
        let block = numel(&shape[prefix..]);
        Self {
            shape,
            strides,
            block,
        }
    }

    // Collapse consecutive spatial dimensions when one operand is a
    // per-channel scalar, e.g. NCHW + [1, C, 1, 1]. Matmul and expand
    // keep their original equal-length blocks.
    fn coalesce_scalars(&mut self) -> (usize, usize) {
        if self.block != 1 {
            return (1, 1);
        }
        let mut steps = (1, 1);
        while let Some(&(sx, sy)) = self.strides.last() {
            let candidate = match (sx, sy) {
                (0, s) if s == self.block => (0, 1),
                (s, 0) if s == self.block => (1, 0),
                _ => break,
            };
            if steps != (1, 1) && steps != candidate {
                break;
            }
            steps = candidate;
            self.strides.pop();
            self.block *= self.shape[self.strides.len()];
        }
        steps
    }

    pub fn blocks(&self, mut f: impl FnMut(usize, usize, usize)) {
        if self.block == 0 {
            return;
        }
        for mut index in 0..numel(&self.shape[..self.strides.len()]) {
            let (mut x, mut y) = (0, 0);
            for (i, &(sx, sy)) in self.strides.iter().enumerate().rev() {
                let pos = index % self.shape[i];
                x += pos * sx;
                y += pos * sy;
                index /= self.shape[i];
            }
            f(x, y, self.block);
        }
    }
}

impl Tensor {
    fn binary(
        &self,
        other: &Self,
        op: impl Fn(f32, f32) -> f32,
        derivatives: impl Fn(f32, f32) -> (f32, f32) + Send + Sync + 'static,
    ) -> Self {
        let mut plan = Broadcast::new(self.shape(), other.shape());
        let shape = plan.shape.clone();
        let (sx, sy) = plan.coalesce_scalars();
        let (x, y) = (self.data(), other.data());
        let mut output = Vec::with_capacity(numel(&shape));
        plan.blocks(|a, b, n| {
            if sx == 0 {
                output.extend(y[b..b + n].iter().map(|&v| op(x[a], v)));
            } else if sy == 0 {
                output.extend(x[a..a + n].iter().map(|&u| op(u, y[b])));
            } else {
                output.extend(
                    x[a..a + n]
                        .iter()
                        .zip(&y[b..b + n])
                        .map(|(&u, &v)| op(u, v)),
                );
            }
        });
        let (gx, gy) = (self.requires_grad(), other.requires_grad());
        Self::from_op(output, &shape, &[self, other], move |grad| {
            let mut dx = vec![0.; if gx { x.len() } else { 0 }];
            let mut dy = vec![0.; if gy { y.len() } else { 0 }];
            let mut offset = 0;
            plan.blocks(|a, b, n| {
                for i in 0..n {
                    let (du, dv) = derivatives(x[a + i * sx], y[b + i * sy]);
                    if gx {
                        dx[a + i * sx] += grad[offset + i] * du;
                    }
                    if gy {
                        dy[b + i * sy] += grad[offset + i] * dv;
                    }
                }
                offset += n;
            });
            vec![dx, dy]
        })
    }

    pub fn add(&self, rhs: &Self) -> Self {
        if let Some(output) = self.autocast_binary(rhs, Self::add) {
            return output;
        }
        if self.device != "cpu" {
            if let Some(result) = self.gpu_binary(rhs, Op::Add) {
                return result.with_rule(Rule::Add);
            }
        }
        self.binary(rhs, |x, y| x + y, |_, _| (1., 1.))
            .with_rule(Rule::Add)
    }
    pub fn sub(&self, rhs: &Self) -> Self {
        if let Some(output) = self.autocast_binary(rhs, Self::sub) {
            return output;
        }
        if self.device != "cpu" {
            if let Some(result) = self.gpu_binary(rhs, Op::Sub) {
                return result.with_rule(Rule::Sub);
            }
        }
        self.binary(rhs, |x, y| x - y, |_, _| (1., -1.))
            .with_rule(Rule::Sub)
    }
    pub fn mul(&self, rhs: &Self) -> Self {
        if let Some(output) = self.autocast_binary(rhs, Self::mul) {
            return output;
        }
        if self.device != "cpu" {
            if let Some(result) = self.gpu_binary(rhs, Op::Mul) {
                return result.with_rule(Rule::Mul);
            }
        }
        self.binary(rhs, |x, y| x * y, |x, y| (y, x))
            .with_rule(Rule::Mul)
    }
    pub fn elementwise_mul(&self, rhs: &Self) -> Self {
        self.mul(rhs)
    }
    pub fn div(&self, rhs: &Self) -> Self {
        if self.device != "cpu" {
            if let Some(result) = self.gpu_binary(rhs, Op::Div) {
                return result.with_rule(Rule::Div);
            }
        }
        self.binary(rhs, |x, y| x / y, |x, y| (y.recip(), -x / y / y))
            .with_rule(Rule::Div)
    }
    pub fn pow_tensor(&self, rhs: &Self) -> Self {
        self.binary(rhs, f32::powf, |x, y| {
            (
                if y == 0. { 0. } else { y * x.powf(y - 1.) },
                if x == 0. && y >= 0. {
                    0.
                } else {
                    x.powf(y) * x.ln()
                },
            )
        })
        .with_rule(Rule::PowTensor)
    }

    pub(super) fn unary(
        &self,
        f: impl Fn(f32) -> f32,
        derivative: impl Fn(f32) -> f32 + Send + Sync + 'static,
    ) -> Self {
        let x = self.data();
        let data = x.iter().copied().map(f).collect();
        Self::from_op(data, self.shape(), &[self], move |g| {
            vec![x.iter().zip(g).map(|(&v, &d)| d * derivative(v)).collect()]
        })
    }

    pub fn scalar_mul(&self, s: f32) -> Self {
        if self.device != "cpu" {
            return self.gpu_unary(Op::Mul, s).with_rule(Rule::Scale(s));
        }
        self.unary(|x| x * s, move |_| s).with_rule(Rule::Scale(s))
    }
    pub fn scalar_add(&self, s: f32) -> Self {
        if self.device != "cpu" {
            return self.gpu_unary(Op::Add, s).with_rule(Rule::Identity);
        }
        self.unary(|x| x + s, |_| 1.).with_rule(Rule::Identity)
    }
    pub fn neg(&self) -> Self {
        self.scalar_mul(-1.)
    }
    pub fn abs(&self) -> Self {
        if self.device != "cpu" {
            return self.gpu_unary(Op::Abs, 0.).with_rule(Rule::Abs);
        }
        self.unary(f32::abs, |x| {
            if x == 0. || x.is_nan() {
                0.
            } else {
                x.signum()
            }
        })
        .with_rule(Rule::Abs)
    }
    pub fn pow(&self, p: f32) -> Self {
        if self.device != "cpu" && p == 2. {
            return crate::amp::full_precision(|| self.mul(self));
        }
        match p {
            0. => self.unary(|_| 1., |_| 0.),
            1. => self.unary(|x| x, |_| 1.),
            2. => self.unary(|x| x * x, |x| 2. * x),
            _ => self.unary(|x| x.powf(p), move |x| p * x.powf(p - 1.)),
        }
        .with_rule(Rule::Pow(p))
    }
    pub fn square(&self) -> Self {
        self.pow(2.)
    }
    pub fn sqrt(&self) -> Self {
        if self.device != "cpu" {
            return self.gpu_unary(Op::Sqrt, 0.).with_rule(Rule::Pow(0.5));
        }
        self.unary(f32::sqrt, |x| 0.5 / x.sqrt())
            .with_rule(Rule::Pow(0.5))
    }
    pub fn rsqrt(&self) -> Self {
        self.unary(|x| x.sqrt().recip(), |x| -0.5 / x.sqrt() / x)
            .with_rule(Rule::Pow(-0.5))
    }
    pub fn reciprocal(&self) -> Self {
        if self.device != "cpu" {
            return self
                .gpu_unary(Op::ReverseDiv, 1.)
                .with_rule(Rule::ReverseDiv(1.));
        }
        self.unary(f32::recip, |x| -1. / (x * x))
            .with_rule(Rule::ReverseDiv(1.))
    }
    pub fn log(&self) -> Self {
        if self.device != "cpu" {
            return self.gpu_unary(Op::Log, 0.).with_rule(Rule::Log);
        }
        self.unary(f32::ln, f32::recip).with_rule(Rule::Log)
    }
    pub fn log1p(&self) -> Self {
        self.unary(f32::ln_1p, |x| (1. + x).recip())
            .with_rule(Rule::Log1p)
    }
    pub fn exp(&self) -> Self {
        if self.device != "cpu" {
            return self.gpu_unary(Op::Exp, 0.).with_rule(Rule::Exp);
        }
        self.unary(f32::exp, f32::exp).with_rule(Rule::Exp)
    }
    pub fn sin(&self) -> Self {
        if self.device != "cpu" {
            return self.gpu_unary(Op::Sin, 0.).with_rule(Rule::Sin);
        }
        self.unary(f32::sin, f32::cos).with_rule(Rule::Sin)
    }
    pub fn cos(&self) -> Self {
        if self.device != "cpu" {
            return self.gpu_unary(Op::Cos, 0.).with_rule(Rule::Cos);
        }
        self.unary(f32::cos, |x| -x.sin()).with_rule(Rule::Cos)
    }
    pub fn tanh(&self) -> Self {
        if let Some(output) = self.autocast_unary(Self::tanh) {
            return output;
        }
        if self.device != "cpu" {
            return self.gpu_unary(Op::Tanh, 0.).with_rule(Rule::Tanh);
        }
        self.unary(f32::tanh, |x| 1. - x.tanh().powi(2))
            .with_rule(Rule::Tanh)
    }
    pub fn relu(&self) -> Self {
        if let Some(output) = self.autocast_unary(Self::relu) {
            return output;
        }
        if self.device != "cpu" {
            return self.gpu_unary(Op::Relu, 0.).with_rule(Rule::Relu);
        }
        self.unary(
            |x| if x < 0. { 0. } else { x },
            |x| if x <= 0. { 0. } else { 1. },
        )
        .with_rule(Rule::Relu)
    }
    pub fn leaky_relu(&self, slope: f32) -> Self {
        if let Some(output) = self.autocast_unary(|v| v.leaky_relu(slope)) {
            return output;
        }
        self.unary(
            |x| if x > 0. { x } else { x * slope },
            move |x| if x > 0. { 1. } else { slope },
        )
        .with_rule(Rule::LeakyRelu(slope))
    }
    pub fn clamp(&self, min: f32, max: f32) -> Self {
        self.unary(
            |x| x.clamp(min, max),
            move |x| if (min..=max).contains(&x) { 1. } else { 0. },
        )
        .with_rule(Rule::Clamp(min, max))
    }
    pub fn sigmoid(&self) -> Self {
        if let Some(output) = self.autocast_unary(Self::sigmoid) {
            return output;
        }
        if self.device != "cpu" {
            return self.gpu_unary(Op::Sigmoid, 0.).with_rule(Rule::Sigmoid);
        }
        self.unary(sigmoid, |x| {
            let s = sigmoid(x);
            s * (1. - s)
        })
        .with_rule(Rule::Sigmoid)
    }
    pub fn silu(&self) -> Self {
        if let Some(output) = self.autocast_unary(Self::silu) {
            return output;
        }
        if self.device != "cpu" {
            return self.gpu_unary(Op::Silu, 0.).with_rule(Rule::Silu);
        }
        self.unary(
            |x| x * sigmoid(x),
            |x| {
                let s = sigmoid(x);
                s * (1. + x * (1. - s))
            },
        )
        .with_rule(Rule::Silu)
    }
    pub fn softplus(&self) -> Self {
        self.softplus_with(1., 20.)
    }

    /// Softplus with configurable slope and a linear region above threshold.
    pub fn softplus_with(&self, beta: f32, threshold: f32) -> Self {
        let linear = move |x: f32| beta * x > threshold;
        self.unary(
            move |x| {
                let z = beta * x;
                if linear(x) {
                    x
                } else {
                    (z.max(0.) + (-z.abs()).exp().ln_1p()) / beta
                }
            },
            move |x| if linear(x) { 1. } else { sigmoid(beta * x) },
        )
        .with_rule(Rule::Softplus(beta, threshold))
    }
    /// Gaussian error function, with a differentiable analytic derivative.
    pub fn erf(&self) -> Self {
        self.unary(libm::erff, |x| {
            std::f32::consts::FRAC_2_SQRT_PI * (-x * x).exp()
        })
        .with_rule(Rule::Erf)
    }
    /// Tanh approximation matching GELU with approximate="tanh".
    pub fn gelu_tanh(&self) -> Self {
        if let Some(output) = self.autocast_unary(Self::gelu_tanh) {
            return output;
        }
        let argument = (self + self.pow(3.) * 0.044715) * (2. / PI).sqrt();
        self * 0.5 * (argument.tanh() + 1.)
    }

    /// Exact Gaussian error linear unit (erf form).
    pub fn gelu(&self) -> Self {
        if let Some(output) = self.autocast_unary(Self::gelu) {
            return output;
        }
        if self.device != "cpu" {
            return self.gpu_unary(Op::Gelu, 0.).with_rule(Rule::Gelu);
        }
        fn cdf(x: f32) -> f32 {
            0.5 * (1. + libm::erff(x * FRAC_1_SQRT_2))
        }
        self.unary(
            |x| x * cdf(x),
            |x| cdf(x) + x * (-0.5 * x * x).exp() / (2. * PI).sqrt(),
        )
        .with_rule(Rule::Gelu)
    }
}

fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}

macro_rules! binary_operator {
    ($trait:ident, $method:ident, $scalar:expr, $reverse:expr) => {
        impl std::ops::$trait<&Tensor> for &Tensor {
            type Output = Tensor;
            fn $method(self, rhs: &Tensor) -> Tensor {
                Tensor::$method(self, rhs)
            }
        }
        impl std::ops::$trait<Tensor> for &Tensor {
            type Output = Tensor;
            fn $method(self, rhs: Tensor) -> Tensor {
                Tensor::$method(self, &rhs)
            }
        }
        impl std::ops::$trait<&Tensor> for Tensor {
            type Output = Tensor;
            fn $method(self, rhs: &Tensor) -> Tensor {
                Tensor::$method(&self, rhs)
            }
        }
        impl std::ops::$trait<Tensor> for Tensor {
            type Output = Tensor;
            fn $method(self, rhs: Tensor) -> Tensor {
                Tensor::$method(&self, &rhs)
            }
        }
        impl std::ops::$trait<f32> for &Tensor {
            type Output = Tensor;
            fn $method(self, rhs: f32) -> Tensor {
                ($scalar)(self, rhs)
            }
        }
        impl std::ops::$trait<f32> for Tensor {
            type Output = Tensor;
            fn $method(self, rhs: f32) -> Tensor {
                ($scalar)(&self, rhs)
            }
        }
        impl std::ops::$trait<&Tensor> for f32 {
            type Output = Tensor;
            fn $method(self, rhs: &Tensor) -> Tensor {
                ($reverse)(rhs, self)
            }
        }
        impl std::ops::$trait<Tensor> for f32 {
            type Output = Tensor;
            fn $method(self, rhs: Tensor) -> Tensor {
                ($reverse)(&rhs, self)
            }
        }
    };
}
binary_operator!(Add, add, Tensor::scalar_add, Tensor::scalar_add);
binary_operator!(
    Sub,
    sub,
    |t: &Tensor, s: f32| t.scalar_add(-s),
    |t: &Tensor, s: f32| if t.device != "cpu" {
        t.neg().scalar_add(s)
    } else {
        t.unary(|x| s - x, |_| -1.).with_rule(Rule::Scale(-1.))
    }
);
binary_operator!(Mul, mul, Tensor::scalar_mul, Tensor::scalar_mul);
binary_operator!(
    Div,
    div,
    |t: &Tensor, s: f32| if t.device != "cpu" {
        t.gpu_unary(Op::Div, s).with_rule(Rule::Scale(1. / s))
    } else {
        t.unary(|x| x / s, move |_| 1. / s)
            .with_rule(Rule::Scale(1. / s))
    },
    |t: &Tensor, s: f32| if t.device != "cpu" {
        t.gpu_unary(Op::ReverseDiv, s)
            .with_rule(Rule::ReverseDiv(s))
    } else {
        t.unary(|x| s / x, move |x| -s / x / x)
            .with_rule(Rule::ReverseDiv(s))
    }
);

impl std::ops::Neg for &Tensor {
    type Output = Tensor;
    fn neg(self) -> Tensor {
        Tensor::neg(self)
    }
}
impl std::ops::Neg for Tensor {
    type Output = Tensor;
    fn neg(self) -> Tensor {
        Tensor::neg(&self)
    }
}
