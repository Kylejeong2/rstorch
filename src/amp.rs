//! Mixed-precision operators and dynamic loss scaling.
//!
//! Dense products round inputs and accumulate into FP32. Selected activations,
//! tensor add/subtract/multiply and pooling round both inputs and outputs.
//! Embeddings round the selected rows. Reductions, losses, normalization,
//! optimizer state and master weights stay in FP32. CPU uses FP32 arithmetic
//! on rounded operands. Casts have identity derivatives.
//!
//! ```
//! use rstorch::{amp::{autocast, GradScaler, Precision}, optim::SGD, Tensor};
//! let w = Tensor::ones(&[3, 1]).with_grad();
//! let mut optimizer = SGD::new(vec![w.clone()], 0.01, 0.);
//! let mut scaler = GradScaler::new(128., 100)?;
//! let x = Tensor::ones(&[2, 3]);
//! let loss = autocast(Precision::F16, || x.matmul(&w).mean_all());
//! scaler.scale(&loss).backward();
//! assert!(scaler.step(&mut optimizer));
//! # Ok::<(), String>(())
//! ```
use crate::{
    autograd::{Node, Rule},
    device::{Op, Storage},
    optim::Optimizer,
    Tensor,
};
use std::{cell::Cell, sync::Arc};

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    #[default]
    F32,
    F16,
    BF16,
}

thread_local! {
    static PRECISION: Cell<Precision> = const { Cell::new(Precision::F32) };
}

/// Select the precision of eligible operators on the calling thread, including nested
/// scopes. The previous setting is restored even if the closure panics.
pub fn autocast<T>(precision: Precision, f: impl FnOnce() -> T) -> T {
    struct Restore(Precision);
    impl Drop for Restore {
        fn drop(&mut self) {
            PRECISION.set(self.0);
        }
    }
    let _guard = Restore(PRECISION.replace(precision));
    f()
}

pub fn current_precision() -> Precision {
    PRECISION.get()
}

impl Precision {
    pub(crate) fn round(self, values: &[f32]) -> Vec<f32> {
        use half::slice::HalfFloatSliceExt;
        fn convert<T: Default + Copy>(values: &[f32]) -> Vec<f32>
        where
            [T]: HalfFloatSliceExt,
        {
            let mut temp = vec![T::default(); values.len()];
            temp.convert_from_f32_slice(values);
            temp.to_f32_vec()
        }
        match self {
            Self::F16 => convert::<half::f16>(values),
            Self::BF16 => convert::<half::bf16>(values),
            Self::F32 => values.to_vec(),
        }
    }
    pub(crate) fn operand(self, values: Arc<Vec<f32>>) -> Arc<Vec<f32>> {
        if self == Self::F32 {
            values
        } else {
            Arc::new(self.round(&values))
        }
    }
}

/// Keep numerically sensitive composites out of reduced-precision scopes.
pub(crate) fn full_precision<T>(f: impl FnOnce() -> T) -> T {
    autocast(Precision::F32, f)
}

impl Tensor {
    // Explicit cast edges keep both backward paths on the exact same saved
    // values. In particular, the derivative of sigmoid uses the unrounded
    // FP32 intermediate and the caller may leave autocast before backward.
    pub(crate) fn autocast_unary(&self, op: impl FnOnce(&Self) -> Self) -> Option<Self> {
        let p = current_precision();
        (p != Precision::F32).then(|| full_precision(|| op(&self.round_to(p)).round_to(p)))
    }

    pub(crate) fn autocast_binary(&self, rhs: &Self, op: fn(&Self, &Self) -> Self) -> Option<Self> {
        let p = current_precision();
        (p != Precision::F32)
            .then(|| full_precision(|| op(&self.round_to(p), &rhs.round_to(p)).round_to(p)))
    }

    /// Round values through a selected format, returning FP32 storage on the
    /// original device. Gradients pass through the cast unchanged.
    pub fn round_to(&self, precision: Precision) -> Self {
        let values = match self.logical_storage() {
            Storage::Cpu(v) => Storage::Cpu(precision.operand(v)),
            #[allow(unreachable_patterns)]
            gpu => gpu.quantize(precision),
        };
        let node = Node::native(&[self], |g| vec![g.clone()]);
        Self::from_storage(values, self.shape(), node).with_rule(Rule::Identity)
    }
}

/// Dynamic loss scale for one optimizer. Synchronize scaled gradients across
/// workers before calling `step` so every rank makes the same overflow decision.
#[derive(Clone, Debug, serde::Serialize)]
pub struct GradScaler {
    scale: f32,
    growth_interval: usize,
    successes: usize,
}

impl Default for GradScaler {
    fn default() -> Self {
        Self {
            scale: 65536.,
            growth_interval: 2000,
            successes: 0,
        }
    }
}

impl GradScaler {
    pub fn new(scale: f32, growth_interval: usize) -> Result<Self, String> {
        if !scale.is_finite() || scale < f32::MIN_POSITIVE || growth_interval == 0 {
            return Err(
                "expected a positive normal loss scale and a nonzero growth interval".into(),
            );
        }
        Ok(Self {
            scale,
            growth_interval,
            successes: 0,
        })
    }

    pub fn get_scale(&self) -> f32 {
        self.scale
    }

    pub fn scale(&self, loss: &Tensor) -> Tensor {
        loss.scalar_mul(self.scale)
    }

    /// Unscale gradients once, skip the entire update on overflow and adjust
    /// the scale for the next iteration. Returns whether the optimizer ran.
    pub fn step(&mut self, optimizer: &mut dyn Optimizer) -> bool {
        self.step_with(optimizer, |_| {})
    }

    /// Run a callback such as gradient clipping after unscaling, before step.
    pub fn step_with(
        &mut self,
        optimizer: &mut dyn Optimizer,
        before_step: impl FnOnce(&dyn Optimizer),
    ) -> bool {
        let inverse = self.scale.recip();
        let mut finite = true;
        let mut flags = std::collections::HashMap::<_, Storage>::new();
        let mut any = false;
        for (_, _, parameter) in &optimizer.params().parameters {
            let Some(gradient) = parameter.grad() else {
                continue;
            };
            any = true;
            if gradient.device == crate::Device::Cpu {
                gradient.update_data(|values| {
                    for x in values {
                        *x *= inverse;
                        finite &= x.is_finite();
                    }
                });
            } else if gradient.numel != 0 {
                let values = gradient.raw_storage().scalar(Op::Mul, inverse);
                // IEEE multiplication by zero maps every finite value to zero
                // and every infinity or NaN to NaN. Reduce to one flag per GPU.
                let flag = values.scalar(Op::Mul, 0.).sum(1, gradient.numel, 1);
                flags
                    .entry(gradient.device_type())
                    .and_modify(|value| *value = value.binary(&flag, Op::Add))
                    .or_insert(flag);
                gradient.replace_storage(values);
            }
        }
        if !any {
            return false;
        }
        if !finite || flags.values().any(|flag| !flag.host()[0].is_finite()) {
            self.scale = (self.scale * 0.5).max(f32::MIN_POSITIVE);
            self.successes = 0;
            return false;
        }
        before_step(optimizer);
        optimizer.step();
        self.successes += 1;
        if self.successes == self.growth_interval {
            if (self.scale * 2.).is_finite() {
                self.scale *= 2.;
            }
            self.successes = 0;
        }
        true
    }
}

impl<'de> serde::Deserialize<'de> for GradScaler {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct State {
            scale: f32,
            growth_interval: usize,
            successes: usize,
        }
        let state = State::deserialize(deserializer)?;
        let mut scaler =
            Self::new(state.scale, state.growth_interval).map_err(serde::de::Error::custom)?;
        if state.successes >= state.growth_interval {
            return Err(serde::de::Error::custom("invalid growth tracker"));
        }
        scaler.successes = state.successes;
        Ok(scaler)
    }
}
