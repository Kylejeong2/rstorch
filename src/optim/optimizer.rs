use super::OptimizerState;
use crate::{nn::Parameter, Tensor};
use std::collections::{HashMap, HashSet};

pub trait Optimizer {
    /// Updates parameters that have gradients. Leaves gradients intact.
    fn step(&mut self);

    fn params(&self) -> &OptimizerParams;
    fn lr(&self) -> f32;
    fn set_lr(&mut self, lr: f32);

    fn zero_grad(&mut self) {
        self.params().zero_grad();
    }

    /// Returns the total L2 norm before rescaling.
    fn clip_grad_norm(&self, max_norm: f32) -> f32 {
        self.params().clip_grad_norm(max_norm)
    }

    /// Save and restore optimizer state separately from model weights.
    fn state_dict(&self) -> OptimizerState;
    fn load_state_dict(&mut self, state: OptimizerState) -> Result<(), String>;
}

/// A stable, ordered collection of shallow tensor handles. A shared weight is
/// updated just once, even when it occurs under several names.
pub struct OptimizerParams {
    pub parameters: Vec<(String, String, Tensor)>,
}

impl OptimizerParams {
    pub fn new<P>(parameters: P) -> Result<Self, String>
    where
        P: IntoIterator<Item = (String, String, Tensor)>,
    {
        Ok(Self::collect_unique(parameters))
    }

    pub(super) fn assert_leaves(&self) {
        assert!(
            self.parameters.iter().all(|(_, _, p)| p.is_leaf()),
            "optimizers require leaf tensors"
        );
    }

    fn collect_unique(parameters: impl IntoIterator<Item = (String, String, Tensor)>) -> Self {
        let mut seen = HashSet::new();
        let parameters = parameters
            .into_iter()
            .filter(|(_, _, p)| seen.insert(p.id()))
            .collect();
        Self { parameters }
    }

    pub fn from_dict(parameters: HashMap<String, Tensor>) -> Self {
        let mut parameters: Vec<_> = parameters.into_iter().collect();
        parameters.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        Self::collect_unique(
            parameters
                .into_iter()
                .map(|(name, p)| (String::new(), name, p)),
        )
    }

    pub fn zero_grad(&self) {
        for (_, _, p) in &self.parameters {
            p.zero_grad();
        }
    }

    pub fn clip_grad_norm(&self, max_norm: f32) -> f32 {
        assert!(nonnegative(max_norm), "invalid clipping norm");
        let gradients = || self.parameters.iter().filter_map(|(_, _, p)| p.grad());
        // Accumulate in f64 so large but finite f32 gradients can still be clipped.
        let sum_squares: f64 = gradients()
            .map(|g| g.data().iter().map(|&v| f64::from(v).powi(2)).sum::<f64>())
            .sum();
        let norm = sum_squares.sqrt();
        let factor = (f64::from(max_norm) / (norm + 1e-6)) as f32;
        if norm.is_finite() && factor < 1.0 {
            for g in gradients() {
                g.update_data(|values| values.iter_mut().for_each(|x| *x *= factor));
            }
        }
        norm as f32
    }
}

impl From<Vec<Tensor>> for OptimizerParams {
    fn from(params: Vec<Tensor>) -> Self {
        Self::collect_unique(
            params
                .into_iter()
                .enumerate()
                .map(|(i, p)| (String::new(), i.to_string(), p)),
        )
    }
}

impl From<Vec<&dyn Parameter>> for OptimizerParams {
    fn from(params: Vec<&dyn Parameter>) -> Self {
        Self::collect_unique(
            params
                .into_iter()
                .enumerate()
                .map(|(i, p)| (String::new(), i.to_string(), p.data().clone())),
        )
    }
}

impl From<Vec<(String, &dyn Parameter)>> for OptimizerParams {
    fn from(params: Vec<(String, &dyn Parameter)>) -> Self {
        Self::collect_unique(
            params
                .into_iter()
                .map(|(name, p)| (String::new(), name, p.data().clone())),
        )
    }
}

/// Clip the global L2 norm across all gradients and return the original norm.
/// A non-finite norm is reported without mutating gradients.
pub fn clip_grad_norm_(params: impl Into<OptimizerParams>, max_norm: f32) -> f32 {
    params.into().clip_grad_norm(max_norm)
}

/// Call `step` after each epoch to multiply the learning rate by `gamma`
/// every `step_size` epochs. The first interval uses the initial rate.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct StepLR {
    step_size: std::num::NonZeroUsize,
    gamma: f32,
    epoch: usize,
}

impl StepLR {
    pub fn new(step_size: usize, gamma: f32) -> Self {
        assert!(nonnegative(gamma), "invalid StepLR decay");
        Self {
            step_size: std::num::NonZeroUsize::new(step_size)
                .expect("StepLR needs a positive step size"),
            gamma,
            epoch: 0,
        }
    }

    pub fn step(&mut self, optimizer: &mut dyn Optimizer) {
        self.epoch += 1;
        if self.epoch.is_multiple_of(self.step_size.get()) {
            optimizer.set_lr(optimizer.lr() * self.gamma);
        }
    }
}

pub(super) fn nonnegative(value: f32) -> bool {
    value.is_finite() && value >= 0.0
}
