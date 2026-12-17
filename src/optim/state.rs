use super::OptimizerParams;
use serde::{Deserialize, Serialize};

/// Serializable optimizer snapshot. Parameter names, order, and shapes must
/// match on restore. Use `model.named_parameters()` for name-based checks.
/// Model weights and accumulated gradients are not stored here.
#[derive(Clone, Serialize, Deserialize)]
pub struct OptimizerState {
    params: Vec<(String, String, Vec<usize>)>,
    algorithm: Algorithm,
}

impl OptimizerState {
    fn layout(params: &OptimizerParams) -> Vec<(String, String, Vec<usize>)> {
        params
            .parameters
            .iter()
            .map(|(module, name, p)| (module.clone(), name.clone(), p.shape().to_vec()))
            .collect()
    }

    pub(super) fn new(params: &OptimizerParams, algorithm: Algorithm) -> Self {
        Self {
            params: Self::layout(params),
            algorithm,
        }
    }

    pub(super) fn for_params(self, params: &OptimizerParams) -> Result<Algorithm, String> {
        if self.params != Self::layout(params) {
            return Err("optimizer parameter names or shapes do not match".into());
        }
        Ok(self.algorithm)
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub(super) enum Algorithm {
    Sgd {
        lr: f32,
        momentum: f32,
        weight_decay: f32,
        nesterov: bool,
        velocities: Vec<Vec<f32>>,
    },
    Adam {
        decoupled: bool,
        lr: f32,
        betas: (f64, f64),
        eps: f32,
        weight_decay: f32,
        moments: Vec<Option<Moments>>,
    },
}

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Moments {
    pub step: u64,
    pub first: Vec<f32>,
    pub second: Vec<f32>,
}
