use crate::optim::{
    optimizer::nonnegative, state::Algorithm, Optimizer, OptimizerParams, OptimizerState,
};
use crate::Tensor;
use std::collections::HashMap;

/// Stochastic gradient descent with optional momentum, Nesterov acceleration
/// and L2 weight decay.
pub struct SGD {
    pub params: OptimizerParams,
    pub lr: f32,
    pub momentum: f32,
    /// Unscaled gradient accumulators. Changing the learning rate therefore
    /// applies to the whole update, including previous momentum.
    pub velocity_cache: Vec<Tensor>,
    weight_decay: f32,
    nesterov: bool,
}

impl SGD {
    pub fn new(parameters: impl Into<OptimizerParams>, lr: f32, momentum: f32) -> Self {
        assert!(
            nonnegative(lr) && nonnegative(momentum),
            "invalid SGD configuration"
        );
        let params = parameters.into();
        params.assert_leaves();
        let velocity_cache = params
            .parameters
            .iter()
            .map(|(_, _, p)| p.zeros_like().expect("invalid parameter shape"))
            .collect();
        Self {
            params,
            lr,
            momentum,
            velocity_cache,
            weight_decay: 0.0,
            nesterov: false,
        }
    }

    pub fn from_dict(parameters: HashMap<String, Tensor>, lr: f32, momentum: f32) -> Self {
        Self::new(OptimizerParams::from_dict(parameters), lr, momentum)
    }

    pub fn with_weight_decay(mut self, decay: f32) -> Self {
        assert!(nonnegative(decay), "invalid weight decay");
        self.weight_decay = decay;
        self
    }

    pub fn with_nesterov(mut self, enabled: bool) -> Self {
        assert!(
            !enabled || self.momentum > 0.0,
            "Nesterov requires momentum"
        );
        self.nesterov = enabled;
        self
    }
}

impl Optimizer for SGD {
    fn step(&mut self) {
        let (lr, momentum, decay) = (self.lr, self.momentum, self.weight_decay);
        assert!(
            nonnegative(lr) && nonnegative(momentum) && (!self.nesterov || momentum > 0.0),
            "invalid SGD configuration"
        );
        for (i, (_, _, param)) in self.params.parameters.iter().enumerate() {
            let Some(grad) = param.grad() else { continue };
            if param.device != "cpu" && param.is_contiguous() {
                use crate::device::Op::*;
                let w = param.raw_storage();
                let mut g = grad.raw_storage();
                if decay != 0. {
                    g = g.binary(&w.scalar(Mul, decay), Add);
                }
                if momentum != 0. {
                    let v = &self.velocity_cache[i];
                    let next = v.raw_storage().scalar(Mul, momentum).binary(&g, Add);
                    g = if self.nesterov {
                        g.binary(&next.scalar(Mul, momentum), Add)
                    } else {
                        next.clone()
                    };
                    v.replace_storage(next);
                }
                param.replace_storage(w.binary(&g.scalar(Mul, lr), Sub));
                continue;
            }
            let grad = grad.data();
            if momentum == 0.0 {
                param.update_data(|weights| {
                    for (w, &g) in weights.iter_mut().zip(grad.iter()) {
                        *w -= lr * (g + decay * *w);
                    }
                });
                continue;
            }

            self.velocity_cache[i].update_data(|velocity| {
                param.update_data(|weights| {
                    for ((w, &g), v) in weights.iter_mut().zip(grad.iter()).zip(velocity) {
                        let g = g + decay * *w;
                        *v = momentum * *v + g;
                        let update = if self.nesterov { g + momentum * *v } else { *v };
                        *w -= lr * update;
                    }
                });
            });
        }
    }

    fn params(&self) -> &OptimizerParams {
        &self.params
    }

    fn lr(&self) -> f32 {
        self.lr
    }

    fn set_lr(&mut self, lr: f32) {
        assert!(nonnegative(lr), "invalid learning rate");
        self.lr = lr;
    }

    fn state_dict(&self) -> OptimizerState {
        OptimizerState::new(
            &self.params,
            Algorithm::Sgd {
                lr: self.lr,
                momentum: self.momentum,
                weight_decay: self.weight_decay,
                nesterov: self.nesterov,
                velocities: self.velocity_cache.iter().map(Tensor::to_vec).collect(),
            },
        )
    }

    fn load_state_dict(&mut self, state: OptimizerState) -> Result<(), String> {
        let Algorithm::Sgd {
            lr,
            momentum,
            weight_decay,
            nesterov,
            velocities,
        } = state.for_params(&self.params)?
        else {
            return Err("expected an SGD snapshot".into());
        };
        if !nonnegative(lr)
            || !nonnegative(momentum)
            || !nonnegative(weight_decay)
            || (nesterov && momentum == 0.0)
            || velocities.len() != self.params.parameters.len()
        {
            return Err("invalid SGD state".into());
        }
        // Validate all buffers before changing any live optimizer fields.
        self.velocity_cache = velocities
            .into_iter()
            .zip(&self.params.parameters)
            .map(|(values, (_, _, p))| Tensor::from_vec_device(values, p.shape(), &p.device.name()))
            .collect::<Result<_, _>>()?;
        self.lr = lr;
        self.momentum = momentum;
        self.weight_decay = weight_decay;
        self.nesterov = nesterov;
        Ok(())
    }
}
