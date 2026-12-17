use crate::optim::{
    optimizer::nonnegative,
    state::{Algorithm, Moments},
    Optimizer, OptimizerParams, OptimizerState,
};

/// Adam with coupled L2 regularization (default weight decay 0).
pub type Adam = AdamOptimizer<false>;
/// AdamW with decoupled weight decay (default 0.01).
pub type AdamW = AdamOptimizer<true>;

/// Adaptive moment estimation. Use the [Adam] and [AdamW] aliases to select
/// the weight decay rule. State allocation and bias correction are per parameter.
pub struct AdamOptimizer<const DECOUPLED: bool> {
    params: OptimizerParams,
    lr: f32,
    betas: (f64, f64),
    eps: f32,
    weight_decay: f32,
    moments: Vec<Option<Moments>>,
}

fn valid_betas((first, second): (f64, f64)) -> bool {
    (0.0..1.0).contains(&first) && (0.0..1.0).contains(&second)
}

impl<const DECOUPLED: bool> AdamOptimizer<DECOUPLED> {
    pub fn new(parameters: impl Into<OptimizerParams>, lr: f32) -> Self {
        assert!(nonnegative(lr), "invalid learning rate");
        let params = parameters.into();
        params.assert_leaves();
        let moments = vec![None; params.parameters.len()];
        Self {
            params,
            lr,
            betas: (0.9, 0.999),
            eps: 1e-8,
            weight_decay: if DECOUPLED { 0.01 } else { 0.0 },
            moments,
        }
    }

    pub fn with_weight_decay(mut self, decay: f32) -> Self {
        assert!(nonnegative(decay), "invalid weight decay");
        self.weight_decay = decay;
        self
    }

    pub fn with_betas(mut self, beta1: f64, beta2: f64) -> Self {
        assert!(valid_betas((beta1, beta2)), "betas must be in [0, 1)");
        self.betas = (beta1, beta2);
        self
    }

    pub fn with_eps(mut self, eps: f32) -> Self {
        assert!(nonnegative(eps), "invalid epsilon");
        self.eps = eps;
        self
    }
}

impl<const DECOUPLED: bool> Optimizer for AdamOptimizer<DECOUPLED> {
    fn step(&mut self) {
        let (beta1, beta2) = self.betas;
        let decay = self.weight_decay;
        let decay_factor = 1.0 - self.lr * decay;
        for ((_, _, p), state) in self.params.parameters.iter().zip(&mut self.moments) {
            let Some(grad) = p.grad() else { continue };
            let grad = grad.data();
            let state = state.get_or_insert_with(|| Moments {
                step: 0,
                first: vec![0.0; p.numel],
                second: vec![0.0; p.numel],
            });
            state.step += 1;
            // Evaluate the small bias corrections in f64 once per tensor.
            let step_size = (f64::from(self.lr) / (1.0 - beta1.powf(state.step as f64))) as f32;
            let correction = (1.0 - beta2.powf(state.step as f64)).sqrt() as f32;
            p.update_data(|weights| {
                let moments = state.first.iter_mut().zip(&mut state.second);
                for ((w, &g), (m, v)) in weights.iter_mut().zip(grad.iter()).zip(moments) {
                    let g = if DECOUPLED {
                        *w *= decay_factor;
                        g
                    } else {
                        g + decay * *w
                    };
                    *m += (g - *m) * (1.0 - beta1) as f32;
                    *v = *v * beta2 as f32 + (1.0 - beta2) as f32 * g * g;
                    *w -= step_size * *m / (v.sqrt() / correction + self.eps);
                }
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
            Algorithm::Adam {
                decoupled: DECOUPLED,
                lr: self.lr,
                betas: self.betas,
                eps: self.eps,
                weight_decay: self.weight_decay,
                moments: self.moments.clone(),
            },
        )
    }

    fn load_state_dict(&mut self, state: OptimizerState) -> Result<(), String> {
        let Algorithm::Adam {
            decoupled,
            lr,
            betas,
            eps,
            weight_decay,
            moments,
        } = state.for_params(&self.params)?
        else {
            return Err("expected an Adam or AdamW snapshot".into());
        };
        if DECOUPLED != decoupled
            || !nonnegative(lr)
            || !valid_betas(betas)
            || !nonnegative(eps)
            || !nonnegative(weight_decay)
            || moments.len() != self.params.parameters.len()
        {
            return Err("invalid or incompatible Adam state".into());
        }
        for (state, (_, _, p)) in moments.iter().zip(&self.params.parameters) {
            if let Some(m) = state {
                if m.first.len() != p.numel
                    || m.second.len() != p.numel
                    || m.step == 0
                    || m.step == u64::MAX
                    || m.second.iter().any(|&v| v < 0.0)
                {
                    return Err("invalid Adam moment buffers".into());
                }
            }
        }
        self.lr = lr;
        self.betas = betas;
        self.eps = eps;
        self.weight_decay = weight_decay;
        self.moments = moments;
        Ok(())
    }
}
