use crate::optim::{
    optimizer::nonnegative,
    state::{Algorithm, Moments},
    Optimizer, OptimizerParams, OptimizerState,
};

use crate::device::{Device, Storage};

#[derive(Clone)]
struct Buffers {
    step: u64,
    first: Storage,
    second: Storage,
}

impl Buffers {
    fn load(m: Moments, device: Device) -> Result<Self, String> {
        Ok(Self {
            step: m.step,
            first: Storage::upload(device, m.first)?,
            second: Storage::upload(device, m.second)?,
        })
    }

    fn save(&self) -> Moments {
        Moments {
            step: self.step,
            first: std::sync::Arc::unwrap_or_clone(self.first.host()),
            second: std::sync::Arc::unwrap_or_clone(self.second.host()),
        }
    }
}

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
    moments: Vec<Option<Buffers>>,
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
            let device = if p.is_contiguous() {
                p.device_type()
            } else {
                Device::Cpu
            };
            let state = state.get_or_insert_with(|| {
                Buffers::load(
                    Moments {
                        step: 0,
                        first: vec![0.0; p.numel],
                        second: vec![0.0; p.numel],
                    },
                    device,
                )
                .unwrap()
            });
            state.step += 1;
            // Evaluate the small bias corrections in f64 once per tensor.
            let step_size = (f64::from(self.lr) / (1.0 - beta1.powf(state.step as f64))) as f32;
            let correction = (1.0 - beta2.powf(state.step as f64)).sqrt() as f32;
            if device != Device::Cpu {
                // Update weights and both moments in a single device dispatch.
                let params = [
                    if DECOUPLED { decay_factor } else { 1. },
                    if DECOUPLED { 0. } else { decay },
                    (1. - beta1) as f32,
                    beta2 as f32,
                    (1. - beta2) as f32,
                    step_size,
                    correction,
                    self.eps,
                ];
                let (w, m, v) =
                    p.raw_storage()
                        .adam(&grad.raw_storage(), &state.first, &state.second, params);
                state.first = m;
                state.second = v;
                p.replace_storage(w);
                continue;
            }
            let grad = grad.data();
            let (first, second) = (state.first.cpu_mut(), state.second.cpu_mut());
            p.update_data(|weights| {
                let moments = first.iter_mut().zip(second);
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
                moments: self
                    .moments
                    .iter()
                    .map(|s| s.as_ref().map(Buffers::save))
                    .collect(),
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
        let moments = moments
            .into_iter()
            .zip(&self.params.parameters)
            .map(|(m, (_, _, p))| {
                let device = if p.is_contiguous() {
                    p.device_type()
                } else {
                    Device::Cpu
                };
                m.map(|m| Buffers::load(m, device)).transpose()
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.lr = lr;
        self.betas = betas;
        self.eps = eps;
        self.weight_decay = weight_decay;
        self.moments = moments;
        Ok(())
    }
}
