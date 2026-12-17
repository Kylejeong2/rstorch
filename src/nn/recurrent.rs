//! Batch-first, unidirectional GRU and LSTM layers.
//!
//! Use `step` on a cell or `sequence` on a full layer to retrieve the final
//! state. The `Module` interface returns only the output for use in Sequential.

use super::{functional::dropout, Module, Parameter, ParameterTensor};
use crate::Tensor;
use std::fmt;

pub type GRUCell = RecurrentCell<false>;
pub type LSTMCell = RecurrentCell<true>;
pub type GRU = Recurrent<false>;
pub type LSTM = Recurrent<true>;

/// Trainable gate matrices with the same layout as PyTorch's GRUCell and LSTMCell.
pub struct RecurrentCell<const MEMORY: bool> {
    pub weight_ih: ParameterTensor,
    pub weight_hh: ParameterTensor,
    pub bias_ih: ParameterTensor,
    pub bias_hh: ParameterTensor,
    training: bool,
}

struct State {
    hidden: Tensor,
    memory: Option<Tensor>,
}

impl<const MEMORY: bool> RecurrentCell<MEMORY> {
    pub fn new(input_size: usize, hidden_size: usize) -> Self {
        assert!(input_size > 0 && hidden_size > 0);
        let rows = hidden_size
            .checked_mul(if MEMORY { 4 } else { 3 })
            .expect("gate size overflows");
        let bound = (hidden_size as f32).sqrt().recip();
        Self {
            weight_ih: ParameterTensor::uniform(&[rows, input_size], bound),
            weight_hh: ParameterTensor::uniform(&[rows, hidden_size], bound),
            bias_ih: ParameterTensor::uniform(&[rows], bound),
            bias_hh: ParameterTensor::uniform(&[rows], bound),
            training: true,
        }
    }

    fn input_size(&self) -> usize {
        self.weight_ih.shape()[1]
    }
    fn hidden_size(&self) -> usize {
        self.weight_hh.shape()[1]
    }

    fn project(&self, x: &Tensor) -> Tensor {
        x.linear(self.weight_ih.data(), Some(self.bias_ih.data()))
    }

    fn advance(&self, projected: &Tensor, state: State) -> State {
        let h = state.hidden;
        let h_proj = h.linear(self.weight_hh.data(), Some(self.bias_hh.data()));
        let width = self.hidden_size();
        if let Some(c) = state.memory {
            let gates = (projected + h_proj).split(width, -1);
            let i = gates[0].sigmoid();
            let f = gates[1].sigmoid();
            let g = gates[2].tanh();
            let o = gates[3].sigmoid();
            let c = f * c + i * g;
            State {
                hidden: o * c.tanh(),
                memory: Some(c),
            }
        } else {
            let a = projected.split(width, -1);
            let b = h_proj.split(width, -1);
            let reset = (&a[0] + &b[0]).sigmoid();
            let update = (&a[1] + &b[1]).sigmoid();
            // PyTorch applies the reset gate after the hidden-state projection.
            let candidate = (&a[2] + reset * &b[2]).tanh();
            State {
                hidden: &candidate + update * (h - &candidate),
                memory: None,
            }
        }
    }

    fn run(
        &self,
        input: &Tensor,
        initial: Option<&Tensor>,
        memory: Option<&Tensor>,
    ) -> Result<State, String> {
        if !(1..=2).contains(&input.ndim) || input.size(-1) != self.input_size() {
            return Err(format!(
                "expected [batch, {}] or [{}] input",
                self.input_size(),
                self.input_size()
            ));
        }
        let mut shape = input.shape().to_vec();
        *shape.last_mut().unwrap() = self.hidden_size();
        if [initial, memory]
            .into_iter()
            .flatten()
            .any(|s| s.shape() != shape)
        {
            return Err(format!("expected state shape {shape:?}"));
        }
        let init = |s: Option<&Tensor>| {
            s.cloned()
                .unwrap_or_else(|| Tensor::full(&shape, 0.).to(input.device_type()).unwrap())
        };
        let state = State {
            hidden: init(initial),
            memory: MEMORY.then(|| init(memory)),
        };
        Ok(self.advance(&self.project(input), state))
    }
}

impl GRUCell {
    /// Return the next hidden state. Omitting the initial state starts at zero.
    pub fn step(&self, input: &Tensor, hidden: Option<&Tensor>) -> Result<Tensor, String> {
        Ok(self.run(input, hidden, None)?.hidden)
    }
}

impl LSTMCell {
    /// Return the next (hidden, cell) pair. Omitting the initial state starts at zero.
    pub fn step(
        &self,
        input: &Tensor,
        initial: Option<(&Tensor, &Tensor)>,
    ) -> Result<(Tensor, Tensor), String> {
        let (h, c) = initial.unzip();
        let state = self.run(input, h, c)?;
        Ok((state.hidden, state.memory.unwrap()))
    }
}

impl<const MEMORY: bool> Module for RecurrentCell<MEMORY> {
    fn forward(&self, inputs: &[&Tensor]) -> Result<Tensor, String> {
        let state = match *inputs {
            [x] => self.run(x, None, None)?,
            [x, h] if !MEMORY => self.run(x, Some(h), None)?,
            [x, h, c] if MEMORY => self.run(x, Some(h), Some(c))?,
            _ => return Err(format!("invalid inputs to {self}")),
        };
        Ok(state.hidden)
    }
    fn parameters(&self) -> Vec<&dyn Parameter> {
        vec![
            &self.weight_ih,
            &self.weight_hh,
            &self.bias_ih,
            &self.bias_hh,
        ]
    }
    fn parameters_mut(&mut self) -> Vec<&mut dyn Parameter> {
        vec![
            &mut self.weight_ih,
            &mut self.weight_hh,
            &mut self.bias_ih,
            &mut self.bias_hh,
        ]
    }
    fn named_parameters(&self) -> Vec<(String, &dyn Parameter)> {
        ["weight_ih", "weight_hh", "bias_ih", "bias_hh"]
            .into_iter()
            .map(String::from)
            .zip(self.parameters())
            .collect()
    }
    fn is_training(&self) -> bool {
        self.training
    }
    fn set_training(&mut self, training: bool) {
        self.training = training;
    }
    fn module_name(&self) -> &'static str {
        if MEMORY {
            "LSTMCell"
        } else {
            "GRUCell"
        }
    }
}

impl<const MEMORY: bool> fmt::Display for RecurrentCell<MEMORY> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}({}, {})",
            self.module_name(),
            self.input_size(),
            self.hidden_size()
        )
    }
}

/// An optionally stacked, unidirectional sequence of recurrent cells.
/// Accepts `[N, length, input_size]` or `[length, input_size]`.
pub struct Recurrent<const MEMORY: bool> {
    layers: Vec<RecurrentCell<MEMORY>>,
    dropout: f32,
}

// Backward through narrow scatters into a buffer the size of its parent.
// Split long sequences in halves so the total scatter work is O(T log T)
// instead of O(T²). A short final split saves extra nodes on small inputs.
fn split_time(x: &Tensor, steps: &mut Vec<Tensor>) {
    let n = x.size(-2);
    if n <= 8 || !x.requires_grad() {
        steps.extend(x.split(1, -2).into_iter().map(|x| x.squeeze_dim(-2)));
    } else {
        split_time(&x.narrow(-2, 0, n / 2), steps);
        split_time(&x.narrow(-2, n / 2, n - n / 2), steps);
    }
}

fn stack(xs: &[Tensor], dim: i32) -> Tensor {
    Tensor::stack(&xs.iter().collect::<Vec<_>>(), dim)
}

impl<const MEMORY: bool> Recurrent<MEMORY> {
    pub fn new(input_size: usize, hidden_size: usize) -> Self {
        Self::with_layers(input_size, hidden_size, 1)
    }

    pub fn with_layers(input_size: usize, hidden_size: usize, num_layers: usize) -> Self {
        assert!(num_layers > 0);
        let layers = (0..num_layers)
            .map(|i| RecurrentCell::new(if i == 0 { input_size } else { hidden_size }, hidden_size))
            .collect();
        Self {
            layers,
            dropout: 0.,
        }
    }

    pub fn layers(&self) -> &[RecurrentCell<MEMORY>] {
        &self.layers
    }

    /// Apply dropout between stacked layers during training.
    pub fn dropout(mut self, p: f32) -> Self {
        assert!((0.0..=1.).contains(&p));
        self.dropout = p;
        self
    }

    fn run(
        &self,
        input: &Tensor,
        initial: Option<&Tensor>,
        memory: Option<&Tensor>,
    ) -> Result<(Tensor, State), String> {
        if !(2..=3).contains(&input.ndim)
            || input.size(-2) == 0
            || input.size(-1) != self.layers[0].input_size()
        {
            return Err(format!(
                "invalid sequence shape {:?} for {self}",
                input.shape()
            ));
        }
        let mut shape = vec![self.layers.len()];
        if input.ndim == 3 {
            shape.push(input.size(0));
        }
        shape.push(self.layers[0].hidden_size());
        if [initial, memory]
            .into_iter()
            .flatten()
            .any(|s| s.shape() != shape)
        {
            return Err(format!("expected initial state shape {shape:?}"));
        }
        let mut out = input.clone();
        let mut hidden = Vec::with_capacity(self.layers.len());
        let mut cells = Vec::new();
        for (i, layer) in self.layers.iter().enumerate() {
            let init = |state: Option<&Tensor>| match state {
                Some(t) => t.narrow(0, i, 1).squeeze_dim(0),
                None => Tensor::full(&shape[1..], 0.)
                    .to(input.device_type())
                    .unwrap(),
            };
            let mut state = State {
                hidden: init(initial),
                memory: MEMORY.then(|| init(memory)),
            };
            if i > 0 {
                out = dropout(&out, self.dropout, self.is_training());
            }
            // A single GEMM projects every time step. Only the hidden-state
            // projections depend on the previous output.
            let mut steps = Vec::with_capacity(input.size(-2));
            split_time(&layer.project(&out), &mut steps);
            for step in &mut steps {
                state = layer.advance(step, state);
                *step = state.hidden.clone();
            }
            out = stack(&steps, -2);
            hidden.push(state.hidden);
            if let Some(c) = state.memory {
                cells.push(c);
            }
        }
        Ok((
            out,
            State {
                hidden: stack(&hidden, 0),
                memory: MEMORY.then(|| stack(&cells, 0)),
            },
        ))
    }
}

impl GRU {
    /// Return the sequence and last hidden state of each layer.
    /// Hidden states have shape `[layers, N, hidden_size]` (omit N for unbatched inputs).
    pub fn sequence(
        &self,
        input: &Tensor,
        hidden: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor), String> {
        let (out, state) = self.run(input, hidden, None)?;
        Ok((out, state.hidden))
    }
}

impl LSTM {
    /// Return the sequence and last (hidden, cell) states of every layer.
    /// State tensors have shape `[layers, N, hidden_size]` (omit N for unbatched inputs).
    pub fn sequence(
        &self,
        input: &Tensor,
        initial: Option<(&Tensor, &Tensor)>,
    ) -> Result<(Tensor, (Tensor, Tensor)), String> {
        let (h, c) = initial.unzip();
        let (out, state) = self.run(input, h, c)?;
        Ok((out, (state.hidden, state.memory.unwrap())))
    }
}

impl<const MEMORY: bool> Module for Recurrent<MEMORY> {
    fn forward(&self, inputs: &[&Tensor]) -> Result<Tensor, String> {
        let (out, _) = match *inputs {
            [x] => self.run(x, None, None)?,
            [x, h] if !MEMORY => self.run(x, Some(h), None)?,
            [x, h, c] if MEMORY => self.run(x, Some(h), Some(c))?,
            _ => return Err(format!("invalid inputs to {self}")),
        };
        Ok(out)
    }
    fn modules(&self) -> Vec<&dyn Module> {
        self.layers
            .iter()
            .map(|layer| layer as &dyn Module)
            .collect()
    }
    fn modules_mut(&mut self) -> Vec<&mut dyn Module> {
        self.layers
            .iter_mut()
            .map(|layer| layer as &mut dyn Module)
            .collect()
    }
    fn named_parameters(&self) -> Vec<(String, &dyn Parameter)> {
        self.layers
            .iter()
            .enumerate()
            .flat_map(|(i, layer)| {
                layer
                    .named_parameters()
                    .into_iter()
                    .map(move |(key, p)| (format!("{key}_l{i}"), p))
            })
            .collect()
    }
    fn is_training(&self) -> bool {
        self.layers[0].is_training()
    }
    fn set_training(&mut self, training: bool) {
        for layer in &mut self.layers {
            layer.set_training(training);
        }
    }
    fn module_name(&self) -> &'static str {
        if MEMORY {
            "LSTM"
        } else {
            "GRU"
        }
    }
}

impl<const MEMORY: bool> fmt::Display for Recurrent<MEMORY> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}({}, {}, num_layers={}, batch_first=true)",
            self.module_name(),
            self.layers[0].input_size(),
            self.layers[0].hidden_size(),
            self.layers.len()
        )
    }
}
