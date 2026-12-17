use crate::nn::{Module, Parameter};
use crate::Tensor;
use std::fmt;

/// Feed the output of each layer into the next. Parameters are visited in
/// insertion order. Checkpoints use the same numeric prefixes as nn.Sequential.
pub struct Sequential {
    layers: Vec<Box<dyn Module + Send + Sync>>,
    training: bool,
}

impl Sequential {
    pub fn new() -> Self {
        Self {
            layers: Vec::new(),
            training: true,
        }
    }

    /// Append a layer and return the model for method chaining.
    #[must_use]
    #[allow(clippy::should_implement_trait)]
    pub fn add(mut self, layer: impl Module + Send + Sync + 'static) -> Self {
        self.push(layer);
        self
    }

    pub fn push(&mut self, mut layer: impl Module + Send + Sync + 'static) {
        layer.set_training(self.training);
        self.layers.push(Box::new(layer));
    }

    pub fn len(&self) -> usize {
        self.layers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }
}

impl Default for Sequential {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for Sequential {
    fn forward(&self, inputs: &[&Tensor]) -> Result<Tensor, String> {
        let Some((first, rest)) = self.layers.split_first() else {
            return match inputs {
                [x] => Ok((*x).clone()),
                _ => Err("empty Sequential expects one input".into()),
            };
        };
        rest.iter()
            .try_fold(first.forward(inputs)?, |x, layer| layer.apply(&x))
    }

    fn modules(&self) -> Vec<&dyn Module> {
        self.layers
            .iter()
            .map(|layer| layer.as_ref() as &dyn Module)
            .collect()
    }

    fn modules_mut(&mut self) -> Vec<&mut dyn Module> {
        let mut modules: Vec<&mut dyn Module> = Vec::with_capacity(self.layers.len());
        for layer in &mut self.layers {
            modules.push(layer.as_mut());
        }
        modules
    }

    fn named_parameters(&self) -> Vec<(String, &dyn Parameter)> {
        self.layers
            .iter()
            .enumerate()
            .flat_map(|(i, layer)| {
                layer
                    .named_parameters()
                    .into_iter()
                    .map(move |(key, p)| (format!("{i}.{key}"), p))
            })
            .collect()
    }

    fn named_buffers(&self) -> Vec<(String, &Tensor)> {
        self.layers
            .iter()
            .enumerate()
            .flat_map(|(i, layer)| {
                layer
                    .named_buffers()
                    .into_iter()
                    .map(move |(key, t)| (format!("{i}.{key}"), t))
            })
            .collect()
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn set_training(&mut self, training: bool) {
        self.training = training;
        for layer in &mut self.layers {
            layer.set_training(training);
        }
    }
}

impl fmt::Display for Sequential {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Sequential(")?;
        for (i, layer) in self.layers.iter().enumerate() {
            writeln!(f, "  ({i}): {layer}")?;
        }
        write!(f, ")")
    }
}
