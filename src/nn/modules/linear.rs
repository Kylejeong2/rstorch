use crate::nn::{Module, Parameter, ParameterTensor};
use crate::Tensor;
use std::fmt;

/// Applies `x Wᵀ + b` across the last dimension of a tensor.
pub struct Linear {
    training: bool,
    pub input_dim: usize,
    pub output_dim: usize,
    pub weight: ParameterTensor,
    pub bias: Option<ParameterTensor>,
}

impl Linear {
    pub fn new(input_dim: usize, output_dim: usize, bias: bool) -> Self {
        let bound = if input_dim == 0 {
            0.
        } else {
            (input_dim as f32).sqrt().recip()
        };
        Self {
            training: true,
            input_dim,
            output_dim,
            weight: ParameterTensor::uniform(&[output_dim, input_dim], bound),
            bias: bias.then(|| ParameterTensor::uniform(&[output_dim], bound)),
        }
    }
}

impl fmt::Display for Linear {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Linear({})", self.inner_repr())
    }
}

impl Module for Linear {
    fn forward(&self, inputs: &[&Tensor]) -> Result<Tensor, String> {
        let [x] = inputs else {
            return Err("Linear expects exactly one input".to_string());
        };
        if x.shape().last() != Some(&self.input_dim) {
            return Err(format!(
                "Linear expected {} features, got input shape {:?}",
                self.input_dim,
                x.shape()
            ));
        }
        Ok(x.linear(self.weight.data(), self.bias.as_ref().map(Parameter::data)))
    }

    fn parameters(&self) -> Vec<&dyn Parameter> {
        let mut params: Vec<&dyn Parameter> = vec![&self.weight];
        if let Some(bias) = &self.bias {
            params.push(bias);
        }
        params
    }

    fn parameters_mut(&mut self) -> Vec<&mut dyn Parameter> {
        let mut params: Vec<&mut dyn Parameter> = vec![&mut self.weight];
        if let Some(bias) = &mut self.bias {
            params.push(bias);
        }
        params
    }

    fn named_parameters(&self) -> Vec<(String, &dyn Parameter)> {
        let mut params: Vec<(String, &dyn Parameter)> = vec![("weight".into(), &self.weight)];
        if let Some(bias) = &self.bias {
            params.push(("bias".into(), bias));
        }
        params
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn set_training(&mut self, training: bool) {
        self.training = training;
    }

    fn inner_repr(&self) -> String {
        format!(
            "in_features={}, out_features={}, bias={}",
            self.input_dim,
            self.output_dim,
            self.bias.is_some()
        )
    }
}
