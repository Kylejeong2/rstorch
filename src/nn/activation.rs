use super::{functional, Module};
use crate::Tensor;
use std::fmt;

pub trait Activation: Module {}

macro_rules! activation {
    ($name:ident, $method:ident) => {
        pub struct $name {
            training: bool,
        }

        impl $name {
            pub fn new() -> Self {
                Self { training: true }
            }
        }

        impl Default for $name {
            fn default() -> Self {
                Self::new()
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}()", stringify!($name))
            }
        }

        impl Module for $name {
            fn forward(&self, inputs: &[&Tensor]) -> Result<Tensor, String> {
                let [x] = inputs else {
                    return Err(format!("{} expects exactly one input", stringify!($name)));
                };
                Ok(x.$method())
            }

            fn is_training(&self) -> bool {
                self.training
            }

            fn set_training(&mut self, training: bool) {
                self.training = training;
            }
        }

        impl Activation for $name {}
    };
}

activation!(ReLU, relu);
activation!(Sigmoid, sigmoid);
activation!(Tanh, tanh);
activation!(GELU, gelu);
activation!(SiLU, silu);

pub struct Softmax {
    training: bool,
    dim: i32,
}

impl Softmax {
    pub fn new(dim: i32) -> Self {
        Self {
            training: true,
            dim,
        }
    }
}

impl fmt::Display for Softmax {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Softmax(dim={})", self.dim)
    }
}

impl Module for Softmax {
    fn forward(&self, inputs: &[&Tensor]) -> Result<Tensor, String> {
        let [input] = inputs else {
            return Err("Softmax expects exactly one input".into());
        };
        let rank = input.ndim.max(1) as i32;
        if !(-rank..rank).contains(&self.dim) {
            return Err("Softmax dimension out of range".into());
        }
        Ok(input.softmax(self.dim))
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn set_training(&mut self, training: bool) {
        self.training = training;
    }
}

impl Activation for Softmax {}

/// Randomly zero elements during training, scaling kept values by `1/(1-p)`.
pub struct Dropout {
    p: f32,
    training: bool,
}

impl Dropout {
    pub fn new(p: f32) -> Self {
        assert!(
            (0.0..=1.0).contains(&p),
            "dropout probability must be in [0, 1]"
        );
        Self { p, training: true }
    }
}

impl Default for Dropout {
    fn default() -> Self {
        Self::new(0.5)
    }
}

impl fmt::Display for Dropout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Dropout(p={})", self.p)
    }
}

impl Module for Dropout {
    fn forward(&self, inputs: &[&Tensor]) -> Result<Tensor, String> {
        let [input] = inputs else {
            return Err("Dropout expects exactly one input".into());
        };
        Ok(functional::dropout(input, self.p, self.training))
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn set_training(&mut self, training: bool) {
        self.training = training;
    }
}
