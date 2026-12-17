use super::{functional, Module};
use crate::Tensor;
use std::fmt;

pub trait Loss: Module {
    fn loss(&self, predictions: &Tensor, target: &Tensor) -> Tensor {
        self.forward(&[predictions, target])
            .unwrap_or_else(|e| panic!("{e}"))
    }
}

macro_rules! loss {
    ($name:ident, $function:ident) => {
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
                let [input, target] = inputs else {
                    return Err(format!("{} expects exactly two inputs", stringify!($name)));
                };
                functional::$function(input, target)
            }

            fn is_training(&self) -> bool {
                self.training
            }

            fn set_training(&mut self, training: bool) {
                self.training = training;
            }
        }

        impl Loss for $name {}
    };
}

loss!(MSELoss, try_mse_loss);
loss!(L1Loss, try_l1_loss);
loss!(CrossEntropyLoss, try_cross_entropy_loss);
loss!(BCEWithLogitsLoss, try_binary_cross_entropy_with_logits);
