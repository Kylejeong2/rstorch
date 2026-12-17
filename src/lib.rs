#![doc = include_str!("../README.md")]
#![deny(unsafe_op_in_unsafe_fn)]
pub mod amp;
pub mod autograd;
pub mod device;
pub mod distributed;
pub mod inference;
pub mod linalg;
pub mod nn;
pub mod optim;
pub mod sparse;
pub mod tensor;
pub mod torchvision;
pub mod utils;

pub use autograd::{is_grad_enabled, no_grad, with_grad};
pub use device::Device;
pub use tensor::Tensor;

pub fn manual_seed(seed: u64) {
    Tensor::manual_seed(seed);
}

pub mod prelude {
    pub use crate::nn::{Module, Parameter};
    pub use crate::optim::Optimizer;
    pub use crate::{manual_seed, nn, no_grad, optim, Device, Tensor};
}
