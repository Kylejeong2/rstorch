//! Optimizers mutate the original parameter storage, so model and optimizer
//! handles can be used independently. Gradients accumulate until `zero_grad`.
//!
//! ```
//! use rstorch::{Tensor, optim::{AdamW, Optimizer}};
//! let x = Tensor::from_vec(vec![1.0], &[1])?.with_grad();
//! let mut optimizer = AdamW::new(vec![x.clone()], 0.01);
//! optimizer.zero_grad();
//! x.pow(2.0).sum_all().backward();
//! optimizer.step();
//! assert!(x.item() < 1.0);
//! # Ok::<(), String>(())
//! ```

pub mod optimizer;
pub mod optimizers;
mod state;

pub use optimizer::{clip_grad_norm_, Optimizer, OptimizerParams, StepLR};
pub use optimizers::{Adam, AdamW, SGD};
pub use state::OptimizerState;
