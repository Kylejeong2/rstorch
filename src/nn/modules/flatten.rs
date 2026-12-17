use crate::nn::Module;
use crate::Tensor;
use std::fmt;

/// Collapse an inclusive range of dimensions, preserving the batch by default.
pub struct Flatten {
    start_dim: i32,
    end_dim: i32,
    training: bool,
}

impl Flatten {
    pub fn new() -> Self {
        Self::with_dims(1, -1)
    }

    pub fn with_dims(start_dim: i32, end_dim: i32) -> Self {
        Self {
            start_dim,
            end_dim,
            training: true,
        }
    }
}

impl Default for Flatten {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for Flatten {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Flatten(start_dim={}, end_dim={})",
            self.start_dim, self.end_dim
        )
    }
}

impl Module for Flatten {
    fn forward(&self, inputs: &[&Tensor]) -> Result<Tensor, String> {
        let [x] = inputs else {
            return Err("Flatten expects exactly one input".to_string());
        };
        let rank = x.ndim.max(1) as i32;
        if !(-rank..rank).contains(&self.start_dim)
            || !(-rank..rank).contains(&self.end_dim)
            || self.start_dim.rem_euclid(rank) > self.end_dim.rem_euclid(rank)
        {
            return Err(format!(
                "invalid flatten range {}..={} for shape {:?}",
                self.start_dim,
                self.end_dim,
                x.shape()
            ));
        }
        if x.ndim == 0 {
            return Ok(x.reshape(&[1]));
        }
        Ok(x.flatten(self.start_dim, self.end_dim))
    }

    fn is_training(&self) -> bool {
        self.training
    }
    fn set_training(&mut self, training: bool) {
        self.training = training;
    }
}
