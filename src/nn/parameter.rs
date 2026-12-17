use super::Parameter;
use crate::Tensor;

/// A leaf tensor whose storage and gradient are shared with the optimizer.
pub struct ParameterTensor {
    base: Tensor,
}

impl ParameterTensor {
    pub fn new(shape: &[usize]) -> Self {
        Self::uniform(shape, 1.)
    }

    pub fn uniform(shape: &[usize], bound: f32) -> Self {
        assert!(bound.is_finite() && bound >= 0.);
        Self::from_tensor(Tensor::uniform(shape, -bound, bound))
    }

    pub fn from_tensor(tensor: Tensor) -> Self {
        Self {
            base: tensor.detach().with_grad(),
        }
    }
}

impl Parameter for ParameterTensor {
    fn zero_grad(&mut self) {
        self.base.zero_grad();
    }

    fn requires_grad(&self) -> bool {
        self.base.requires_grad()
    }

    fn set_requires_grad(&mut self, requires_grad: bool) {
        self.base.set_requires_grad(requires_grad);
    }

    fn to_device(&mut self, device: &str) {
        self.base = self
            .base
            .moved_leaf(device.parse().expect("invalid device"))
            .expect("parameter transfer failed");
    }

    fn shape(&self) -> &[usize] {
        self.base.shape()
    }

    fn data(&self) -> &Tensor {
        &self.base
    }

    fn data_mut(&mut self) -> &mut Tensor {
        &mut self.base
    }

    fn set_data(&mut self, data: Vec<f32>) -> Result<(), String> {
        self.base.set_data(data)
    }
}
