use crate::distributed::{ensure_single_process, Operation, ProcessGroup};
use crate::nn::{Module, Parameter};
use crate::Tensor;
use std::fmt;

/// Data parallelism across threads or local processes. Create a separate model on each
/// worker. Call [Self::sync_gradients] after backward and before each step.
pub struct DistributedDataParallel {
    module: Box<dyn Module>,
    group: Option<ProcessGroup>,
}

impl DistributedDataParallel {
    /// Single-process compatibility wrapper. Use [Self::with_group] for workers.
    pub fn new(module: Box<dyn Module>) -> Self {
        ensure_single_process().expect("unsupported distributed launcher");
        Self {
            module,
            group: None,
        }
    }

    /// Synchronizes all parameters and buffers from rank zero at construction.
    pub fn with_group(
        mut module: Box<dyn Module>,
        mut group: ProcessGroup,
    ) -> Result<Self, String> {
        if let Some(device) = group.device() {
            module.to(device)?;
        }
        let tensors = module
            .named_parameters()
            .into_iter()
            .map(|(name, p)| (format!("parameter.{name}"), p.data().clone()))
            .chain(
                module
                    .named_buffers()
                    .into_iter()
                    .map(|(name, t)| (format!("buffer.{name}"), t.clone())),
            )
            .collect::<Vec<_>>();
        group.collect(Operation::Broadcast(0), &tensors)?;
        Ok(Self {
            module,
            group: Some(group),
        })
    }

    /// Refresh registered buffers such as BatchNorm running statistics from
    /// rank zero. Call on every replica before a forward or evaluation pass.
    pub fn broadcast_buffers(&mut self) -> Result<(), String> {
        let Some(group) = &mut self.group else {
            return Ok(());
        };
        let buffers = self
            .module
            .named_buffers()
            .into_iter()
            .map(|(name, t)| (name, t.clone()))
            .collect::<Vec<_>>();
        group.collect(Operation::Broadcast(0), &buffers)
    }

    /// Average gradients from equally weighted workers. All workers must have
    /// gradients for the same parameters. Globally unused weights are skipped.
    pub fn sync_gradients(&mut self) -> Result<(), String> {
        self.reduce_gradients(Operation::Mean, 1)
    }

    /// Average gradients of local mean losses over uneven, nonempty batches.
    /// Pass the number of examples contributing to this worker's loss.
    pub fn sync_gradients_weighted(&mut self, samples: usize) -> Result<(), String> {
        self.reduce_gradients(Operation::WeightedMean, samples)
    }

    fn reduce_gradients(&mut self, op: Operation, samples: usize) -> Result<(), String> {
        let Some(group) = &mut self.group else {
            return if samples == 0 {
                Err("each rank needs a nonempty batch".into())
            } else {
                Ok(())
            };
        };
        let gradients = self
            .module
            .named_parameters()
            .into_iter()
            .filter_map(|(name, p)| p.data().grad().map(|grad| (name, grad)))
            .collect::<Vec<_>>();
        group.collect_weighted(op, &gradients, samples)
    }
}

impl Module for DistributedDataParallel {
    fn forward(&self, inputs: &[&Tensor]) -> Result<Tensor, String> {
        self.module.forward(inputs)
    }

    fn parameters(&self) -> Vec<&dyn Parameter> {
        self.module.parameters()
    }

    fn parameters_mut(&mut self) -> Vec<&mut dyn Parameter> {
        self.module.parameters_mut()
    }

    fn named_parameters(&self) -> Vec<(String, &dyn Parameter)> {
        self.module.named_parameters()
    }

    fn named_buffers(&self) -> Vec<(String, &Tensor)> {
        self.module.named_buffers()
    }

    fn modules(&self) -> Vec<&dyn Module> {
        vec![self.module.as_ref()]
    }

    fn modules_mut(&mut self) -> Vec<&mut dyn Module> {
        vec![self.module.as_mut()]
    }

    fn is_training(&self) -> bool {
        self.module.is_training()
    }

    fn set_training(&mut self, training: bool) {
        self.module.set_training(training);
    }
}

impl fmt::Display for DistributedDataParallel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "DistributedDataParallel(\n  (module): {}\n)",
            self.module
        )
    }
}
