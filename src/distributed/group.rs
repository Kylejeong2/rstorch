use crate::Tensor;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// One rank in a CPU thread group. Each handle belongs to a single worker.
/// Workers must call collectives in the same order with matching tensor shapes.
/// A timeout or disagreement permanently invalidates the group.
pub struct ProcessGroup {
    rank: usize,
    world_size: usize,
    timeout: Duration,
    shared: Arc<(Mutex<Round>, Condvar)>,
}

#[derive(PartialEq, Clone, Copy)]
pub(crate) enum Operation {
    Broadcast(usize),
    Sum,
    Mean,
}

type Buffers = Vec<Arc<Vec<f32>>>;

#[derive(PartialEq)]
struct Signature {
    op: Operation,
    layout: Vec<(String, Vec<usize>)>,
}

struct Round {
    generation: u64,
    signature: Option<Signature>,
    inputs: Vec<Buffers>,
    arrived: usize,
    output: Buffers,
    failed: Option<String>,
}

impl Round {
    fn finish(&mut self, op: Operation) {
        let root = match op {
            Operation::Broadcast(src) => src,
            _ => 0,
        };
        let mut output = std::mem::take(&mut self.inputs[root]);
        if !matches!(op, Operation::Broadcast(_)) {
            // Fix reduction order by rank, independent of thread scheduling.
            for (i, result) in output.iter_mut().enumerate() {
                let values = Arc::make_mut(result);
                for other in &self.inputs[1..] {
                    for (x, y) in values.iter_mut().zip(other[i].iter()) {
                        *x += y;
                    }
                }
                if op == Operation::Mean {
                    let scale = 1.0 / self.inputs.len() as f32;
                    for x in values {
                        *x *= scale;
                    }
                }
            }
        }
        self.inputs.iter_mut().for_each(Vec::clear);
        self.output = output;
        self.arrived = 0;
        self.signature = None;
        self.generation += 1;
    }
}

impl ProcessGroup {
    /// Move one handle into each worker thread. No external launcher is needed.
    pub fn local(world_size: usize, timeout: Duration) -> Result<Vec<Self>, String> {
        if world_size == 0 || timeout.is_zero() || Instant::now().checked_add(timeout).is_none() {
            return Err("invalid world size or timeout".into());
        }
        let round = Round {
            generation: 0,
            signature: None,
            inputs: vec![vec![]; world_size],
            arrived: 0,
            output: vec![],
            failed: None,
        };
        let shared = Arc::new((Mutex::new(round), Condvar::new()));
        Ok((0..world_size)
            .map(|rank| Self {
                rank,
                world_size,
                timeout,
                shared: shared.clone(),
            })
            .collect())
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn world_size(&self) -> usize {
        self.world_size
    }

    pub fn broadcast(&mut self, tensor: &Tensor, src: usize) -> Result<(), String> {
        self.collect(
            Operation::Broadcast(src),
            &[(String::new(), tensor.clone())],
        )
    }

    pub fn all_reduce_sum(&mut self, tensor: &Tensor) -> Result<(), String> {
        self.collect(Operation::Sum, &[(String::new(), tensor.clone())])
    }

    pub fn all_reduce_mean(&mut self, tensor: &Tensor) -> Result<(), String> {
        self.collect(Operation::Mean, &[(String::new(), tensor.clone())])
    }

    /// The whole module is one collective. Validate every name and shape before
    /// modifying any parameters, even when a rank has missing gradients.
    pub(crate) fn collect(
        &mut self,
        op: Operation,
        tensors: &[(String, Tensor)],
    ) -> Result<(), String> {
        let signature = Signature {
            op,
            layout: tensors
                .iter()
                .map(|(name, t)| (name.clone(), t.shape().to_vec()))
                .collect(),
        };
        let input = tensors.iter().map(|(_, t)| t.data()).collect();
        let (lock, ready) = &*self.shared;
        let mut round = lock.lock().map_err(|_| "collective failed")?;
        if let Some(error) = &round.failed {
            return Err(error.clone());
        }
        let invalid = if matches!(op, Operation::Broadcast(src) if src >= self.world_size) {
            Some("invalid broadcast source")
        } else if tensors.iter().any(|(_, t)| !t.is_leaf()) {
            Some("collectives require leaf tensors")
        } else if round.signature.as_ref().is_some_and(|s| s != &signature) {
            Some("collective operation or tensor layout mismatch")
        } else {
            None
        };
        if let Some(error) = invalid {
            round.failed = Some(error.into());
            ready.notify_all();
            return Err(error.into());
        }
        let generation = round.generation;
        round.signature = Some(signature);
        round.inputs[self.rank] = input;
        round.arrived += 1;
        if round.arrived == self.world_size {
            round.finish(op);
            ready.notify_all();
        } else {
            (round, _) = ready
                .wait_timeout_while(round, self.timeout, |r| {
                    r.generation == generation && r.failed.is_none()
                })
                .map_err(|_| "collective failed")?;
            if round.generation == generation {
                let error = round
                    .failed
                    .get_or_insert_with(|| "collective timed out".to_owned());
                ready.notify_all();
                return Err(error.clone());
            }
        }
        // This rank must enter the next round before its output can replace
        // the current one. Apply updates outside the shared lock.
        let output = round.output.clone();
        drop(round);
        if self.world_size > 1 && op != Operation::Broadcast(self.rank) {
            for ((_, tensor), values) in tensors.iter().zip(output) {
                tensor.update_data(|dst| dst.copy_from_slice(&values));
            }
        }
        Ok(())
    }
}
