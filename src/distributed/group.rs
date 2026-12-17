#[cfg(feature = "nccl")]
use crate::device::nccl;
use crate::{device::Storage, Device, Tensor};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

#[cfg(unix)]
mod process;
#[cfg(unix)]
pub use process::LocalRendezvous;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    /// Stage tensors on the host. Also supports CPU and heterogeneous workers.
    Host,
    /// CUDA-only, using NCCL directly on the workers' device buffers.
    Nccl,
}

type SharedRound = Arc<(Mutex<Round>, Condvar)>;

enum Members {
    Threads(SharedRound),
    #[cfg(unix)]
    Processes(process::Connection),
}

/// One rank in a group of worker threads or local processes.
/// Workers must call collectives in the same order with matching tensor shapes.
/// A timeout or disagreement permanently invalidates the group.
pub struct ProcessGroup {
    rank: usize,
    device: Option<Device>,
    #[cfg(feature = "nccl")]
    transport: Option<nccl::Transport>,
    world_size: usize,
    timeout: Duration,
    members: Members,
}

#[derive(PartialEq, Clone, Copy, serde::Serialize)]
pub(crate) enum Operation {
    Broadcast(usize),
    Sum,
    Mean,
    WeightedMean,
}

type Buffers = Vec<Storage>;

#[derive(PartialEq, serde::Serialize)]
struct Signature {
    op: Operation,
    layout: Vec<(String, Vec<usize>)>,
}

struct Round {
    generation: u64,
    signature: Option<Signature>,
    inputs: Vec<Buffers>,
    samples: Vec<usize>,
    arrived: usize,
    targets: Vec<Vec<Tensor>>,
    failed: Option<String>,
}

impl Round {
    fn finish(
        &mut self,
        op: Operation,
        #[cfg(feature = "nccl")] transport: Option<&nccl::Transport>,
    ) -> Result<(), String> {
        if op == Operation::WeightedMean {
            // Exchange counts in the rendezvous itself. Gradient values stay
            // on their original GPUs when using NCCL.
            let total = self
                .samples
                .iter()
                .try_fold(0usize, |n, &x| n.checked_add(x))
                .ok_or("sample count overflow")?;
            for (row, &count) in self.inputs.iter_mut().zip(&self.samples) {
                let weight = count as f32 / total as f32;
                for value in row {
                    match value {
                        Storage::Cpu(_) => value.cpu_mut().iter_mut().for_each(|x| *x *= weight),
                        #[allow(unreachable_patterns)]
                        _ => *value = value.scalar(crate::device::Op::Mul, weight),
                    }
                }
            }
        }
        #[cfg(feature = "nccl")]
        let output = if let Some(transport) = transport {
            let collective = match op {
                Operation::Broadcast(src) => nccl::Collective::Broadcast(src),
                Operation::Sum | Operation::WeightedMean => nccl::Collective::Sum,
                Operation::Mean => nccl::Collective::Mean,
            };
            let batch = self.inputs.iter_mut().map(std::mem::take).collect();
            transport.reduce(batch, collective)?
        } else {
            self.reduce_on_host(op)
        };
        #[cfg(not(feature = "nccl"))]
        let output = self.reduce_on_host(op);

        // No rank can observe a partially applied collective if any transfer
        // fails. All output buffers are ready before the first write.
        let mut updates = Vec::new();
        for (rank, (targets, row)) in self.targets.iter().zip(output).enumerate() {
            if self.inputs.len() > 1 && op != Operation::Broadcast(rank) {
                for (tensor, values) in targets.iter().zip(row) {
                    updates.push(tensor.prepare_update(values)?);
                }
            }
        }
        for update in updates {
            update();
        }
        self.targets.iter_mut().for_each(Vec::clear);
        self.arrived = 0;
        self.signature = None;
        self.generation += 1;
        Ok(())
    }

    fn reduce_on_host(&mut self, op: Operation) -> Vec<Buffers> {
        let root = match op {
            Operation::Broadcast(src) => src,
            _ => 0,
        };
        let mut output = std::mem::take(&mut self.inputs[root]);
        if !matches!(op, Operation::Broadcast(_)) {
            // Fix reduction order by rank, independent of thread scheduling.
            for (i, result) in output.iter_mut().enumerate() {
                let values = result.cpu_mut();
                for other in &self.inputs[1..] {
                    for (x, y) in values.iter_mut().zip(other[i].host().iter()) {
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
        vec![output; self.inputs.len()]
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
            samples: vec![0; world_size],
            arrived: 0,
            targets: vec![vec![]; world_size],
            failed: None,
        };
        let shared = Arc::new((Mutex::new(round), Condvar::new()));
        Ok((0..world_size)
            .map(|rank| Self {
                rank,
                device: None,
                #[cfg(feature = "nccl")]
                transport: None,
                world_size,
                timeout,
                members: Members::Threads(shared.clone()),
            })
            .collect())
    }

    /// Assign one thread to each device. A GPU may only belong to one rank.
    /// The timeout bounds the rendezvous, not execution inside a driver call.
    pub fn for_devices(
        devices: &[Device],
        backend: Backend,
        timeout: Duration,
    ) -> Result<Vec<Self>, String> {
        let mut groups = Self::local(devices.len(), timeout)?;
        for (rank, &device) in devices.iter().enumerate() {
            if device != Device::Cpu && devices[..rank].contains(&device) {
                return Err(format!("duplicate accelerator {device}"));
            }
            if backend == Backend::Nccl && !matches!(device, Device::CudaAt(_)) {
                return Err("NCCL requires CUDA devices".into());
            }
            groups[rank].device = Some(device);
        }
        if backend == Backend::Nccl {
            #[cfg(not(feature = "nccl"))]
            return Err("NCCL requires the nccl feature".into());
            #[cfg(feature = "nccl")]
            {
                let ordinals: Vec<_> = devices
                    .iter()
                    .map(|d| match d {
                        Device::CudaAt(i) => *i,
                        _ => unreachable!(),
                    })
                    .collect();
                let transport = nccl::Transport::new(&ordinals, timeout)?;
                for group in &mut groups {
                    group.transport = Some(transport.clone());
                }
            }
        } else {
            for device in devices {
                device.check()?;
            }
        }
        Ok(groups)
    }

    /// Assigned adapter, or None for a group created with `local`.
    pub fn device(&self) -> Option<Device> {
        self.device
    }

    fn uses_nccl(&self) -> bool {
        #[cfg(feature = "nccl")]
        return self.transport.is_some();
        #[cfg(not(feature = "nccl"))]
        false
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn world_size(&self) -> usize {
        self.world_size
    }

    /// Wait until every rank reaches this point.
    pub fn barrier(&mut self) -> Result<(), String> {
        self.collect(Operation::Sum, &[])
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
        self.collect_weighted(op, tensors, 1)
    }

    pub(crate) fn collect_weighted(
        &mut self,
        op: Operation,
        tensors: &[(String, Tensor)],
        samples: usize,
    ) -> Result<(), String> {
        let signature = Signature {
            op,
            layout: tensors
                .iter()
                .map(|(name, t)| (name.clone(), t.shape().to_vec()))
                .collect(),
        };
        let uses_nccl = self.uses_nccl();
        let invalid = if matches!(op, Operation::Broadcast(src) if src >= self.world_size) {
            Some("invalid broadcast source")
        } else if samples == 0 {
            Some("each rank needs a nonempty batch")
        } else if tensors.iter().any(|(_, t)| !t.is_leaf()) {
            Some("collectives require leaf tensors")
        } else if self
            .device
            .is_some_and(|d| tensors.iter().any(|(_, t)| t.device_type() != d))
        {
            Some("tensor is on the wrong device for this rank")
        } else if uses_nccl && tensors.iter().any(|(_, t)| !t.is_contiguous()) {
            Some("NCCL requires contiguous tensors")
        } else {
            None
        };
        let shared = match &mut self.members {
            Members::Threads(shared) => shared,
            #[cfg(unix)]
            Members::Processes(connection) => {
                return connection.collect(
                    invalid,
                    &signature,
                    tensors,
                    samples,
                    #[cfg(feature = "nccl")]
                    self.transport.as_ref(),
                );
            }
        };
        let input = tensors
            .iter()
            .map(|(_, t)| {
                if uses_nccl {
                    t.raw_storage()
                } else {
                    Storage::Cpu(t.data())
                }
            })
            .collect();
        let (lock, ready) = &**shared;
        let mut round = lock.lock().map_err(|_| "collective failed")?;
        if let Some(error) = &round.failed {
            return Err(error.clone());
        }
        let invalid = invalid.or_else(|| {
            round
                .signature
                .as_ref()
                .is_some_and(|s| s != &signature)
                .then_some("collective operation or tensor layout mismatch")
        });
        if let Some(error) = invalid {
            round.failed = Some(error.into());
            ready.notify_all();
            return Err(error.into());
        }
        let generation = round.generation;
        round.signature = Some(signature);
        round.targets[self.rank].extend(tensors.iter().map(|(_, t)| t.clone()));
        round.inputs[self.rank] = input;
        round.samples[self.rank] = samples;
        round.arrived += 1;
        if round.arrived == self.world_size {
            if let Err(error) = round.finish(
                op,
                #[cfg(feature = "nccl")]
                self.transport.as_ref(),
            ) {
                round.failed = Some(error.clone());
                ready.notify_all();
                return Err(error);
            }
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
        Ok(())
    }
}

/// Spawn one worker per device and return its result in rank order. Each
/// worker constructs its own model and optimizer. An error or panic wakes
/// peers waiting at a collective.
pub fn run_on_devices<R: Send>(
    devices: &[Device],
    backend: Backend,
    timeout: Duration,
    worker: impl Fn(Device, ProcessGroup) -> Result<R, String> + Sync,
) -> Result<Vec<R>, String> {
    let groups = ProcessGroup::for_devices(devices, backend, timeout)?;
    std::thread::scope(|scope| {
        let handles = groups
            .into_iter()
            .map(|group| {
                let worker = &worker;
                let shared = match &group.members {
                    Members::Threads(shared) => shared.clone(),
                    #[cfg(unix)]
                    Members::Processes(_) => unreachable!("for_devices creates threads"),
                };
                let rank = group.rank;
                scope.spawn(move || {
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        worker(group.device.unwrap(), group)
                    }))
                    .unwrap_or_else(|_| Err(format!("rank {rank} panicked")));
                    if let Err(error) = &result {
                        let (lock, ready) = &*shared;
                        let mut round = lock.lock().unwrap_or_else(|e| e.into_inner());
                        round.failed.get_or_insert_with(|| error.clone());
                        ready.notify_all();
                    }
                    result
                })
            })
            .collect::<Vec<_>>();
        handles
            .into_iter()
            .map(|handle| handle.join().map_err(|_| "worker panicked")?)
            .collect()
    })
}
