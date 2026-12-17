//! Single-process NCCL transport. One owner thread creates, submits to and
//! releases all communicators. CUDA buffers stay on the worker GPUs.
use super::{cuda::Buffer, Storage};
use cudarc::{
    driver::{CudaEvent, CudaSlice},
    nccl::{self, result::NcclStatus, Comm, ReduceOp},
};
use std::{
    collections::HashSet,
    sync::{
        mpsc::{self, RecvTimeoutError, SyncSender},
        Arc, Mutex,
    },
    thread,
    time::{Duration, Instant},
};

// Transports can share the same per-device streams. Keep launch order
// identical on all ranks even when independent process groups run concurrently.
static NCCL_ORDER: Mutex<()> = Mutex::new(());
const TIMED_OUT: &str = "NCCL operation timed out";

#[derive(Clone, Copy, Debug)]
pub(crate) enum Collective {
    Broadcast(usize),
    Sum,
    Mean,
}

type Batch = Vec<Vec<Storage>>;
type Outputs = Vec<Vec<Option<CudaSlice<f32>>>>;

struct Job {
    inputs: Batch,
    op: Collective,
    deadline: Instant,
    reply: SyncSender<Result<Batch, String>>,
}

#[derive(Clone, Debug)]
pub(crate) struct Transport {
    ordinals: Arc<[usize]>,
    queue: mpsc::Sender<Job>,
    timeout: Duration,
}

fn receive_error(error: RecvTimeoutError) -> String {
    match error {
        RecvTimeoutError::Disconnected => "NCCL worker stopped".into(),
        RecvTimeoutError::Timeout => TIMED_OUT.into(),
    }
}

fn nccl_error(e: nccl::result::NcclError) -> String {
    format!("NCCL error {:?}", e.0)
}

fn cuda_error(e: cudarc::driver::DriverError) -> String {
    format!("CUDA error during NCCL collective {e:?}")
}

fn complete(status: Result<NcclStatus, nccl::result::NcclError>) -> Result<(), String> {
    match status.map_err(nccl_error)? {
        NcclStatus::Success => Ok(()),
        _ => Err("unexpected asynchronous response from blocking NCCL communicator".into()),
    }
}

impl Transport {
    pub(crate) fn new(ordinals: &[usize], timeout: Duration) -> Result<Self, String> {
        if ordinals.is_empty() || ordinals.len() > i32::MAX as usize {
            return Err("invalid NCCL group size".into());
        }
        if ordinals.iter().collect::<HashSet<_>>().len() != ordinals.len() {
            return Err("each NCCL rank must have a distinct GPU".into());
        }
        // SAFETY: check for the standard NVIDIA library before lazy symbol lookup.
        if !unsafe { nccl::sys::is_culib_present() } {
            return Err("NCCL unavailable (expected libnccl.so from libnccl-dev)".into());
        }
        let streams = ordinals
            .iter()
            .map(|&i| Buffer::stream(i))
            .collect::<Result<Vec<_>, _>>()?;
        let (queue, requests) = mpsc::channel::<Job>();
        let (ready, started) = mpsc::sync_channel(0);
        // The last sender closes the queue. Do not join on drop: a driver
        // call may outlive the timeout and must retain its GPU allocations.
        thread::Builder::new()
            .name("rstorch-nccl".into())
            .spawn(move || {
                let init = {
                    let _order = NCCL_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                    Comm::from_devices(streams)
                };
                let mut comms = match init {
                    Ok(comms) => comms,
                    Err(error) => {
                        let _ = ready.send(Err(nccl_error(error)));
                        return;
                    }
                };
                if ready.send(Ok(())).is_ok() {
                    while let Ok(job) = requests.recv() {
                        let result = execute(&mut comms, job.inputs, job.op, job.deadline);
                        let failed = result.is_err();
                        if job.reply.send(result).is_err() || failed {
                            break;
                        }
                    }
                }
                release(&mut comms);
            })
            .map_err(|e| e.to_string())?;
        started.recv_timeout(timeout).map_err(receive_error)??;
        Ok(Self {
            ordinals: ordinals.into(),
            queue,
            timeout,
        })
    }

    pub(crate) fn reduce(&self, inputs: Batch, op: Collective) -> Result<Batch, String> {
        // Validate all ranks *before* entering a group. A partial collective
        // with a missing peer or mismatched count can block indefinitely.
        if inputs.len() != self.ordinals.len() {
            return Err("NCCL rank count mismatch".into());
        }
        if matches!(op, Collective::Broadcast(root) if root >= inputs.len()) {
            return Err("NCCL broadcast root is out of range".into());
        }
        for (&device, tensors) in self.ordinals.iter().zip(&inputs) {
            if tensors.len() != inputs[0].len() {
                return Err("NCCL tensor count mismatch".into());
            }
            for (value, reference) in tensors.iter().zip(&inputs[0]) {
                let Storage::Cuda(buffer, len) = value else {
                    return Err("NCCL requires CUDA tensors".into());
                };
                if buffer.ordinal() != device
                    || *len != reference.len()
                    || (*len != 0 && *len != buffer.slice().len())
                {
                    return Err(format!("invalid NCCL buffer on cuda:{device}"));
                }
            }
        }
        if inputs[0].iter().all(|t| t.len() == 0) {
            return Ok(inputs);
        }
        let (reply, response) = mpsc::sync_channel(0);
        let deadline = Instant::now()
            .checked_add(self.timeout)
            .ok_or("invalid NCCL timeout")?;
        self.queue
            .send(Job {
                inputs,
                op,
                deadline,
                reply,
            })
            .map_err(|_| "NCCL worker stopped")?;
        response.recv_timeout(self.timeout).map_err(receive_error)?
    }
}

fn release(comms: &mut Vec<Comm>) {
    let _order = NCCL_ORDER.lock().unwrap_or_else(|e| e.into_inner());
    for comm in comms.drain(..) {
        let _ = comm.context().bind_to_thread();
        // cudarc aborts the communicator on drop.
        drop(comm);
    }
}

fn execute(
    comms: &mut Vec<Comm>,
    mut inputs: Batch,
    op: Collective,
    deadline: Instant,
) -> Result<Batch, String> {
    // Allocate all receive buffers up front. Avoid allocation, readback or
    // synchronization inside a group spanning multiple CUDA contexts.
    let mut outputs = Vec::with_capacity(inputs.len());
    for (comm, row) in comms.iter().zip(&inputs) {
        let stream = comm.stream();
        let mut buffers = Vec::with_capacity(row.len());
        for src in row {
            let recv = if src.len() == 0 {
                None
            } else {
                Some(stream.alloc_zeros::<f32>(src.len()).map_err(cuda_error)?)
            };
            buffers.push(recv);
        }
        outputs.push(buffers);
    }

    let finished = launch(comms, &inputs, &mut outputs, op, deadline)
        .and_then(|events| wait_for_ranks(&events, deadline));
    if let Err(e) = finished {
        // Abort while all send and receive allocations are still owned here.
        release(comms);
        return Err(e);
    }
    for (row, out) in inputs.iter_mut().zip(outputs) {
        for (value, result) in row.iter_mut().zip(out) {
            if let Some(result) = result {
                *value = Storage::Cuda(Arc::new(Buffer::from_slice(result)?), value.len());
            }
        }
    }
    Ok(inputs)
}

fn launch(
    comms: &[Comm],
    inputs: &Batch,
    outputs: &mut Outputs,
    op: Collective,
    deadline: Instant,
) -> Result<Vec<CudaEvent>, String> {
    let _order = NCCL_ORDER.lock().unwrap_or_else(|e| e.into_inner());
    if Instant::now() >= deadline {
        return Err(TIMED_OUT.into());
    }
    complete(nccl::group_start())?;
    let submitted = submit(comms, inputs, outputs, op);
    // Balance every successful group_start, even when a rank reports an error.
    let ended = complete(nccl::group_end());
    submitted.and(ended)?;
    // Record all fences before another group submits work to these streams.
    comms
        .iter()
        .map(|c| c.stream().record_event(None).map_err(cuda_error))
        .collect()
}

fn wait_for_ranks(events: &[CudaEvent], deadline: Instant) -> Result<(), String> {
    // Blocking on the first stream alone can hang if a peer fails. Check
    // every rank's completion event and abort on an async error or timeout.
    loop {
        let mut done = true;
        for event in events {
            event.context().bind_to_thread().map_err(cuda_error)?;
            done &= event.try_is_complete().map_err(cuda_error)?;
        }
        if done {
            return Ok(());
        }
        if Instant::now() >= deadline {
            return Err(TIMED_OUT.into());
        }
        thread::sleep(Duration::from_micros(50));
    }
}

fn submit(
    comms: &[Comm],
    inputs: &Batch,
    outputs: &mut Outputs,
    op: Collective,
) -> Result<(), String> {
    for ((comm, row), out) in comms.iter().zip(inputs).zip(outputs) {
        comm.context().bind_to_thread().map_err(cuda_error)?;
        for (src, dst) in row.iter().zip(out) {
            let Some(dst) = dst else { continue };
            let Storage::Cuda(buffer, _) = src else {
                unreachable!("validated CUDA input")
            };
            let src = buffer.slice();
            complete(match op {
                Collective::Broadcast(root) => comm.broadcast(Some(src), dst, root as i32),
                Collective::Sum => comm.all_reduce(src, dst, &ReduceOp::Sum),
                Collective::Mean => comm.all_reduce(src, dst, &ReduceOp::Avg),
            })?;
        }
    }
    Ok(())
}
