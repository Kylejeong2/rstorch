//! Bounded, concurrent inference over a single batched input and output.
//! Construct a candidate model off the request path. A reload publishes the
//! new snapshot only after a successful warm-up. Existing requests finish on
//! their original snapshot. No locks are held during model execution.
//!
//! ```
//! use rstorch::{inference::{Session, SessionConfig}, nn::Linear};
//! let config = SessionConfig::new(&[8], &[3], 32, 4);
//! let session = Session::new(Linear::new(8, 3, true), config)?;
//! let scores = session.predict(&[0.5; 16])?;
//! assert_eq!(scores.len(), 6);
//! # Ok::<(), rstorch::inference::Error>(())
//! ```
use crate::{
    amp::{autocast, Precision},
    device::{Op, Storage},
    nn::Module,
    no_grad, Device, Tensor,
};
use std::{
    collections::{HashMap, HashSet},
    fmt,
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, RwLock,
    },
};

#[derive(Clone, Debug)]
pub struct SessionConfig {
    /// Dimensions of one example, excluding the leading batch dimension.
    pub input_shape: Vec<usize>,
    pub output_shape: Vec<usize>,
    pub max_batch_size: usize,
    pub max_in_flight: usize,
    pub device: Device,
    pub precision: Precision,
}

impl SessionConfig {
    pub fn new(
        input: &[usize],
        output: &[usize],
        max_batch_size: usize,
        max_in_flight: usize,
    ) -> Self {
        Self {
            input_shape: input.to_vec(),
            output_shape: output.to_vec(),
            max_batch_size,
            max_in_flight,
            device: Device::Cpu,
            precision: Precision::F32,
        }
    }

    fn validate(&self) -> Result<usize, Error> {
        if self.max_batch_size == 0 || self.max_in_flight == 0 {
            return Err(Error::InvalidConfig);
        }
        let width = |dims: &[usize]| {
            dims.iter()
                .try_fold(1usize, |n, &v| n.checked_mul(v))
                .filter(|&n| {
                    n > 0 && n <= (isize::MAX as usize / size_of::<f32>()) / self.max_batch_size
                })
                .ok_or(Error::InvalidConfig)
        };
        width(&self.output_shape)?;
        width(&self.input_shape)
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    InvalidConfig,
    InvalidInput,
    Busy,
    Model(String),
    InvalidOutput,
    Unhealthy,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidConfig => "invalid dimension or request limit",
            Self::InvalidInput => {
                "expected a nonempty batch of finite, complete examples within the configured limit"
            }
            Self::Busy => "inference concurrency limit reached",
            Self::Model(message) => return write!(f, "model execution failed: {message}"),
            Self::InvalidOutput => {
                "non-finite model state or invalid output shape, device or values"
            }
            Self::Unhealthy => "model panicked during preparation or inference",
        })
    }
}
impl std::error::Error for Error {}

struct Snapshot {
    model: Box<dyn Module + Send + Sync>,
    unhealthy: AtomicBool,
}

impl Snapshot {
    fn prepare(
        model: impl Module + Send + Sync + 'static,
        config: &SessionConfig,
        width: usize,
    ) -> Result<Arc<Self>, Error> {
        // eval and state traversal can also execute user-defined module code.
        catch_unwind(AssertUnwindSafe(|| Self::stage(model, config, width)))
            .map_err(|_| Error::Unhealthy)?
    }

    fn stage(
        mut model: impl Module + Send + Sync + 'static,
        config: &SessionConfig,
        width: usize,
    ) -> Result<Arc<Self>, Error> {
        config
            .device
            .check_precision(config.precision)
            .map_err(Error::Model)?;
        model.eval();
        // Fresh leaves keep model updates through pre-existing optimizer
        // handles from changing live requests. Share immutable backing data.
        let mut tensors = HashMap::new();
        let mut flags = HashMap::<Device, Storage>::new();
        let mut freeze = |t: &mut Tensor| -> Result<(), Error> {
            let id = t.id();
            if let std::collections::hash_map::Entry::Vacant(entry) = tensors.entry(id) {
                // Warm-up may touch only a subset of the weights, e.g. row 0
                // of an embedding. Check the exact snapshot being published.
                let storage = t.logical_storage();
                if storage.device() == Device::Cpu {
                    if storage.host().iter().any(|x| !x.is_finite()) {
                        return Err(Error::InvalidOutput);
                    }
                } else if storage.len() > 0 {
                    // IEEE 0 * x produces NaN for infinity and NaN. Read
                    // back one flag per GPU after traversing the whole model.
                    let flag = storage.scalar(Op::Mul, 0.).sum(1, storage.len(), 1);
                    flags
                        .entry(storage.device())
                        .and_modify(|total| *total = total.binary(&flag, Op::Add))
                        .or_insert(flag);
                }
                let storage = storage.on(config.device).map_err(Error::Model)?;
                entry.insert(Tensor::from_storage(storage, t.shape(), None));
            }
            *t = tensors[&id].clone();
            Ok(())
        };
        for p in model.parameters_mut() {
            freeze(p.data_mut())?;
        }
        for buffer in model.buffers_mut() {
            freeze(buffer)?;
        }
        if flags.values().any(|flag| !flag.host()[0].is_finite()) {
            return Err(Error::InvalidOutput);
        }
        // A custom module can expose a parameter or buffer through immutable
        // traversal yet omit it from its mutable counterpart. Such a handle
        // could still be changed by the caller after publication.
        let frozen: HashSet<_> = tensors.values().map(Tensor::id).collect();
        let registered = model
            .parameters()
            .into_iter()
            .map(|p| p.data())
            .chain(model.named_parameters().into_iter().map(|(_, p)| p.data()))
            .chain(model.named_buffers().into_iter().map(|(_, t)| t));
        for tensor in registered {
            if !frozen.contains(&tensor.id()) {
                return Err(Error::Model(
                    "all registered parameters and buffers must be exposed by parameters_mut and buffers_mut".into(),
                ));
            }
        }
        let snapshot = Arc::new(Self {
            model: Box::new(model),
            unhealthy: AtomicBool::new(false),
        });
        snapshot.run(config, 1, &vec![0.; width])?;
        Ok(snapshot)
    }

    fn run(&self, config: &SessionConfig, batch: usize, values: &[f32]) -> Result<Vec<f32>, Error> {
        if self.unhealthy.load(Ordering::Acquire) {
            return Err(Error::Unhealthy);
        }
        // A panic can leave interior mutable state inconsistent. Retire this
        // model generation instead of letting further requests reuse it.
        catch_unwind(AssertUnwindSafe(|| {
            no_grad(|| {
                autocast(config.precision, || {
                    let shape = [vec![batch], config.input_shape.clone()].concat();
                    let x = Tensor::from_vec(values.to_vec(), &shape)
                        .and_then(|t| t.to(config.device))
                        .map_err(Error::Model)?;
                    let y = self.model.apply(&x).map_err(Error::Model)?;
                    if y.device_type() != config.device
                        || y.shape().first() != Some(&batch)
                        || y.shape()[1..] != config.output_shape
                    {
                        return Err(Error::InvalidOutput);
                    }
                    let result = y.to_vec();
                    if !result.iter().all(|v| v.is_finite()) {
                        return Err(Error::InvalidOutput);
                    }
                    Ok(result)
                })
            })
        }))
        .unwrap_or_else(|_| {
            self.unhealthy.store(true, Ordering::Release);
            Err(Error::Unhealthy)
        })
    }
}

/// Share a session between request handlers using `Arc<Session>`. This API
/// blocks the calling thread and rejects excess work without queueing.
pub struct Session {
    config: SessionConfig,
    width: usize,
    active: AtomicUsize,
    current: RwLock<Arc<Snapshot>>,
}

impl Session {
    /// Validate all registered parameters and buffers and warm up the model
    /// with one zero-valued example. Custom modules must expose their state
    /// through both immutable and mutable traversal.
    pub fn new(
        model: impl Module + Send + Sync + 'static,
        config: SessionConfig,
    ) -> Result<Self, Error> {
        let width = config.validate()?;
        let current = RwLock::new(Snapshot::prepare(model, &config, width)?);
        Ok(Self {
            config,
            width,
            current,
            active: AtomicUsize::new(0),
        })
    }

    /// Atomically replace a warmed model. A failed reload leaves the old one active.
    pub fn reload(&self, model: impl Module + Send + Sync + 'static) -> Result<(), Error> {
        let next = Snapshot::prepare(model, &self.config, self.width)?;
        let previous = std::mem::replace(&mut *self.current.write().unwrap(), next);
        drop(previous);
        Ok(())
    }

    /// Infer the batch dimension from the number of flat row-major values.
    pub fn predict(&self, input: &[f32]) -> Result<Vec<f32>, Error> {
        let batch = input.len() / self.width;
        if batch == 0
            || batch > self.config.max_batch_size
            || !input.len().is_multiple_of(self.width)
        {
            return Err(Error::InvalidInput);
        }
        struct Permit<'a>(&'a AtomicUsize);
        impl Drop for Permit<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::Release);
            }
        }
        let mut active = self.active.load(Ordering::Relaxed);
        loop {
            if active >= self.config.max_in_flight {
                return Err(Error::Busy);
            }
            match self.active.compare_exchange_weak(
                active,
                active + 1,
                Ordering::Acquire,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(current) => active = current,
            }
        }
        let _permit = Permit(&self.active);
        if !input.iter().all(|x| x.is_finite()) {
            return Err(Error::InvalidInput);
        }
        let current = self.current.read().unwrap().clone();
        current.run(&self.config, batch, input)
    }
}
