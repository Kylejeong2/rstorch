//! Dense tensors with row-major storage and permutation views. Cloning a handle shares data and gradient
//! identity. `data()` gives an immutable snapshot for kernels and saved inputs.
mod accelerated;
mod elementwise;
mod indexing;
mod matmul;
mod reductions;

use crate::autograd::{self, Node};
use crate::{device::Storage, Device};
use rand::{rngs::StdRng, Rng, SeedableRng};
use rand_distr::StandardNormal;
use std::cell::RefCell;
use std::fmt;
use std::ops::Deref;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};

thread_local! { static RNG: RefCell<StdRng> = RefCell::new(StdRng::from_entropy()); }

#[derive(Clone)]
pub struct Tensor {
    inner: Arc<TensorInner>,
    /// Per-handle tracking request. Use set_requires_grad to freeze a shared leaf.
    pub requires_grad: bool,
}

/// Read-only metadata keeps the shape, storage and kernel bounds consistent.
pub struct TensorInner {
    pub shape: Vec<usize>,
    pub ndim: usize,
    pub device: Device,
    pub numel: usize,
    // Map logical axes to physical axes. None is contiguous row-major storage.
    axes: Option<Box<[usize]>>,
    storage: Arc<RwLock<Storage>>,
    grad: Mutex<Option<Tensor>>,
    retain: AtomicBool,
    frozen: AtomicBool,
    pub(crate) node: Option<Node>,
}

impl Deref for Tensor {
    type Target = TensorInner;
    fn deref(&self) -> &TensorInner {
        &self.inner
    }
}

impl Drop for TensorInner {
    fn drop(&mut self) {
        // Break long chains iteratively. Shared nodes remain alive for other outputs.
        let Some(node) = self.node.take() else { return };
        let mut pending = node.parents;
        while let Some(parent) = pending.pop() {
            if let Some(mut inner) = Arc::into_inner(parent.tensor.inner) {
                if let Some(node) = inner.node.take() {
                    pending.extend(node.parents);
                }
            }
        }
    }
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tensor")
            .field("shape", &self.shape)
            .field("device", &self.device)
            .field("requires_grad", &self.requires_grad())
            .finish()
    }
}

impl fmt::Display for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let values = self.data();
        if values.len() <= 16 {
            write!(f, "tensor({values:?}, shape={:?})", self.shape)
        } else {
            write!(
                f,
                "tensor({:?} ... {:?}, shape={:?})",
                &values[..6],
                &values[values.len() - 6..],
                self.shape
            )
        }
    }
}

fn checked_numel(shape: &[usize]) -> Result<usize, String> {
    // Validate nonzero strides even when an empty dimension masks overflow.
    let count = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d.max(1)))
        .filter(|&n| n <= isize::MAX as usize / size_of::<f32>())
        .ok_or_else(|| format!("tensor shape {shape:?} exceeds addressable storage"))?;
    Ok(if shape.contains(&0) { 0 } else { count })
}

fn numel(shape: &[usize]) -> usize {
    checked_numel(shape).expect("invalid tensor shape")
}

fn axis(dim: i32, rank: usize) -> usize {
    let d = if dim < 0 {
        rank as i64 + i64::from(dim)
    } else {
        i64::from(dim)
    };
    assert!(
        (0..rank as i64).contains(&d),
        "dimension {dim} out of range for rank {rank}"
    );
    d as usize
}

impl Tensor {
    fn build(
        storage: Arc<RwLock<Storage>>,
        shape: &[usize],
        node: Option<Node>,
        axes: Option<Box<[usize]>>,
    ) -> Self {
        let device = storage.read().unwrap().device();
        Self {
            requires_grad: node.is_some(),
            inner: Arc::new(TensorInner {
                storage,
                axes,
                shape: shape.to_vec(),
                ndim: shape.len(),
                numel: numel(shape),
                device,
                grad: Mutex::new(None),
                retain: AtomicBool::new(false),
                frozen: AtomicBool::new(false),
                node,
            }),
        }
    }

    fn owned(data: Vec<f32>, shape: &[usize], node: Option<Node>) -> Self {
        Self::from_storage(data.into(), shape, node)
    }

    pub(crate) fn from_storage(data: Storage, shape: &[usize], node: Option<Node>) -> Self {
        assert_eq!(data.len(), numel(shape), "invalid output shape");
        Self::build(Arc::new(RwLock::new(data)), shape, node, None)
    }

    pub(crate) fn with_rule(mut self, rule: autograd::Rule) -> Self {
        if self.node.is_some() {
            let inner = Arc::get_mut(&mut self.inner).expect("tag only a fresh result");
            inner.node.as_mut().unwrap().rule = rule;
        }
        self
    }

    /// Use forward values while retaining a differentiable identity edge to
    /// the original operand. The storage snapshot uses its physical layout.
    pub(crate) fn saved_operand(&self, data: Storage) -> Self {
        Self::build(
            Arc::new(RwLock::new(data)),
            self.shape(),
            Node::native(&[self], |g| vec![g.clone()]),
            self.axes.clone(),
        )
        .with_rule(autograd::Rule::Identity)
    }

    pub fn device_type(&self) -> Device {
        self.device
    }

    pub(crate) fn same_device(parents: &[&Self]) -> Device {
        let device = parents.first().map_or(Device::Cpu, |t| t.device_type());
        assert!(
            parents.iter().all(|t| t.device == device),
            "mixed tensor devices, move inputs to the same device first"
        );
        device
    }

    /// A differentiable copy. Use detach() first for an independent leaf.
    pub fn to(&self, device: Device) -> Result<Self, String> {
        if self.device == device {
            return Ok(self.clone());
        }
        let values = self.logical_storage().on(device)?;
        let node = Node::native(&[self], |grad| vec![grad.clone()]);
        Ok(Self::from_storage(values, self.shape(), node).with_rule(autograd::Rule::Identity))
    }

    pub(crate) fn moved_leaf(&self, device: Device) -> Result<Self, String> {
        if self.device_type() == device {
            return Ok(self.clone());
        }
        let mut moved = self.detach().to(device)?;
        moved.set_requires_grad(self.requires_grad());
        if let Some(grad) = self.grad() {
            *moved.grad.lock().unwrap() = Some(grad.to(device)?);
        }
        Ok(moved)
    }

    pub fn to_device(&self, device: &str) -> Result<Self, String> {
        self.to(device.parse()?)
    }

    pub fn cpu(&self) -> Self {
        self.to(Device::Cpu).expect("device readback failed")
    }

    pub(crate) fn raw_storage(&self) -> Storage {
        self.storage.read().unwrap().clone()
    }

    pub(crate) fn logical_storage(&self) -> Storage {
        if self.is_contiguous() {
            self.raw_storage()
        } else {
            Storage::upload(self.device_type(), self.to_vec()).unwrap()
        }
    }

    pub(crate) fn replace_storage(&self, data: Storage) {
        assert!(self.is_leaf() && self.is_contiguous());
        assert_eq!(self.device_type(), data.device());
        assert_eq!(self.numel, data.len());
        *self.storage.write().unwrap() = data;
    }

    /// Define a differentiable operation. Return one gradient per parent, in
    /// order. A parent without gradients may use an empty vector. Capture saved
    /// inputs with `data()` so later parameter updates cannot change them.
    #[track_caller]
    pub fn from_op(
        data: Vec<f32>,
        shape: &[usize],
        parents: &[&Self],
        backward: impl Fn(&[f32]) -> Vec<Vec<f32>> + Send + Sync + 'static,
    ) -> Self {
        let device = Self::same_device(parents);
        let node = Node::record(parents, backward);
        Self::from_storage(
            Storage::upload(device, data).expect("output transfer failed"),
            shape,
            node,
        )
    }

    pub fn new(data: Option<Vec<f32>>, device: &str, requires_grad: bool) -> Result<Self, String> {
        let data = data.unwrap_or_default();
        let n = data.len();
        let mut tensor = Self::from_vec_device(data, &[n], device)?;
        tensor.requires_grad = requires_grad;
        Ok(tensor)
    }

    pub fn from_vec(data: Vec<f32>, shape: &[usize]) -> Result<Self, String> {
        let count = checked_numel(shape)?;
        if data.len() != count {
            return Err(format!(
                "Data length {} doesn't match shape size {count}",
                data.len()
            ));
        }
        Ok(Self::owned(data, shape, None))
    }

    pub fn from_vec_device(data: Vec<f32>, shape: &[usize], device: &str) -> Result<Self, String> {
        if data.len() != checked_numel(shape)? {
            return Err("tensor data length does not match shape".into());
        }
        Ok(Self::from_storage(
            Storage::upload(device.parse()?, data)?,
            shape,
            None,
        ))
    }

    pub fn of_slice(data: &[f32]) -> Self {
        Self::owned(data.to_vec(), &[data.len()], None)
    }
    pub fn scalar(value: f32) -> Self {
        Self::owned(vec![value], &[], None)
    }
    pub fn full(shape: &[usize], value: f32) -> Self {
        Self::owned(vec![value; numel(shape)], shape, None)
    }
    pub fn zeros(shape: &[usize]) -> Result<Self, String> {
        checked_numel(shape)?;
        Ok(Self::full(shape, 0.))
    }
    pub fn ones(shape: &[usize]) -> Self {
        Self::full(shape, 1.)
    }
    pub fn ones_like(&self) -> Result<Self, String> {
        Self::ones(self.shape()).to(self.device_type())
    }
    pub fn zeros_like(&self) -> Result<Self, String> {
        Self::zeros(self.shape())?.to(self.device_type())
    }
    pub fn eye(n: usize) -> Self {
        let mut data = vec![0.; numel(&[n, n])];
        for i in 0..n {
            data[i * n + i] = 1.;
        }
        Self::owned(data, &[n, n], None)
    }
    pub fn arange(end: usize) -> Self {
        Self::owned((0..end).map(|i| i as f32).collect(), &[end], None)
    }
    /// Seed the current thread's tensor random number generator.
    pub fn manual_seed(seed: u64) {
        RNG.with_borrow_mut(|rng| *rng = StdRng::seed_from_u64(seed));
    }
    pub fn uniform(shape: &[usize], low: f32, high: f32) -> Self {
        if low == high {
            return Self::full(shape, low);
        }
        let dist = rand::distributions::Uniform::new(low, high);
        let data = RNG.with_borrow_mut(|rng| rng.sample_iter(dist).take(numel(shape)).collect());
        Self::owned(data, shape, None)
    }
    pub fn rand(shape: &[usize]) -> Self {
        Self::uniform(shape, 0., 1.)
    }
    pub fn bernoulli(shape: &[usize], p: f32) -> Self {
        let dist =
            rand::distributions::Bernoulli::new(p as f64).expect("probability must be in [0,1]");
        let data = RNG.with_borrow_mut(|rng| {
            rng.sample_iter(dist)
                .take(numel(shape))
                .map(|b| b as u8 as f32)
                .collect()
        });
        Self::owned(data, shape, None)
    }
    pub fn randn(shape: &[usize]) -> Self {
        let data =
            RNG.with_borrow_mut(|rng| rng.sample_iter(StandardNormal).take(numel(shape)).collect());
        Self::owned(data, shape, None)
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn size(&self, dim: i32) -> usize {
        self.shape[axis(dim, self.ndim)]
    }
    fn raw_data(&self) -> Arc<Vec<f32>> {
        self.storage.read().unwrap().host()
    }
    /// Immutable snapshot in logical, row-major order. Materializes permutations.
    pub fn data(&self) -> Arc<Vec<f32>> {
        let raw = self.raw_data();
        match &self.axes {
            Some(order) => Arc::new(indexing::permute(&raw, &self.physical_shape(), order)),
            None => raw,
        }
    }
    pub fn to_vec(&self) -> Vec<f32> {
        Arc::unwrap_or_clone(self.data())
    }
    pub fn item(&self) -> f32 {
        assert_eq!(self.numel, 1, "item requires exactly one element");
        self.data()[0]
    }

    pub fn set_data(&self, data: Vec<f32>) -> Result<(), String> {
        self.prepare_update(data.into())?();
        Ok(())
    }

    /// Prepare the allocation and logical-to-physical conversion for a group
    /// of updates before installing any of them into shared leaf storage.
    pub(crate) fn prepare_update(&self, data: Storage) -> Result<impl FnOnce() + '_, String> {
        if self.numel != data.len() {
            return Err(format!(
                "Data length mismatch: expected {}, got {}",
                self.numel,
                data.len()
            ));
        }
        if !self.is_leaf() {
            return Err("only leaf tensors can be updated".into());
        }
        let physical = if self.axes.is_some() {
            let raw = self.physical_values(&data.host()).into_owned();
            Storage::upload(self.device_type(), raw)?
        } else {
            data.on(self.device_type())?
        };
        Ok(move || *self.storage.write().unwrap() = physical)
    }
    /// Update a leaf in place, copying only if a snapshot is still live.
    /// The closure must not access the same storage through another handle.
    #[allow(irrefutable_let_patterns)]
    pub fn update_data(&self, f: impl FnOnce(&mut [f32])) {
        assert!(self.is_leaf(), "only leaf tensors can be updated");
        let mut data = self.storage.write().unwrap();
        if let Some(order) = &self.axes {
            let mut values = indexing::permute(&data.host(), &self.physical_shape(), order);
            f(&mut values);
            let raw = self.physical_values(&values).into_owned();
            *data = Storage::upload(self.device_type(), raw).unwrap();
        } else if let Storage::Cpu(host) = &mut *data {
            f(Arc::make_mut(host).as_mut_slice());
        } else {
            let mut host = Arc::unwrap_or_clone(data.host());
            f(&mut host);
            *data = Storage::upload(self.device_type(), host).unwrap();
        }
    }
    pub fn is_same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
    pub(crate) fn id(&self) -> usize {
        Arc::as_ptr(&self.inner) as usize
    }
    /// Unlike the autograd ID this is shared by detached views.
    pub(crate) fn storage_id(&self) -> usize {
        Arc::as_ptr(&self.storage) as usize
    }

    pub(crate) fn physical_values<'a>(&self, values: &'a [f32]) -> std::borrow::Cow<'a, [f32]> {
        if self.axes.is_some() {
            indexing::permute(values, self.shape(), &self.inverse_axes()).into()
        } else {
            values.into()
        }
    }

    pub fn with_grad(mut self) -> Self {
        self.requires_grad = true;
        self.frozen.store(false, Ordering::Release);
        self
    }

    /// Effective tracking state, including a freeze on another handle to the leaf.
    pub fn requires_grad(&self) -> bool {
        self.requires_grad && !self.frozen.load(Ordering::Acquire)
    }

    /// Freeze or unfreeze a leaf. Freezing also cancels gradient accumulation
    /// from previously recorded graphs and clears the optimizer's gradient.
    pub fn set_requires_grad(&mut self, enabled: bool) {
        assert!(
            self.is_leaf(),
            "detach before changing tracking on a non-leaf"
        );
        self.requires_grad = enabled;
        self.frozen.store(!enabled, Ordering::Release);
        if !enabled {
            self.zero_grad();
        }
    }
    pub fn is_leaf(&self) -> bool {
        self.node.is_none()
    }
    pub fn detach(&self) -> Self {
        Self::build(self.storage.clone(), self.shape(), None, self.axes.clone())
    }
    pub fn grad(&self) -> Option<Self> {
        self.grad.lock().unwrap().clone()
    }
    pub fn zero_grad(&self) {
        *self.grad.lock().unwrap() = None;
    }
    pub fn retain_grad(&self) {
        assert!(
            self.requires_grad(),
            "retain_grad requires gradient tracking"
        );
        self.retain.store(true, Ordering::Relaxed);
    }
    pub fn retains_grad(&self) -> bool {
        self.retain.load(Ordering::Relaxed)
    }
    pub(crate) fn accumulate_grad(&self, grad: Storage) {
        let mut slot = self.grad.lock().unwrap();
        if !self.requires_grad() {
            return;
        }
        if let Some(old) = slot.as_ref() {
            old.storage.write().unwrap().accumulate(&grad);
        } else {
            *slot = Some(Self::from_storage(grad, self.shape(), None));
        }
    }
    pub fn backward(&self) {
        assert_eq!(self.numel, 1, "non-scalar outputs need backward_with_grad");
        autograd::backward(self, vec![1.].into());
    }
    pub fn backward_with_grad(&self, grad: &Self) {
        assert_eq!(self.shape(), grad.shape(), "gradient shape mismatch");
        autograd::backward(self, grad.logical_storage());
    }
}
