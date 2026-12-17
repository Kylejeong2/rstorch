//! Explicit device selection. Enabling a feature never changes the default device.
//! CUDA adapters are addressed by ordinal. Metal uses the default adapter.
use crate::amp::Precision;
use std::{fmt, str::FromStr, sync::Arc};

#[cfg(feature = "cuda")]
mod cuda;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal;
#[cfg(feature = "nccl")]
pub(crate) mod nccl;

thread_local! {
    static DOWNLOADED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Bytes copied from accelerator storage into host vectors on this thread.
/// Compare snapshots around a workload to detect host fallbacks and reads.
/// On unified memory this counts logical copies, not bus traffic.
pub fn readback_bytes() -> u64 {
    DOWNLOADED.get()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub enum Device {
    #[default]
    Cpu,
    Metal,
    CudaAt(usize),
}

impl FromStr for Device {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "cpu" => Ok(Self::Cpu),
            "metal" | "mps" | "mps:0" => Ok(Self::Metal),
            "cuda" | "cuda:0" => Ok(Self::Cuda),
            _ => s
                .strip_prefix("cuda:")
                .filter(|index| index.bytes().all(|c| c.is_ascii_digit()))
                .and_then(|index| index.parse().ok())
                .map(Self::cuda)
                .ok_or_else(|| format!("unsupported device {s:?}")),
        }
    }
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.name())
    }
}

// Keep comparisons against the original public device names working.
impl PartialEq<&str> for Device {
    fn eq(&self, other: &&str) -> bool {
        match self {
            Self::Cpu => *other == "cpu",
            Self::Metal => *other == "metal",
            Self::CudaAt(i) => other.strip_prefix("cuda:").and_then(|s| s.parse().ok()) == Some(*i),
        }
    }
}

impl Device {
    /// The default CUDA adapter.
    #[allow(non_upper_case_globals)]
    pub const Cuda: Self = Self::CudaAt(0);

    pub const fn cuda(ordinal: usize) -> Self {
        Self::CudaAt(ordinal)
    }

    /// Visible NVIDIA adapters in CUDA runtime order.
    pub fn cuda_count() -> Result<usize, String> {
        #[cfg(feature = "cuda")]
        return cuda::Buffer::device_count();
        #[cfg(not(feature = "cuda"))]
        Err(Self::Cuda.unavailable())
    }

    pub fn name(self) -> std::borrow::Cow<'static, str> {
        match self {
            Self::Cpu => "cpu".into(),
            Self::Metal => "metal".into(),
            Self::Cuda => "cuda:0".into(),
            Self::CudaAt(i) => format!("cuda:{i}").into(),
        }
    }

    /// Probe runtime availability, including driver and hardware initialization.
    pub fn check(self) -> Result<(), String> {
        Storage::upload(self, Vec::new()).map(drop)
    }

    /// Check a small product, including compilation and execution of the
    /// requested mixed-precision kernel, before starting training.
    pub fn check_precision(self, precision: Precision) -> Result<(), String> {
        if precision == Precision::F32 || self == Self::Cpu {
            return self.check();
        }
        #[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
        {
            let spec = Gemm {
                m: 1,
                k: 1,
                n: 1,
                batch: 1,
                trans_a: false,
                trans_b: false,
                broadcast_a: false,
                broadcast_b: false,
            };
            let bf16 = precision == Precision::BF16;
            match Storage::upload(self, vec![1.])? {
                Storage::Cpu(_) => unreachable!(),
                #[cfg(feature = "cuda")]
                Storage::Cuda(b, _) => {
                    b.matmul_cast(&b, spec, bf16)?;
                }
                #[cfg(all(feature = "metal", target_os = "macos"))]
                Storage::Metal(b, _) => {
                    b.matmul_cast(&b, spec, bf16)?;
                }
            }
        }
        self.synchronize()
    }

    pub fn is_available(self) -> bool {
        self.check().is_ok()
    }

    /// Wait for all previously submitted work on this adapter.
    pub fn synchronize(self) -> Result<(), String> {
        match self {
            Self::Cpu => Ok(()),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal => metal::Buffer::synchronize(),
            #[cfg(feature = "cuda")]
            Self::CudaAt(i) => cuda::Buffer::synchronize_on(i),
            #[allow(unreachable_patterns)]
            _ => Err(self.unavailable()),
        }
    }

    fn unavailable(self) -> String {
        format!("{self} is unavailable on this build. Enable the corresponding Cargo feature on a supported platform")
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Gemm {
    pub m: usize,
    pub k: usize,
    pub n: usize,
    pub batch: usize,
    pub trans_a: bool,
    pub trans_b: bool,
    pub broadcast_a: bool,
    pub broadcast_b: bool,
}

// Stable identifiers shared by the Metal and CUDA shaders.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum Op {
    Add = 0,
    Sub,
    Mul,
    Div,
    Relu,
    Sigmoid,
    Tanh,
    Exp,
    Log,
    Sqrt,
    ReluGrad,
    Abs,
    Sin,
    Cos,
    Expand = 15,
    Sign,
    ReverseDiv,
    Silu,
    SiluGrad,
    Gelu,
    GeluGrad,
}

#[derive(Clone)]
pub(crate) enum Storage {
    Cpu(Arc<Vec<f32>>),
    #[cfg(all(feature = "metal", target_os = "macos"))]
    Metal(Arc<metal::Buffer>, usize),
    #[cfg(feature = "cuda")]
    Cuda(Arc<cuda::Buffer>, usize),
}

impl From<Vec<f32>> for Storage {
    fn from(data: Vec<f32>) -> Self {
        Self::Cpu(Arc::new(data))
    }
}

// Use the same checked dispatch for every backend. A second input must have
// the same variant before its native buffer can reach the driver.
macro_rules! dispatch {
    ($this:expr, $other:expr, $len:expr, |$x:ident, $y:ident| $call:expr) => {{
        let rhs: Option<&Storage> = $other;
        let size = $len;
        macro_rules! run {
            ($arg:ident, $variant:ident) => {{
                let $x = $arg;
                let $y = rhs.map(|other| match other {
                    Storage::$variant(b, _) => b.as_ref(),
                    _ => panic!("mixed devices in GPU operation"),
                });
                Storage::$variant(Arc::new($call.expect("GPU operation failed")), size)
            }};
        }
        match $this {
            Storage::Cpu(_) => unreachable!("GPU kernel called for CPU tensor"),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Storage::Metal(b, _) => run!(b, Metal),
            #[cfg(feature = "cuda")]
            Storage::Cuda(b, _) => run!(b, Cuda),
        }
    }};
}

impl Storage {
    pub fn upload(device: Device, values: Vec<f32>) -> Result<Self, String> {
        match device {
            Device::Cpu => Ok(values.into()),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Device::Metal => Ok(Self::Metal(
                Arc::new(metal::Buffer::upload(&values)?),
                values.len(),
            )),
            #[cfg(feature = "cuda")]
            Device::CudaAt(i) => Ok(Self::Cuda(
                Arc::new(cuda::Buffer::upload_on(i, &values)?),
                values.len(),
            )),
            #[allow(unreachable_patterns)]
            _ => Err(device.unavailable()),
        }
    }
    pub fn device(&self) -> Device {
        match self {
            Self::Cpu(_) => Device::Cpu,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(..) => Device::Metal,
            #[cfg(feature = "cuda")]
            Self::Cuda(b, _) => Device::cuda(b.ordinal()),
        }
    }
    pub fn len(&self) -> usize {
        match self {
            Self::Cpu(v) => v.len(),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(_, n) => *n,
            #[cfg(feature = "cuda")]
            Self::Cuda(_, n) => *n,
        }
    }
    pub fn host(&self) -> Arc<Vec<f32>> {
        self.try_host().expect("device readback failed")
    }

    fn try_host(&self) -> Result<Arc<Vec<f32>>, String> {
        let result = match self {
            Self::Cpu(v) => Ok(v.clone()),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(b, _) => b.download().map(Arc::new),
            #[cfg(feature = "cuda")]
            Self::Cuda(b, _) => b.download().map(Arc::new),
        };
        if self.device() != Device::Cpu && result.is_ok() {
            DOWNLOADED.set(readback_bytes().saturating_add((self.len() * size_of::<f32>()) as u64));
        }
        result
    }
    pub fn on(&self, device: Device) -> Result<Self, String> {
        if self.device() == device {
            Ok(self.clone())
        } else {
            Self::upload(device, Arc::unwrap_or_clone(self.try_host()?))
        }
    }

    pub fn cpu_mut(&mut self) -> &mut [f32] {
        match self {
            Self::Cpu(v) => Arc::make_mut(v).as_mut_slice(),
            #[allow(unreachable_patterns)]
            _ => panic!("expected CPU buffer"),
        }
    }

    pub fn accumulate(&mut self, grad: &Self) {
        assert_eq!(self.len(), grad.len());
        match self {
            Self::Cpu(dst) => {
                crate::autograd::accumulate(Arc::make_mut(dst).as_mut_slice(), &grad.host())
            }
            #[allow(unreachable_patterns)]
            _ => *self = self.binary(&grad.on(self.device()).unwrap(), Op::Add),
        }
    }

    pub fn binary(&self, rhs: &Self, op: Op) -> Self {
        self.map(Some(rhs), op, 0.)
    }
    pub fn scalar(&self, op: Op, value: f32) -> Self {
        self.map(None, op, value)
    }
}

// In CPU-only builds no accelerator variants are instantiated.
#[cfg_attr(
    not(any(feature = "cuda", all(feature = "metal", target_os = "macos"))),
    allow(unused_macros, unused_variables)
)]
impl Storage {
    pub fn adam(
        &self,
        grad: &Self,
        first: &Self,
        second: &Self,
        params: [f32; 8],
    ) -> (Self, Self, Self) {
        macro_rules! step {
            ($variant:ident, $w:expr, $g:expr, $m:expr, $v:expr) => {{
                let (w, m, v) = $w.adam($g, $m, $v, params).expect("device Adam failed");
                let wrap = |b| Storage::$variant(Arc::new(b), self.len());
                (wrap(w), wrap(m), wrap(v))
            }};
        }
        match (self, grad, first, second) {
            #[cfg(feature = "cuda")]
            (Self::Cuda(w, _), Self::Cuda(g, _), Self::Cuda(m, _), Self::Cuda(v, _)) => {
                step!(Cuda, w, g, m, v)
            }
            #[cfg(all(feature = "metal", target_os = "macos"))]
            (Self::Metal(w, _), Self::Metal(g, _), Self::Metal(m, _), Self::Metal(v, _)) => {
                step!(Metal, w, g, m, v)
            }
            _ => panic!("expected Adam buffers on the same GPU"),
        }
    }

    pub fn map(&self, rhs: Option<&Self>, op: Op, scalar: f32) -> Self {
        if self.len() == 0 {
            return self.clone();
        }
        if let Some(y) = rhs {
            assert!(y.len() > 0 && self.len().is_multiple_of(y.len()));
        }
        dispatch!(self, rhs, self.len(), |a, b| a.map(b, op, scalar))
    }
    pub fn quantize(&self, precision: Precision) -> Self {
        if precision == Precision::F32 || self.len() == 0 {
            return self.clone();
        }
        dispatch!(self, None, self.len(), |a, _b| a
            .quantize(precision == Precision::BF16))
    }

    pub fn matmul(&self, rhs: &Self, spec: Gemm, precision: Precision) -> Self {
        let Gemm {
            m,
            k,
            n,
            batch,
            broadcast_a,
            broadcast_b,
            ..
        } = spec;
        assert_eq!(self.len(), m * k * if broadcast_a { 1 } else { batch });
        assert_eq!(rhs.len(), k * n * if broadcast_b { 1 } else { batch });
        dispatch!(self, Some(rhs), m * n * batch, |a, b| match precision {
            Precision::F32 => a.matmul(b.unwrap(), spec),
            _ => a.matmul_cast(b.unwrap(), spec, precision == Precision::BF16),
        })
    }
    pub fn sum(&self, outer: usize, width: usize, inner: usize) -> Self {
        assert_eq!(self.len(), outer * width * inner);
        dispatch!(self, None, outer * inner, |a, _b| a
            .sum(outer, width, inner))
    }
    pub fn softmax(&self, width: usize, log: bool) -> Self {
        dispatch!(self, None, self.len(), |a, _b| a.softmax(width, log))
    }
    pub fn softmax_backward(&self, grad: &Self, width: usize, log: bool) -> Self {
        dispatch!(self, Some(grad), self.len(), |a, b| a.softmax_backward(
            b.unwrap(),
            width,
            log
        ))
    }
}
