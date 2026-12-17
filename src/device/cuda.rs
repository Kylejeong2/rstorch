//! One nonblocking stream and cuBLAS handle per CUDA adapter. cuBLAS operates
//! directly on row-major data via the identity (AB)ᵀ = BᵀAᵀ.
use super::{Gemm, Op};
use cudarc::{
    cublas::{
        self, sys::cublasOperation_t::*, CudaBlas, Gemm as _, GemmConfig, StridedBatchedConfig,
    },
    driver::{
        self, CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr, DevicePtrMut,
        LaunchConfig, PushKernelArg,
    },
    nvrtc,
};
use std::sync::{Arc, OnceLock};

const KERNELS: &str = include_str!("cuda_kernels.cu");

struct Runtime {
    stream: Arc<CudaStream>,
    blas: CudaBlas,
    small_bmm: CudaFunction,
    map: CudaFunction,
    sum_strided: CudaFunction,
    sum_blocks: CudaFunction,
    softmax: CudaFunction,
    adam: CudaFunction,
    cast: CudaFunction,
    quantize: CudaFunction,
    supports_bf16: bool,
}

fn error(e: impl std::fmt::Debug) -> String {
    format!("CUDA error {e:?}")
}

type Adapter = OnceLock<Result<Runtime, String>>;

fn adapters() -> Result<&'static [Adapter], String> {
    // CUDA ordinals are relative to CUDA_VISIBLE_DEVICES, not physical PCI IDs.
    // The driver enumerates them once. Each adapter initializes independently.
    static ADAPTERS: OnceLock<Result<Vec<Adapter>, String>> = OnceLock::new();
    ADAPTERS
        .get_or_init(|| {
            // SAFETY: probe the driver's standard library name before cudarc
            // attempts to resolve symbols on a machine without CUDA.
            if !unsafe { driver::sys::is_culib_present() } {
                return Err("CUDA driver unavailable".into());
            }
            let count = match CudaContext::device_count() {
                Ok(n) => usize::try_from(n).map_err(error)?,
                Err(e) if e.0 == driver::sys::CUresult::CUDA_ERROR_NO_DEVICE => 0,
                Err(e) => return Err(error(e)),
            };
            Ok((0..count).map(|_| OnceLock::new()).collect())
        })
        .as_deref()
        .map_err(Clone::clone)
}

impl Runtime {
    fn new(ordinal: usize) -> Result<Self, String> {
        // SAFETY: probe the standard NVIDIA libraries before symbol resolution.
        unsafe {
            if !cublas::sys::is_culib_present() {
                return Err("CUDA requires the cuBLAS shared library".into());
            }
            if !nvrtc::sys::is_culib_present() {
                return Err("CUDA requires the NVRTC shared library".into());
            }
        }
        let ctx = CudaContext::new(ordinal).map_err(error)?;
        let stream = ctx.new_stream().map_err(error)?;
        let supports_bf16 = ctx.compute_capability().map_err(error)?.0 >= 8;
        let options = nvrtc::CompileOptions {
            arch: supports_bf16.then_some("compute_80"),
            ..Default::default()
        };
        let ptx = nvrtc::compile_ptx_with_opts(KERNELS, options).map_err(error)?;
        let module = ctx.load_module(ptx).map_err(error)?;
        Ok(Self {
            small_bmm: module.load_function("small_bmm").map_err(error)?,
            map: module.load_function("map_values").map_err(error)?,
            sum_strided: module.load_function("sum_strided").map_err(error)?,
            sum_blocks: module.load_function("sum_blocks").map_err(error)?,
            softmax: module.load_function("softmax_rows").map_err(error)?,
            adam: module.load_function("adam_step").map_err(error)?,
            cast: module.load_function("cast_inputs").map_err(error)?,
            quantize: module.load_function("quantize_values").map_err(error)?,
            supports_bf16,
            blas: CudaBlas::new(stream.clone()).map_err(error)?,
            stream,
        })
    }

    fn get(ordinal: usize) -> Result<&'static Self, String> {
        let devices = adapters()?;
        let slot = devices.get(ordinal).ok_or_else(|| {
            format!(
                "cuda:{ordinal} is out of range ({} visible devices)",
                devices.len()
            )
        })?;
        let runtime = slot
            .get_or_init(|| Self::new(ordinal))
            .as_ref()
            .map_err(|e| format!("cuda:{ordinal} initialization failed: {e}"))?;
        // A worker can switch devices between calls. cuBLAS and NCCL require
        // the matching CUDA context to be current on the submitting thread.
        runtime.stream.context().bind_to_thread().map_err(error)?;
        Ok(runtime)
    }
}

const THREADS: usize = 256;

fn launch(blocks: usize) -> LaunchConfig {
    LaunchConfig {
        block_dim: (THREADS as u32, 1, 1),
        grid_dim: (blocks.min(65_535) as u32, 1, 1),
        shared_mem_bytes: 0,
    }
}

fn elements(a: usize, b: usize) -> Result<usize, String> {
    a.checked_mul(b)
        .filter(|&n| n <= isize::MAX as usize / size_of::<f32>())
        .ok_or_else(|| "CUDA buffer shape overflow".into())
}

fn layout(spec: Gemm, lhs: usize, rhs: usize) -> Result<StridedBatchedConfig<f32>, String> {
    let Gemm {
        m,
        k,
        n,
        batch,
        trans_a,
        trans_b,
        broadcast_a,
        broadcast_b,
    } = spec;
    let a = elements(m, k)?;
    let b = elements(k, n)?;
    let c = elements(m, n)?;
    if lhs != elements(a, if broadcast_a { 1 } else { batch })?
        || rhs != elements(b, if broadcast_b { 1 } else { batch })?
    {
        return Err("CUDA matmul shape mismatch".into());
    }
    let [m, k, n, batch] = [m, k, n, batch].map(i32::try_from);
    let (m, k, n) = (m.map_err(error)?, k.map_err(error)?, n.map_err(error)?);
    Ok(StridedBatchedConfig {
        gemm: GemmConfig {
            transa: if trans_b { CUBLAS_OP_T } else { CUBLAS_OP_N },
            transb: if trans_a { CUBLAS_OP_T } else { CUBLAS_OP_N },
            m: n,
            n: m,
            k,
            alpha: 1.,
            beta: 0.,
            lda: if trans_b { k } else { n },
            ldb: if trans_a { m } else { k },
            ldc: n,
        },
        batch_size: batch.map_err(error)?,
        stride_a: if broadcast_b { 0 } else { b as i64 },
        stride_b: if broadcast_a { 0 } else { a as i64 },
        stride_c: c as i64,
    })
}

pub(crate) struct Buffer {
    data: CudaSlice<f32>,
    // Zero-byte allocations are unsupported by some drivers. An empty tensor
    // has a single unused device float and a logical length of zero.
    len: usize,
}

impl Buffer {
    pub(crate) fn device_count() -> Result<usize, String> {
        Ok(adapters()?.len())
    }

    pub(crate) fn ordinal(&self) -> usize {
        self.data.ordinal()
    }

    fn ensure_local(&self, other: &Self) -> Result<(), String> {
        if self.ordinal() != other.ordinal() {
            return Err(format!(
                "cannot combine buffers from cuda:{} and cuda:{} without a transfer",
                self.ordinal(),
                other.ordinal()
            ));
        }
        Ok(())
    }

    #[cfg(feature = "nccl")]
    pub(crate) fn stream(ordinal: usize) -> Result<Arc<CudaStream>, String> {
        Ok(Runtime::get(ordinal)?.stream.clone())
    }

    #[cfg(feature = "nccl")]
    pub(crate) fn slice(&self) -> &CudaSlice<f32> {
        &self.data
    }

    #[cfg(feature = "nccl")]
    pub(crate) fn from_slice(data: CudaSlice<f32>) -> Result<Self, String> {
        let gpu = Runtime::get(data.ordinal())?;
        if !Arc::ptr_eq(data.stream(), &gpu.stream) {
            return Err("expected allocation from the selected CUDA adapter stream".into());
        }
        Ok(Self {
            len: data.len(),
            data,
        })
    }

    pub(crate) fn upload_on(ordinal: usize, data: &[f32]) -> Result<Self, String> {
        let gpu = Runtime::get(ordinal)?;
        let len = data.len();
        let data = if len == 0 {
            gpu.stream.alloc_zeros(1).map_err(error)?
        } else {
            gpu.stream.clone_htod(data).map_err(error)?
        };
        Ok(Self { data, len })
    }

    pub(crate) fn synchronize_on(ordinal: usize) -> Result<(), String> {
        Runtime::get(ordinal)?.stream.synchronize().map_err(error)
    }

    pub(crate) fn download(&self) -> Result<Vec<f32>, String> {
        if self.len == 0 {
            return Ok(vec![]);
        }
        let gpu = Runtime::get(self.ordinal())?;
        let values = gpu.stream.clone_dtoh(&self.data).map_err(error)?;
        gpu.stream.synchronize().map_err(error)?;
        Ok(values)
    }

    pub(crate) fn matmul(&self, rhs: &Self, spec: Gemm) -> Result<Self, String> {
        self.ensure_local(rhs)?;
        let cfg = layout(spec, self.len, rhs.len)?;
        let len = elements(elements(spec.m, spec.n)?, spec.batch)?;
        let gpu = Runtime::get(self.ordinal())?;
        if len == 0 || spec.k == 0 {
            let data = gpu.stream.alloc_zeros(len.max(1)).map_err(error)?;
            return Ok(Self { data, len });
        }

        // Small batches use one lane per output and a fixed FP32 reduction
        // order. Avoid the overhead and reassociation of a tiled BLAS kernel.
        let tiny_matrix = spec.m.max(spec.n).max(spec.k) <= 8;
        let short_vector = spec.m.min(spec.n) == 1 && spec.m.max(spec.n).max(spec.k) <= 32;
        if spec.batch > 1 && (tiny_matrix || short_vector) {
            let (m, k, n) = (spec.m as u32, spec.k as u32, spec.n as u32);
            let flags = u32::from(spec.trans_a)
                | (u32::from(spec.trans_b) << 1)
                | (u32::from(spec.broadcast_a) << 2)
                | (u32::from(spec.broadcast_b) << 3);
            let count = len as u64;
            // SAFETY: layout checked all input spans. The grid-stride loop
            // assigns exactly one writer to each of the count output floats.
            let mut data = unsafe { gpu.stream.alloc(len) }.map_err(error)?;
            let mut args = gpu.stream.launch_builder(&gpu.small_bmm);
            args.arg(&self.data)
                .arg(&rhs.data)
                .arg(&mut data)
                .arg(&count)
                .arg(&m)
                .arg(&k)
                .arg(&n)
                .arg(&flags);
            unsafe { args.launch(launch(len.div_ceil(THREADS))) }.map_err(error)?;
            return Ok(Self { data, len });
        }

        // SAFETY: layout checks both input lengths and every leading dimension.
        // Each batch covers m*n disjoint output elements, beta is zero, and
        // cuBLAS writes every element before subsequent work on this stream.
        let mut data = unsafe { gpu.stream.alloc(len) }.map_err(error)?;
        unsafe {
            if spec.batch == 1 {
                gpu.blas.gemm(cfg.gemm, &rhs.data, &self.data, &mut data)
            } else {
                gpu.blas
                    .gemm_strided_batched(cfg, &rhs.data, &self.data, &mut data)
            }
        }
        .map_err(error)?;
        Ok(Self { data, len })
    }

    fn packed(&self, gpu: &Runtime, bf16: bool) -> Result<CudaSlice<u16>, String> {
        let n = self.len as u64;
        let kind = u32::from(bf16);
        // SAFETY: the input is a nonempty local buffer with n f32 values.
        // The cast kernel initializes one u16 for every input element.
        let mut packed = unsafe { gpu.stream.alloc(self.len) }.map_err(error)?;
        let mut args = gpu.stream.launch_builder(&gpu.cast);
        args.arg(&self.data).arg(&mut packed).arg(&n).arg(&kind);
        unsafe { args.launch(launch(self.len.div_ceil(THREADS))) }.map_err(error)?;
        Ok(packed)
    }

    /// Round to f16 or bf16 and expand back to f32 in one device pass.
    pub(crate) fn quantize(&self, bf16: bool) -> Result<Self, String> {
        let len = self.len;
        if len == 0 {
            return Self::upload_on(self.ordinal(), &[]);
        }
        let gpu = Runtime::get(self.ordinal())?;
        let n = len as u64;
        let kind = u32::from(bf16);
        // SAFETY: the input and output each contain n f32 values. A separate
        // allocation preserves any forward snapshots of the original data.
        let mut data = unsafe { gpu.stream.alloc(len) }.map_err(error)?;
        let mut args = gpu.stream.launch_builder(&gpu.quantize);
        args.arg(&self.data).arg(&mut data).arg(&n).arg(&kind);
        unsafe { args.launch(launch(len.div_ceil(THREADS))) }.map_err(error)?;
        Ok(Self { data, len })
    }

    /// Use half-width inputs with f32 accumulation and f32 output. The cast
    /// buffers and cuBLAS work are ordered on this adapter's stream.
    pub(crate) fn matmul_cast(&self, rhs: &Self, spec: Gemm, bf16: bool) -> Result<Self, String> {
        use cublas::sys::{
            cublasComputeType_t::CUBLAS_COMPUTE_32F,
            cublasGemmAlgo_t,
            cudaDataType_t::{CUDA_R_16BF, CUDA_R_16F, CUDA_R_32F},
        };
        self.ensure_local(rhs)?;
        let cfg = layout(spec, self.len, rhs.len)?;
        let len = elements(elements(spec.m, spec.n)?, spec.batch)?;
        if len == 0 || spec.k == 0 {
            return self.matmul(rhs, spec);
        }
        let gpu = Runtime::get(self.ordinal())?;
        if bf16 && !gpu.supports_bf16 {
            return Err(format!(
                "cuda:{} requires compute capability 8.0 or newer for BF16 matmul",
                self.ordinal()
            ));
        }

        let left = rhs.packed(gpu, bf16)?;
        let right = self.packed(gpu, bf16)?;
        let dtype = if bf16 { CUDA_R_16BF } else { CUDA_R_16F };
        let g = cfg.gemm;
        // SAFETY: layout verified every access to both inputs. Packing keeps
        // their element counts. Each destination is written once with beta=0.
        let mut data = unsafe { gpu.stream.alloc::<f32>(len) }.map_err(error)?;
        {
            let (a, _read_a) = left.device_ptr(&gpu.stream);
            let (b, _read_b) = right.device_ptr(&gpu.stream);
            let (c, _write_c) = data.device_ptr_mut(&gpu.stream);
            let handle = *gpu.blas.handle();
            let alpha = std::ptr::from_ref(&g.alpha).cast();
            let beta = std::ptr::from_ref(&g.beta).cast();
            // SAFETY: the stream guards keep pointers live and order the
            // packed allocations' release after cuBLAS consumes them. The
            // handle uses the default host pointer mode for alpha and beta.
            unsafe {
                if cfg.batch_size == 1 {
                    cublas::result::gemm_ex(
                        handle,
                        g.transa,
                        g.transb,
                        g.m,
                        g.n,
                        g.k,
                        alpha,
                        a as *const _,
                        dtype,
                        g.lda,
                        b as *const _,
                        dtype,
                        g.ldb,
                        beta,
                        c as *mut _,
                        CUDA_R_32F,
                        g.ldc,
                        CUBLAS_COMPUTE_32F,
                        cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                    )
                } else {
                    cublas::result::gemm_strided_batched_ex(
                        handle,
                        g.transa,
                        g.transb,
                        g.m,
                        g.n,
                        g.k,
                        alpha,
                        a as *const _,
                        dtype,
                        g.lda,
                        cfg.stride_a,
                        b as *const _,
                        dtype,
                        g.ldb,
                        cfg.stride_b,
                        beta,
                        c as *mut _,
                        CUDA_R_32F,
                        g.ldc,
                        cfg.stride_c,
                        cfg.batch_size,
                        CUBLAS_COMPUTE_32F,
                        cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                    )
                }
            }
            .map_err(error)?;
        }
        Ok(Self { data, len })
    }

    pub(crate) fn map(&self, rhs: Option<&Self>, op: Op, scalar: f32) -> Result<Self, String> {
        let len = self.len;
        if let Some(other) = rhs {
            self.ensure_local(other)?;
        }
        if len == 0 {
            return Self::upload_on(self.ordinal(), &[]);
        }
        if rhs.is_some_and(|v| v.len == 0 || !len.is_multiple_of(v.len)) {
            return Err("CUDA map shape mismatch".into());
        }
        if matches!(op, Op::Expand) {
            let inner = scalar as usize;
            if inner == 0
                || scalar.fract() != 0.
                || rhs.is_none_or(|y| !y.len.is_multiple_of(inner))
            {
                return Err("CUDA expand inner stride mismatch".into());
            }
        }
        let gpu = Runtime::get(self.ordinal())?;
        let op = op as u32;
        let (n, yn) = (len as u64, rhs.map_or(0, |v| v.len as u64));
        // SAFETY: n and yn describe the device buffers. For scalar operations
        // yn=0 disables reads from y. Each output has a single writer.
        let mut data = unsafe { gpu.stream.alloc(len) }.map_err(error)?;
        let mut args = gpu.stream.launch_builder(&gpu.map);
        args.arg(&self.data)
            .arg(&rhs.unwrap_or(self).data)
            .arg(&mut data)
            .arg(&n)
            .arg(&yn)
            .arg(&op)
            .arg(&scalar);
        unsafe { args.launch(launch(len.div_ceil(THREADS))) }.map_err(error)?;
        Ok(Self { data, len })
    }

    pub(crate) fn sum(&self, outer: usize, width: usize, inner: usize) -> Result<Self, String> {
        let rows = elements(outer, inner)?;
        if elements(rows, width)? != self.len {
            return Err("CUDA reduction shape mismatch".into());
        }
        let gpu = Runtime::get(self.ordinal())?;
        if self.len == 0 {
            let data = gpu.stream.alloc_zeros(rows.max(1)).map_err(error)?;
            return Ok(Self { data, len: rows });
        }
        let strided = width < 64 || (inner > 1 && rows >= THREADS);
        let splits = if rows < 64 {
            width.div_ceil(2048).min(1024)
        } else {
            1
        };
        let len = elements(rows, splits)?;
        let (kernel, blocks) = if strided {
            (&gpu.sum_strided, len.div_ceil(THREADS))
        } else {
            (&gpu.sum_blocks, len)
        };
        let dims = [len as u64, width as u64, inner as u64, splits as u64];
        // SAFETY: rows*width equals the input length. Each output is written
        // once by one thread (strided) or the first lane of a block (split).
        let mut data = unsafe { gpu.stream.alloc(len) }.map_err(error)?;
        let mut args = gpu.stream.launch_builder(kernel);
        args.arg(&self.data)
            .arg(&mut data)
            .arg(&dims[0])
            .arg(&dims[1])
            .arg(&dims[2]);
        if !strided {
            args.arg(&dims[3]);
        }
        unsafe { args.launch(launch(blocks)) }.map_err(error)?;
        let partials = Self { data, len };
        if splits == 1 {
            Ok(partials)
        } else {
            partials.sum(rows, splits, 1)
        }
    }

    /// Fuse weight decay, both moments, bias correction and the parameter update.
    /// Always write fresh buffers so saved forward inputs keep their old values.
    pub(crate) fn adam(
        &self,
        grad: &Self,
        first: &Self,
        second: &Self,
        params: [f32; 8],
    ) -> Result<(Self, Self, Self), String> {
        let len = self.len;
        for input in [grad, first, second] {
            self.ensure_local(input)?;
        }
        if [grad, first, second].iter().any(|b| b.len != len) {
            return Err("CUDA Adam buffer length mismatch".into());
        }
        if len == 0 {
            return Ok((
                Self::upload_on(self.ordinal(), &[])?,
                Self::upload_on(self.ordinal(), &[])?,
                Self::upload_on(self.ordinal(), &[])?,
            ));
        }

        let gpu = Runtime::get(self.ordinal())?;
        let n = len as u64;
        // SAFETY: all four inputs contain n f32 elements. Every thread owns a
        // disjoint set of indices and initializes all three outputs at each.
        let mut weights = unsafe { gpu.stream.alloc(len) }.map_err(error)?;
        let mut m = unsafe { gpu.stream.alloc(len) }.map_err(error)?;
        let mut v = unsafe { gpu.stream.alloc(len) }.map_err(error)?;
        let mut args = gpu.stream.launch_builder(&gpu.adam);
        args.arg(&self.data)
            .arg(&grad.data)
            .arg(&first.data)
            .arg(&second.data)
            .arg(&mut weights)
            .arg(&mut m)
            .arg(&mut v)
            .arg(&n);
        for value in &params {
            args.arg(value);
        }
        unsafe { args.launch(launch(len.div_ceil(THREADS))) }.map_err(error)?;
        Ok((
            Self { data: weights, len },
            Self { data: m, len },
            Self { data: v, len },
        ))
    }

    pub(crate) fn softmax(&self, width: usize, log: bool) -> Result<Self, String> {
        self.softmax_rows(None, width, log)
    }

    pub(crate) fn softmax_backward(
        &self,
        upstream: &Self,
        width: usize,
        log: bool,
    ) -> Result<Self, String> {
        self.softmax_rows(Some(upstream), width, log)
    }

    fn softmax_rows(
        &self,
        upstream: Option<&Self>,
        width: usize,
        log: bool,
    ) -> Result<Self, String> {
        let len = self.len;
        if let Some(other) = upstream {
            self.ensure_local(other)?;
        }
        if upstream.is_some_and(|dy| dy.len != len) {
            return Err("CUDA softmax gradient shape mismatch".into());
        }
        if len == 0 {
            return Self::upload_on(self.ordinal(), &[]);
        }
        if width == 0 || !len.is_multiple_of(width) {
            return Err("CUDA softmax row width mismatch".into());
        }
        let gpu = Runtime::get(self.ordinal())?;
        let rows = len / width;
        let dims = [rows as u64, width as u64];
        let flags = [u32::from(log), u32::from(upstream.is_some())];
        // SAFETY: the checked input and optional gradient lengths are rows*width.
        // Each block writes one full row of the new output at a time.
        let mut data = unsafe { gpu.stream.alloc(len) }.map_err(error)?;
        let mut args = gpu.stream.launch_builder(&gpu.softmax);
        args.arg(&self.data)
            .arg(&upstream.unwrap_or(self).data)
            .arg(&mut data)
            .arg(&dims[0])
            .arg(&dims[1])
            .arg(&flags[0])
            .arg(&flags[1]);
        unsafe { args.launch(launch(rows)) }.map_err(error)?;
        Ok(Self { data, len })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires an NVIDIA GPU with cuBLAS and NVRTC"]
    fn adapter_isolation_and_cast_products() -> Result<(), String> {
        let devices = Buffer::device_count()?;
        assert!(devices > 0);
        assert!(Buffer::upload_on(devices, &[]).is_err());
        assert!(Buffer::synchronize_on(devices).is_err());
        let a = [
            300.0, 2.1, -3.4, 1.0006, 0.1, -0.25, -1.25, 1.1, 2.125, 1.0, 2.0, 3.0,
        ];
        let b = [300.0, 0.0, 0.0, -0.02, 0.55, 1.01];
        let first = Buffer::upload_on(0, &b)?;
        for ordinal in 0..devices {
            let rhs = Buffer::upload_on(ordinal, &b)?;
            assert_eq!(rhs.ordinal(), ordinal);
            assert_eq!(first.download()?, b);
            if ordinal != 0 {
                assert!(rhs.map(Some(&first), Op::Add, 0.0).is_err());
            }
            for batch in [1, 2] {
                let spec = Gemm {
                    m: 2,
                    k: 3,
                    n: 2,
                    batch,
                    trans_a: false,
                    trans_b: true,
                    broadcast_a: false,
                    broadcast_b: batch > 1,
                };
                let values = &a[..batch * 6];
                let lhs = Buffer::upload_on(ordinal, values)?;
                if ordinal != 0 {
                    assert!(lhs.matmul_cast(&first, spec, false).is_err());
                }
                for bf16 in [false, true] {
                    let round = |x| {
                        if bf16 {
                            half::bf16::from_f32(x).to_f32()
                        } else {
                            half::f16::from_f32(x).to_f32()
                        }
                    };
                    let rounded: Vec<_> = values.iter().copied().map(round).collect();
                    assert_eq!(lhs.quantize(bf16)?.download()?, rounded);
                    if bf16 && !Runtime::get(ordinal)?.supports_bf16 {
                        assert!(lhs.matmul_cast(&rhs, spec, bf16).is_err());
                        continue;
                    }
                    let product = lhs.matmul_cast(&rhs, spec, bf16)?;
                    assert_eq!(product.ordinal(), ordinal);
                    let result = product.download()?;
                    assert_eq!(result.len(), batch * 4);
                    assert_eq!(result[0], 90_000.0); // outside the f16 range
                    for (i, &actual) in result.iter().enumerate() {
                        let expected: f32 = (0..3)
                            .map(|j| rounded[(i / 2) * 3 + j] * round(b[(i % 2) * 3 + j]))
                            .sum();
                        assert!((actual - expected).abs() < 1e-5 * expected.abs().max(1.0));
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires NVIDIA's NVRTC shared library, no GPU or driver needed"]
    fn nvrtc_compiles_all_kernels() {
        for arch in ["compute_70", "compute_80"] {
            let options = nvrtc::CompileOptions {
                arch: Some(arch),
                ..Default::default()
            };
            let ptx = nvrtc::compile_ptx_with_opts(KERNELS, options)
                .expect("CUDA kernel compilation failed")
                .to_src();
            for name in [
                "small_bmm",
                "map_values",
                "sum_strided",
                "sum_blocks",
                "softmax_rows",
                "adam_step",
                "cast_inputs",
                "quantize_values",
            ] {
                assert!(
                    ptx.contains(&format!(".entry {name}(")),
                    "missing PTX entry {name} for {arch}"
                );
            }
        }
    }

    // Exercise the BLAS address arithmetic in CUDA-enabled CI even without a GPU.
    #[test]
    fn row_major_offsets_match_cublas_with_transposes_and_broadcasts() {
        let offset = |r, c, stride, op| {
            if op == CUBLAS_OP_N {
                r + c * stride
            } else {
                c + r * stride
            }
        };
        for mask in 0..16 {
            let spec = Gemm {
                m: 2,
                k: 3,
                n: 5,
                batch: 4,
                trans_a: mask & 1 != 0,
                trans_b: mask & 2 != 0,
                broadcast_a: mask & 4 != 0,
                broadcast_b: mask & 8 != 0,
            };
            let a = if spec.broadcast_a { 6 } else { 24 };
            let b = if spec.broadcast_b { 15 } else { 60 };
            assert!(layout(spec, a - 1, b).is_err());
            assert!(layout(spec, a, b - 1).is_err());
            let cfg = layout(spec, a, b).unwrap();
            let g = cfg.gemm;
            assert_eq!((g.m, g.n, g.k, cfg.batch_size), (5, 2, 3, 4));
            assert_eq!((g.ldc, cfg.stride_c), (5, 10));
            for batch in 0..4 {
                let lhs = if spec.broadcast_a { 0 } else { batch * 6 };
                let rhs = if spec.broadcast_b { 0 } else { batch * 15 };
                for j in 0..3 {
                    for i in 0..2 {
                        let expected = lhs + if spec.trans_a { j * 2 + i } else { i * 3 + j };
                        let actual = batch * cfg.stride_b as i32 + offset(j, i, g.ldb, g.transb);
                        assert_eq!(actual, expected);
                    }
                    for c in 0..5 {
                        let expected = rhs + if spec.trans_b { c * 3 + j } else { j * 5 + c };
                        let actual = batch * cfg.stride_a as i32 + offset(c, j, g.lda, g.transa);
                        assert_eq!(actual, expected);
                    }
                }
            }
        }
    }
}
