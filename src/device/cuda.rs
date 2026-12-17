//! CUDA device 0, one shared stream, immutable resident buffers. cuBLAS operates
//! directly on row-major data via the identity (AB)ᵀ = BᵀAᵀ.
use super::{Gemm, Op};
use cudarc::{
    cublas::{
        self, sys::cublasOperation_t::*, CudaBlas, Gemm as _, GemmConfig, StridedBatchedConfig,
    },
    driver::{self, CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg},
    nvrtc,
};
use std::sync::{Arc, OnceLock};

const KERNELS: &str = include_str!("cuda_kernels.cu");

struct Runtime {
    stream: Arc<CudaStream>,
    blas: CudaBlas,
    map: CudaFunction,
    sum_strided: CudaFunction,
    sum_blocks: CudaFunction,
    softmax: CudaFunction,
    adam: CudaFunction,
}

fn error(e: impl std::fmt::Debug) -> String {
    format!("CUDA error {e:?}")
}

impl Runtime {
    fn new() -> Result<Self, String> {
        // cudarc's lazy symbol loader panics on missing libraries. Probe first
        // so feature-enabled binaries can still run on CPU-only machines.
        // SAFETY: these probes load the standard NVIDIA libraries by name.
        unsafe {
            if !driver::sys::is_culib_present() {
                return Err("CUDA driver unavailable".into());
            }
            if !cublas::sys::is_culib_present() {
                return Err("CUDA requires the cuBLAS shared library".into());
            }
            if !nvrtc::sys::is_culib_present() {
                return Err("CUDA requires the NVRTC shared library".into());
            }
        }
        let ctx = CudaContext::new(0).map_err(error)?;
        let stream = ctx.default_stream();
        let ptx = nvrtc::compile_ptx(KERNELS).map_err(error)?;
        let module = ctx.load_module(ptx).map_err(error)?;
        Ok(Self {
            map: module.load_function("map_values").map_err(error)?,
            sum_strided: module.load_function("sum_strided").map_err(error)?,
            sum_blocks: module.load_function("sum_blocks").map_err(error)?,
            softmax: module.load_function("softmax_rows").map_err(error)?,
            adam: module.load_function("adam_step").map_err(error)?,
            blas: CudaBlas::new(stream.clone()).map_err(error)?,
            stream,
        })
    }

    fn get() -> Result<&'static Self, String> {
        static CUDA: OnceLock<Result<Runtime, String>> = OnceLock::new();
        CUDA.get_or_init(Self::new).as_ref().map_err(Clone::clone)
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
    pub(crate) fn upload(data: &[f32]) -> Result<Self, String> {
        let gpu = Runtime::get()?;
        let len = data.len();
        let data = if len == 0 {
            gpu.stream.alloc_zeros(1).map_err(error)?
        } else {
            gpu.stream.clone_htod(data).map_err(error)?
        };
        Ok(Self { data, len })
    }

    pub(crate) fn synchronize() -> Result<(), String> {
        Runtime::get()?.stream.synchronize().map_err(error)
    }

    pub(crate) fn download(&self) -> Result<Vec<f32>, String> {
        if self.len == 0 {
            return Ok(vec![]);
        }
        let values = Runtime::get()?
            .stream
            .clone_dtoh(&self.data)
            .map_err(error)?;
        Self::synchronize()?;
        Ok(values)
    }

    pub(crate) fn matmul(&self, rhs: &Self, spec: Gemm) -> Result<Self, String> {
        let cfg = layout(spec, self.len, rhs.len)?;
        let len = elements(elements(spec.m, spec.n)?, spec.batch)?;
        let gpu = Runtime::get()?;
        if len == 0 || spec.k == 0 {
            let data = gpu.stream.alloc_zeros(len.max(1)).map_err(error)?;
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

    pub(crate) fn map(&self, rhs: Option<&Self>, op: Op, scalar: f32) -> Result<Self, String> {
        let len = self.len;
        if len == 0 {
            return Self::upload(&[]);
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
        let gpu = Runtime::get()?;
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
        let gpu = Runtime::get()?;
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
        if [grad, first, second].iter().any(|b| b.len != len) {
            return Err("CUDA Adam buffer length mismatch".into());
        }
        if len == 0 {
            return Ok((Self::upload(&[])?, Self::upload(&[])?, Self::upload(&[])?));
        }

        let gpu = Runtime::get()?;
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
        if upstream.is_some_and(|dy| dy.len != len) {
            return Err("CUDA softmax gradient shape mismatch".into());
        }
        if len == 0 {
            return Self::upload(&[]);
        }
        if width == 0 || !len.is_multiple_of(width) {
            return Err("CUDA softmax row width mismatch".into());
        }
        let gpu = Runtime::get()?;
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
    #[ignore = "requires NVIDIA's NVRTC shared library, no GPU or driver needed"]
    fn nvrtc_compiles_all_kernels() {
        let options = nvrtc::CompileOptions {
            arch: Some("compute_80"),
            ..Default::default()
        };
        let ptx = nvrtc::compile_ptx_with_opts(KERNELS, options)
            .expect("CUDA kernel compilation failed")
            .to_src();
        for name in [
            "map_values",
            "sum_strided",
            "sum_blocks",
            "softmax_rows",
            "adam_step",
        ] {
            assert!(
                ptx.contains(&format!(".entry {name}(")),
                "missing PTX entry {name}"
            );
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
