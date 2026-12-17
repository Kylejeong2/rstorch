//! Shared Metal buffers on the system's default GPU. All encoders retain their
//! resources and commit to a single ordered queue. Reads wait for completion.
use super::{Gemm, Op};
use objc2::{
    rc::{autoreleasepool, Retained},
    runtime::ProtocolObject,
    AnyThread,
};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary, MTLResourceOptions, MTLSize,
};
use objc2_metal_performance_shaders::{
    MPSDataType, MPSMatrix, MPSMatrixDescriptor, MPSMatrixMultiplication, MPSSupportsMTLDevice,
};
use std::{
    collections::VecDeque,
    ptr::NonNull,
    sync::{Mutex, OnceLock},
};

type Metal<T> = Retained<ProtocolObject<T>>;
type Command = Metal<dyn MTLCommandBuffer>;
type Pipeline = Metal<dyn MTLComputePipelineState>;

const THREADS: usize = 256;
const TILE: usize = 2048;

struct Queued(Command);
// SAFETY: The queue mutex serializes all encoding, submission, status queries
// and waits. No encoder escapes its critical section or runs after commit.
unsafe impl Send for Queued {}

#[derive(Default)]
struct QueueState {
    encoding: Option<Queued>,
    operations: usize,
    elements: usize,
    pending: VecDeque<Queued>,
}

impl QueueState {
    fn flush(&mut self) -> Result<(), String> {
        if self.encoding.is_none() {
            return Ok(());
        }
        while self.pending.len() >= 4
            || self
                .pending
                .front()
                .is_some_and(|c| c.0.status() == MTLCommandBufferStatus::Completed)
        {
            self.finish_one()?;
        }
        let command = self.encoding.take().unwrap();
        command.0.commit();
        self.pending.push_back(command);
        self.operations = 0;
        self.elements = 0;
        Ok(())
    }

    fn finish_one(&mut self) -> Result<(), String> {
        let command = &self.pending.front().unwrap().0;
        command.waitUntilCompleted();
        if command.status() != MTLCommandBufferStatus::Completed {
            return Err(format!("Metal execution failed: {:?}", command.error()));
        }
        self.pending.pop_front();
        Ok(())
    }
}

struct Context {
    device: Metal<dyn MTLDevice>,
    queue: Metal<dyn MTLCommandQueue>,
    state: Mutex<QueueState>,
    pointwise: Pipeline,
    adam_step: Pipeline,
    short_sum: Pipeline,
    tile_sum: Pipeline,
    softmax_rows: Pipeline,
}

fn context() -> Result<&'static Context, String> {
    static INSTANCE: OnceLock<Result<Context, String>> = OnceLock::new();
    INSTANCE
        .get_or_init(|| autoreleasepool(|_| Context::new()))
        .as_ref()
        .map_err(Clone::clone)
}

impl Context {
    fn new() -> Result<Self, String> {
        let device = MTLCreateSystemDefaultDevice().ok_or("no Metal GPU available")?;
        // SAFETY: The system device is live and retained.
        if !unsafe { MPSSupportsMTLDevice(Some(&device)) } {
            return Err("Metal Performance Shaders are unavailable on this GPU".into());
        }
        let queue = device
            .newCommandQueue()
            .ok_or("cannot create Metal command queue")?;
        let options = MTLCompileOptions::new();
        // macOS versions prior to 15 do not have the newer mathMode selector.
        #[allow(deprecated)]
        options.setFastMathEnabled(false);
        let library = device
            .newLibraryWithSource_options_error(
                &NSString::from_str(include_str!("kernels.metal")),
                Some(&options),
            )
            .map_err(|e| format!("Metal shader compilation failed: {e}"))?;
        let compile = |name: &str| {
            let function = library
                .newFunctionWithName(&NSString::from_str(name))
                .ok_or_else(|| format!("missing Metal kernel {name}"))?;
            let pipeline = device
                .newComputePipelineStateWithFunction_error(&function)
                .map_err(|e| format!("Metal pipeline {name}: {e}"))?;
            if pipeline.maxTotalThreadsPerThreadgroup() < THREADS {
                return Err(format!(
                    "Metal kernel {name} requires {THREADS} threads per group"
                ));
            }
            Ok(pipeline)
        };
        Ok(Self {
            pointwise: compile("pointwise")?,
            adam_step: compile("adam_step")?,
            short_sum: compile("short_sum")?,
            tile_sum: compile("tile_sum")?,
            softmax_rows: compile("softmax_rows")?,
            state: Mutex::default(),
            device,
            queue,
        })
    }

    // Group dependent kernels into one command buffer. A host read, an
    // explicit sync, or a bounded amount of queued work triggers submission.
    fn encode(
        &self,
        elements: usize,
        f: impl FnOnce(&Command) -> Result<(), String>,
    ) -> Result<(), String> {
        let mut state = self.state.lock().map_err(|e| e.to_string())?;
        if state.encoding.is_none() {
            let command = self
                .queue
                .commandBuffer()
                .ok_or("cannot create Metal command buffer")?;
            state.encoding = Some(Queued(command));
        }
        f(&state.encoding.as_ref().unwrap().0)?;
        state.operations += 1;
        state.elements = state.elements.saturating_add(elements);
        if state.operations >= 32 || state.elements >= 4 * 1024 * 1024 {
            state.flush()?;
        }
        Ok(())
    }

    fn dispatch<const N: usize, const P: usize>(
        &self,
        pipeline: &Pipeline,
        args: [&Buffer; N],
        params: [u32; P],
        groups: usize,
        threads: usize,
    ) -> Result<(), String> {
        self.encode(args[2].len, |command| {
            let encoder = command
                .computeCommandEncoder()
                .ok_or("cannot create Metal compute encoder")?;
            encoder.setComputePipelineState(pipeline);
            // SAFETY: The private callers validate all buffer lengths against the
            // kernel dimensions. Each slot is a retained f32 buffer with offset 0.
            // Metal copies the u32 constants before this call returns.
            unsafe {
                for (i, buffer) in args.iter().enumerate() {
                    encoder.setBuffer_offset_atIndex(Some(&buffer.storage), 0, i);
                }
                encoder.setBytes_length_atIndex(
                    NonNull::from(&params).cast(),
                    size_of_val(&params),
                    N,
                );
            }
            let grid = |width| MTLSize {
                width,
                height: 1,
                depth: 1,
            };
            encoder.dispatchThreadgroups_threadsPerThreadgroup(grid(groups), grid(threads));
            encoder.endEncoding();
            Ok(())
        })
    }
}

pub(crate) struct Buffer {
    storage: Metal<dyn MTLBuffer>,
    len: usize,
}

// SAFETY: Only a fresh allocation can be a write destination. Published buffers
// are immutable and retained across threads. GPU writes complete before host
// reads, and subsequent GPU reads are ordered by the same tracked queue.
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

fn product(dims: &[usize]) -> Result<usize, String> {
    dims.iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .ok_or_else(|| "Metal dimension overflow".into())
}

impl Buffer {
    fn allocate(len: usize) -> Result<Self, String> {
        let gpu = &context()?.device;
        // The kernels use 32-bit indices with room for rounding up a final tile.
        if len > i32::MAX as usize || len * size_of::<f32>() > gpu.maxBufferLength() {
            return Err("Metal buffer exceeds device or index limits".into());
        }
        let storage = gpu
            .newBufferWithLength_options(
                len.max(1) * size_of::<f32>(),
                MTLResourceOptions::StorageModeShared,
            )
            .ok_or_else(|| format!("Metal allocation failed for {len} elements"))?;
        Ok(Self { storage, len })
    }

    pub(crate) fn upload(data: &[f32]) -> Result<Self, String> {
        let buffer = Self::allocate(data.len())?;
        // SAFETY: Fresh shared allocation, sized for this entire slice, not yet
        // visible to any encoder. Metal's base address is aligned for f32.
        unsafe {
            buffer
                .storage
                .contents()
                .cast::<f32>()
                .as_ptr()
                .copy_from_nonoverlapping(data.as_ptr(), data.len());
        }
        Ok(buffer)
    }

    pub(crate) fn synchronize() -> Result<(), String> {
        let mut state = context()?.state.lock().map_err(|e| e.to_string())?;
        state.flush()?;
        while !state.pending.is_empty() {
            state.finish_one()?;
        }
        Ok(())
    }

    pub(crate) fn download(&self) -> Result<Vec<f32>, String> {
        Self::synchronize()?;
        // SAFETY: Storage is shared, ordered, and never mutated after its
        // initialization finishes. The borrowed slice is copied immediately.
        Ok(unsafe {
            std::slice::from_raw_parts(self.storage.contents().cast::<f32>().as_ptr(), self.len)
        }
        .to_vec())
    }

    pub(crate) fn adam(
        &self,
        grad: &Self,
        first: &Self,
        second: &Self,
        params: [f32; 8],
    ) -> Result<(Self, Self, Self), String> {
        if [grad, first, second].iter().any(|b| b.len != self.len) {
            return Err("incompatible Adam buffer lengths".into());
        }
        let weights = Self::allocate(self.len)?;
        let m = Self::allocate(self.len)?;
        let v = Self::allocate(self.len)?;
        if self.len > 0 {
            let mut values = [0u32; 9];
            values[0] = self.len as u32;
            values[1..].copy_from_slice(&params.map(f32::to_bits));
            let ctx = context()?;
            autoreleasepool(|_| {
                ctx.dispatch(
                    &ctx.adam_step,
                    [self, grad, first, second, &weights, &m, &v],
                    values,
                    self.len.div_ceil(THREADS),
                    THREADS,
                )
            })?;
        }
        Ok((weights, m, v))
    }

    pub(crate) fn map(&self, rhs: Option<&Self>, op: Op, scalar: f32) -> Result<Self, String> {
        if self.len == 0 {
            return Self::upload(&[]);
        }
        if rhs.is_some_and(|r| r.len == 0 || !self.len.is_multiple_of(r.len)) {
            return Err("invalid Metal pointwise broadcast".into());
        }
        let output = Self::allocate(self.len)?;
        let ctx = context()?;
        let value = if matches!(op, Op::Expand) {
            let inner = scalar as usize;
            if inner == 0
                || scalar.fract() != 0.0
                || !rhs.is_some_and(|r| r.len.is_multiple_of(inner))
            {
                return Err("invalid Metal expansion stride".into());
            }
            inner as u32
        } else {
            scalar.to_bits()
        };
        let params = [
            self.len as u32,
            rhs.map_or(0, |r| r.len as u32),
            op as u32,
            value,
        ];
        autoreleasepool(|_| {
            ctx.dispatch(
                &ctx.pointwise,
                [self, rhs.unwrap_or(self), &output],
                params,
                self.len.div_ceil(THREADS),
                THREADS,
            )
        })?;
        Ok(output)
    }

    pub(crate) fn sum(&self, outer: usize, width: usize, inner: usize) -> Result<Self, String> {
        if product(&[outer, width, inner])? != self.len {
            return Err("invalid Metal reduction dimensions".into());
        }
        if self.len == 0 {
            return Self::allocate(product(&[outer, inner])?);
        }
        let ctx = context()?;
        let tiled = width > 64 && (inner < 32 || width > 2048);
        let tiles = if tiled { width.div_ceil(TILE) } else { 1 };
        let n = outer * tiles * inner;
        let output = Self::allocate(n)?;
        let (pipeline, groups) = if tiled {
            (&ctx.tile_sum, n)
        } else {
            (&ctx.short_sum, n.div_ceil(THREADS))
        };
        let params = [n as u32, width as u32, inner as u32, tiles as u32];
        autoreleasepool(|_| {
            ctx.dispatch(pipeline, [self, self, &output], params, groups, THREADS)
        })?;
        if tiles > 1 {
            output.sum(outer, tiles, inner)
        } else {
            Ok(output)
        }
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
        if upstream.is_some_and(|g| g.len != self.len) || !self.len.is_multiple_of(width) {
            return Err("invalid Metal softmax dimensions".into());
        }
        if self.len == 0 {
            return Self::upload(&[]);
        }
        let ctx = context()?;
        let output = Self::allocate(self.len)?;
        let params = [width as u32, log as u32, upstream.is_some() as u32, 0];
        let threads = width.next_power_of_two().clamp(32, THREADS);
        autoreleasepool(|_| {
            ctx.dispatch(
                &ctx.softmax_rows,
                [self, upstream.unwrap_or(self), &output],
                params,
                self.len / width,
                threads,
            )
        })?;
        Ok(output)
    }

    fn matrix(&self, rows: usize, cols: usize, count: usize, offset: usize) -> Retained<MPSMatrix> {
        // SAFETY: matmul validates each operand's element count before encoding.
        // Both strides are contiguous and offset is a whole number of matrices.
        unsafe {
            let stride = cols * size_of::<f32>();
            let desc = MPSMatrixDescriptor::matrixDescriptorWithRows_columns_matrices_rowBytes_matrixBytes_dataType(
                rows, cols, count, stride, rows * stride, MPSDataType::Float32,
            );
            MPSMatrix::initWithBuffer_offset_descriptor(
                MPSMatrix::alloc(),
                &self.storage,
                offset * rows * stride,
                &desc,
            )
        }
    }

    pub(crate) fn matmul(&self, rhs: &Self, spec: Gemm) -> Result<Self, String> {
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
        if self.len != product(&[m, k, if broadcast_a { 1 } else { batch }])?
            || rhs.len != product(&[k, n, if broadcast_b { 1 } else { batch }])?
        {
            return Err("invalid Metal product dimensions".into());
        }
        let output = Self::allocate(product(&[batch, m, n])?)?;
        if output.len == 0 || k == 0 {
            return Ok(output);
        }
        let ctx = context()?;
        autoreleasepool(|_| {
            ctx.encode(output.len,|command| {
            let count = if broadcast_a || broadcast_b { 1 } else { batch };
            let (ar, ac) = if trans_a { (k, m) } else { (m, k) };
            let (br, bc) = if trans_b { (n, k) } else { (k, n) };
            // SAFETY: All matrices on this device have the exact checked product
            // extents above, a disjoint result and a matching batch range.
            unsafe {
                let kernel = MPSMatrixMultiplication::initWithDevice_transposeLeft_transposeRight_resultRows_resultColumns_interiorColumns_alpha_beta(
                    MPSMatrixMultiplication::alloc(), &ctx.device, trans_a, trans_b, m, n, k, 1., 0.,
                );
                kernel.setBatchSize(count);
                for i in 0..batch / count {
                    let left = self.matrix(ar, ac, count, if broadcast_a { 0 } else { i });
                    let right = rhs.matrix(br, bc, count, if broadcast_b { 0 } else { i });
                    let result = output.matrix(m, n, count, i);
                    kernel.encodeToCommandBuffer_leftMatrix_rightMatrix_resultMatrix(
                        command, &left, &right, &result,
                    );
                }
            }
            Ok(())
            })
        })?;
        Ok(output)
    }
}
