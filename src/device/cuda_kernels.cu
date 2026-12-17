// Compiled once by NVRTC. Launches use 256 threads (eight full warps).
using index_t = unsigned long long;

extern "C" __global__ void map_values(
    const float *x, const float *y, float *out, index_t n, index_t yn,
    unsigned op, float scalar) {
    const index_t start = index_t(blockIdx.x) * blockDim.x + threadIdx.x;
    for (index_t i = start; i < n; i += index_t(gridDim.x) * blockDim.x) {
        if (op == 15) {
            const index_t inner = index_t(scalar);
            const index_t span = yn ? (n / yn) * inner : 0;
            out[i] = span ? y[(i / span) * inner + i % inner] : 0.f;
            continue;
        }
        const float a = x[i], b = yn == 0 ? scalar : y[yn == n ? i : i % yn];
        // Discriminants of device::Op.
        switch (op) {
            case 0: out[i] = a + b; break;
            case 1: out[i] = a - b; break;
            case 2: out[i] = a * b; break;
            case 3: out[i] = a / b; break;
            case 4: out[i] = a < 0.f ? 0.f : a; break;
            case 5: out[i] = 1.f / (1.f + expf(-a)); break;
            case 6: out[i] = tanhf(a); break;
            case 7: out[i] = expf(a); break;
            case 8: out[i] = logf(a); break;
            case 9: out[i] = sqrtf(a); break;
            case 10: out[i] = a <= 0.f ? 0.f : b; break;
            case 11: out[i] = fabsf(a); break;
            case 12: out[i] = sinf(a); break;
            case 13: out[i] = cosf(a); break;
            case 14: out[i] = fmaxf(a, b); break;
            case 16: out[i] = a > 0.f ? 1.f : (a < 0.f ? -1.f : 0.f); break;
            case 17: out[i] = b / a; break;
            case 18:
            case 19: {
                const float s = 1.f / (1.f + expf(-a));
                out[i] = op == 18 ? a * s : b * s * (1.f + a * (1.f - s));
                break;
            }
            case 20:
            case 21: {
                const float cdf = 0.5f * erfcf(-0.70710678f * a);
                out[i] = op == 20 ? a * cdf : b * (cdf + a * 0.39894228f * expf(-0.5f * a * a));
                break;
            }
        }
    }
}

template<bool Max>
__device__ float warp_reduce(float value) {
    #pragma unroll
    for (int delta = 16; delta; delta >>= 1) {
        float y = __shfl_down_sync(0xffffffff, value, delta);
        value = Max ? fmaxf(value, y) : value + y;
    }
    return value;
}

// Every thread receives the result, including when the row is shorter than a warp.
template<bool Max>
__device__ float block_reduce(float value) {
    __shared__ float partial[8];
    const int lane = threadIdx.x % 32;
    value = warp_reduce<Max>(value);
    if (lane == 0) partial[threadIdx.x / 32] = value;
    __syncthreads();
    value = lane < 8 ? partial[lane] : (Max ? partial[0] : 0.f);
    __syncthreads();
    return __shfl_sync(0xffffffff, warp_reduce<Max>(value), 0);
}

// One thread per output keeps reads coalesced when reducing a strided axis.
extern "C" __global__ void sum_strided(
    const float *x, float *out, index_t rows, index_t width, index_t inner) {
    const index_t start = index_t(blockIdx.x) * blockDim.x + threadIdx.x;
    for (index_t row = start; row < rows; row += index_t(gridDim.x) * blockDim.x) {
        const index_t base = row / inner * width * inner + row % inner;
        float s = 0.f;
        for (index_t j = 0; j < width; ++j) s += x[base + j * inner];
        out[row] = s;
    }
}

// Wide reductions can split one row over several blocks. Each block produces
// one partial sum, so the final reduction needs no floating-point atomics.
extern "C" __global__ void sum_blocks(
    const float *x, float *out, index_t outputs, index_t width,
    index_t inner, index_t splits) {
    for (index_t i = blockIdx.x; i < outputs; i += gridDim.x) {
        const index_t row = i / splits;
        const index_t base = row / inner * width * inner + row % inner;
        const index_t start = i % splits * blockDim.x + threadIdx.x;
        float s = 0.f;
        for (index_t j = start; j < width; j += splits * blockDim.x) s += x[base + j * inner];
        s = block_reduce<false>(s);
        if (threadIdx.x == 0) out[i] = s;
    }
}

extern "C" __global__ void softmax_rows(
    const float *x, const float *dy, float *out, index_t rows, index_t width,
    unsigned logarithmic, unsigned backward) {
    for (index_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const index_t start = row * width, end = start + width;
        const index_t first = start + threadIdx.x;
        float s = 0.f;
        if (backward) {
            for (index_t i = first; i < end; i += blockDim.x)
                s += logarithmic ? dy[i] : dy[i] * x[i];
            s = block_reduce<false>(s);
            for (index_t i = first; i < end; i += blockDim.x)
                out[i] = logarithmic ? dy[i] - expf(x[i]) * s : x[i] * (dy[i] - s);
        } else {
            float m = x[start];
            for (index_t i = first; i < end; i += blockDim.x) m = fmaxf(m, x[i]);
            m = block_reduce<true>(m);
            for (index_t i = first; i < end; i += blockDim.x) s += expf(x[i] - m);
            s = block_reduce<false>(s);
            const float scale = logarithmic ? logf(s) : 1.f / s;
            for (index_t i = first; i < end; i += blockDim.x)
                out[i] = logarithmic ? (x[i] - m) - scale : expf(x[i] - m) * scale;
        }
    }
}

// Adam uses decay_factor=1. AdamW uses coupled_decay=0.
extern "C" __global__ void adam_step(
    const float *weights, const float *grad, const float *first, const float *second,
    float *next_weights, float *next_first, float *next_second, index_t n,
    float decay_factor, float coupled_decay, float one_minus_beta1, float beta2,
    float one_minus_beta2, float step_size, float correction, float eps) {
    const index_t start = index_t(blockIdx.x) * blockDim.x + threadIdx.x;
    for (index_t i = start; i < n; i += index_t(gridDim.x) * blockDim.x) {
        const float w = weights[i];
        const float g = coupled_decay == 0.f ? grad[i] : grad[i] + coupled_decay * w;
        const float m = first[i] + (g - first[i]) * one_minus_beta1;
        const float v = second[i] * beta2 + one_minus_beta2 * g * g;
        next_weights[i] = w * decay_factor - step_size * m / (sqrtf(v) / correction + eps);
        next_first[i] = m;
        next_second[i] = v;
    }
}

// PTX conversions avoid depending on CUDA headers at runtime. Before Ampere,
// round BF16 ties to even in integer arithmetic for explicit casts.
__device__ unsigned short rounded_bits(float x, unsigned bf16) {
    unsigned short result;
    if (bf16) {
#if __CUDA_ARCH__ >= 800
        asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(result) : "f"(x));
#else
        unsigned bits = __float_as_uint(x);
        if ((bits & 0x7fffffffU) > 0x7f800000U)
            return (bits >> 16) | 0x40U;
        result = (bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16;
#endif
    } else {
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(result) : "f"(x));
    }
    return result;
}

// Pack cuBLAS operands without changing their physical layout or batch stride.
extern "C" __global__ void cast_inputs(
    const float *x, unsigned short *out, index_t n, unsigned bf16) {
    const index_t start = index_t(blockIdx.x) * blockDim.x + threadIdx.x;
    for (index_t i = start; i < n; i += index_t(gridDim.x) * blockDim.x)
        out[i] = rounded_bits(x[i], bf16);
}

extern "C" __global__ void quantize_values(
    const float *x, float *out, index_t n, unsigned bf16) {
    const index_t start = index_t(blockIdx.x) * blockDim.x + threadIdx.x;
    for (index_t i = start; i < n; i += index_t(gridDim.x) * blockDim.x) {
        unsigned short bits = rounded_bits(x[i], bf16);
        float value;
        if (bf16)
            value = __uint_as_float(unsigned(bits) << 16);
        else
            asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
        out[i] = value;
    }
}

// Tiny batched products. Round the multiply and add separately and preserve
// contraction order across devices, including broadcast and transposed inputs.
extern "C" __global__ void small_bmm(
    const float *x, const float *y, float *out, index_t count,
    unsigned m, unsigned k, unsigned n, unsigned flags) {
    const index_t start = index_t(blockIdx.x) * blockDim.x + threadIdx.x;
    for (index_t i = start; i < count; i += index_t(gridDim.x) * blockDim.x) {
        const index_t batch = i / (m * n);
        const unsigned row = (i / n) % m, col = i % n;
        const float *a = x + ((flags & 4) ? 0 : batch * m * k);
        const float *b = y + ((flags & 8) ? 0 : batch * k * n);
        float acc = 0.f;
        for (unsigned j = 0; j < k; ++j) {
            const float u = a[(flags & 1) ? j*m + row : row*k + j];
            const float v = b[(flags & 2) ? col*k + j : j*n + col];
            acc = __fadd_rn(acc, __fmul_rn(u, v));
        }
        out[i] = acc;
    }
}
