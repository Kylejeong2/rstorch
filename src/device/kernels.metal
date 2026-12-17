#include <metal_stdlib>
using namespace metal;

// Normal CDF via Abramowitz-Stegun 7.1.26 for the erf form of GELU.
// Use exp(-x*x/2) directly in the smaller tail to avoid cancellation.
inline float normal_cdf(float x, float gaussian) {
    if (x == 0.f) return 0.5f;
    const float t = 1.f / (1.f + 0.23164192f * abs(x));
    const float poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f)
                       * t - 0.284496736f) * t + 0.254829592f) * t;
    const float tail = 0.5f * poly * gaussian;
    return x < 0.f ? tail : 1.f - tail;
}

// The opcode values follow device::Op. A zero rhs count selects the scalar.
kernel void pointwise(device const float *x [[buffer(0)]],
                      device const float *rhs [[buffer(1)]],
                      device float *out [[buffer(2)]],
                      constant uint4 &p [[buffer(3)]],
                      uint i [[thread_position_in_grid]]) {
    if (i >= p.x) return;
    if (p.z == 15) {
        uint inner = p.w;
        if (p.y == 0 || p.y > p.x || inner == 0) return;
        uint width = p.x / p.y;
        out[i] = rhs[(i / (width * inner)) * inner + i % inner];
        return;
    }
    float a = x[i];
    float b = p.y ? rhs[p.y == p.x ? i : i % p.y] : as_type<float>(p.w);
    switch (p.z) {
        case 0: out[i] = a + b; break;
        case 1: out[i] = a - b; break;
        case 2: out[i] = a * b; break;
        case 3: out[i] = a / b; break;
        case 4: out[i] = a < 0.f ? 0.f : a; break;
        case 5: out[i] = 1.f / (1.f + exp(-a)); break;
        case 6: out[i] = tanh(a); break;
        case 7: out[i] = exp(a); break;
        case 8: out[i] = log(a); break;
        case 9: out[i] = sqrt(a); break;
        case 10: out[i] = a <= 0.f ? 0.f : b; break;
        case 11: out[i] = abs(a); break;
        case 12: out[i] = sin(a); break;
        case 13: out[i] = cos(a); break;
        case 14: out[i] = fmax(a, b); break;
        case 16: out[i] = a > 0.f ? 1.f : a < 0.f ? -1.f : 0.f; break;
        case 17: out[i] = b / a; break;
        case 18:
        case 19: {
            const float s = 1.f / (1.f + exp(-a));
            out[i] = p.z == 18 ? a * s : b * s * (1.f + a * (1.f - s));
            break;
        }
        case 20:
        case 21: {
            const float gaussian = exp(-0.5f * a * a);
            const float cdf = normal_cdf(a, gaussian);
            out[i] = p.z == 20 ? a * cdf : b * (cdf + a * 0.39894228f * gaussian);
            break;
        }
    }
}

// Each output owns one strided lane. Adjacent threads read adjacent columns.
kernel void short_sum(device const float *x [[buffer(0)]],
                      device float *out [[buffer(2)]],
                      constant uint4 &p [[buffer(3)]],
                      uint i [[thread_position_in_grid]]) {
    if (i >= p.x) return;
    uint width = p.y, inner = p.z;
    uint start = (i / inner) * width * inner + i % inner;
    float total = 0.f;
    for (uint k = 0; k < width; ++k) total += x[start + k * inner];
    out[i] = total;
}

// All lanes participate. Callers use a power-of-two threadgroup of at most
// 256 threads. The final barrier lets every lane reuse scratch in the next pass.
template <bool Maximum>
inline float reduce_group(float value, threadgroup float *scratch, uint lane, uint count) {
    scratch[lane] = value;
    for (uint stride = count >> 1; stride > 0; stride >>= 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < stride) {
            float other = scratch[lane + stride];
            scratch[lane] = Maximum ? fmax(scratch[lane], other) : scratch[lane] + other;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float result = scratch[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return result;
}

// Produce [outer, ceil(width / 2048), inner] partials in one GPU dispatch.
// The host submits additional passes until the middle dimension is one.
kernel void tile_sum(device const float *x [[buffer(0)]],
                     device float *out [[buffer(2)]],
                     constant uint4 &p [[buffer(3)]],
                     uint group [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[256];
    uint width = p.y, inner = p.z, tiles = p.w;
    uint row = group / inner;
    uint first = (row % tiles) * 2048;
    uint start = (row / tiles) * width * inner + group % inner;
    float total = 0.f;
    for (uint k = first + lane; k < min(width, first + 2048); k += 256)
        total += x[start + k * inner];
    total = reduce_group<false>(total, scratch, lane, 256);
    if (lane == 0) out[group] = total;
}

// One group per row. On backward x contains the saved output.
kernel void softmax_rows(device const float *x [[buffer(0)]],
                         device const float *dy [[buffer(1)]],
                         device float *out [[buffer(2)]],
                         constant uint4 &p [[buffer(3)]],
                         uint row [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_threadgroup]],
                         uint count [[threads_per_threadgroup]]) {
    threadgroup float scratch[256];
    uint width = p.x, start = row * width, end = start + width;
    bool logarithmic = p.y, backward = p.z;
    float sum = 0.f;
    if (backward) {
        for (uint i = start + lane; i < end; i += count)
            sum += logarithmic ? dy[i] : dy[i] * x[i];
        sum = reduce_group<false>(sum, scratch, lane, count);
        for (uint i = start + lane; i < end; i += count)
            out[i] = logarithmic ? dy[i] - exp(x[i]) * sum : x[i] * (dy[i] - sum);
    } else {
        float maximum = -INFINITY;
        for (uint i = start + lane; i < end; i += count)
            maximum = fmax(maximum, x[i]);
        maximum = reduce_group<true>(maximum, scratch, lane, count);
        for (uint i = start + lane; i < end; i += count)
            sum += exp(x[i] - maximum);
        sum = reduce_group<false>(sum, scratch, lane, count);
        float scale = logarithmic ? log(sum) : 1.f / sum;
        for (uint i = start + lane; i < end; i += count)
            out[i] = logarithmic ? (x[i] - maximum) - scale : exp(x[i] - maximum) * scale;
    }
}

// Input buffers remain immutable so saved forward values and checkpoints
// cannot change as a side effect of an optimizer step.
kernel void adam_step(device const float *w [[buffer(0)]],
                      device const float *grad [[buffer(1)]],
                      device const float *m [[buffer(2)]],
                      device const float *v [[buffer(3)]],
                      device float *next_w [[buffer(4)]],
                      device float *next_m [[buffer(5)]],
                      device float *next_v [[buffer(6)]],
                      constant uint *params [[buffer(7)]],
                      uint i [[thread_position_in_grid]]) {
    if (i >= params[0]) return;
    float g = grad[i] + as_type<float>(params[2]) * w[i];
    float a = m[i] + (g - m[i]) * as_type<float>(params[3]);
    float b = v[i] * as_type<float>(params[4]) + as_type<float>(params[5]) * g * g;
    float denominator = sqrt(b) / as_type<float>(params[7]) + as_type<float>(params[8]);
    next_w[i] = w[i] * as_type<float>(params[1]) - as_type<float>(params[6]) * a / denominator;
    next_m[i] = a;
    next_v[i] = b;
}
