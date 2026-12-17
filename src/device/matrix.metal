#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Each SIMD group owns sixteen rows and all columns of an output tile.
// k advances by sixteen. A padded shared-memory stride spreads adjacent
// rows across banks. Group tiles in 16-by-8 blocks where
// possible so neighbors can reuse both panels in the GPU cache.
template<typename T, ushort B, bool Packed>
kernel void product(device const float *a [[buffer(0)]],
                    device const float *b [[buffer(1)]],
                    device float *out [[buffer(2)]],
                    constant uint4 &p [[buffer(3)]],
                    uint group [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr ushort threads = B * 2;
    constexpr ushort sa = 16 + 8, sb = B + 8;
    const uint m = p.x, k = p.y, n = p.z;
    const uint rows = (m + B - 1) / B, cols = (n + B - 1) / B;
    const uint batch = group / (rows * cols);
    const uint tile = group % (rows * cols);
    const uint strip = rows % 16 == 0 ? 16 : 1;
    const uint block = strip == 16 && cols % 8 == 0 ? 8 : 1;
    // Long dot products stream a large right-hand panel. Traverse eight
    // rows per column before advancing, keeping that panel hot for reuse.
    const uint span = k >= 2048 && block == 8 ? 8 : 1;
    const uint row = (tile / (cols * strip) * strip
                    + (tile / (span * block) * span) % strip + tile % span) * B;
    const uint col = (tile / (strip * block) * block % cols + tile / span % block) * B;
    const uint origin_a = (p.w & 4) ? 0 : batch * m * k;
    const uint origin_b = (p.w & 8) ? 0 : batch * k * n;
    const ushort sr = sg * 16;

    alignas(16) threadgroup T x[B * sa];
    alignas(16) threadgroup T y[16 * sb];
    simdgroup_float8x8 acc[2][B/8];
    #pragma unroll
    for (ushort i = 0; i < 2; ++i)
        #pragma unroll
        for (ushort j = 0; j < B/8; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);

    for (uint t = 0; t < k; t += 16) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (Packed) {
            // Full, non-transposed tiles use naturally aligned four-wide loads.
            #pragma unroll
            for (uint i = 0; i < B*4; i += threads) {
                uint q = tid + i;
                uint ar = q / 4, ac = q % 4 * 4;
                uint br = q / (B/4), bc = q % (B/4) * 4;
                *(threadgroup float4 *)(x + ar*sa + ac) =
                    *(device const float4 *)(a + origin_a + (row+ar)*k + t+ac);
                *(threadgroup float4 *)(y + br*sb + bc) =
                    *(device const float4 *)(b + origin_b + (t+br)*n + col+bc);
            }
        } else {
            // Quantize operands as they enter the tile, zero-padding only
            // the fringe. The matrix instructions still accumulate into f32.
            #pragma unroll
            for (uint i = 0; i < B*16; i += threads) {
                uint q = tid + i;
                uint ar = row + q/16, ac = t + q%16;
                uint br = t + q/B, bc = col + q%B;
                uint ia = (p.w & 1) ? ac*m + ar : ar*k + ac;
                uint ib = (p.w & 2) ? bc*k + br : br*n + bc;
                x[q/16*sa + q%16] = T(ar < m && ac < k ? a[origin_a + ia] : 0.f);
                y[q/B*sb + q%B] = T(br < k && bc < n ? b[origin_b + ib] : 0.f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (ushort z = 0; z < 16; z += 8) {
            simdgroup_matrix<T,8,8> left[2], right[B/8];
            #pragma unroll
            for (ushort i = 0; i < 2; ++i)
                simdgroup_load(left[i], x + (sr + i*8)*sa + z, sa);
            #pragma unroll
            for (ushort j = 0; j < B/8; ++j)
                simdgroup_load(right[j], y + z*sb + j*8, sb);
            #pragma unroll
            for (ushort i = 0; i < 2; ++i) {
                #pragma unroll
                for (ushort j = 0; j < B/8; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], left[i], right[j], acc[i][j]);
            }
        }
    }

    const uint origin = batch * m * n;
    if (Packed || (row + B <= m && col + B <= n)) {
        #pragma unroll
        for (ushort i = 0; i < 2; ++i)
            #pragma unroll
            for (ushort j = 0; j < B/8; ++j)
                simdgroup_store(acc[i][j], out + origin + (row+sr+i*8)*n + col+j*8, n);
    } else {
        threadgroup float edge[B*B];
        #pragma unroll
        for (ushort i = 0; i < 2; ++i)
            #pragma unroll
            for (ushort j = 0; j < B/8; ++j)
                simdgroup_store(acc[i][j], edge + (sr+i*8)*B + j*8, B);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint q = tid; q < B*B; q += threads) {
            uint r = row + q/B, c = col + q%B;
            if (r < m && c < n) out[origin + r*n + c] = edge[q];
        }
    }
}

// For a small result and long inner dimension, split a 16x16 output tile
// over four SIMD groups. Independent 8x8 products need no shared memory.
kernel void product_narrow(device const float *a [[buffer(0)]],
                           device const float *b [[buffer(1)]],
                           device float *out [[buffer(2)]],
                           constant uint4 &p [[buffer(3)]],
                           uint group [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint m = p.x, k = p.y, n = p.z;
    const uint cols = n / 16, rows = m / 16;
    const uint batch = group / (rows * cols);
    const uint row = group / cols % rows * 16 + sg / 2 * 8;
    const uint col = group % cols * 16 + sg % 2 * 8;
    a += (p.w & 4) ? 0 : batch * m * k;
    b += (p.w & 8) ? 0 : batch * k * n;

    auto acc = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    #pragma unroll 2
    for (uint z = 0; z < k; z += 8) {
        simdgroup_float8x8 left, right;
        simdgroup_load(left, a + row*k + z, k);
        simdgroup_load(right, b + z*n + col, n);
        simdgroup_multiply_accumulate(acc, left, right, acc);
    }
    simdgroup_store(acc, out + batch*m*n + row*n + col, n);
}

template<typename T>
kernel void quantize(device const float *a [[buffer(0)]],
                     device float *out [[buffer(2)]],
                     constant uint &length [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
    if (i < length) out[i] = float(T(a[i]));
}

#define PRODUCT(name,T,B,full) \
    template [[host_name(name)]] kernel void product<T,B,full>( \
        device const float *, device const float *, device float *, constant uint4 &, uint, uint, uint);
#define QUANTIZE(name,T) \
    template [[host_name(name)]] kernel void quantize<T>(device const float *, device float *, constant uint &, uint);

PRODUCT("product_small", float, 16, true)
PRODUCT("product_large", float, 32, true)
PRODUCT("product_half", half, 32, false)
QUANTIZE("quantize_half", half)
#if __METAL_VERSION__ >= 310
PRODUCT("product_bfloat", bfloat, 32, false)
QUANTIZE("quantize_bfloat", bfloat)
#endif
