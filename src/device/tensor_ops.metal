#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// Each of four SIMD groups computes a 32x32 quadrant of a 64x64 tile.
// Visit nearby 4x4 squares of tiles together to reuse both matrix panels.
[[max_total_threads_per_threadgroup(128)]]
kernel void product_f32(device const float *a [[buffer(0)]],
                        device const float *b [[buffer(1)]],
                        device float *out [[buffer(2)]],
                        constant uint4 &p [[buffer(3)]],
                        uint group [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
    const int m = p.x, k = p.y, n = p.z;
    const uint rows = m / 64, cols = n / 64;
    const uint batch = group / (rows * cols);
    const uint tile = group % (rows * cols);
    uint r = tile / cols, c = tile % cols;
    if (rows % 8 == 0 && cols % 8 == 0) {
        const uint quadrant = tile / 16 % 4;
        r = tile / (cols * 8) * 8 + quadrant / 2 * 4 + tile / 4 % 4;
        c = tile / 64 * 8 % cols + quadrant % 2 * 4 + tile % 4;
    }
    const uint row = r * 64 + sg / 2 * 32, col = c * 64 + sg % 2 * 32;
    a += (p.w & 4) ? 0 : batch * m * k;
    b += (p.w & 8) ? 0 : batch * k * n;
    out += batch * m * n;

    // Positive pass numbers select four consecutive panels of a long
    // contraction. Zero computes the entire inner dimension in one pass.
    const uint pass = p.w >> 4;
    const int width = pass ? k / 4 : k;
    const uint start = pass ? (pass - 1) * width : 0;

    // Metal Performance Primitives requires mutable element types for its
    // tensor views. Only the destination is written. All strides count floats.
    tensor left(const_cast<device float *>(a + row*k + start),
                extents<int, dynamic_extent, 32>(width), array<int, 2>{1, k});
    tensor right(const_cast<device float *>(b + start*n + col),
                 extents<int, 32, dynamic_extent>(width), array<int, 2>{1, n});
    tensor result(out + row*n + col, extents<int, 32, 32>(), array<int, 2>{1, n});
    if (pass <= 1) {
        constexpr matmul2d_descriptor descriptor(32, 32);
        matmul2d<descriptor, execution_simdgroup> op;
        op.run(left, right, result);
    } else {
        // Continue the same FP32 sum in K order. Combining independently
        // reduced partial products would change floating-point rounding.
        constexpr matmul2d_descriptor descriptor(32, 32, int(dynamic_extent),
            false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<descriptor, execution_simdgroup> op;
        auto acc = op.get_destination_cooperative_tensor<decltype(left), decltype(right), float>();
        acc.load(result);
        op.run(left, right, acc);
        acc.store(result);
    }
}
