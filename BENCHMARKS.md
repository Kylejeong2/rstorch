# Matrix multiplication and training performance

On an Apple M4 Pro, rstorch recorded lower median times than PyTorch 2.15.0 on all seven CPU products and all seven Metal products in the runs below. The two largest Metal products reached 1.12× and 1.10× the throughput of PyTorch MPS. All output values matched PyTorch exactly for these inputs on both devices.

The machine had 14 CPU cores and 20 GPU cores, macOS 27.3 and rustc 1.93.1. These results measure eager f32 calls from Rust and Python with output allocation included. They apply to these shapes and hardware.

## CPU vs. PyTorch

The [comparison](scripts/compare_matmul.py) measured seven rounds with default threading. PyTorch reported ten intra-op threads. For a shape M × K × N, the inputs are M × K and K × N.

| M × K × N | rstorch (µs) | PyTorch (µs) | PyTorch time / Rust time | Rounds Rust was faster |
| --- | ---: | ---: | ---: | ---: |
| 16 × 16 × 16 | 0.307 | 0.915 | 2.98× | 7/7 |
| 64 × 784 × 128 | 10.127 | 10.692 | 1.06× | 6/7 |
| 256 × 256 × 256 | 23.895 | 24.636 | 1.03× | 4/7 |
| 512 × 512 × 512 | 109.327 | 113.116 | 1.03× | 2/7 |
| 1024 × 1024 × 1024 | 727.854 | 831.908 | 1.14× | 7/7 |
| 512 × 1024 × 2048 | 905.446 | 1,032.196 | 1.14× | 6/7 |
| 512 × 4096 × 2048 | 4,639.242 | 5,401.383 | 1.16× | 7/7 |

The 256³ and 512³ results are close. Each time column is the median of its own seven rounds. The last column counts paired wins, so the lower median on 512³ can coexist with losing five individual rounds. Treat those two sizes as roughly even.

### What changed

The six larger products used to take 28 to 6,503 µs in the [first Rust implementation](https://github.com/Kylejeong2/rstorch/commit/0ba776805e95bf41940580b6be3ddf438360d3e0). The new [SME2 kernel](src/tensor/matmul/sme.rs) uses Rust inline assembly to pack 16 rows of the left operand and accumulate a 16 × 64 output tile entirely in matrix registers. Workers claim disjoint output rows and write into the final allocation. They reuse scratch space and repack each new input.

This path requires macOS on Apple Silicon, runtime SME2 support and a 512-bit streaming vector length. Contiguous products qualify when M and K are multiples of 16, N is a multiple of 64 and the product has at least 524,288 multiply-adds. It supports flattening leading batches with shared weights. Transposed, biased, small and irregular products use the [general Rust kernel](src/tensor/matmul.rs) with `t4a-gemm`.

## Metal vs. PyTorch MPS

The [Metal 4 shader](src/device/tensor_ops.metal) uses Metal Performance
Primitives on compatible GPUs. Four SIMD groups compute a 64 × 64 tile.
For K ≥ 2,048 divisible by 64, four passes continue the FP32 accumulation
in order over smaller panels. For small outputs with long inner dimensions,
the [narrow shader](src/device/matrix.metal) loads independent 8 × 8 tiles.
Older devices retain the SIMD-group and MPS paths.

The queue commits after 32 operations or 8,388,608 output elements. A
bounded pool reuses completed allocations. Neither inputs nor products are
cached by the matrix implementation. The [comparison](scripts/compare_matmul.py)
used 11 rounds with the same iteration counts, resident inputs,
synchronization on both sides and full output checks outside the timer.

| M × K × N | rstorch Metal (µs) | PyTorch MPS (µs) | PyTorch time / Rust time | Rounds Rust was faster |
| --- | ---: | ---: | ---: | ---: |
| 16 × 16 × 16 | 7.921 | 23.656 | 2.99× | 11/11 |
| 64 × 784 × 128 | 16.125 | 33.063 | 2.05× | 10/11 |
| 256 × 256 × 256 | 14.816 | 32.419 | 2.19× | 11/11 |
| 512 × 512 × 512 | 50.722 | 70.204 | 1.38× | 11/11 |
| 1024 × 1024 × 1024 | 332.854 | 371.458 | 1.12× | 10/11 |
| 512 × 1024 × 2048 | 332.087 | 372.721 | 1.12× | 11/11 |
| 512 × 4096 × 2048 | 1,273.825 | 1,404.475 | 1.10× | 9/11 |

The last two ratios were 1.014× and 1.004× in the [previous run](https://github.com/Kylejeong2/rstorch/blob/10fe6729dd7e101670c8aad48f84ac2cfb5d160b/BENCHMARKS.md).
A second 11-round measurement of the new kernels gave 1.14× and 1.09×.
GPU load varied, and both implementations ran faster on the large shapes
than in the previous run. The smallest product took longer in Rust than
before (7.921 µs vs 3.878 µs). Compare paired results on the deployment
machine. These timings do not predict training speed or CUDA performance.

## Training

A [full classifier step](examples/bench_train.rs) took **245 µs in Rust and 632 µs in PyTorch** on CPU. A 784 → 128 → 10 network with ReLU, mean cross entropy and Adam at 0.001 started from identical SafeTensors weights and reused a synthetic batch of 128 examples. Each step cleared gradients, ran forward and backward, read the loss and updated the weights. After one warmup step and seven samples of 20 steps, both reached a loss of 0.00294424.

On [real MNIST](examples/mnist.rs), CPU and Metal each classified 9,654 of 10,000 test examples correctly after three epochs. The small network trained faster on CPU. The [device test](tests/devices.rs) also checks three Adam updates with dense targets and asserts that the loop copies zero bytes from GPU tensors into host vectors.

The [parity test](scripts/parity.py) trains a different model for five AdamW steps, then loads the Rust checkpoint into PyTorch in strict mode. The following are maximum absolute differences from PyTorch CPU.

| Quantity | rstorch CPU | rstorch Metal |
| --- | ---: | ---: |
| Logits | 2.98e-7 | 3.58e-7 |
| Loss | 1.19e-7 | 1.19e-7 |
| Input gradients | 1.86e-8 | 1.86e-8 |
| Input Hessian-vector products | 1.04e-7 | 8.43e-8 |
| Parameter gradients | 7.45e-8 | 8.94e-8 |
| Final weights | 5.96e-8 | 1.79e-7 |
| Service predictions on 32 inputs | 2.98e-7 | 1.79e-7 |

With `--mixed` the parity script also checks a 19 × 33 input against a transposed 17 × 33 weight. PyTorch rounds operands through FP16 or BF16 before FP32 multiplication, including the upstream gradient. Products and both gradients matched exactly in both formats on CPU and Metal. A separate FP16 and BF16 test combines broadcast addition, SiLU, multiplication and GELU. The resulting activations matched exactly. The largest gradient difference was 4.77e-7. These comparisons check the chosen precision policy.

The [data-parallel example](examples/data_parallel.rs) split 257 inputs between CPU and Metal. After 100 mixed-precision updates, both replicas reported a slope of 2.99645 and intercept of 0.50000 for the target line `y = 3x + 0.5`. This run used host collectives. The same example converged to those values on two NVIDIA L4 GPUs using NCCL 2.25.1. Four consecutive runs completed and exited cleanly.

The [separate-process example](examples/multi_process.rs) fits a different
line using two workers with different batch sizes. Both ranks recovered
`y = 2x + 1` after 50 updates on CPU, CPU plus Metal, and two L4 GPUs
with either host transfers or NCCL. See [hardware checks](tests/README.md#hardware-checks)
for the reproduction commands. These are correctness checks. No CUDA
speed comparison was measured.

## Original rstorch vs. current CPU engine

The [same legacy benchmark](examples/bench.rs) ran on the original C++ backend at `c0958b9` and on the Rust engine in separate release runs on this machine. Non-matrix operations use 1024 × 1024 inputs. These runs use shorter samples than the direct PyTorch comparison above.

| Operation | Original (µs) | Rust (µs) | Speedup |
| --- | ---: | ---: | ---: |
| Add | 345.854 | 108.583 | 3.2× |
| ReLU | 291.229 | 73.895 | 3.9× |
| Sum | 577.592 | 96.946 | 6.0× |
| Transpose and export to a vector | 3,998.854 | 478.250 | 8.4× |
| 16 × 16 × 16 | 1.487 | 0.282 | 5.3× |
| 64 × 784 × 128 | 5,040.850 | 9.100 | 554× |
| 256 × 256 × 256 | 10,830.083 | 20.250 | 535× |
| 512 × 512 × 512 | 98,035.166 | 93.458 | 1,049× |
| 1024 × 1024 × 1024 | 938,354.750 | 642.125 | 1,461× |
| 512 × 1024 × 2048 | 1,127,582.334 | 739.708 | 1,524× |
| 512 × 4096 × 2048 | 12,975,566.000 | 4,395.209 | 2,952× |

Clone now shares storage, and transpose returns a view. Those operations do less work than before, so the table includes a transpose that also materializes the output vector.

## Reproduce

```sh
uv run --python 3.12 --with torch==2.15.0 scripts/compare_matmul.py cpu --rounds 7
uv run --python 3.12 --with torch==2.15.0 scripts/compare_matmul.py metal --rounds 11
uv run --python 3.12 --with torch==2.15.0 scripts/compare_matmul.py cuda --rounds 5
RSTORCH_LARGE_BENCH=1 uv run --python 3.12 --with torch==2.15.0 --with safetensors --with numpy scripts/torch_bench.py
uv run --python 3.12 --with torch==2.15.0 --with safetensors --with numpy scripts/parity.py --device metal --mixed
cargo run --locked --release --features metal --example data_parallel -- host cpu metal
RSTORCH_LARGE_BENCH=1 ./scripts/compare.sh
```

The [matrix runner](examples/bench_matmul.rs) and PyTorch use identical input values, one warmup sample and seven timed samples per round. Both sides repeat each product the same number of times per sample. The script takes the median per call within each round, then the median across rounds. Rust runs first in each round, so sustained load or temperature changes can affect the comparison.

Setup, input transfers, output readback and full-array verification take place outside timing. The last command needs a checkout with the original commit and a C++ compiler. Omit `RSTORCH_LARGE_BENCH` for a shorter baseline run.
