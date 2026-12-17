# Matrix multiplication and training performance

On an Apple M4 Pro, rstorch recorded lower median times than PyTorch 2.15.0 on all seven CPU products and all seven Metal products in the runs below. Two Metal results were within 1.5% and changed order during tuning. All output values matched PyTorch exactly for these inputs on both devices.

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

The [previous Metal implementation](https://github.com/Kylejeong2/rstorch/blob/c6aef102f47dca87954e878ab308dbe1659d681d/BENCHMARKS.md) led on one of seven shapes. The [new shader](src/device/matrix.metal) uses SIMD-group matrix instructions, shared tiles and FP32 accumulation. It walks long products down eight row tiles at a time to reuse the right-hand panel.

A bounded buffer pool reuses temporary allocations after synchronization. Transposed or irregular FP32 products still use MPS.

The comparison ran for **11 rounds** with resident inputs, synchronized timings and full output checks. Both sides used FP32 throughout. No input packing or computed products were cached.

| M × K × N | rstorch Metal (µs) | PyTorch MPS (µs) | PyTorch time / Rust time | Rounds Rust was faster |
| --- | ---: | ---: | ---: | ---: |
| 16 × 16 × 16 | 3.878 | 21.719 | 5.60× | 11/11 |
| 64 × 784 × 128 | 23.523 | 33.635 | 1.43× | 9/11 |
| 256 × 256 × 256 | 15.532 | 31.482 | 2.03× | 11/11 |
| 512 × 512 × 512 | 57.659 | 79.961 | 1.39× | 10/11 |
| 1024 × 1024 × 1024 | 474.163 | 497.346 | 1.05× | 8/11 |
| 512 × 1024 × 2048 | 496.100 | 503.062 | 1.014× | 6/11 |
| 512 × 4096 × 2048 | 2,071.033 | 2,079.642 | 1.004× | 7/11 |

Treat the last two rows as near ties. The largest margin there was 1.4%, and the 512 × 4096 × 2048 result was just 0.4% faster. In a nine-round run before changing the tile order for long products, PyTorch won that shape by 1.5%.

These timings measure eager matrix products, including allocation and dispatch. They do not predict end-to-end training speed.

CUDA timings require an NVIDIA GPU. No NVIDIA hardware was available for this run.

## Training

A [full classifier step](examples/bench_train.rs) took **245 µs in Rust and 632 µs in PyTorch** on CPU. A 784 → 128 → 10 network with ReLU, mean cross entropy and Adam at 0.001 started from identical SafeTensors weights and reused a synthetic batch of 128 examples. Each step cleared gradients, ran forward and backward, read the loss and updated the weights. After one warmup step and seven samples of 20 steps, both reached a loss of 0.00294424.

On [real MNIST](examples/mnist.rs), CPU and Metal each classified 9,654 of 10,000 test examples correctly after three epochs. The small network trained faster on CPU. The [device test](tests/devices.rs) also checks three Adam updates with dense targets and asserts that the loop copies zero bytes from GPU tensors into host vectors.

The [parity test](scripts/parity.py) trains a different model for five AdamW steps, then loads the Rust checkpoint into PyTorch in strict mode. The following are maximum absolute differences from PyTorch CPU.

| Quantity | rstorch CPU | rstorch Metal |
| --- | ---: | ---: |
| Logits | 2.98e-7 | 4.17e-7 |
| Loss | 1.19e-7 | 1.19e-7 |
| Input gradients | 1.86e-8 | 1.86e-8 |
| Input Hessian-vector products | 1.04e-7 | 5.22e-8 |
| Parameter gradients | 7.45e-8 | 1.19e-7 |
| Final weights | 5.96e-8 | 1.79e-7 |

With `--mixed` the parity script also checks a 19 × 33 input against a transposed 17 × 33 weight. PyTorch rounds operands through FP16 or BF16 before FP32 multiplication, including the upstream gradient. Products and both gradients matched exactly in both formats on CPU and Metal. This comparison checks the chosen precision policy.

The [data-parallel example](examples/data_parallel.rs) split 257 inputs between CPU and Metal. After 100 mixed-precision updates, both replicas reported a slope of 2.99645 and intercept of 0.50000 for the target line `y = 3x + 0.5`. This run used host collectives. Two-GPU CUDA training and NCCL execution still need a machine with two NVIDIA GPUs.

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
