# Matrix multiplication and training performance

The Rust CPU implementation recorded lower median times on all seven tested matrix shapes than PyTorch 2.15.0 on an Apple M4 Pro. On Metal, PyTorch MPS was faster on six shapes. All output values matched PyTorch exactly for these inputs on both devices.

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

Five rounds used resident buffers and synchronized the GPU after each sample. Both implementations use Apple's native GPU stack. Command submission and temporary allocation can dominate short products.

| M × K × N | rstorch Metal (µs) | PyTorch MPS (µs) | Rounds Rust was faster |
| --- | ---: | ---: | ---: |
| 16 × 16 × 16 | 35.477 | 30.256 | 1/5 |
| 64 × 784 × 128 | 52.227 | 64.907 | 5/5 |
| 256 × 256 × 256 | 56.071 | 52.356 | 2/5 |
| 512 × 512 × 512 | 155.440 | 141.320 | 3/5 |
| 1024 × 1024 × 1024 | 1,053.029 | 732.658 | 2/5 |
| 512 × 1024 × 2048 | 928.812 | 604.817 | 0/5 |
| 512 × 4096 × 2048 | 3,956.425 | 3,194.808 | 2/5 |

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
| Parameter gradients | 7.45e-8 | 1.19e-7 |
| Final weights | 5.96e-8 | 1.79e-7 |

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
uv run --python 3.12 --with torch==2.15.0 scripts/compare_matmul.py metal --rounds 5
uv run --python 3.12 --with torch==2.15.0 scripts/compare_matmul.py cuda --rounds 5
RSTORCH_LARGE_BENCH=1 uv run --python 3.12 --with torch==2.15.0 --with safetensors --with numpy scripts/torch_bench.py
uv run --python 3.12 --with torch==2.15.0 --with safetensors --with numpy scripts/parity.py --device metal
RSTORCH_LARGE_BENCH=1 ./scripts/compare.sh
```

The [matrix runner](examples/bench_matmul.rs) and PyTorch use identical input values, one warmup sample and seven timed samples per round. Both sides repeat each product the same number of times per sample. The script takes the median per call within each round, then the median across rounds. Rust runs first in each round, so sustained load or temperature changes can affect the comparison.

Setup, input transfers, output readback and full-array verification take place outside timing. The last command needs a checkout with the original commit and a C++ compiler. Omit `RSTORCH_LARGE_BENCH` for a shorter baseline run.
