# CPU performance

On an Apple M4 Pro, multiplying a 512 × 4096 matrix by a 4096 × 2048 matrix took **8.12 ms** in Rust and **12.98 s** in the original rstorch. That 1,598× improvement applies to this particular product. A 16 × 16 product improved by 5.2×.

A full training step on a small classifier took **244 µs in rstorch and 672 µs in PyTorch**. PyTorch was faster on six of the seven standalone matrix products. The training measurement includes the cost of calling each framework from its usual host language.

All times below are median microseconds per operation. The two tables come from separate runs on the same 14-core M4 Pro, macOS 27.3, with rustc 1.93.1 and release builds. Thread scheduling, CPU frequency and cache state can change the results between runs.

## Original rstorch vs. Rust engine

The [same program](examples/bench.rs) ran first on commit `c0958b9` with its C++ backend and then on this revision. Matrix dimensions are M × K × N for an M × K input and K × N weight. Other operations use 1024 × 1024 inputs.

| Operation | Original (µs) | Rust (µs) | Speedup |
| --- | ---: | ---: | ---: |
| Add | 345.854 | 110.354 | 3.1× |
| ReLU | 291.229 | 70.730 | 4.1× |
| Sum | 577.592 | 102.717 | 5.6× |
| Transpose and export to a vector | 3,998.854 | 382.250 | 10.5× |
| 16 × 16 × 16 | 1.487 | 0.287 | 5.2× |
| 64 × 784 × 128 | 5,040.850 | 28.633 | 176× |
| 256 × 256 × 256 | 10,830.083 | 130.875 | 82.8× |
| 512 × 512 × 512 | 98,035.166 | 263.833 | 372× |
| 1024 × 1024 × 1024 | 938,354.750 | 1,557.667 | 602× |
| 512 × 1024 × 2048 | 1,127,582.334 | 1,676.083 | 673× |
| 512 × 4096 × 2048 | 12,975,566.000 | 8,120.250 | 1,598× |

Two more operations changed semantics. Cloning used to copy the buffer in 378.597 µs. Sharing a handle now takes about 0.004 µs.

Transpose formerly rearranged the data in 3,794.354 µs. Creating a view takes 0.107 µs. The row above that exports a vector includes the cost of producing every transposed value.

The original matrix product used a scalar loop. The [new implementation](src/tensor/matmul.rs) passes strides directly to the Rust `t4a-gemm` crate. This permits transposed inputs without a copy and allows the kernel to accumulate into an output already filled with bias values.

On this Mac, the backend can use Arm SME matrix instructions. For large row-major products, Rayon splits the output into disjoint rows across up to eight tasks.

## Rust vs. PyTorch 2.15.0

Both frameworks ran on the CPU with dense f32 inputs, using their default worker settings. PyTorch reported ten intra-op threads. The Rust measurements here are a fresh run of the same matrix program.

| Operation | rstorch (µs) | PyTorch (µs) |
| --- | ---: | ---: |
| 16 × 16 × 16 | 0.284 | 0.914 |
| 64 × 784 × 128 | 28.475 | 11.000 |
| 256 × 256 × 256 | 86.895 | 26.000 |
| 512 × 512 × 512 | 270.917 | 112.791 |
| 1024 × 1024 × 1024 | 1,420.042 | 799.333 |
| 512 × 1024 × 2048 | 1,450.958 | 910.208 |
| 512 × 4096 × 2048 | 6,503.416 | 4,793.458 |
| Full classifier training step | 243.904 | 671.850 |

A repeat of the direct comparison timed the same training step at 239 µs in Rust and 642 µs in PyTorch. The largest product varied more, reaching 12.08 ms in Rust and 6.74 ms in PyTorch. Use the paired runs for ratios and check your own model and CPU before estimating throughput.

The [training benchmark](examples/bench_train.rs) uses a 784 → 128 → 10 network with ReLU, mean cross entropy and Adam at 0.001. Each framework starts with the same SafeTensors checkpoint and repeats one synthetic batch of 128 examples. A step clears gradients, runs the forward and backward passes, reads the loss and updates the weights.

After one warmup step, each of seven samples covers 20 consecutive steps. Loading data and checkpoints takes place outside the timer. Both runs reached a loss of 0.00294424 on step 141.

For an independent correctness check, [the parity test](scripts/parity.py) trains a different model for five AdamW steps. The largest absolute errors against PyTorch were 2.98e-7 for logits, 1.19e-7 for loss, 1.86e-8 for input gradients, 7.45e-8 for parameter gradients and 5.96e-8 for the final weights.

## Reproduce

Run from a checkout with the original commit in its history. The first command builds the old backend in a temporary directory and needs a C++ compiler. Omit `RSTORCH_LARGE_BENCH` to skip the slowest product.

```sh
RSTORCH_LARGE_BENCH=1 ./scripts/compare.sh
RSTORCH_LARGE_BENCH=1 uv run --python 3.12 --with torch==2.15.0 --with safetensors --with numpy scripts/torch_bench.py
uv run --python 3.12 --with torch==2.15.0 --with safetensors --with numpy scripts/parity.py
```

For Rust alone, run `cargo run --locked --release --example bench` and `cargo run --locked --release --example bench_train`.

The matrix benchmark prepares inputs before timing and includes output allocation. Each Rust product is checked at three positions against f64 dot products.

Each framework warms up once and reports the median of seven samples. Small operations repeat within a sample to reduce clock noise. Repetition counts vary by cost and host language.
