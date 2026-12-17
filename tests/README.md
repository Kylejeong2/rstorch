# Verifying rstorch

Run these from the crate root. The test suites use local fixtures and require no Python or dataset downloads.

```sh
cargo test --locked
cargo test --locked --release --all-features
cargo clippy --locked --all-features --all-targets -- -D warnings
cargo fmt --all --check
RUSTDOCFLAGS="-D warnings" cargo doc --locked --all-features --no-deps
```

| Test target | What it checks |
| --- | --- |
| `engine` | Finite differences, saved values, repeated edges, a 20,000-op graph, views, reductions, gather and batched products |
| `test_cpu_kernels` | Matrix results against scalar f64 arithmetic, non-square parallel products, partial tiles and unsupported devices |
| `neural`, `layers`, `recurrent` | Checkpoints, losses, train/eval, vision, attention and recurrent gradient fixtures |
| `amp`, `mixed_ops` | Nested precision scopes, forward and backward rounding, scaler resume, overflow handling and skipped updates |
| `higher_order`, `neural_derivatives` | Repeated derivatives, Hessian-vector products, PyTorch fixtures and finite differences for neural layers |
| `metal_kernels` | Matrix tiles, partial batches, transposes, buffer reuse and mixed products on Apple GPUs |
| `inference`, `service_load` | Request bounds, concurrent traffic during reloads, staging and error recovery |
| `upstream` | Scalar and empty indexing, concatenation, logsumexp and batched linear algebra regressions |
| `process_group` | Independent Unix workers, rank disagreement, timeouts and worker failure |
| `multi_device` | Rank placement, uneven shards, overflow across replicas, worker failures, explicit buffer sync and CUDA collectives |
| `devices` | Device transfers, GPU outputs and gradients, reduction and transpose edge cases, optimizer resume, readback counts and explicit failure on unavailable devices |
| `sparse`, `checkpoint_cast` | Sparse products and derivatives, mixed floating-point checkpoints and atomic validation |
| `optimizers` | Multi-step optimizer updates, clipping, shared weights, scheduling and resume |
| `linalg` | Pivoting, solves, singular matrices, Cholesky and derivatives |
| `distributed_test`, `test_distributed` | CPU worker synchronization, timeouts and agreement with a combined batch |
| `test_mnist_training` | Synthetic patterns in local IDX files, corrupted headers, shuffling and a real optimization loop |

For example, `cargo test --test engine` runs just the tensor graph checks. For the real dataset, run `cargo run --locked --release --features download --example mnist`.

## Hardware checks

The standard suites run without requiring a GPU. Run the matching hardware test explicitly. A missing adapter or runtime fails that test.

```sh
cargo test --locked --release --features metal --test devices --test metal_kernels --test amp --test mixed_ops --test inference --test higher_order --test multi_device --test process_group -- --include-ignored --test-threads=1
cargo test --locked --release --features cuda --test devices --test amp --test mixed_ops --test inference --test higher_order -- --ignored
cargo test --locked --release --features cuda --lib device::cuda::tests::adapter_isolation_and_cast_products -- --ignored --exact
cargo test --locked --release --features nccl --test multi_device --test process_group -- --ignored --test-threads=1
```

The final command needs two NVIDIA GPUs and NCCL. It repeats the same update with host staging and direct NCCL transfers. The mixed-precision tests require BF16-capable hardware.

With CUDA enabled, CPU-only tests check the cuBLAS layout for all 16 combinations of transpose and batch broadcasting. The Linux CI job also installs the standalone NVRTC library to compile every kernel to PTX. An NVIDIA GPU is still required to exercise memory transfers, driver launches and cuBLAS execution.

### Reproduce on two NVIDIA GPUs

To run on your own Modal account with a configured profile and sufficient
credits, use the following command from the repository root. This uses paid
cloud resources if your account exceeds its included credits.

```sh
MODAL_PROFILE=my-profile uv run --python 3.12 --with modal==1.5.5 scripts/check_nvidia.py
```

The [runner](../scripts/check_nvidia.py) archives the committed version of
the Rust source, examples, tests, manifests, README and comparison scripts.
Uncommitted changes stay local. It builds on CPU, then runs the hardware
tests on two L4 GPUs in a single container with a five-minute timeout.
It repeats single-process NCCL training four times to catch shutdown faults
and launches two-process jobs twice each with host and NCCL collectives.
The PyTorch oracle runs on CPU. Rust selects CUDA and may use host fallbacks.

## Live PyTorch comparison

See [the upstream test guide](../docs/UPSTREAM.md) for the 174 pinned
PyTorch unittest selectors. Linux CI runs the strict selection and uploads
a report. It also runs `./scripts/check_package.sh` to test consumption of
the packaged crate in a clean service.



```sh
uv run --python 3.12 --with torch --with safetensors --with numpy scripts/parity.py
uv run --python 3.12 --with torch --with safetensors --with numpy scripts/parity.py --device metal --mixed
uv run --python 3.12 --with torch --with safetensors --with numpy scripts/torch_bench.py
uv run --python 3.12 --with torch scripts/compare_matmul.py cpu --rounds 7
uv run --python 3.12 --with torch scripts/compare_matmul.py metal --rounds 11
```

The [parity script](../scripts/parity.py) writes a temporary PyTorch checkpoint, runs the [Rust training example](../examples/parity.rs), and checks five AdamW updates on the same inputs. It compares logits, cross entropy, input gradients, every parameter gradient, input Hessian-vector products and the final weights with `atol=2e-6` and `rtol=2e-5`. It also loads the final Rust checkpoint into PyTorch in strict mode. The model uses two linear layers, GELU and LayerNorm. After the last update, the script also compares a full batch of service predictions.

With `--mixed`, a separate comparison uses PyTorch to round FP16 and BF16 operands before FP32 products and gradient calculations. It also checks a broadcast addition, SiLU, multiplication and GELU with explicit casts and identity cast derivatives. These checks use the rstorch precision policy.

The [matrix comparison](../scripts/compare_matmul.py) also accepts `metal` or `cuda`. It uses the same number of iterations on both sides, synchronizes each sample, and checks each output against PyTorch outside the timer.

The [original timing script](../scripts/torch_bench.py) compares CPU float32 matrix products, including allocation of the output. Each implementation uses its default thread settings and reports a median of seven samples after warmup. Iterations per sample can differ. Small products also measure language and dispatch overhead.

The same script times 141 steps of a small classifier on a fixed synthetic batch, checking that the initial and final losses agree. See the [measured results](../BENCHMARKS.md).

For comparisons against the original C++ backend use `./scripts/compare.sh` with a full git checkout, a C++ toolchain and the build dependencies of the old revision.
