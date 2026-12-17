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
| `optimizers` | Multi-step optimizer updates, clipping, shared weights, scheduling and resume |
| `linalg` | Pivoting, solves, singular matrices, Cholesky and derivatives |
| `distributed_test`, `test_distributed` | CPU worker synchronization, timeouts and agreement with a combined batch |
| `test_mnist_training` | Synthetic patterns in local IDX files, corrupted headers, shuffling and a real optimization loop |

For example, `cargo test --test engine` runs just the tensor graph checks. For the real dataset, run `cargo run --locked --release --features download --example mnist`.

## Live PyTorch comparison

```sh
uv run --python 3.12 --with torch --with safetensors --with numpy scripts/parity.py
uv run --python 3.12 --with torch --with safetensors --with numpy scripts/torch_bench.py
```

The [parity script](../scripts/parity.py) writes a temporary PyTorch checkpoint, runs the [Rust training example](../examples/parity.rs), and checks five AdamW updates on the same inputs. It compares logits, cross entropy, input gradients, every parameter gradient and the final weights with `atol=2e-6` and `rtol=2e-5`. It also loads the final Rust checkpoint into PyTorch in strict mode. The model uses two linear layers, GELU and LayerNorm.

The [timing script](../scripts/torch_bench.py) compares CPU float32 matrix products, including allocation of the output. Each implementation uses its default thread settings and reports a median of seven samples after warmup. Iterations per sample can differ. Small products also measure language and dispatch overhead.

The same script times 141 steps of a small classifier on a fixed synthetic batch, checking that the initial and final losses agree. See the [measured results](../BENCHMARKS.md).

For comparisons against the original C++ backend use `./scripts/compare.sh` with a full git checkout, a C++ toolchain and the build dependencies of the old revision.
