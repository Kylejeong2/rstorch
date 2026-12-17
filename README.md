# rstorch

Train PyTorch-style models in Rust on CPU, Metal or CUDA. The default CPU build needs no Python, LibTorch or C++ compiler. GPU features use native device libraries and runtime-compiled shaders.

On an M4 Pro, rstorch had the lower median time on [seven CPU matrix products](BENCHMARKS.md) against PyTorch 2.15.0. The 512 × 512 result was close enough to flip between runs. See the full results and hardware limits before picking a backend.

The [MNIST example](examples/mnist.rs) trains a 784 → 128 → 10 classifier from scratch. With seed 42 it classified **9,654 of 10,000 test images** correctly after three passes over the 60,000 training images on an M4 Pro. To try it, run the following from this checkout.

```sh
cargo run --locked --release --features download --example mnist
```

The first run downloads the four gzip files into `target/data`. For later runs you can omit `--features download`. The default build reads local IDX files and keeps the HTTP and archive dependencies out of the training path.

## Train a model

To use the local checkout from a neighboring crate, add a path dependency to its `Cargo.toml`.

```toml
[dependencies]
rstorch = { path = "../rstorch" }
```

This example learns the function `2x₁ − 3x₂ + 0.5` and checks its prediction on a new input.

```rust
use rstorch::prelude::*;

fn main() -> Result<(), String> {
    manual_seed(42);
    let x = Tensor::randn(&[128, 2]);
    let w = Tensor::of_slice(&[2., -3.]).reshape(&[2, 1]);
    let y = x.matmul(&w) + 0.5;
    let mut model = nn::Linear::new(2, 1, true);
    let mut optimizer = optim::Adam::new(model.parameters(), 0.1);

    for _ in 0..200 {
        optimizer.zero_grad();
        let prediction = model.apply(&x)?;
        nn::functional::mse_loss(&prediction, &y).backward();
        optimizer.step();
    }

    model.eval();
    let out = no_grad(|| model.apply(&Tensor::of_slice(&[4., 1.])))?;
    assert!((out.item() - 5.5).abs() < 0.01);
    Ok(())
}
```

The optimizer holds handles to the same weights used by `model.apply`. Each operation records how to propagate its output gradient to its inputs. When a weight is used twice, `backward()` adds both contributions before updating its gradient. Gradients accumulate across calls until you clear them.

`model.eval()` changes dropout and batch normalization. Use `no_grad` separately to turn off graph construction. Graphs live as long as their outputs, so letting the loss go out of scope before `step()` allows the optimizer to reuse the underlying buffers.

Try the three offline examples with `cargo run --release --example NAME`.

| Name | What to check |
| --- | --- |
| [train](examples/train.rs) | Fit the regression above with a learning-rate schedule and print the held-out prediction. |
| [vision](examples/vision.rs) | Train a CNN on vertical and horizontal stripes and classify new noisy images. |
| [transformer](examples/transformer.rs) | Overfit a small causal decoder on a single word and generate `abracadabra` from the first character. |

## Run on a GPU

The examples accept `RSTORCH_DEVICE` and default to CPU. Select a matching Cargo feature when building.

```sh
RSTORCH_DEVICE=metal cargo run --locked --release --features metal --example vision
RSTORCH_DEVICE=cuda cargo run --locked --release --features cuda --example transformer
```

Move the model **before constructing the optimizer**. Moving a module replaces its parameter handles, while optimizers hold on to the handles they were given. A tensor transfer participates in autograd. Use `detach()` before transferring if you want a new leaf.

```rust
use rstorch::prelude::*;

fn classify(device: Device) -> Result<Tensor, String> {
    let mut model = nn::Linear::new(32, 8, true);
    model.to(device)?;
    let x = Tensor::randn(&[16, 32]).to(device)?;
    no_grad(|| Ok(model.apply(&x)?.softmax(-1).cpu()))
}

let scores = classify(Device::Cpu)?;
assert_eq!(scores.shape(), &[16, 8]);
# Ok::<(), String>(())
```

| Backend | Requirements and scope |
| --- | --- |
| `Device::Cpu` | Rust kernels with runtime dispatch to an SME2 kernel on compatible Apple CPUs |
| `Device::Metal` | macOS, the `metal` feature, a Metal GPU supporting MPS and a working runtime shader compiler. Tested on M4 Pro |
| `Device::Cuda` | The `cuda` feature, default NVIDIA adapter, CUDA 12 driver support, cuBLAS and NVRTC shared libraries. Hardware execution still needs verification |

Use `Device::check()` on the chosen device for a diagnostic or `is_available()` for a boolean. Explicit requests for an unavailable device fail. Call `device.synchronize()?` before stopping a GPU timer.

Dense GPU buffers persist across compatible matrix products, linear layers, common pointwise operations, sum and mean, last-axis softmax, backward passes and optimizer steps. The [device tests](tests/devices.rs) check a complete training loop for unexpected host reads. On Metal the queue groups encoders into bounded command buffers and flushes them on synchronization or readback.

Other operations use a CPU implementation and transfer the output back. Examples include irregular indexing, many permutations, complex broadcasts, normalization, GELU, convolution patch extraction and pooling. Class-index cross entropy validates labels on the host and builds a dense target mask. Compare `rstorch::device::readback_bytes()` on the same thread before and after a region to check for copies into host vectors.

## Move weights between Rust and PyTorch

Define the same model on each side. Python can write its state with `safetensors.torch.save_file(model.state_dict(), "model.safetensors")`. Rust loads it with `model.load("model.safetensors")?` and writes it back with `model.save("updated.safetensors")?`.

The loader validates names, shapes and dtypes before loading. It accepts f32 weights and buffers, plus scalar i64 BatchNorm counters up to 2²⁴. Sequential layers use names like `0.weight`.

For mixed FP16, BF16 and f32 SafeTensors, use `nn::checkpoint::load_cast(&mut model, path)?`. To export a smaller file, use `nn::checkpoint::save_as(&model, path, nn::checkpoint::WeightDtype::F16)?`. The conversion happens at the file boundary and computation stays in f32.

The legacy JSON format uses positional keys and only stores flattened values. Optimizer state is separate and can be serialized with Serde using `optimizer.state_dict()`.

Run the [live comparison](scripts/parity.py) to check both directions. It runs five AdamW steps in each framework on the same inputs and checks logits, loss, input gradients, parameter gradients and final weights. Python is only needed for these optional comparisons.

```sh
uv run --python 3.12 --with torch --with safetensors --with numpy scripts/parity.py
```

## Coverage

| Area | Implemented |
| --- | --- |
| Tensors | Dense f32, broadcasting, batched matrix products, strided permutations, reshape, indexing, gather, split, concatenate, stack, reductions, top-k and sorting |
| Autograd | First-order reverse mode, custom operations, explicit upstream gradients, `autograd::grad`, shared weights, `retain_grad`, `detach` and thread-local `no_grad` |
| Layers | Linear, Sequential, Flatten, activations, Dropout, Conv2d, max/average pooling, BatchNorm1d/2d, LayerNorm, Embedding, multi-head attention, GRU and LSTM |
| Training | Cross entropy with class indices or probability labels, BCE with logits, L1, MSE, SGD with momentum and Nesterov, Adam, AdamW, gradient clipping and StepLR |
| Sparse matrices | CPU COO and CSR, duplicate coalescing, transpose and sparse × dense products with gradients for values and dense inputs. See [the example](src/sparse.rs). |
| Linear algebra | Single-matrix solve, inverse, determinant and Cholesky, plus a flattened L2 norm |
| Data | Seeded mini-batches via `TensorDataset`, example-based DataLoader, distributed sampling and MNIST |
| Parallelism | CPU matrix kernels and local worker threads. Call `sync_gradients()` explicitly after backward and before each optimizer step. See the [two-worker test](tests/integration/test_distributed.rs). |

### Porting details

* This Rust API covers a subset of PyTorch. Current limits include f32 arithmetic, first-order gradients, one GPU per process and thread-based data parallelism. It cannot load TorchScript or Python pickle files.
* Rust indices use `usize`. Cross-entropy class targets are integer-valued f32 tensors. Mean-reduced losses keep the original shape `[1]`. Use `sum_all()` for a scalar or `sum_dim(-1, false)` for the last axis. Legacy `sum(-1, false)` sums the entire tensor.
* `Tensor::clone()` shares storage and gradient identity. Use `to_vec()` for a copy or `data()` for an immutable snapshot in logical order. A transpose creates a view. Reading a non-contiguous view as a flat buffer materializes it. Matrix products can read last-two-axis transposes directly.
* `Tensor::grad()` replaces the old public gradient field. Raw `CTensor` pointers and the native build script are gone. Use `set_requires_grad(false)` to freeze a shared leaf. Constructors and layer forwards validate inputs with `Result` where indicated. Invalid dimensions on infallible tensor operations panic.
* Convolution and pooling use square kernels. Attention accepts matching batch dimensions and supports causal masking. Recurrent layers run forward in time and expect batch-first or unbatched sequences.

## Performance and verification

The [benchmark results](BENCHMARKS.md) separate matrix arithmetic, views and materialized copies. Run `cargo run --locked --release --example bench` on this checkout or `./scripts/compare.sh` to compare it with the original C++ backend. Set `RAYON_NUM_THREADS` to control the worker pool.

Run `cargo test --locked` for offline checks, including the training loop above. The [test guide](tests/README.md) covers release checks, PyTorch comparisons and numerical gradient tests. The [architecture map](map.mermaid) follows the data from a mini-batch to a weight update.

## License

MIT
