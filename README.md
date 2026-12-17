# rstorch

Train PyTorch-style models in Rust on CPU, Metal or CUDA. The default CPU build needs no Python, LibTorch or C++ compiler. GPU features use native device libraries and runtime-compiled shaders.

On an M4 Pro, rstorch had the lower median time on [seven FP32 matrix products](BENCHMARKS.md) against PyTorch 2.15.0 on both CPU and Metal. The two largest Metal products reached 1.12× and 1.10× PyTorch throughput. See the paired results and hardware limits before picking a backend.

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

## Serve a model

Use [`inference::Session`](src/inference.rs) for a model with a single batched
input and output. A session validates shapes and finite values, bounds
concurrency, disables gradients and runs in evaluation mode. Reloading warms
the candidate before switching traffic. In-flight requests keep their weights.

```rust
use rstorch::{inference::{Session, SessionConfig}, nn::Linear};
let config = SessionConfig::new(&[8], &[3], 32, 4);
let session = Session::new(Linear::new(8, 3, true), config)?;
let scores = session.predict(&[0.5; 16])?;
assert_eq!(scores.len(), 6);
# Ok::<(), rstorch::inference::Error>(())
```

Run `cargo run --release --locked --example service` for a working reload.
The [service guide](docs/SERVING.md) covers loading a PyTorch checkpoint,
overload, worker failures and rollout checks. Validate your own model before
moving traffic. The [upstream tests](docs/UPSTREAM.md) cover 59 operations
from PyTorch 2.15.0, including forward values and selected input gradients.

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
| `Device::cuda(i)` | The `cuda` feature, CUDA 12 driver support, cuBLAS and NVRTC shared libraries. `Device::Cuda` selects ordinal zero. Tested with two NVIDIA L4 GPUs |

Use `Device::cuda_count()?` to enumerate visible NVIDIA devices. Names such as `cuda:1` use CUDA runtime order.

Use `Device::check()` on the chosen device for a diagnostic or `is_available()` for a boolean. Explicit requests for an unavailable device fail. Call `device.synchronize()?` before stopping a GPU timer.

Dense GPU buffers persist across compatible matrix products, linear layers, common pointwise operations, sum and mean, last-axis softmax, backward passes and optimizer steps. The [device tests](tests/devices.rs) check a complete training loop for unexpected host reads. On Metal the queue groups encoders into bounded command buffers and flushes them on synchronization or readback.

Other operations use a CPU implementation and transfer the output back. Examples include irregular indexing, many permutations, complex broadcasts, normalization, convolution patch extraction and pooling. Class-index cross entropy validates labels on the host and builds a dense target mask. Compare `rstorch::device::readback_bytes()` on the same thread before and after a region to check for copies into host vectors.

## Mixed precision

Use [`amp::autocast`](src/amp.rs) to select FP16 or BF16 on the current
thread. Tensor storage, master weights, gradients and optimizer state stay in
FP32. Each dense product saves its precision for backward.

| Operation | Precision policy |
| --- | --- |
| Matrix products and linear layers | Round operands, accumulate and return FP32. Metal casts tiles and CUDA packs operands for cuBLAS. CPU multiplies rounded values in FP32. |
| Tensor add, subtract and multiply, ReLU, leaky ReLU, sigmoid, tanh, SiLU, GELU and pooling | Round inputs and outputs through the selected format. Compute in FP32. |
| Embeddings | Round the selected rows. |
| Reductions, softmax, normalization and losses | Keep the calculations in FP32. |

`Tensor::round_to` applies an explicit rounding step with an identity
derivative. Extra casts can increase latency. This policy differs from
PyTorch autocast and does not reduce the size of resident f32 tensors.

```rust
use rstorch::{amp::{autocast, GradScaler, Precision}, prelude::*};

let device = Device::Cpu;
device.check_precision(Precision::F16)?;
let x = Tensor::ones(&[8, 3]).to(device)?;
let w = Tensor::ones(&[3, 1]).to(device)?.with_grad();
let mut opt = optim::AdamW::new(vec![w.clone()], 0.001);
let mut scaler = GradScaler::new(128., 2000)?;
opt.zero_grad();
let loss = autocast(Precision::F16, || x.matmul(&w).square().mean_all());
scaler.scale(&loss).backward();
let updated = scaler.step(&mut opt);
assert!(updated);
# Ok::<(), String>(())
```

The scaler unscales gradients, skips the whole update on overflow and adjusts the scale. `step_with` accepts a callback for clipping after unscaling. Save the scaler with Serde alongside optimizer state.

The GPU check reads one f32 flag per device. Probe support before training, especially for BF16. The Metal kernels require Apple GPU family 7 or later and BF16 needs Metal 3.1. CUDA BF16 products require compute capability 8.0 or later.

## Higher-order derivatives

Use `autograd::grad_create_graph` to differentiate a gradient again, or compute a Hessian-vector product directly. Both return an optional tensor per input and leave leaf gradients untouched.

```rust
use rstorch::{autograd::{grad_create_graph, hessian_vector_product}, Tensor};
let x = Tensor::of_slice(&[2., 3.]).with_grad();
let loss = x.pow(3.).sum_all();
let dx = grad_create_graph(&loss, &[&x], None)?.remove(0).unwrap();
assert_eq!(dx.to_vec(), [12., 27.]);
let direction = Tensor::of_slice(&[1., -1.]);
let hv = hessian_vector_product(&loss, &[&x], &[&direction])?;
assert_eq!(hv[0].as_ref().unwrap().to_vec(), [12., -18.]);
# Ok::<(), String>(())
```

The [derivative tests](tests/higher_order.rs) cover repeated differentiation, shared parameters, losses and dense linear algebra. [Neural layer tests](tests/neural_derivatives.rs) compare Hessian products with finite differences.

Use `Tensor::from_op_with_vjp` for a custom operation with a differentiable backward rule. A custom `from_op` alone supports first-order gradients. Missing higher-order rules and undefined higher derivatives such as the vector norm at zero return errors.

## Train across devices

The [data-parallel example](examples/data_parallel.rs) shards 257 samples and fits the same linear model on each worker. Run any of these configurations from the crate root.

```sh
cargo run --locked --release --example data_parallel
cargo run --locked --release --features metal --example data_parallel -- host cpu metal
cargo run --locked --release --features cuda --example data_parallel -- host cuda:0 cuda:1
cargo run --locked --release --features nccl --example data_parallel -- nccl cuda:0 cuda:1
```

`distributed::run_on_devices` creates one thread per rank in a single process. Assign each GPU to one rank.

`Backend::Host` stages collective data on the CPU. `Backend::Nccl` requires CUDA and a discoverable `libnccl.so` from the NCCL development package. It groups broadcasts and reductions on contiguous CUDA buffers. A missing library or invalid group returns an error.

Create a separate model on each rank. `DistributedDataParallel::with_group` moves the model and broadcasts rank zero's parameters and buffers. Build the optimizer afterward.

Call `broadcast_buffers()` before a forward pass to refresh running statistics. Call `sync_gradients()` after backward for equal batches or `sync_gradients_weighted(local_samples)` for unequal nonempty batches with mean losses. With loss scaling, start all ranks at the same scale and synchronize gradients before `scaler.step` so they agree on skipped steps.

All ranks must call collectives in the same order with matching parameter names, shapes and active gradients. Timeouts bound the rendezvous and waiting for NCCL responses. A stalled driver call can continue in its worker thread.

### Separate processes on one machine

The [multiprocess example](examples/multi_process.rs) starts two independent
workers with unequal shards. Each prints its process ID and learned weights.

```sh
cargo run --locked --release --example multi_process
cargo run --locked --release --features metal --example multi_process -- metal
cargo run --locked --release --features cuda --example multi_process -- cuda
cargo run --locked --release --features nccl --example multi_process -- nccl
```

On Unix, create a `distributed::LocalRendezvous` per launch. Its `command`
method sets `RANK`, `LOCAL_RANK`, `WORLD_SIZE` and `RSTORCH_SOCKET`.
Workers join with `ProcessGroup::from_env(device, backend, timeout)`.
Use 1–64 trusted local ranks. A private Unix socket carries coordination
messages. Host mode streams tensor data over the socket. NCCL keeps the
collective payload on CUDA devices. The Metal example pairs CPU and Metal.

If a worker dies during an update, stop the group and restore every rank
from the same checkpoint. The protocol cannot roll back a partially
applied optimizer step. Use a supervisor for driver hangs.

## Move weights between Rust and PyTorch

Define the same model on each side. Python can write its state with `safetensors.torch.save_file(model.state_dict(), "model.safetensors")`. Rust loads it with `model.load("model.safetensors")?` and writes it back with `model.save("updated.safetensors")?`.

The loader validates names, shapes and dtypes before loading. It accepts f32 weights and buffers, plus scalar i64 BatchNorm counters up to 2²⁴. Sequential layers use names like `0.weight`.

For mixed FP16, BF16 and f32 SafeTensors, use `nn::checkpoint::load_cast(&mut model, path)?`. To export a smaller file, use `nn::checkpoint::save_as(&model, path, nn::checkpoint::WeightDtype::F16)?`. Checkpoint conversion is independent of autocast. Loaded weights use f32 storage.

The legacy JSON format uses positional keys and only stores flattened values. Optimizer state is separate and can be serialized with Serde using `optimizer.state_dict()`.

Run the [live comparison](scripts/parity.py) to check both directions. It runs five AdamW steps in each framework on the same inputs and checks logits, loss, input and parameter gradients, Hessian-vector products and final weights. Add `--mixed` to check reduced-precision products, activations and their gradients. Python is only needed for these optional comparisons.

```sh
uv run --python 3.12 --with torch --with safetensors --with numpy scripts/parity.py
```

## Coverage

| Area | Implemented |
| --- | --- |
| Tensors | Dense f32, broadcasting, batched matrix products, strided permutations, reshape, indexing, gather, split, concatenate, stack, reductions, top-k and sorting |
| Autograd | Reverse mode, higher-order derivatives, custom vector-Jacobian products, explicit upstream gradients, `autograd::grad`, shared weights, `retain_grad`, `detach` and thread-local `no_grad` |
| Layers | Linear, Sequential, Flatten, activations, Dropout, Conv2d, max/average pooling, BatchNorm1d/2d, LayerNorm, Embedding, multi-head attention, GRU and LSTM |
| Training | Cross entropy with class indices or probability labels, BCE with logits, L1, MSE, SGD with momentum and Nesterov, Adam, AdamW, gradient clipping and StepLR |
| Sparse matrices | CPU COO and CSR, duplicate coalescing, transpose and sparse × dense products with gradients for values and dense inputs. See [the example](src/sparse.rs). |
| Linear algebra | Single and batched solve, inverse, determinant and Cholesky, plus a flattened L2 norm |
| Data | Seeded mini-batches via `TensorDataset`, example-based DataLoader, distributed sampling and MNIST |
| Parallelism | Threads and separate Unix processes on one machine with host or NCCL collectives. See the [process tests](tests/process_group.rs). |

### Porting details

* This Rust API covers a subset of PyTorch. It uses f32 tensor storage. Custom layers in `Sequential` must implement `Send + Sync`. Multi-node launchers, TorchScript and Python pickle files are unsupported.
* Rust indices use `usize`. Cross-entropy class targets are integer-valued f32 tensors. Mean-reduced losses keep the original shape `[1]`. Use `sum_all()` for a scalar or `sum_dim(-1, false)` for the last axis. Legacy `sum(-1, false)` sums the entire tensor.
* `Tensor::clone()` shares storage and gradient identity. Use `to_vec()` for a copy or `data()` for an immutable snapshot in logical order. A transpose creates a view. Reading a non-contiguous view as a flat buffer materializes it. Matrix products can read last-two-axis transposes directly.
* `Tensor::device` now holds a `Device`. Use `device.name()` to obtain its canonical name. `Tensor::grad()` replaces the old public gradient field. Raw `CTensor` pointers and the native build script are gone. Use `set_requires_grad(false)` to freeze a shared leaf. Constructors and layer forwards validate inputs with `Result` where indicated. Invalid dimensions on infallible tensor operations panic.
* Convolution and pooling use square kernels. Attention accepts matching batch dimensions and supports causal masking. Recurrent layers run forward in time and expect batch-first or unbatched sequences.

## Performance and verification

The [benchmark results](BENCHMARKS.md) separate matrix arithmetic, views and materialized copies. Run `cargo run --locked --release --example bench` on this checkout or `./scripts/compare.sh` to compare it with the original C++ backend. Set `RAYON_NUM_THREADS` to control the worker pool.

Run `cargo test --locked` for offline checks, including the training loop above. The [test guide](tests/README.md) covers release checks, PyTorch comparisons and numerical gradient tests. The [architecture map](map.mermaid) follows the data from a mini-batch to a weight update.

## License

MIT
