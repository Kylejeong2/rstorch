# Using rstorch in a Rust service

Start with a model that takes one dense, batched f32 input and returns one
dense, batched f32 output. The [service example](../examples/service.rs)
loads weights, runs inference on another thread and replaces a model. The
default build needs neither Python nor a GPU.

```sh
cargo run --release --locked --example service
RSTORCH_DEVICE=metal cargo run --release --locked --features metal --example service
RSTORCH_DEVICE=cuda:0 cargo run --release --locked --features cuda --example service
```

With no arguments the first request returns `[5., 10.]` and the example
prints `[-2., 2.]` after reloading. To use your own checkpoint, append
`-- path/to/model.safetensors`. This example expects one tensor named
`weight` with shape `[1, 2]`, such as a PyTorch `Linear(2, 1, bias=False)`.
Recreate a different architecture with the corresponding Rust modules
before loading its state. SafeTensors contains weights, not executable code.

## Integrate a handler

```rust
use rstorch::{
    inference::{Session, SessionConfig},
    nn::{checkpoint, Linear},
};
use std::sync::Arc;

fn load(bytes: &[u8]) -> Result<Arc<Session>, Box<dyn std::error::Error>> {
    let mut model = Linear::new(8, 3, true);
    checkpoint::load_bytes(&mut model, bytes, false)?;
    let config = SessionConfig::new(&[8], &[3], 32, 4);
    Ok(Arc::new(Session::new(model, config)?))
}
```

* Keep the model and dimensions under application control. Authenticate
  checkpoint provenance and bound file, request and decompressed body sizes
  before decoding. The example caps its tiny checkpoint at 64 KiB. Pass
  `true` to `load_bytes` to convert FP16 and BF16 tensors to FP32.
* Share an `Arc<Session>`. Call `session.predict(&flat_input)` from a
  bounded blocking worker pool. The example configuration accepts 1–32
  examples of eight numbers, returns three scores per example and admits
  four calls concurrently. A call is synchronous. Set application deadlines
  and budget for CPU worker threads and GPU memory. A timeout in an HTTP
  handler does not interrupt a kernel.
* Each request supplies its own batch. The session does not combine requests.
  It runs in evaluation mode with gradients off. Set `config.device` and
  `config.precision` before construction. The defaults are CPU and FP32.
* Build the next model off the request path and call `session.reload(next)`.
  New requests see the replacement after validation and a one-example zero
  warm-up. Existing requests finish with their original weights. Serialize
  administrative reloads and budget memory for overlapping models. A failed
  reload leaves the previous model live.
* Custom modules must be `Send + Sync`, propagate evaluation mode, and
  expose every parameter and persistent buffer through the corresponding
  immutable and mutable accessors. Hidden state or side effects in a custom
  forward pass are the module author's responsibility.

| Result | Suggested handling |
| --- | --- |
| `InvalidInput` | Reject an incomplete, empty, oversized or nonfinite batch. |
| `Busy` | Shed load or apply bounded backoff. Avoid an unbounded retry queue. |
| `InvalidConfig` | Reject configuration before routing traffic. |
| `Model(_)`, `InvalidOutput` | Record the failing version and return a generic error. Avoid exposing model details. |
| `Unhealthy` | Stop routing to this generation after a panic. Reload a known-good model or restart the worker. |

A panic with unwinding enabled can retire a model. An allocation failure,
abort, process crash or hung driver can still require a supervisor.
Use process isolation when a worker must be forcibly replaced.

## Qualify a deployment

1. Pin a reviewed Git revision and the service's Cargo.lock. Run
   `./scripts/check_package.sh` on a clean checkout. It builds a crate
   archive and runs the example in a separate Cargo project with only
   rstorch as a direct dependency.
2. Compare real model outputs and decision thresholds with your existing
   service, including edge cases, maximum batches and each target precision.
   The [upstream tests](UPSTREAM.md) cover selected operators. They cannot
   certify a particular model or replace application fixtures.
3. Exercise failed reloads, overload and worker restarts. Track latency
   percentiles, memory, rejected calls and model versions during sustained
   load. Check host transfers with `rstorch::device::readback_bytes()` on
   the executing thread. Measure end-to-end latency on the deployment GPU.
4. Shadow requests or canary a small share of traffic with a verified
   rollback artifact. Expand only after quality and resource targets hold.

This library implements a subset of PyTorch. Python modules, pickle archives,
TorchScript programs, arbitrary dtype semantics and custom PyTorch operators
require porting. Some GPU operators transfer to the CPU. Tensor APIs outside
the service boundary can panic on invalid dimensions.
