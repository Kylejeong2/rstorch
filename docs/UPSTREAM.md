# Running PyTorch tests against rstorch

[`scripts/upstream.py`](../scripts/upstream.py) runs selected generated Python
`unittest` methods from [PyTorch 2.15.0](https://github.com/pytorch/pytorch/tree/d0f2af8b66b20da4baa50644c0cd3f887a2eae2e/test).
Each test runs twice with the same seeds. The first run establishes the original
PyTorch result. The second routes the operation under test through a persistent
[Rust worker](../examples/upstream.rs). The test bodies, upstream input
generators, decorators, assertions and tolerances stay unchanged.

## Reproduce

From the crate root, using Python 3.12 and Rust, run

```sh
python3.12 -m venv target/upstream-env
target/upstream-env/bin/python -m pip install -r scripts/upstream-requirements.txt
target/upstream-env/bin/python scripts/upstream.py --strict --report target/upstream/report.json
```

The runner checks the installed PyTorch Git revision, downloads four test modules
to `target/upstream/` and checks their SHA-256 digests before execution. Cached
files are checked on every run. Use `--offline` to require the cached files.
Cargo needs the locked Rust dependencies and builds the worker in release mode.

To list individual tests, repeat one, or try a GPU, run

```sh
py=target/upstream-env/bin/python
"$py" scripts/upstream.py --offline --list
"$py" scripts/upstream.py --offline --strict --select '*_eager_matmul_cpu_float32'
"$py" scripts/upstream.py --offline --strict --device metal --report target/upstream/metal.json
"$py" scripts/upstream.py --offline --strict --device cuda --report target/upstream/cuda.json
```

Each device flag enables the corresponding Cargo feature. The worker requires
that adapter to be available. The upstream fixture and reference still run on
CPU with float32 inputs. As elsewhere in rstorch, an operation may use the host
implementation for unsupported device kernels.

## Coverage

The pinned selection covers 59 OpInfos. The following results were observed
with both the CPU and Metal workers on an Apple M4 Pro. Each row counts generated
test methods. An individual method can exercise many input samples.

| Upstream module | What the upstream test compares | Passed | Skipped |
| --- | --- | ---: | ---: |
| [Unary ufuncs](https://github.com/pytorch/pytorch/blob/d0f2af8b66b20da4baa50644c0cd3f887a2eae2e/test/test_unary_ufuncs.py) | Normal, small, large and extremal inputs against NumPy or SciPy, plus domain checks | 72 | 0 |
| [Binary ufuncs](https://github.com/pytorch/pytorch/blob/d0f2af8b66b20da4baa50644c0cd3f887a2eae2e/test/test_binary_ufuncs.py) | Reference numerics and broadcasting for add, subtract and power | 15 | 0 |
| [Reductions](https://github.com/pytorch/pytorch/blob/d0f2af8b66b20da4baa50644c0cd3f887a2eae2e/test/test_reductions.py) | Scalar, small, repeated and extremal values against reference reductions | 26 | 2 |
| [Eager variant consistency](https://github.com/pytorch/pytorch/blob/d0f2af8b66b20da4baa50644c0cd3f887a2eae2e/test/test_ops.py#L1355-L1480) | Rust method results and first-input gradients against PyTorch functions | 59 | 0 |

Both runs matched the PyTorch baseline with 172 passes, two [upstream variance
skips](https://github.com/pytorch/pytorch/blob/d0f2af8b66b20da4baa50644c0cd3f887a2eae2e/torch/testing/_internal/common_methods_invocations.py#L22509-L22511),
zero failures and zero unsupported selectors. Each run completed 919 Rust
forward requests and 485 backward requests. Expected warnings include NumPy
overflow on extreme values and degrees of freedom for single-element variance.

## How to interpret the results

- Numerical reference tests replace the selected `OpInfo.op` callable with the
  worker adapter. The eager consistency test replaces `OpInfo.method_variant`,
  preserving the PyTorch function as the reference. Both substitutions are
  scoped to a single test.
- `torch.autograd.Function` passes the upstream gradient to the worker. Rust
  rebuilds the differentiable operation on saved operands and calls
  `rstorch::autograd::grad`. The upstream consistency assertion checks the first
  input gradient for a summed output. It does not check all operands or higher
  derivatives.
- The transport sends dense logical values as little-endian float32. It
  preserves nonfinite values and signed zero. It materializes noncontiguous
  inputs, so these tests do not establish stride, aliasing or in-place semantics.
  Multi-axis reductions use rstorch permutations and reshaping. Batched
  linear algebra accepts matching batch shapes.
- The report separates failures, upstream skips and unsupported adapter cases.
  A passing selector must invoke Rust. Eager consistency must also invoke Rust
  backward. Failures or unmatched selectors exit nonzero. `--strict` rejects
  unsupported cases, partial OpInfo sample selection, unexpected skips and
  runs with zero passing selectors.
- These counts describe the explicit float32 selection. They do not cover the
  full PyTorch suite, Python API compatibility or performance. Use
  `cargo test --locked --test upstream` for the corresponding Rust regressions
  without a Python installation.
