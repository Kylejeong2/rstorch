"""Run pinned, unmodified PyTorch unittest selectors against torch and rstorch."""

import argparse
import fnmatch
import hashlib
import importlib.util
import json
import math
import os
import random
import subprocess
import sys
import unittest
import urllib.request
from collections import Counter
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

REVISION = "d0f2af8b66b20da4baa50644c0cd3f887a2eae2e"
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "target" / "upstream"
SOURCES = {
    "test_unary_ufuncs": "1d0142d16debf21856e760cc2536cfebf3db5cbb88a5b9ad42b8bd291f7899a8",
    "test_binary_ufuncs": "0ee95d011d575408a4af2b4c48c4e5274aae03c5725bb8b20803f2c80f6048e9",
    "test_reductions": "0cdd8d5f15ea31c2387f9961f6db588e154ceb9ec6dddf1b70017a125620a9fd",
    "test_ops": "7b7973a5b4283963a1cddd5f21aa521a767aee765cf124268d6fa87cd31f4cd8",
}
# Upstream variance decorators skip these two checks for every device and dtype.
UPSTREAM_SKIPS = {
    "test_reductions.TestReductionsCPU.test_ref_small_input_var_cpu_float32",
    "test_reductions.TestReductionsCPU.test_ref_duplicate_values_var_cpu_float32",
}
UNARY = """
abs cos erf exp log log1p neg reciprocal rsqrt sigmoid sin sqrt square tanh
nn_functional_relu nn_functional_silu nn_functional_softplus
""".split()
BINARY = ["add", "sub", "pow"]
REDUCTIONS = ["mean", "sum", "prod", "amax", "amin", "std", "var"]
VARIANTS = (
    UNARY
    + BINARY
    + REDUCTIONS
    + """
mul div_no_rounding_mode dot mv mm bmm matmul nn_functional_linear
nn_functional_gelu nn_functional_leaky_relu softmax log_softmax logsumexp cumsum
reshape flatten permute transpose t unsqueeze squeeze expand cat stack
gather index_select narrow select linalg_det linalg_inv linalg_solve linalg_cholesky
""".split()
)


def load_suite(name, offline):
    path = CACHE / f"{name}.py"
    if path.exists():
        source = path.read_bytes()
    elif offline:
        raise SystemExit(f"Missing cached upstream source {path}")
    else:
        url = f"https://raw.githubusercontent.com/pytorch/pytorch/{REVISION}/test/{name}.py"
        with urllib.request.urlopen(url, timeout=60) as response:
            source = response.read()
    if hashlib.sha256(source).hexdigest() != SOURCES[name]:
        raise SystemExit(f"SHA-256 mismatch for {name} at {REVISION}")
    if not path.exists():
        path.write_bytes(source)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    # Execute exactly the verified bytes, without reading a cached .pyc.
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def cases(offline):
    # Import after parsing the runner's arguments: common_utils parses sys.argv.
    from torch.testing._internal.common_methods_invocations import op_db

    operations = {op.formatted_name: op for op in op_db}
    groups = [
        (
            "test_unary_ufuncs",
            "TestUnaryUfuncsCPU",
            UNARY,
            [
                "reference_numerics_normal",
                "reference_numerics_small",
                "reference_numerics_large",
                "reference_numerics_extremal",
                "float_domains",
            ],
        ),
        (
            "test_binary_ufuncs",
            "TestBinaryUfuncsDeviceCPU",
            BINARY,
            [
                "reference_numerics",
                "reference_numerics_small_values",
                "reference_numerics_large_values",
                "reference_numerics_extremal_values",
                "broadcasting",
            ],
        ),
        (
            "test_reductions",
            "TestReductionsCPU",
            REDUCTIONS,
            [
                "ref_scalar_input",
                "ref_small_input",
                "ref_duplicate_values",
                "ref_extremal_values",
            ],
        ),
        ("test_ops", "TestCommonCPU", VARIANTS, ["variant_consistency_eager"]),
    ]
    for module, cls, names, tests in groups:
        suite = getattr(load_suite(module, offline), cls)
        for name in names:
            matched = False
            for test in tests:
                method = f"test_{test}_{name}_cpu_float32"
                if hasattr(suite, method):
                    matched = True
                    yield suite, method, operations[name], module == "test_ops"
            if not matched:
                raise SystemExit(f"No upstream {module} selectors found for {name}")


def normalize(op, x, *args, **kwargs):
    """Map PyTorch argument spellings to Rust APIs. Never evaluate the operation here."""
    params = {"op": op}
    inputs = list(x) if isinstance(x, (tuple, list)) else [x]
    if kwargs.pop("dtype", None) not in (None, torch.float32):
        raise unittest.SkipTest("unsupported: non-float32 output")
    if op in REDUCTIONS or op == "logsumexp":
        dim = args[0] if args else kwargs.pop("dim", None)
        dims = [] if dim is None else [dim] if isinstance(dim, int) else list(dim)
        if len(dims) > 1:
            dims = [d % x.ndim for d in dims]
        keep = args[1] if len(args) > 1 else kwargs.pop("keepdim", False)
        params.update(dims=dims, keepdim=keep)
        if op in ("std", "var"):
            correction = kwargs.pop("correction", None)
            params["correction"] = (
                int(kwargs.pop("unbiased", True)) if correction is None else correction
            )
        args = args[2:]
    elif op in ("stack", "cat", "softmax", "log_softmax", "cumsum", "squeeze", "unsqueeze"):
        dim = args[0] if args else kwargs.pop("dim", None if op == "squeeze" else 0)
        params["dims"] = [] if dim is None else [dim]
        args = args[1:]
    elif op in ("gather", "index_select", "narrow", "select"):
        dim, index, *args = args
        params["dims"] = [dim]
        if op in ("gather", "index_select"):
            params.update(indices=index.flatten().tolist(), shape=list(index.shape))
        else:
            i = int(index)
            params["indices"] = [i if i >= 0 else x.shape[dim] + i]
            if op == "narrow":
                params["indices"].append(args.pop(0))
    elif op in ("reshape", "permute", "expand"):
        shape, *args = args
        if op == "permute":
            shape = [i % x.ndim for i in shape]
        if op == "expand":
            shape = [x.shape[i - len(shape)] if d == -1 else d for i, d in enumerate(shape)]
        params["shape"] = list(shape)
    elif op == "flatten":
        params["dims"] = [kwargs.pop("start_dim", 0), kwargs.pop("end_dim", -1)]
    elif op == "transpose":
        params["dims"] = list(args)
        args = ()
    elif op == "nn.functional.softplus":
        params.update(beta=kwargs.pop("beta", 1), threshold=kwargs.pop("threshold", 20))
    elif op == "nn.functional.gelu":
        params["approximate"] = kwargs.pop("approximate", "none") == "tanh"
    elif op == "nn.functional.leaky_relu":
        params["alpha"] = kwargs.pop("negative_slope", 0.01)
    elif op in ("add", "sub"):
        params["alpha"] = kwargs.pop("alpha", None)
    elif op == "linalg.cholesky":
        params["upper"] = kwargs.pop("upper", False)
    if kwargs or any(not isinstance(t, torch.Tensor) for t in args):
        raise ValueError(f"unmapped {op} arguments {args}, {kwargs}")
    inputs.extend(args)
    if any(t.dtype != torch.float32 or t.device.type != "cpu" for t in inputs):
        raise unittest.SkipTest("unsupported: requires a CPU float32 fixture")
    return params, inputs


class RustOperation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, worker, params, *inputs):
        ctx.worker = worker
        ctx.params = params
        ctx.save_for_backward(*inputs)
        (result,) = worker.call(params, inputs, backward=False)
        return result

    @staticmethod
    def backward(ctx, upstream):
        grads = ctx.worker.call(ctx.params, (*ctx.saved_tensors, upstream), backward=True)
        if len(grads) != len(ctx.saved_tensors):
            raise RuntimeError("wrong number of Rust gradients")
        return None, None, *grads


class Worker:
    def __init__(self, process):
        self.process = process
        self.calls = Counter()

    def call(self, params, tensors, backward):
        send, receive = self.process.stdin, self.process.stdout
        header = dict(params, shapes=[list(t.shape) for t in tensors], backward=backward)
        send.write((json.dumps(header, allow_nan=False) + "\n").encode())
        for t in tensors:
            send.write(t.detach().contiguous().numpy().astype("<f4", copy=False).tobytes())
        send.flush()
        line = receive.readline()
        if not line:
            raise RuntimeError("rstorch worker exited before responding")
        response = json.loads(line)
        if "error" in response:
            raise RuntimeError(response["error"])
        results = []
        for shape in response["shapes"]:
            data = receive.read(math.prod(shape) * 4)
            array = np.frombuffer(data, dtype="<f4").astype(np.float32, copy=True).reshape(shape)
            results.append(torch.from_numpy(array))
        self.calls["backward" if backward else "forward"] += 1
        return results


@contextmanager
def launch(device):
    cmd = ["cargo", "run", "--quiet", "--release", "--locked", "--example", "upstream"]
    if device != "cpu":
        cmd.extend(["--features", device])
    with subprocess.Popen(
        cmd + ["--", device], cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as process:
        yield Worker(process)
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError(f"rstorch worker exited with code {process.returncode}")


def run(suite, method):
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    result = unittest.TestResult()
    suite(method).run(result)
    failures = result.errors + result.failures + result.expectedFailures
    if failures:
        return {"status": "fail", "detail": failures[0][1]}
    # Some unittest versions record a decorator skip before startTest().
    # Never count an unexecuted method as a pass.
    if result.unexpectedSuccesses or (result.testsRun != 1 and not result.skipped):
        return {"status": "fail", "detail": "unexpected unittest result"}
    if result.skipped:
        reason = result.skipped[0][1]
        return {
            "status": "unsupported" if reason.startswith("unsupported:") else "skip",
            "detail": reason,
        }
    return {"status": "pass"}


def evaluate(worker, suite, method, op, variant):
    def rust(*args, **kwargs):
        params, inputs = normalize(op.name, *args, **kwargs)
        return RustOperation.apply(worker, params, *inputs)

    baseline = run(suite, method)
    worker.calls.clear()
    # For variant consistency retain the upstream torch function as oracle.
    # For numerical reference tests leave the NumPy/SciPy reference intact.
    with patch.object(op, "method_variant" if variant else "op", rust):
        rust_result = run(suite, method)
    if rust_result["status"] == "pass" and (
        not worker.calls["forward"] or (variant and not worker.calls["backward"])
    ):
        rust_result = {"status": "fail", "detail": "test did not execute the Rust implementation"}
    return {
        "selector": suite(method).id(),
        "torch": baseline,
        "rstorch": rust_result,
        "forward": worker.calls["forward"],
        "backward": worker.calls["backward"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "metal", "cuda"), default="cpu")
    parser.add_argument("--select", action="append", help="unittest ID glob, repeatable")
    parser.add_argument("--list", action="store_true", help="list matching selectors")
    parser.add_argument(
        "--offline", action="store_true", help="require the pinned files in target/upstream"
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="also reject unsupported selectors, unexpected skips and partial sample selection",
    )
    parser.add_argument("--report", type=Path, help="write JSON results with failure tracebacks")
    args = parser.parse_args()
    del sys.argv[1:]
    if torch.version.git_version != REVISION:
        raise SystemExit(
            f"Requires PyTorch 2.15.0 revision {REVISION}, got {torch.version.git_version}"
        )
    if args.strict and os.environ.get("PYTORCH_OPINFO_SAMPLE_INPUT_INDEX"):
        raise SystemExit("--strict requires all OpInfo samples for each selected test")
    CACHE.mkdir(parents=True, exist_ok=True)
    inventory = {row[0](row[1]).id(): row for row in cases(args.offline)}
    if args.strict and len(inventory) != 174:
        raise SystemExit(f"Expected 174 generated selectors for the pinned suite, got {len(inventory)}")
    selected = {}
    for pattern in args.select or ["*"]:
        matches = fnmatch.filter(inventory, pattern)
        if not matches:
            raise SystemExit(f"No matching upstream selectors for {pattern!r}")
        selected.update((name, inventory[name]) for name in matches)
    if args.list:
        for name in selected:
            print(name)
        return
    print(
        f"PyTorch {torch.__version__} {REVISION}, CPU float32 vs rstorch {args.device}", flush=True
    )
    rows = []
    with launch(args.device) as worker:
        for case in selected.values():
            row = evaluate(worker, *case)
            rows.append(row)
            for engine in ("torch", "rstorch"):
                result = row[engine]
                if result["status"] != "pass":
                    print(
                        engine,
                        row["selector"],
                        result["status"],
                        result.get("detail", ""),
                        flush=True,
                    )
    counts = {}
    for engine in ("torch", "rstorch"):
        tally = Counter(r[engine]["status"] for r in rows)
        counts[engine] = {k: tally[k] for k in ("pass", "fail", "skip", "unsupported")}
    print(f"{len(rows)} selectors. {counts}")
    print(
        f"Rust calls: {sum(r['forward'] for r in rows)} forward, {sum(r['backward'] for r in rows)} backward"
    )
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(
                {
                    "torch": torch.__version__,
                    "revision": REVISION,
                    "python": sys.version,
                    "packages": {pkg: version(pkg) for pkg in ("numpy", "scipy", "expecttest")},
                    "device": args.device,
                    "sources": SOURCES,
                    "counts": counts,
                    "tests": rows,
                },
                indent=2,
            )
            + "\n"
        )
    if any(c.get("fail") for c in counts.values()):
        raise SystemExit(1)
    if args.strict:
        for row in rows:
            if row["torch"]["status"] == row["rstorch"]["status"] == "pass":
                continue
            if (
                row["selector"] in UPSTREAM_SKIPS
                and row["torch"]["status"] == row["rstorch"]["status"] == "skip"
            ):
                continue
            raise SystemExit(f"Unexpected skip or unsupported selector: {row['selector']}")
        if not counts["rstorch"]["pass"]:
            raise SystemExit("No selectors executed against Rust")


if __name__ == "__main__":
    main()
