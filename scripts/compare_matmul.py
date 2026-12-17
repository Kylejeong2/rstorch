"""Compare the same f32 matrix products, warmups and loop lengths on one device."""
import argparse
import json
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import torch


def matrix(m, n, device):
    host = ((torch.arange(m * n) % 37).float() - 18).reshape(m, n) / 37
    return host.to(device)


def elapsed_us(x, w, iterations, synchronize):
    def run():
        for _ in range(iterations):
            x @ w
        synchronize()

    run()
    samples = []
    for _ in range(7):
        start = time.perf_counter_ns()
        run()
        samples.append((time.perf_counter_ns() - start) / 1e3 / iterations)
    return statistics.median(samples)


def compare(backend, rounds):
    device = "mps" if backend == "metal" else backend
    if device == "cpu":
        def synchronize():
            pass
    else:
        engine = getattr(torch, device)
        if not engine.is_available():
            raise SystemExit(f"PyTorch reports {device} unavailable")
        synchronize = engine.synchronize

    features = [] if device == "cpu" else ["--features", backend]
    rust = {}
    python = {}
    errors = {}
    print(f"PyTorch {torch.__version__}, {device}, f32, {rounds} rounds")
    if device == "cpu":
        print(f"PyTorch intra-op threads: {torch.get_num_threads()}")
    for _ in range(rounds):
        with tempfile.TemporaryDirectory() as tmp:
            raw = subprocess.check_output(
                [
                    "cargo", "run", "--quiet", "--release", "--locked", *features,
                    "--example", "bench_matmul", "--", backend, tmp,
                ],
                text=True,
            )
            for line in raw.splitlines():
                row = json.loads(line)
                m, k, n = row["shape"]
                shape = f"{m}x{k}x{n}"
                x, w = matrix(m, k, device), matrix(k, n, device)
                us = elapsed_us(x, w, row["iterations"], synchronize)
                rust.setdefault(shape, []).append(row["median_us"])
                python.setdefault(shape, []).append(us)

                # Readback and full-array correctness checks are outside timing.
                data = bytearray((Path(tmp) / f"{shape}.f32").read_bytes())
                actual = torch.frombuffer(data, dtype=torch.float32).view(m, n)
                expected = (x @ w).cpu()
                torch.testing.assert_close(actual, expected, atol=5e-4, rtol=1e-4)
                error = (actual - expected).abs().max().item()
                errors[shape] = max(errors.get(shape, 0), error)
    print("M x K x N           rstorch (us)  PyTorch (us)   ratio   max abs error  rounds faster")
    for shape, durations in rust.items():
        a = statistics.median(durations)
        b = statistics.median(python[shape])
        wins = sum(x < y for x, y in zip(durations, python[shape]))
        print(f"{shape:18} {a:12.3f} {b:13.3f} {b/a:6.2f}x {errors[shape]:14.3g} {wins:5}/{rounds}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("cpu", "metal", "cuda"))
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("rounds must be positive")
    compare(args.backend, args.rounds)
