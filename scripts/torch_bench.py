"""Compare CPU matrix multiplication and complete training steps through the two public APIs."""
import json
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn


def matrix(m, n):
    return ((torch.arange(m * n) % 37).float() - 18).reshape(m, n) / 37


def elapsed_us(x, w):
    x @ w
    iterations = max(1, min(10_000, 30_000_000 // (x.numel() * w.size(1))))
    samples = []
    for _ in range(7):
        start = time.perf_counter_ns()
        for _ in range(iterations):
            x @ w
        samples.append((time.perf_counter_ns() - start) / iterations / 1e3)
    return statistics.median(samples)


def training():
    model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "initial.safetensors")
        raw = subprocess.check_output(
            ["cargo", "run", "--release", "--locked", "--example", "bench_train", "--", path],
            text=True,
        )
        result = json.loads(raw)
        model.load_state_dict(load_file(path))

    x = (torch.arange(128 * 784).square() % 65537).view(128, 784).float() / 32768 - 1
    y = torch.arange(128) % 10
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    def step():
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(model(x), y)
        loss.backward()
        value = loss.item()
        optimizer.step()
        return value

    first = step()
    samples = []
    for _ in range(7):
        start = time.perf_counter_ns()
        for _ in range(20):
            last = step()
        samples.append((time.perf_counter_ns() - start) / 20 / 1e3)
    torch.testing.assert_close(
        torch.tensor([first, last]),
        torch.tensor([result["initial_loss"], result["last_loss"]]),
        atol=2e-6,
        rtol=2e-5,
    )
    print(f"{'Adam step':20} {result['step_us']:12.3f} {statistics.median(samples):13.3f}")
    print(
        f"PyTorch loss {first:.8f} -> {last:.8f}, "
        f"rstorch {result['initial_loss']:.8f} -> {result['last_loss']:.8f}"
    )


def main():
    rows = subprocess.check_output(
        ["cargo", "run", "--release", "--locked", "--example", "bench"], text=True
    ).splitlines()
    print(f"PyTorch {torch.__version__} CPU, {torch.get_num_threads()} intra-op threads")
    print("m x k x n            rstorch (us)  PyTorch (us)")
    for line in rows:
        if not line.startswith("matmul "):
            continue
        _, shape, rust_us, _ = line.split()
        m, k, n = map(int, shape.split("x"))
        torch_us = elapsed_us(matrix(m, k), matrix(k, n))
        print(f"{shape:20} {float(rust_us):12.3f} {torch_us:13.3f}")
    training()


if __name__ == "__main__":
    main()
