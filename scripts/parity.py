"""Cross-check a Rust training run against PyTorch. Run from the crate root."""
import argparse
import json
import os
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "metal", "cuda"), default="cpu")
    parser.add_argument("--mixed", action="store_true", help="also check FP16 and BF16 products, activations and gradients")
    args = parser.parse_args()
    features = [] if args.device == "cpu" else ["--features", args.device]
    torch.manual_seed(42)
    model = nn.Sequential(
        nn.Linear(8, 16), nn.GELU(), nn.LayerNorm(16), nn.Linear(16, 4)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, foreach=False)
    errors = defaultdict(float)

    def check(name, actual, expected):
        if not isinstance(actual, torch.Tensor):
            actual = torch.tensor(actual).view_as(expected)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
        delta = (actual - expected.detach()).abs().max().item()
        errors[name] = max(errors[name], delta)

    with tempfile.TemporaryDirectory() as tmp:
        before, after = [str(Path(tmp) / f"{key}.safetensors") for key in ("in", "out")]
        save_file(model.state_dict(), before)
        rows = subprocess.check_output(
            ["cargo", "run", "--release", "--locked", *features, "--example", "parity",
             "--", before, after, *(["--mixed"] if args.mixed else [])], text=True, env={**os.environ, "RSTORCH_DEVICE": args.device}
        ).splitlines()
        assert len(rows) == (8 if args.mixed else 6)
        for step, row in enumerate(rows[:5]):
            rust = json.loads(row)
            optimizer.zero_grad()
            x = ((torch.arange(96, dtype=torch.float32) + step) / 13).sin()
            x = x.reshape(12, 8).requires_grad_()
            y = (torch.arange(12) + step) % 4
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y)
            dx, = torch.autograd.grad(loss, x, create_graph=True)
            direction = torch.arange(x.numel()).view_as(x) / 96
            hvp, = torch.autograd.grad(dx, x, direction, retain_graph=True)
            check("input Hessian product", rust["input_hvp"], hvp)
            loss.backward()
            check("logits", rust["logits"], logits)
            check("loss", rust["loss"], loss)
            check("input gradients", rust["input_grad"], x.grad)
            assert set(rust["grad"]) == set(dict(model.named_parameters()))
            for name, param in model.named_parameters():
                check("parameter gradients", rust["grad"][name], param.grad)
            optimizer.step()

        updated = load_file(after)
        for name, param in model.state_dict().items():
            check("updated weights", updated[name], param)
        model.load_state_dict(updated, strict=True)
        model.eval()
        with torch.no_grad():
            request = torch.arange(256).float().view(32, 8) / 128 - 1
            check("service scores", json.loads(rows[5])["scores"], model(request))

    if args.mixed:
        # Mirror rstorch's FP32 output and accumulation policy in PyTorch.
        # The saved input and upstream operands are rounded before each product.
        for row, dtype in zip(rows[6:], (torch.float16, torch.bfloat16)):
            rust = json.loads(row)

            def operand(m, n):
                x = ((torch.arange(m * n) % 37).float() - 18) / 37
                return x.reshape(m, n).to(dtype).float()

            x = operand(19, 33).requires_grad_()
            w = operand(17, 33).requires_grad_()
            y = x @ w.T
            y.backward(operand(19, 17))
            for name, tensor in [("product", y), ("dx", x.grad), ("dw", w.grad)]:
                check(f"{dtype} {name}", rust[name], tensor)

            # Explicit quantization has an identity derivative. Keep the backward
            # pass in FP32, including gradients through the broadcast operand.
            def rounded(v):
                return v + (v.to(dtype).float() - v).detach()

            z = torch.tensor([[-1.1726, 0.1348, 0.7942], [2.0158, 3.71, -4.021]], requires_grad=True)
            bias = torch.tensor([1.391, 0.1728, 1.066], requires_grad=True)
            added = rounded(rounded(z) + rounded(bias))
            gated = rounded(rounded(nn.functional.silu(added)) * rounded(bias))
            activated = rounded(nn.functional.gelu(gated))
            activated.sum().backward()
            for name, tensor in [("activated", activated), ("dz", z.grad), ("db", bias.grad)]:
                check(f"{dtype} {name}", rust[name], tensor)

    print(f"Passed 5 rstorch {args.device} AdamW steps against PyTorch {torch.__version__} on CPU")
    for name, value in errors.items():
        print(f"{name:22} max absolute error {value:.3g}")


if __name__ == "__main__":
    main()
