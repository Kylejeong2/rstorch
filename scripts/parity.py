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
             "--", before, after], text=True, env={**os.environ, "RSTORCH_DEVICE": args.device}
        ).splitlines()
        assert len(rows) == 5
        for step, row in enumerate(rows):
            rust = json.loads(row)
            optimizer.zero_grad()
            x = ((torch.arange(96, dtype=torch.float32) + step) / 13).sin()
            x = x.reshape(12, 8).requires_grad_()
            y = (torch.arange(12) + step) % 4
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y)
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

    print(f"Passed 5 rstorch {args.device} AdamW steps against PyTorch {torch.__version__} on CPU")
    for name, value in errors.items():
        print(f"{name:22} max absolute error {value:.3g}")


if __name__ == "__main__":
    main()
