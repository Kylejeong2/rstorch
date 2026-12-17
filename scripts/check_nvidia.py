"""Run the committed CUDA/NCCL tests on a short-lived pair of NVIDIA GPUs.

Run from the repository root with an explicitly selected personal Modal profile.
Only the committed Rust sources, manifests, README, tests, comparison scripts and examples are sent.
Building runs on CPU. The GPU job has a five-minute deadline and no retries.
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import modal


def check():
    import os
    import subprocess
    import sys

    os.chdir("/rstorch")
    os.environ["RUST_BACKTRACE"] = "1"
    os.environ["CARGO_NET_OFFLINE"] = "true"
    os.environ["NCCL_DEBUG"] = "WARN"

    def run(*args):
        print("+", *args, flush=True)
        subprocess.run(args, check=True, timeout=90)

    run("nvidia-smi", "--query-gpu=index,name,driver_version,memory.total", "--format=csv")
    flags = ["--release", "--locked", "--features", "nccl"]
    run("cargo", "test", *flags, "--lib", "device::cuda::tests", "--",
        "--include-ignored", "--test-threads=1")
    targets = ["devices", "amp", "mixed_ops", "multi_device", "higher_order", "inference", "process_group"]
    for name in targets:
        run("cargo", "test", *flags, "--test", name, "--", "--include-ignored", "--test-threads=1")
    for _ in range(4):
        run("target/release/examples/data_parallel", "nccl", "cuda:0", "cuda:1")
    for _ in range(2):
        for mode in ("cuda", "nccl"):
            run("target/release/examples/multi_process", mode)
    run(sys.executable, "scripts/parity.py", "--device", "cuda", "--mixed")
    run(sys.executable, "scripts/upstream.py", "--device", "cuda", "--offline", "--strict")


def main():
    if sys.version_info[:2] != (3, 12):
        raise SystemExit("Use Python 3.12 to match the remote worker.")
    if not os.getenv("MODAL_PROFILE"):
        raise SystemExit("Select a Modal workspace with MODAL_PROFILE before running.")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    print(f"Checking revision {revision}", flush=True)
    app = modal.App("rstorch-nvidia-tests")
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "source.tar"
        subprocess.run(["git", "archive", "--format=tar", "-o", str(archive), revision,
                        "Cargo.toml", "Cargo.lock", "README.md", "src", "examples", "tests",
                        "scripts/parity.py", "scripts/upstream.py", "scripts/upstream-requirements.txt"],
                       check=True)
        requirements = subprocess.check_output(
            ["git", "show", f"{revision}:scripts/upstream-requirements.txt"], text=True
        ).splitlines()
        image = (
            modal.Image.from_registry("rust:1.96.0-slim-bookworm", add_python="3.12")
            .pip_install("nvidia-cuda-nvrtc-cu12==12.6.85", "nvidia-cublas-cu12==12.6.4.1",
                         "nvidia-nccl-cu12==2.25.1", extra_options="--target=/opt/cuda")
            .run_commands(
                "for lib in nvrtc cublas cublasLt nccl; do "
                "so=$(find /opt/cuda -name lib$lib.so.\\* | head -1); "
                "test -f \"$so\" && ln -s \"$so\" /usr/local/lib/lib$lib.so || exit 1; done; "
                "echo /opt/cuda/nvidia/*/lib | tr ' ' '\\n' >/etc/ld.so.conf.d/cuda.conf; ldconfig"
            )
            .pip_install("torch==2.15.0+cpu", extra_index_url="https://download.pytorch.org/whl/cpu")
            .pip_install(*requirements, "safetensors==0.8.0")
            .add_local_file(archive, "/tmp/source.tar", copy=True)
            .run_commands(
                "mkdir /rstorch && cd /rstorch && tar xf /tmp/source.tar && "
                "python -u scripts/upstream.py --list >/dev/null && "
                "cargo test --locked --release --features nccl --lib --tests --no-run && "
                "cargo build --locked --release --features nccl --examples && "
                "cargo build --locked --release --features cuda --example parity --example upstream"
            )
        )
        worker = app.function(
            image=image, gpu="L4:2", cpu=2, retries=0, max_containers=1, timeout=300,
            scaledown_window=2, serialized=True, include_source=False,
        )(check)
        with modal.enable_output(), app.run():
            worker.remote()


if __name__ == "__main__":
    main()
