#!/bin/sh
# Exercise the same public API in both revisions without changing the checkout.
set -eu
cd "$(dirname "$0")/.."
baseline=${1:-c0958b9}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
git archive "$baseline" > "$tmp/base.tar"
tar -xf "$tmp/base.tar" -C "$tmp"
mkdir -p "$tmp/examples"
cp examples/bench.rs "$tmp/examples/bench.rs"
printf 'Baseline %s\n' "$baseline"
(cd "$tmp" && cargo run --release --locked --example bench)
printf '\nCurrent checkout\n'
cargo run --release --locked --example bench
