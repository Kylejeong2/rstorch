#!/bin/sh
# Test the artifact a service would consume without inheriting dev dependencies.
set -eu
cd "$(dirname "$0")/.."
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target}"
cargo package --locked
version=$(awk -F '"' '/^version = / { print $2; exit }' Cargo.toml)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
tar -xzf "$CARGO_TARGET_DIR/package/rstorch-$version.crate" -C "$tmp"
cd "$tmp"
mv "rstorch-$version" library
cp library/Cargo.lock .
mkdir src
cp library/examples/service.rs src/main.rs
cat >Cargo.toml <<'TOML'
[package]
name = "service-consumer"
edition = "2021"
version = "0.0.0"

[dependencies]
rstorch = { path = "library", default-features = false }
TOML
output=$(RSTORCH_DEVICE=cpu cargo run --offline)
test "$output" = '[-2.0, 2.0]'
echo "Verified rstorch $version as an external dependency"
