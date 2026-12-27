#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
lib="$PWD/.build/install"
out="$PWD/.build/v2"
if [[ ! -f "$lib/lib/libmlx.a" || ! -f "$lib/lib/mlx.metallib" ]]; then
    echo "Build the MLX libraries first with bash rust-mlx/build.sh" >&2
    exit 1
fi
mkdir -p "$out"
clang++ -std=c++20 -O3 -I"$lib/include" -c v2/graph.cpp -o "$out/graph.o"
rustc --edition=2021 -O v2/pilot.rs -C "link-arg=$out/graph.o" \
    -L "native=$lib/lib" -l dylib=c++ -C link-arg=-lmlx -C link-arg=-ljaccl \
    -l framework=Metal -l framework=Foundation -l framework=QuartzCore \
    -l framework=IOKit -l framework=Accelerate -o "$out/pilot-run"
ln -sfn "$lib/lib/mlx.metallib" "$out/mlx.metallib"
