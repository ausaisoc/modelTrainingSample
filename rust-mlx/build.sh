#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
rev=e3bfb83227c593f289824ee011d1e13e1f44ceb7
if [[ ! -d .build/mlx-src ]]; then
  git clone --branch v0.33.0 --depth 1 https://github.com/ml-explore/mlx.git .build/mlx-src
fi
test "$(git -C .build/mlx-src rev-parse HEAD)" = "$rev"
xcrun metal --version
cmake -S .build/mlx-src -B .build/mlx -DCMAKE_BUILD_TYPE=Release -DMLX_BUILD_TESTS=OFF -DMLX_BUILD_EXAMPLES=OFF -DMLX_BUILD_BENCHMARKS=OFF -DMLX_BUILD_PYTHON_BINDINGS=OFF -DMLX_BUILD_GGUF=OFF -DMLX_BUILD_METAL=ON -DMLX_BUILD_CUDA=OFF -DMLX_BUILD_SAFETENSORS=ON -DBUILD_SHARED_LIBS=OFF -DCMAKE_INSTALL_PREFIX="$PWD/.build/install"
cmake --build .build/mlx -j "${JOBS:-8}"
cmake --install .build/mlx
cargo build --release --locked --manifest-path rust-mlx/Cargo.toml "$@"
cp .build/install/lib/mlx.metallib rust-mlx/target/release/
