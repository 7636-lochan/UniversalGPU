#!/bin/bash
# run_universal.sh -- compile a CUDA file and run it through the UniversalGPU runtime.
# Usage: ./run_universal.sh <file.cu>

set -euo pipefail

if [ $# -eq 0 ]; then
    echo "Usage: $0 <file.cu>" >&2
    exit 1
fi

INPUT="$(realpath "$1")"
BASENAME=$(basename "$INPUT" .cu)
BUILD_DIR="/tmp/ugpu_run_$$"
mkdir -p "$BUILD_DIR"

echo "=== [1/4] Compiling $INPUT to MLIR ==="
cd ~/ugpu/frontend/build
./cuda-launch-parser "$INPUT" -- > "$BUILD_DIR/$BASENAME.mlir"

echo "=== [2/4] Lowering to LLVM IR ==="
mlir-opt-22 "$BUILD_DIR/$BASENAME.mlir" \
  --convert-scf-to-cf \
  --convert-func-to-llvm \
  --convert-arith-to-llvm \
  --finalize-memref-to-llvm \
  --convert-cf-to-llvm \
  --reconcile-unrealized-casts \
  -o "$BUILD_DIR/${BASENAME}_llvm.mlir"

mlir-translate-22 "$BUILD_DIR/${BASENAME}_llvm.mlir" --mlir-to-llvmir -o "$BUILD_DIR/$BASENAME.ll"

echo "=== [3/4] Generating x86 binary ==="
llc-22 "$BUILD_DIR/$BASENAME.ll" -o "$BUILD_DIR/$BASENAME.s"
clang-22 "$BUILD_DIR/$BASENAME.s" ~/ugpu/runtime/driver.c -o "$BUILD_DIR/$BASENAME" -lm

echo "=== [4/4] Running with UniversalGPU runtime ==="
cd ~/ugpu/runtime/v2
LD_LIBRARY_PATH=$(pwd):${LD_LIBRARY_PATH:-} LD_PRELOAD=$(pwd)/libcudart.so.12:$(pwd)/libcublas.so.12 "$BUILD_DIR/$BASENAME"

echo ""
echo "=== UniversalGPU pipeline complete ==="
echo "  MLIR:    $BUILD_DIR/$BASENAME.mlir"
echo "  LLVM IR: $BUILD_DIR/$BASENAME.ll"
echo "  x86 asm: $BUILD_DIR/$BASENAME.s"
echo "  Binary:  $BUILD_DIR/$BASENAME"
