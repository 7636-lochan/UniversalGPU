#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

CXXFLAGS="-std=c++17 -O2 -Wall -Wextra -Wno-unused-parameter -fPIC -shared"

echo "[1/4] libcudart.so.12"
g++ $CXXFLAGS -Wl,-soname,libcudart.so.12 cudart_shim.cpp -o libcudart.so.12

echo "[2/4] libcublas.so.12"
g++ $CXXFLAGS -Wl,-soname,libcublas.so.12 libcublas_shim.cpp -o libcublas.so.12

ln -sf libcudart.so.12 libcudart.so
ln -sf libcublas.so.12 libcublas.so

echo "[3/4] Checking exports are unmangled C symbols"
if nm -D libcudart.so.12 libcublas.so.12 | grep -E ' T _Z(cuda|cublas)' >/dev/null; then
    echo "ERROR: C++-mangled exports found" >&2
    exit 1
fi
echo "      cudart exports: $(nm -D libcudart.so.12 | grep -c ' T ')   cublas exports: $(nm -D libcublas.so.12 | grep -c ' T ')"

echo "[4/4] Tests"


echo "[4/4] Tests"
gcc -O1 -Wall test_cublas.c -o test_cublas -L. -l:libcudart.so.12 -l:libcublas.so.12 -lm -Wl,-rpath,'$ORIGIN'
g++ -O1 -Wall test_app.cpp -o test_app -L. -l:libcudart.so.12 -Wl,-rpath,'$ORIGIN'

echo "Built. Run:  ./test_cublas && ./test_app && python3 test_mock_ai.py"
