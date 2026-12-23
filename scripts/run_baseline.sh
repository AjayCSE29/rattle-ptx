#!/usr/bin/env bash
# Compile and run the unverified CUDA C++ / cuBLAS baseline on a GPU host.
#
#   ./scripts/run_baseline.sh [GiB]        # L4 (sm_89), default 16 GiB
#   RUNNER=./scripts/run_h200.sh ARCH=sm_90 ./scripts/run_baseline.sh 128
#
# Compiles baseline/baseline.cu with nvcc and runs fma, reduce and gemm.
set -euo pipefail

cd "$(dirname "$0")/.."
RUNNER="${RUNNER:-./scripts/remote_run.sh}"
ARCH="${ARCH:-sm_89}"
GIB="${1:-16}"

CMD="nvcc -O3 -std=c++17 -arch=${ARCH} -o /tmp/baseline baseline/baseline.cu -lcublas \
  && /tmp/baseline fma ${GIB} 20 \
  && /tmp/baseline reduce ${GIB} 20 \
  && /tmp/baseline gemm 4096 20"

echo "[run_baseline] arch=${ARCH} gib=${GIB} via ${RUNNER}" >&2
${RUNNER} "${CMD}"
