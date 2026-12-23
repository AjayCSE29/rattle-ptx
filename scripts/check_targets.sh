#!/usr/bin/env bash
# Validate every PTX artifact for the targets of interest on the L4 VM
# (via ./scripts/remote_run.sh): sm_89 (L4), sm_90 (H200), sm_120.
#
# Includes the hand-written reduce/gemm kernels, the reference fma kernel, and
# the fma kernel *emitted from the typed IR* by the ptx-emitter crate.
set -euo pipefail

cd "$(dirname "$0")/.."

./scripts/remote_run.sh '
  set -e
  cargo run --release -q -p ptx-emitter --bin emit-ptx > /tmp/emitted-fma.ptx
  echo "== emitted fma (ptx-emitter) =="
  head -3 /tmp/emitted-fma.ptx
  for a in sm_89 sm_90 sm_120; do
    for k in kernel reduce gemm; do
      ptxas --gpu-name "$a" -o "/tmp/$k-$a.cubin" cuda-runtime/$k.ptx
      echo "OK: cuda-runtime/$k.ptx ($a)"
    done
    ptxas --gpu-name "$a" -o "/tmp/emitted-$a.cubin" /tmp/emitted-fma.ptx
    echo "OK: emitted fma ($a)"
  done
'
