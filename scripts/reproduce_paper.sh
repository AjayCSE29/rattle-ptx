#!/usr/bin/env bash
# Full reproducibility bundle on L4 (16 GiB) and H200 (128 GiB).
# Fails loudly on any required step; records exact provenance incl. the
# Rattle-PTX commit (synced to the remote) and verifies it on each host.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .env ] && { set -a; . ./.env; set +a; }
: "${L4_HOST:?Set L4_HOST=user@ip}"
: "${H200_HOST:?Set H200_HOST=user@ip}"

mkdir -p results
TMP="$(mktemp -d)"; mkdir -p "$TMP/l4" "$TMP/h200"
GIT_SHA="$(git rev-parse HEAD)"
echo "$GIT_SHA" > .rattle-ptx-rev
trap 'rm -f .rattle-ptx-rev' EXIT
echo "[reproduce] rattle-ptx commit=${GIT_SHA}"

PROV_CMD="set -e
  test \"\$(cat .rattle-ptx-rev)\" = \"$GIT_SHA\"
  echo RATTLE_PTX=\$(cat .rattle-ptx-rev)
  echo GPU=\$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
  echo DRIVER=\$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
  echo ECC=\$(nvidia-smi --query-gpu=ecc.mode.current --format=csv,noheader | head -1)
  echo PTXAS=\$(ptxas --version | grep -o 'V[0-9.]*' | tail -1)
  echo CUDA=\$(/usr/local/cuda/bin/nvcc --version | tail -1)
  echo RUSTC=\$(\$HOME/.cargo/bin/rustc -V)
  echo OS=\$(uname -sr)
  echo CORES=\$(nproc)
  echo CPU=\$(lscpu | grep 'Model name' | sed 's/.*: *//')
  echo RATTLE=\$(git -C \$HOME/rattle rev-parse HEAD 2>/dev/null || echo unknown)"

echo "[reproduce] L4 provenance + benchmarks"
./scripts/remote_run.sh "$PROV_CMD" > "$TMP/l4/provenance.txt" 2>&1
test -s "$TMP/l4/provenance.txt"
./scripts/remote_run.sh "set -e
  test \"\$(cat .rattle-ptx-rev)\" = \"$GIT_SHA\"
  cargo build --release -q
  ./target/release/bench 16
  ./target/release/bench 16 --kernel reduce
  ./target/release/bench --kernel gemm --n 4096" > "$TMP/l4/bench.txt" 2>&1
test -s "$TMP/l4/bench.txt"
./scripts/run_baseline.sh 16 > "$TMP/l4/baseline.txt" 2>&1
test -s "$TMP/l4/baseline.txt"

echo "[reproduce] H200 provenance + benchmarks"
H200_HOST="$H200_HOST" ./scripts/run_h200.sh "$PROV_CMD" > "$TMP/h200/provenance.txt" 2>&1
test -s "$TMP/h200/provenance.txt"
H200_HOST="$H200_HOST" ./scripts/run_h200.sh "set -e
  test \"\$(cat .rattle-ptx-rev)\" = \"$GIT_SHA\"
  cargo build --release -q
  ./target/release/bench 128
  ./target/release/bench 128 --kernel reduce
  ./target/release/bench --kernel gemm --n 4096" > "$TMP/h200/bench.txt" 2>&1
test -s "$TMP/h200/bench.txt"
H200_HOST="$H200_HOST" RUNNER=./scripts/run_h200.sh ARCH=sm_90 ./scripts/run_baseline.sh 128 > "$TMP/h200/baseline.txt" 2>&1
test -s "$TMP/h200/baseline.txt"

python3 scripts/summarize_results.py "$TMP/l4" "$TMP/h200" "$GIT_SHA"
test -s results/l4_summary.json && test -s results/h200_summary.json
wc -c results/l4_summary.json results/h200_summary.json
