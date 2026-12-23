#!/usr/bin/env bash
# Full reproducibility bundle: provenance + statistical benchmarks + native
# baseline on the L4 (16 GiB) and H200 (128 GiB), written to
# results/l4_summary.json and results/h200_summary.json.
#
#   ./scripts/reproduce_paper.sh
#
# Hosts come from a local .env (see .env.example) or the environment.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi
: "${L4_HOST:?Set L4_HOST=user@ip in .env or environment}"
: "${H200_HOST:?Set H200_HOST=user@ip in .env or environment}"

mkdir -p results
TMP="$(mktemp -d)"
mkdir -p "$TMP/l4" "$TMP/h200"
GIT_SHA="$(git rev-parse HEAD)"
echo "[reproduce] git=${GIT_SHA} tmp=${TMP}"

PROV_CMD='
  echo "GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
  echo "DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
  echo "ECC=$(nvidia-smi --query-gpu=ecc.mode.current --format=csv,noheader | head -1)"
  echo "PTXAS=$(ptxas --version | grep -o "V[0-9.]*" | tail -1)"
  echo "RUSTC=$($HOME/.cargo/bin/rustc -V)"
  echo "CORES=$(nproc)"
  echo "CPU=$(lscpu | grep "Model name" | sed "s/.*: *//")"
  echo "RATTLE=$(git -C $HOME/rattle rev-parse HEAD 2>/dev/null || echo unknown)"
'

echo "[reproduce] L4 provenance + benchmarks (16 GiB)"
./scripts/remote_run.sh "$PROV_CMD" > "$TMP/l4/provenance.txt" 2>&1 || true
./scripts/remote_run.sh '
  cargo build --release -q
  ./target/release/bench 16
  ./target/release/bench 16 --kernel reduce
  ./target/release/bench --kernel gemm --n 4096
' > "$TMP/l4/bench.txt" 2>&1
./scripts/run_baseline.sh 16 > "$TMP/l4/baseline.txt" 2>&1 || true

echo "[reproduce] H200 provenance + benchmarks (128 GiB)"
H200_HOST="$H200_HOST" ./scripts/run_h200.sh "$PROV_CMD" > "$TMP/h200/provenance.txt" 2>&1 || true
H200_HOST="$H200_HOST" ./scripts/run_h200.sh '
  cargo build --release -q
  ./target/release/bench 128
  ./target/release/bench 128 --kernel reduce
  ./target/release/bench --kernel gemm --n 4096
' > "$TMP/h200/bench.txt" 2>&1
H200_HOST="$H200_HOST" RUNNER=./scripts/run_h200.sh ARCH=sm_90 ./scripts/run_baseline.sh 128 > "$TMP/h200/baseline.txt" 2>&1 || true

python3 scripts/summarize_results.py "$TMP/l4" "$TMP/h200" "$GIT_SHA"
echo "[reproduce] done; sizes:"
wc -c results/l4_summary.json results/h200_summary.json
