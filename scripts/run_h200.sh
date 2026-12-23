#!/usr/bin/env bash
# Sync the source tree to the NVIDIA H200 VM and run the 128 GiB benchmark.
#
# Host details come from the environment or from a local `.env` file:
#   H200_HOST=user@host
#   REMOTE_DIR=~/rattle-ptx-work
#
# Usage:
#   H200_HOST=user@host ./scripts/run_h200.sh
#   H200_HOST=user@host ./scripts/run_h200.sh cargo run --release -- 16
#
# With no arguments the default command is `cargo run --release -- 128`, i.e.
# 128 GiB = 34_359_738_368 f32 elements. Rust is bootstrapped on the H200 the
# first time if it is missing.
set -euo pipefail

if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

: "${H200_HOST:?Set H200_HOST=user@ip in .env or environment}"
REMOTE_DIR="${REMOTE_DIR:-~/rattle-ptx-work/}"
CMD="${*:-cargo run --release -- 128}"
SSH_OPTS=(-o StrictHostKeyChecking=accept-new)

echo "[run_h200] syncing $(pwd) -> ${H200_HOST}:${REMOTE_DIR}" >&2
rsync -az --delete -e "ssh ${SSH_OPTS[*]}" \
  --exclude '.git' \
  --exclude 'target' \
  --exclude '*.cubin' \
  --exclude '*.bin' \
  ./ "${H200_HOST}:${REMOTE_DIR}"

echo "[run_h200] executing on ${H200_HOST}: $CMD" >&2
ssh "${SSH_OPTS[@]}" "${H200_HOST}" "
  export PATH=\$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH
  if ! command -v cargo >/dev/null 2>&1; then
    echo '[run_h200] installing Rust toolchain ...' >&2
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal >/dev/null
    export PATH=\$HOME/.cargo/bin:\$PATH
  fi
  cd ${REMOTE_DIR} && $CMD
"
