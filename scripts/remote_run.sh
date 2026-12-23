#!/usr/bin/env bash
# Sync the lightweight source tree to a remote GPU VM and execute a command
# there. All builds, AnTT checks, ptxas validation and benchmarks run on the
# remote host -- never on this laptop.
#
# Host details come from the environment or from a local `.env` file:
#   L4_HOST=user@host
#   REMOTE_DIR=~/rattle-ptx-work
#
# Usage:
#   ./scripts/remote_run.sh '<shell command to run in ~/rattle-ptx-work>'
set -euo pipefail

if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

: "${L4_HOST:?Set L4_HOST=user@ip in .env or environment}"
REMOTE_DIR="${REMOTE_DIR:-~/rattle-ptx-work/}"
SSH_OPTS=(-o StrictHostKeyChecking=accept-new)

if [ "$#" -lt 1 ]; then
  echo "usage: $0 '<command to run on the remote host>'" >&2
  exit 2
fi

echo "[remote_run] syncing $(pwd) -> ${L4_HOST}:${REMOTE_DIR}" >&2
rsync -az --delete -e "ssh ${SSH_OPTS[*]}" \
  --exclude '.git' \
  --exclude 'target' \
  --exclude '*.cubin' \
  --exclude '*.bin' \
  ./ "${L4_HOST}:${REMOTE_DIR}"

echo "[remote_run] executing on ${L4_HOST}: $*" >&2
ssh "${SSH_OPTS[@]}" "${L4_HOST}" \
  "export PATH=\$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH; cd ${REMOTE_DIR} && $*"
