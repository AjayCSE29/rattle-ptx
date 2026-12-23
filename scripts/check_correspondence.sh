#!/usr/bin/env bash
# Strict correspondence check of the emitter's PTX against the AnTT golden,
# with negative tests for a corrupted predicate and an injected instruction.
set -euo pipefail
cd "$(dirname "$0")/.."
./scripts/remote_run.sh '
  set -e
  cargo build --release -q -p ptx-emitter 2>/dev/null
  cargo run --release -q -p ptx-emitter --bin check-correspondence
  cargo run --release -q -p ptx-emitter --bin check-correspondence -- --negative-pred
  cargo run --release -q -p ptx-emitter --bin check-correspondence -- --negative-extra
'
