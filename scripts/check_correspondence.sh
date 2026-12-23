#!/usr/bin/env bash
# Strict correspondence + 12 negative corruption tests.
set -euo pipefail
cd "$(dirname "$0")/.."
./scripts/remote_run.sh '
  set -e
  cargo build --release -q -p ptx-emitter
  cargo run --release -q -p ptx-emitter --bin check-correspondence
  for n in branch-pred branch-target extra deleted reorder addr-reg fma-operand store-operand param directive missing-label unknown-op; do
    cargo run --release -q -p ptx-emitter --bin check-correspondence -- --negative "$n"
  done
'
