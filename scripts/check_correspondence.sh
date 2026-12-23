#!/usr/bin/env bash
# Independent correspondence check between the emitter's PTX output and the
# `compile-ir` specification, plus a negative test that corrupts an instruction.
#
#   ./scripts/check_correspondence.sh          # runs on the L4 VM
set -euo pipefail
cd "$(dirname "$0")/.."
./scripts/remote_run.sh '
  set -e
  cargo build --release -q -p ptx-emitter 2>/dev/null
  cargo run --release -q -p ptx-emitter --bin check-correspondence
  cargo run --release -q -p ptx-emitter --bin check-correspondence -- --negative
'
