#!/usr/bin/env bash
# Runs on the remote GPU host, normally via:
#   ./scripts/remote_run.sh './scripts/test_negative.sh'
#
# Every module in ptx-model/negative/ is intentionally unsafe and MUST be
# refused by `antt check --no-cache` (non-zero exit status). This script asserts
# that all of them fail and prints a pass/fail table.
set -uo pipefail

ANTT="${ANTT:-$HOME/rattle/antt/target/release/antt}"
DIR="${1:-ptx-model/negative}"
FILES=(
  neg_oob_off_by_one
  neg_state_space_mixup
  neg_divergent_barrier
  neg_overflow_offset
  neg_oob_active_load
)

pass=0
fail=0

printf '%-32s %-6s %s\n' "negative test" "exit" "verdict"
printf '%-32s %-6s %s\n' "--------------------------------" "------" "------------------------"
for name in "${FILES[@]}"; do
  file="$DIR/$name.antt"
  out="$("$ANTT" check --no-cache "$file" 2>&1)"
  rc=$?
  if [ "$rc" -ne 0 ]; then
    verdict="PASS (rejected)"
    pass=$((pass + 1))
  else
    verdict="FAIL (accepted!)"
    fail=$((fail + 1))
  fi
  printf '%-32s %-6s %s\n' "$name.antt" "$rc" "$verdict"
  reason="$(printf '%s\n' "$out" | grep -m1 -E 'TypeMismatch|NoProofFound|TacticRefused|Rewrite|does not follow|not definitionally|refus' | cut -c1-110)"
  [ -n "$reason" ] && printf '    \xe2\x86\xb3 %s\n' "$reason"
done

printf '\n'
if [ "$fail" -ne 0 ]; then
  echo "NEGATIVE SUITE FAILED: $fail of $((pass + fail)) unsafe module(s) were accepted"
  exit 1
fi
echo "NEGATIVE SUITE PASSED: $pass/$((pass + fail)) unsafe modules correctly rejected"
