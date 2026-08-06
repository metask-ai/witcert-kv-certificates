#!/usr/bin/env bash
# One-command reproduction: L0 numbers -> L1 figures -> L2 self-checks.
set -u
cd "$(dirname "$0")"
fail=0
step() { echo; echo "=== $1 ==="; }

step "L0: every paper number regenerates from shipped artifacts"
python3 tools/make_canon.py || fail=1
python3 tests/test_paper_claims.py || fail=1

step "L1: figures regenerate"
python3 tools/make_figs.py || fail=1

step "L2: certificate mathematics self-checks"
python3 tests/test_certificates.py || fail=1
python3 tests/test_independent_crosscheck.py || fail=1

echo
if [ $fail -eq 0 ]; then
  echo "REPRODUCTION OK: numbers, figures, and certificate math all verified."
else
  echo "REPRODUCTION FAILED: see the first failing step above."
fi
exit $fail
