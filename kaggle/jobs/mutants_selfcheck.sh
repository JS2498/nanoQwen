#!/usr/bin/env bash
# Checks the mutant harness itself using the existing weak smoke test.
# Expected: real model PASS, both mutants "NOT CAUGHT" (exit 1 is correct here).
python tests/check_mutants.py test_qwen3_smoke 2>&1 | tail -30
exit 0
