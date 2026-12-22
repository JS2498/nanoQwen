#!/usr/bin/env bash
# Runs the equivalence tests against the real model and the broken mutants.
python tests/check_mutants.py test_equivalence 2>&1 | tail -30
exit ${PIPESTATUS[0]}
