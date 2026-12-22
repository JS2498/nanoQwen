#!/usr/bin/env bash
# Runs the unit tests; exits non-zero if any fail.
python -m unittest discover -s tests -v 2>&1 | tail -40
exit ${PIPESTATUS[0]}
