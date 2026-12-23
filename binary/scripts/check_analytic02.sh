#!/usr/bin/env bash
# Separation of three-point functions by a rational threshold.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --certificates ) ]]; then
    echo 'Usage: bash scripts/check_analytic02.sh [--certificates]' >&2
    exit 2
fi
python3 -B -c 'import sys; sys.exit(0 if __debug__ else "assertions required")'
python3 -B scripts/analytic02/check_geometry.py
python3 -B scripts/analytic02/strips.py
