#!/usr/bin/env bash
# Checks for the binary classification. See README.md.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --tables && $1 != --quick && $1 != --certificates ) ]]; then
    echo 'Usage: bash scripts/check_analytic.sh [--tables | --quick | --certificates]' >&2
    exit 2
fi
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
python3 -B -c 'import sys; sys.exit(0 if __debug__ else "assertions required")'
python3 -B scripts/check_fixed.py
python3 -B scripts/check_transport.py
python3 -B scripts/check_word_tables.py
python3 -B scripts/check_triangle.py
python3 -B scripts/check_bases.py
python3 -B scripts/check_surface_tables.py
python3 -B scripts/check_paired_layers.py
python3 -B scripts/check_signed_layers.py
python3 -B scripts/check_stable_layers.py
if [[ $# -eq 1 && $1 == --tables ]]; then exit 0; fi

if [[ $# -eq 1 && $1 == --quick ]]; then
    bash scripts/check_analytic02.sh --certificates
    python3 -B scripts/analytic03/honey.py
    echo "PASS quick checks (all except the 03 upper bound)."
    exit 0
fi
bash scripts/check_analytic02.sh "$@"
bash scripts/check_analytic03.sh "$@"
echo "PASS analytic checks"
