#!/usr/bin/env bash
# Run from a checkout or the extracted source bundle. No extra download.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --certificates && $1 != --lower && $1 != --upper ) ]]; then
    echo 'Usage: bash scripts/check_analytic03.sh [--certificates | --lower | --upper]' >&2
    exit 2
fi
s=scripts/analytic03
mode=${1:---all}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-6}
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
n="$OMP_NUM_THREADS"
mkdir -p tmp/research
w=$(mktemp -d tmp/research/analytic03.XXXXXXXX)
printf '03 check in %s with %s OpenMP threads\n' "$w" "$n"
compile() {
    "${CXX:-g++}" -std=c++17 -O3 -fopenmp "$@"
}

if [[ $mode != --upper ]]; then
    python3 -B "$s/freehand.py"
    python3 -B "$s/chains.py"
fi

if [[ $mode != --lower ]]; then
    compile -fPIC -shared scripts/gram03.cpp -o "$w/gram.so"
    python3 -B "$s/polygon.py" "$w/gram.so" "$n"
fi
echo "PASS 03 ($mode)"
