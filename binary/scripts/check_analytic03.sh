#!/usr/bin/env bash
# Run from a checkout or the extracted source bundle. No extra download.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --certificates && $1 != --lower && $1 != --upper ) ]]; then
    echo 'Usage: bash scripts/check_analytic03.sh [--certificates | --lower | --upper]' >&2
    exit 2
fi
s=scripts/analytic03
data=output/analytic03
mode=${1:---rebuild}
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
compare() {
    # Different platforms write CRLF or LF. Do not ignore any other differences.
    python3 -B - "$1" "$2" <<'PY'
from pathlib import Path
import sys
a,b=map(Path,sys.argv[1:])
if a.read_bytes().replace(b'\r\n',b'\n') != b.read_bytes().replace(b'\r\n',b'\n'):
    raise SystemExit(f"Records differ: {a}, {b}")
print(f"{a}: regenerated records agree.")
PY
}

if [[ $mode != --upper ]]; then
    python3 -B "$s/honey.py"
fi

if [[ $mode != --lower ]]; then
    python3 -B "$s/mk.py" "$w/weights"
    if [[ $mode != --certificates ]]; then
        echo 'Upper search, depth 123, cutoff 41'
        compile "$s/cover.cpp" -o "$w/cover"
        "$w/cover" "$w/weights" 123 41 "$n" >"$w/cover.txt"
        compare "$data/pc41.txt" "$w/cover.txt"
    fi
    compile -fPIC -shared scripts/gram03.cpp -o "$w/gram.so"
    python3 -B "$s/tensor.py" "$w/gram.so" "$data/pc41.txt" "$n"
fi
echo "PASS 03 ($mode)"
