# Stacking rigidity in tetrahedral networks

*From a common surface law to strict pressure inequalities*

Research draft · 23 December 2026 · [Main paper](output/pdf/stacking-analytic.pdf) · [Supplement](output/pdf/stacking-certificates.pdf)

Which local constraints can detect the stacking of a tetrahedral network?
**Theorem 3 on page 2** gives a complete answer for the 31 nonempty binary
degree rules. To our knowledge this is the first classification of both
stacking extrema for this full family. Earlier work by
[Chen and Ran](https://arxiv.org/abs/2608.07613v2) established hexagonal
maximality for the ice rule.

## The classification

A rule lists the allowed numbers of occupied incident edges at each
vertex. For example, 02 allows degree zero or two. Complementing
every edge bit replaces each allowed degree $k$ by $4-k$.

The six rules **0, 4, 04, 024, 13, 01234** are independent of stacking
on every periodic box. For the other 25 rules, the entropy per vertex
is largest for alternating layer signs (hexagonal stacking) and smallest
for constant signs (cubic stacking). Among periodic words these are the
only extremizers up to a sign change, a cyclic shift and repetition.

Let $d$ be the fraction of adjacent signs that agree, including the
join across the end of the period. Write $p_h$ and $p_c$ for the two
extremal pressures. For each of the 25 rules there are positive constants
independent of the period such that

$$
p_c+c_-(1-d)\le p\le p_h-gd,\qquad g=p_h-p_{++--}>0.
$$

The same bounds hold for limiting block frequencies. The two deficits
also have matching upper bounds up to rule-dependent factors.

| Strict rules, including complements | Count | Proof of strict loss from the maximum |
| --- | ---: | --- |
| 01, 34, 0123, 1234 | 4 | [Incident edges](paper/analytic/stars.tex) |
| 012, 234, 0124, 0234, 013, 134, 023, 124 | 8 | [Three-site moments](paper/analytic/shell.tex) |
| 014, 034 | 2 | [Signed moments](paper/analytic/signed.tex) |
| 12, 23 | 2 | [Real stability](paper/analytic/stable.tex) |
| 123, 0134 | 2 | [Four-site tests](paper/analytic/paired.tex) |
| 1, 2, 3 | 3 | [Exchange of entrance laws](paper/analytic/rigidity.tex) |
| 02, 24 | 2 | [Two-layer rational tables](paper/analytic/strips.tex) |
| 03, 14 | 2 | [One-layer lower bound](paper/analytic/honey.tex) and [six-layer upper bound](paper/analytic/upper.tex) |

The [single-layer variational principle](paper/analytic/frame.tex) and
[common conditional law](paper/analytic/root.tex) organize the comparison.
The [minimum argument](paper/analytic/minimum.tex) uses
[exchange](paper/analytic/bases.tex) and [triangular windows](paper/analytic/triangle.tex).

## Proof status and dependencies

The six equalities and 21 strict cases have proofs by hand. The two
remaining arguments each cover a rule and its complement.

* **02, 24.** Explicit rational tables reduce the two-layer test to
  matrices of order at most eight. The proof supplies the entries and
  intermediate bounds for checking the arithmetic by hand.
* **03, 14.** The lower bound keeps four small honeycomb graphs.
  Summing over the turning of the boundary replaces a search over
  contours in the upper bound. The latter still uses computer-assisted
  local matrix estimates and direct contractions for 64 short polygons.
  Together the bounds give $g>7.6\times10^{-9}$.

These texts are research drafts. The full classification awaits
independent review and has no complete Lean formalization.

The unit-activity comparisons for degrees one and two are available in
the [diamond](https://github.com/SUPERkelesss/stacking-in-tetrahedral-network/tree/pub/diamond)
and [ice](https://github.com/SUPERkelesss/stacking-in-tetrahedral-network/tree/pub/ice)
projects. Degree three follows by complementation.
The fixed-density comparison, the fixed-degree minimum argument and
the result on prescribed word frequencies also use the companion
manuscript cited as *On The Strict Residual Entropy Gap between Hexagonal
and Cubic Ice*. That draft is separate from this snapshot. The finite
checks below cover the stated calculations only.

## Two further results for 03

[Opening a surface](output/pdf/stacking-surface03.pdf) gives a necessary
comparison under equality of the pressures for alternating stacking and
the double period. It allows a change of entrance prices with free
lateral edges. Its last section studies a six-site test through cubic
order about the balanced weight. The [supplement](output/pdf/stacking-certificates.pdf)
also derives a one-sided pressure expansion at that weight. These
expansions have their own ranges of validity.

[Detecting the direction of a layer](output/pdf/stacking-probes03.pdf)
proves two comparisons directly at the binary weight.

* On a **two-column strip** with free sides, the expected difference
  of the two entrance bits in the middle of 129 rows has magnitude
  at least $3/10000$. Its sign detects the layer direction for every
  prescribed exit and all longitudinal end states. A change of inner
  product converts the test into a strict pressure gap proportional
  to the repeat density. [Proof](paper/analytic/width03.tex) ·
  [Exact checks](scripts/check_width03.py)
* In a **plane**, prescribe all exit bits to be one except for three
  zeros. For product entrance price $t^{|X|}$ with
  $2^{1/3}\le t\le r$, where $1<r<2$ solves $r^3-3r+1=0$,
  the limiting log ratio between the two orientations exceeds
  $0.00095$. Each well-separated triple retains a log gain of at
  least $0.0009$, with arbitrary orientations of the other groups.
  [Proof](paper/analytic/hard03.tex) ·
  [Exact checks](scripts/check_hard_triads03.py)

The first proof uses the fixed width. The second sums over the other
face with a product price. The full three-dimensional result still uses
the six-layer argument in the supplement.

## Check the calculations

Use the directory containing this guide or the root of the extracted
archive. The checks run offline on Linux or WSL with Python 3.11 or later,
NumPy and a C++17 compiler supporting OpenMP and signed 128-bit integers.
Leave Python assertions enabled.

~~~sh
sha256sum -c SHA256SUMS
bash scripts/check_analytic.sh --tables
OMP_NUM_THREADS=6 bash scripts/check_analytic.sh
~~~

The full command checks both finite certificates, including the local
prices, closed walks and short polygon contractions. The option
`--certificates` runs the same tests. Use `--quick` to omit the six-layer
upper bound. See the [replay instructions](paper/analytic/replay.tex)
and the [recorded run](output/stacking-analytic-check.txt).

## Typeset the papers

| Document | Modular source | Single-file LaTeX |
| --- | --- | --- |
| [Main paper](output/pdf/stacking-analytic.pdf) | [main.tex](paper/analytic/main.tex) | [stacking-analytic.tex](output/tex/stacking-analytic.tex) |
| [Supplement](output/pdf/stacking-certificates.pdf) | [supplement.tex](paper/analytic/supplement.tex) | [stacking-certificates.tex](output/tex/stacking-certificates.tex) |
| [Opening a surface](output/pdf/stacking-surface03.pdf) | [surface03.tex](paper/analytic/surface03.tex) | [stacking-surface03.tex](output/tex/stacking-surface03.tex) |
| [Detecting the direction of a layer](output/pdf/stacking-probes03.pdf) | [probes03.tex](paper/analytic/probes03.tex) | [stacking-probes03.tex](output/tex/stacking-probes03.tex) |

With Python and pdfLaTeX installed, use the following commands.
The sources use AMS packages, geometry, booktabs, TikZ, graphicx,
xcolor, fancyhdr and hyperref.

~~~sh
python3 -B scripts/flatten_analytic.py
python3 -B scripts/build_analytic.py
~~~

Verify the checksums before rebuilding because PDF timestamps can change.
The [downloadable archive](https://github.com/SUPERkelesss/stacking-in-tetrahedral-network/raw/refs/heads/pub/binary/stacking-binary-replay.zip)
contains the four documents, source files, scripts, recorded checks
and checksum list.
