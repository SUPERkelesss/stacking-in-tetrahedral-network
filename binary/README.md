# Stacking rigidity in tetrahedral networks

*From a common surface law to strict pressure inequalities*

Research draft · 21 December 2026 · [Main paper](output/pdf/stacking-analytic.pdf) · [Supplement](output/pdf/stacking-certificates.pdf)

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
| 02, 24 | 2 | [Two-layer rational certificate](paper/analytic/strips.tex) |
| 03, 14 | 2 | [One-layer lower bound](paper/analytic/honey.tex) and [six-layer upper bound](paper/analytic/upper.tex) |

The [single-layer variational principle](paper/analytic/frame.tex) and
[common conditional law](paper/analytic/root.tex) organize the comparison.
The [minimum argument](paper/analytic/minimum.tex) uses
[exchange](paper/analytic/bases.tex) and [triangular windows](paper/analytic/triangle.tex).

## Proof status and dependencies

The six equalities and 21 strict cases have written arguments by hand.
The remaining four strict cases use the finite certificates above.
The paper and supplement are research drafts. The full classification
has not been independently reviewed or formalized in Lean.

The unit-activity comparisons for degrees one and two are available in
the [diamond](https://github.com/SUPERkelesss/stacking-in-tetrahedral-network/tree/pub/diamond)
and [ice](https://github.com/SUPERkelesss/stacking-in-tetrahedral-network/tree/pub/ice)
projects. Degree three follows by complementation.
The fixed-density comparison, the fixed-degree minimum argument and
the result on prescribed word frequencies also use the companion
manuscript cited as *On The Strict Residual Entropy Gap between Hexagonal
and Cubic Ice*. That draft is separate from this snapshot. The finite
checks below cover the stated calculations only.

## Check the calculations

Run the commands from this directory or the root of the extracted
archive. Use Linux or WSL with Python 3.11 or later, NumPy and a C++17
compiler with OpenMP and signed 128-bit integers. Leave Python assertions
enabled. The checks need no network access.

~~~sh
sha256sum -c SHA256SUMS
bash scripts/check_analytic.sh --tables
bash scripts/check_analytic.sh --certificates
~~~

The second command checks auxiliary arithmetic. The third also replays
the two certificate arguments using the [saved search record](output/analytic03/pc41.txt).
To regenerate the record and compare it with the saved file, run

~~~sh
OMP_NUM_THREADS=4 bash scripts/check_analytic.sh
~~~

See [Section 4 of the supplement](paper/analytic/replay.tex) and the
[recorded binary checks](output/stacking-analytic-check.txt). The record
contains the binary sections of the original combined run. The search
for rule 03 visited 29,262,114 nodes. The calculation for rule 02 uses
rational inequalities and requires no saved search.

## Typeset the papers

| Document | Modular source | Single-file LaTeX |
| --- | --- | --- |
| Main paper | [main.tex](paper/analytic/main.tex) | [stacking-analytic.tex](output/tex/stacking-analytic.tex) |
| Supplement | [supplement.tex](paper/analytic/supplement.tex) | [stacking-certificates.tex](output/tex/stacking-certificates.tex) |

With Python and pdfLaTeX installed, run the following commands from this
directory. Figures are drawn in LaTeX. The build uses AMS packages,
geometry, booktabs, TikZ, graphicx, xcolor, fancyhdr and hyperref.

~~~sh
python3 -B scripts/flatten_analytic.py
python3 -B scripts/build_analytic.py
~~~

Verify the original checksums before rebuilding. PDF timestamps can
change on compilation. The [downloadable bundle](https://github.com/SUPERkelesss/stacking-in-tetrahedral-network/raw/refs/heads/pub/binary/stacking-binary-replay.zip)
contains these documents, sources, scripts, recorded checks and the
checksum list.
