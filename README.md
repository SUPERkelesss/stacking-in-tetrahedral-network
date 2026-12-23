# Stacking in tetrahedral networks

**Can a local counting rule distinguish hexagonal from cubic stacking?**
Both networks have four neighbours at every vertex. Their honeycomb layers
have the same geometry, but the orientation of successive layers alternates
in the hexagonal network and stays constant in the cubic one.

## Stacking rigidity in tetrahedral networks

**Research draft · 23 December 2026** · [Paper](binary/output/pdf/stacking-analytic.pdf) · [Finite certificates](binary/output/pdf/stacking-certificates.pdf) · [All 31 rules](binary/README.md) · [Source and replay archive](binary/stacking-binary-replay.zip)

To our knowledge, this is the **first complete classification of stacking
extrema for all 31 nonempty binary degree rules** on the tetrahedral
networks considered here. Each rule specifies which of the five possible
numbers of occupied bonds a vertex may have.

* **Six rules** give the same count for every stacking at each fixed box size.
* **All other 25 rules** have a unique periodic maximum at hexagonal stacking
  and a unique periodic minimum at cubic stacking, up to symmetry. Theorem 3
  quantifies the pressure loss at both ends, uniformly in the period.

The arguments for 27 rules are by hand. For **02 and 24**, the supplement
now reduces the calculation to explicit rational tables and traces of
order at most eight. For **03 and 14**, the three-dimensional upper bound
still uses computer-assisted matrix estimates. The full classification
awaits independent review and has no complete Lean formalization.

Two notes develop the **03** argument further. [Opening a surface](binary/output/pdf/stacking-surface03.pdf)
gives a comparison with free lateral edges. [Detecting the direction of a layer](binary/output/pdf/stacking-probes03.pdf)
proves strict loss at every positive density of repeated signs on a strip
of width two. It also proves a directional inequality for three prescribed
zeros in a plane, with a product price at the other face.

## Papers and proofs

The two individual papers below establish the unit-activity comparisons
for ice and dimers. Each has a separate Lean development.

| Model | Manuscript | Sources | Lean 4 |
| --- | --- | --- | --- |
| [Ice I](ice/README.md) | Hanshen Chen. [Strict separation of proton configurational entropies in cubic and hexagonal ice](https://chemrxiv.org/doi/full/10.26434/chemrxiv.15014220/v1). *ChemRxiv* preprint, **v1**, 17 December 2026. [10.26434/chemrxiv.15014220/v1](https://doi.org/10.26434/chemrxiv.15014220/v1) | [PDF](ice/output/pdf/ice-entropy-lean.pdf) · [LaTeX](ice/paper/arxiv/main.tex) · [Source ZIP](ice/output/arxiv/ice-entropy-lean.zip) | [Strict inequality](ice/lean/IceEntropy/StrictEntropy.lean) · [Verification](ice/lean/README.md) |
| [Diamond dimers](diamond/README.md) | [Perfect-matching entropy on hexagonal and cubic diamond](diamond/output/pdf/diamond.pdf) | [LaTeX](diamond/paper/short/main.tex) · [Proof guide](diamond/RESEARCH.md) | [Strict inequality](diamond/lean/DiamondDimerizationEntropy/Main.lean) · [Verification](diamond/lean/README.md) |

## One network, two rules

Colour the two sublattices black and white. For ice, mark a bond if its
arrow points from black to white. The two-in, two-out ice rule then requires
exactly **two** marked bonds at every vertex. For dimers, mark the bonds
of a perfect matching. Each vertex now meets exactly **one** marked bond.

For either rule, let $Z_{\mathrm{hex}}$ and $Z_{\mathrm{cub}}$ count the
allowed configurations in corresponding periodic boxes with $N$ vertices
each. As all three periods grow independently, the papers establish

$$
\lim \frac{1}{N}\log\frac{Z_{\mathrm{hex}}}{Z_{\mathrm{cub}}}
= s_{\mathrm{hex}}-s_{\mathrm{cub}}>0.
$$

The entropies use natural logarithms per vertex. The proofs establish the
sign of each gap and leave its numerical value open. The verification guides
describe which arguments are formalized in Lean.

## Reproduce a finite example

With Python 3.11 or later, run the following command from this repository's root.

~~~sh
python3 -B diamond/scripts/check_transfer.py
~~~

On a $2\times2\times2$ periodic box, both networks have 272 perfect
matchings. Increasing one period to give a $2\times3\times2$ box yields
2,436 cubic and 2,736 hexagonal matchings. The script checks these counts
by direct enumeration and by transfer matrices. The limiting inequality
requires a separate proof.

## Verify the formal results for ice and dimers

Each directory is a standalone Lean project with its own pinned dependencies.
With Git, Python 3.11 or later and [elan](https://github.com/leanprover/elan)
installed, run either block from the repository root on Linux or WSL.

**Ice**

~~~sh
(cd ice/lean && lake exe cache get)
(cd ice && python3 -B scripts/verify_lean.py)
~~~

**Diamond**

~~~sh
(cd diamond/lean && lake exe cache get)
(cd diamond && python3 -B scripts/check_proof.py --types)
~~~

## Source versions

The [ice v1 snapshot](https://github.com/SUPERkelesss/ice-residual-entropy/tree/a021d7dd3a07b297fa438cb06e16d25b0185ba3b)
and the [diamond snapshot](https://github.com/SUPERkelesss/diamond-dimerization-entropy/tree/e9ba53420ed898d146d90409fb7d1ef99a0891d7)
preserve the original public files, including the author credits, proof
histories and accounts of AI assistance. Commands in the original guides
use the corresponding subdirectory as the project root.
