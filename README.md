# Curvature Bounds for Unique Equilibrium with Separable Utilities: A Uniform Bound of Two and Sharp Frontiers for Two and Three Goods

Tohid Atashbar. Version v1.1, 13 December 2026. Not yet peer reviewed.

Archived on Zenodo: https://doi.org/10.5281/zenodo.25142996 (all versions). Version 1.1: https://doi.org/10.5281/zenodo.25167386 . Version 1.0: https://doi.org/10.5281/zenodo.25142997 .

Version 1.1 adds a footnote to the title and four passages that point to the sequel, "Uniqueness of Equilibrium with Many Goods and One Highly Curved Good" (doi:10.5281/zenodo.25167256); no statement or proof has changed.

## What this is

A text in general equilibrium theory (`paper/curvature_bounds_uniqueness.pdf`, with its LaTeX source
`paper/curvature_bounds_uniqueness.tex`) and the programs that check its computed statements, with their saved
outputs.

- `paper/`: the text and its source.
- `code/`: Python programs, the exact data of the four-good economies (`code/data/`, JSON) and `code/README.md`,
  which describes every program.
- `code/outputs/`: the saved output of each program.

## The question

In a pure-exchange economy every consumer has an additively separable utility whose components satisfy the Inada
condition. Let R_g bound the Arrow-Pratt relative risk aversion (RRA) of every agent's component for good g. How
much curvature can each good carry before multiple equilibria appear?

## Results and their status

1. Two goods (Theorems 4 and 5, Corollary 6). Every economy whose components for good g have RRA at most R_g has a
   unique equilibrium if 1/R_1 + 1/R_2 >= 1, and every equilibrium is regular with index +1. If 1/R_1 + 1/R_2 < 1,
   any two components attaining the bounds at one point each, completed with logarithms, give a two-agent economy
   with at least three equilibria. Proved. For two agents the infimum of K_22 per unit of trade is exactly
   1/R_1 + 1/R_2 - 1 when R_1, R_2 >= 1 (proved).
2. Uniform bound (Theorem 8). If every component has RRA at most 2, every equilibrium is regular with index +1 and
   unique, for any number of goods and agents and any endowments. Proved.
3. One unrestricted good (Theorem 11). If every component for every good but one has RRA at most 1, the
   equilibrium is unique. Proved.
4. Three goods (Theorem 12). The pairwise condition 1/R_g + 1/R_h >= 1 for all pairs is sufficient, and by
   Proposition 10 necessary for classes of components that contain log and are closed under scaling. Proved, with a
   certificate whose 24 quadratic forms and their signs are checked by computer algebra.
5. Four or more goods (Proposition 13). An economy with bounds 6 on one good and 1.195 on three others has an
   equilibrium of index -1 (exact rational arithmetic) and two further equilibria of index +1 (interval
   arithmetic), so at least three. Adding goods with logarithmic components (Lemma 9) extends this to every number
   of goods from four on.
6. How far inside the frontier (Section 6, Appendix C). With q*(p, n) the critical common bound on the other goods
   given bound p on one good, interior economies checked in exact rational arithmetic give, for every n >= 4,
   q*(3, n) <= 1.4959073158, q*(4, n) <= 1.3266115106 and q*(6, n) <= 1.1914902009: at least 0.27, 0.50 and 0.70
   percent inside the pairwise frontier p/(p-1). The thresholds of the family of limit configurations from which
   these economies come, about 1.495905, 1.326610 and 1.191488, are high-precision numerical values only, as are
   the largest gap of the family (about 0.77 percent, for p between 9 and 10) and the degree-9 polynomials.
7. Stability and monotonicity (Corollary 14, Proposition 15). Local tatonnement stability for all speeds in each
   uniqueness theorem; under the uniform bound, own-price demand slopes down wherever excess demand is
   nonnegative. Proved.

## What is known and is used as such

Gross substitutes and the RRA-1 bound for separable utilities are classical (Arrow and Hurwicz; Arrow, Block and
Hurwicz; Dana 1993; Hens and Loeffler). With collinear endowments, uniqueness up to RRA 4 follows from Mitjushin and
Polterovich (1978) (extended by Dana 1995); the bound 2 here is for arbitrary endowments, where it cannot be raised.
For CES utilities with exponents rho_i in [-1, 0) that may differ across agents (RRA in (1, 2], constant across
goods), Codenotti, McCune, Penumatcha and Varadarajan (2005) showed connectedness of the equilibrium set and
polynomial-time computation; this text adds uniqueness with regularity, index +1 and stability for any separable
Inada utilities, with curvature that varies with consumption and across goods and may fall below 1. Loi and Matta (2023)
proved uniqueness for a common HARA utility with heterogeneous impatience and curvature in (1, I/(I-1)], I the
number of impatience types, which answered the question of Toda and Walsh (2017) for two agents; the two-good
theorem here contains their CRRA case, and the results otherwise do not nest. Ordered-endowment results are due to
Geanakoplos and Walsh (2018) and Loi and Matta (2026).

## Limits

- Utilities are additively separable and satisfy the Inada condition; the bounds R_g are common to all agents.
- The exact frontier for four or more goods is open: the bounds on q*(p, n) are upper bounds from explicit
  economies, the family's thresholds are numerical, and the family is not shown to be extremal.
- The list of equilibria of the four-good economy is not claimed to be complete.
- The programs check the computed statements; the proofs establish the results. The checks share the limits of
  AI-assisted checking. The results have not yet been peer reviewed.

## How to check

Run every command from the repository root on Python 3.11; `code/README.md` gives the command, run time and
requirements of each program (numpy, sympy, mpmath, python-flint). The saved outputs are in `code/outputs/`, with
LF line endings; on Windows compare with `diff --strip-trailing-cr`.

- Algebra of Sections 3 to 5: `python3 -I -B code/identities/symbolic_checks.py`.
- Two goods: `python3 -I -B code/two_goods/k22_infimum.py` and `python3 -I -B code/two_goods/bump_example.py`.
- Three goods: `python3 -I -B code/three_goods/certificate_forms.py`, `python3 -I -B code/three_goods/certificate_signs.py`
  and `python3 -I -B code/three_goods/cycle_example.py`.
- Adding goods: `python3 -I -B code/pairwise_necessity/schur_formula_check.py`.
- Four goods: `python3 -I -B code/four_goods/counterexample_exact.py`,
  `python3 -I -B code/four_goods/counterexample_equilibria.py`, `python3 -I -B code/four_goods/family_threshold.py`
  and `python3 -I -B code/four_goods/family_interior_exact.py`.

To build the text, run `pdflatex curvature_bounds_uniqueness.tex` three times in `paper/`. The reference list is
written out in the source, so no bibliography program is needed.

## How this work was carried out

The modeling work in this paper was carried out by the author with the use of Claude Fable 5.2 (Anthropic) inside
his own AI modeling tool, Economic Modeling Studio ("The Studio"),
https://github.com/tatashbar/Economic-Modeling-Studio, under the author's direction and step-by-step guidance. The
author chose the problem, directed the work at each stage, decided which results to pursue and set the standards of
verification. Under that direction the theorems, the certificate, the examples and the first version of the text
and programs were obtained with Claude Fable 5.2; separate checks, also made with Claude Fable 5.2, covered the
proofs, the programs, the exact data and the credits to earlier work, and led to corrections (the
exact bound on K_22 per unit of trade, the lemma on added goods, certified enclosures of the further equilibria of
the four-good economy, the interior four-good economies with their data, corrected credits to earlier work, and
corrected numbers and wording). The author has read the statements of the results and followed the overall
structure of the proofs, but has not checked every argument line by line. The line-by-line verification was
delegated to separate AI-assisted checks of the arguments, with corrections where needed. The author is responsible
for the content and for any errors. The results have not yet been peer reviewed. See the section of that name in
the paper.

## Licence

Text, saved outputs, data and documentation: CC BY 4.0. Programs: MIT License. See `LICENSE`.

## How to cite

Atashbar, T. (2026). *Curvature Bounds for Unique Equilibrium with Separable Utilities: A Uniform Bound of Two and Sharp Frontiers for Two and Three Goods.* Version 1.1, 13 December 2026. https://doi.org/10.5281/zenodo.25142996 (all versions); https://github.com/tatashbar/curvature-bounds-unique-equilibrium.

> This repository is part of the **experiments** I run in [my AI Studio](https://github.com/tatashbar/Economic-Modeling-Studio) using different AI models. I choose each problem, propose an approach, and guide the work step by step. I follow the main reasoning and decide whether to accept it, reject it, or suggest an alternative. I generally review the text and code at a high level, looking more closely when needed. So if you ask me about a specific detail later, I'll probably need to revisit it to refresh my memory. Any errors are mine. The results have not yet been peer reviewed.
