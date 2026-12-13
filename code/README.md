# Programs

Every program is run from the repository root with Python 3.11:

    python3 -I -B code/<folder>/<name>.py

and prints its results; the saved output of `code/<folder>/<name>.py` is `code/outputs/<name>.txt` (LF line
endings; on Windows compare with `diff --strip-trailing-cr`). Programs marked *exact* use rational arithmetic
(`fractions`, `sympy`) or computer algebra and certify the statements that the text calls exact; programs marked
*interval* use ball arithmetic (`python-flint`) and certify what they say; the others are floating point or
high-precision numerics and give evidence only. Run times were measured on a desktop PC (Windows 11).
Requirements: `numpy`, `sympy`, `mpmath`, and for two programs `python-flint` (`pip install python-flint`).
No program writes files; the programs read only the JSON data in `code/data/` (and `certificate_signs.py` loads
`certificate_forms.py`).

## Data

- `data/four_good_economy.json`: the exact rationals of Table 3 (Appendix B), the four-good economy of
  Proposition 13.
- `data/four_good_family_points.json`: the parameters of the interior four-good economies of Appendix C (Table 4).

## identities

- `symbolic_checks.py` (exact; sympy; about 15 s). The Jacobian lemma (D Dx_i D = -K_i for n = 2, 3, 4, from the
  first-order conditions and the budget), formula (2) for K22, the values phi^(2), phi^(1) in the proof of
  Theorem 4, K22 of the construction of Theorem 5 and its limit, and the identities in the proof of Lemma 7.

## two_goods

- `k22_infimum.py` (floating point and exact; numpy; a few seconds). The bound on K22 per unit of trade after
  Theorem 4: 400,000 random two-agent configurations per pair of bounds never go below
  min(1, 1/R1) + min(1, 1/R2) - 1, and the exact limiting sequence approaches 1/R1 + 1/R2 - 1.
- `bump_example.py` (mpmath and interval; mpmath, python-flint; about 100 s). The numerical illustration of
  Section 4: the set where RRA exceeds 2, the three zeros of z_2, agent 1's curvature at the outer two, and signs of
  z_2 on both sides of each zero certified by interval arithmetic.

## three_goods

- `certificate_forms.py` (exact; sympy; about 15 s). Rederives the 24 forms G_{k,S} of the three-good certificate
  from the Jacobian lemma and the flow form and compares them with Table 2.
- `certificate_signs.py` (exact; sympy; about 20 s, it reruns the previous program silently). Checks that 22 forms
  have only nonnegative coefficients after p = 2 + P, t = a/(a + b); handles the square and the binary quadratic
  form; prints the coefficients used in the strictness step of Theorem 12.
- `cycle_example.py` (exact; sympy; a few seconds). The three-agent trade cycle of Section 6: limits of y'Ky and
  det K-hat, the limit matrix, positivity of the diagonal and of the determinant of K-hat for every delta > 0,
  an explicit positive diagonal P with P K-hat + K-hat' P positive definite at R = 3, 6 and three values of delta,
  and an interior version with a third-good share of 10^-9.

## pairwise_necessity

- `schur_formula_check.py` (exact; sympy; a few seconds). Lemma 9 on the four-good economy: adds m = 1, 2, 3 goods
  with components eps*log x, computes det K-hat directly and compares it with both closed forms of the lemma, for
  eps = 1/10, 1/1000, 10^-6, 10^-8.

## four_goods

- `counterexample_exact.py` (exact; sympy, numpy; a few seconds). Proposition 13 at p = 1: bounds, exact market
  clearing, rounded data of Table 1 and spending shares, K from the Jacobian lemma, det K-hat for every numeraire,
  det K-hat / det S-hat; eigenvalues and the nearly null direction in floating point from the exact matrix.
- `counterexample_equilibria.py` (interval; mpmath, python-flint; about 15 s). Newton in 60 digits from three
  starting points, then the Krawczyk test on boxes of radius 10^-30 in (log p_2, log p_3, log p_4, log mu_1..7):
  each box contains exactly one equilibrium; encloses det K-hat (index); and compares the exact det K-hat at p = 1
  with a 60-digit finite-difference Jacobian of the actual excess demand.
- `family_threshold.py` (high precision; sympy, mpmath; about 7 minutes). The family of limit configurations of
  Section 6: its determinant symbolically, the critical-point equations and their solution q_fam(p) by Newton in
  60 digits, continued in p (p = 2.05 to 20), with the smallest Hessian eigenvalue; the critical points used for
  the interior economies; and, for p = 3, 4, 6, a 110-digit check that q_fam(p) is a root of the stated degree-9
  integer polynomial and that the polynomial is irreducible over the rationals. Numerical evidence only.
- `family_interior_exact.py` (exact; mpmath for the second check; a few seconds). The interior four-good economies of
  Appendix C at the three points of Table 4, in two constructions: positivity, bounds, ownership, exact market
  clearing, exact det K-hat < 0; and, for construction I, a 130-digit finite-difference Jacobian of the actual CRRA
  excess demand.

## Scope

The proofs in the text establish the results; these programs check the computed statements. The linear-programming
searches by which the three-good certificate and the four-good configurations were found are not included; no
statement of the text rests on them.
