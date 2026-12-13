"""Adding goods with components eps*log (the lemma on added goods, Section 6), checked exactly.

The four-good economy of Appendix B (data/four_good_economy.json; N = 7 agents, every marginal utility
of income equal to 1 at p = 1) is extended by m = 1, 2, 3 goods at price 1, for which every agent has the
component eps*log x and endowment eps.  For eps in {1/10, 1/1000, 10^-6, 10^-8} the program computes, in
exact rational arithmetic, det K-hat of the extended economy (good 1 as numeraire) directly from the
Jacobian lemma, and compares it with the two closed forms of the lemma:
  det K-hat_new = eps^m N^(m-1) (N - m eps s) det(K-hat_eps + m eps/(N - m eps s) beta delta^T)
               = eps^m N^(m-1) [ (N - m eps s) det K-hat_eps + m eps delta^T adj(K-hat_eps) beta ],
with s = sum_i 1/A_i, beta_g = sum_i a_ig/A_i, delta_g = sum_i (T_ig - a_ig)/A_i (A_i including the added
goods).  It also prints N/(m s_0), with s_0 = sum_i 1/A_i before the goods are added; since s <= s_0,
every eps below it gives N - m eps s > 0.

Run from the repository root:  python3 -I -B code/pairwise_necessity/schur_formula_check.py
Needs: sympy.  Run time: a few seconds.
"""
import json
import os
from fractions import Fraction as Fr

import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = json.load(open(os.path.join(HERE, "..", "data", "four_good_economy.json"), encoding="utf-8"))
n0 = DATA["goods"]
Q = lambda f: sp.Rational(f.numerator, f.denominator)
base = []
for ag in DATA["agents"]:
    sig = Fr(ag["sigma"])
    a = [sig * Fr(v) for v in ag["ahat"]]
    r = [Fr(v) for v in ag["r"]]
    x = [r[g] * a[g] for g in range(n0)]
    E = sum(x)
    T = [x[g] - (E if g == ag["home"] - 1 else 0) for g in range(n0)]
    base.append((sp.Matrix([Q(v) for v in a]), sp.Matrix([Q(v) for v in T])))
N = len(base)


def K_of(agent_list, n):
    K = sp.zeros(n, n)
    for a, T in agent_list:
        A = sum(a)
        K += sp.diag(*a) - a * a.T / A + a * T.T / A
    return K


s0 = sum(1 / sum(a) for a, T in base)
print("N = %d agents; s_0 = sum_i 1/A_i (before adding goods) = %.6e" % (N, float(s0)))
for m in (1, 2, 3):
    print("m = %d added goods: N/(m s_0) = %.4e" % (m, float(N / (m * s0))))
    for eps in (sp.Rational(1, 10), sp.Rational(1, 1000), sp.Rational(1, 10 ** 6), sp.Rational(1, 10 ** 8)):
        emb = [(sp.Matrix(list(a) + [eps] * m), sp.Matrix(list(T) + [0] * m)) for a, T in base]
        K = K_of(emb, n0 + m)
        assert all(v == 0 for v in sp.ones(1, n0 + m) * K) and all(v == 0 for v in K * sp.ones(n0 + m, 1))
        d = K[1:, 1:].det()
        s = sum(1 / sum(a) for a, T in emb)
        beta = sp.Matrix([sum(a[g] / sum(a) for a, T in emb) for g in range(1, n0)])
        delta = sp.Matrix([sum((T[h] - a[h]) / sum(a) for a, T in emb) for h in range(1, n0)])
        Keps = K[1:n0, 1:n0]
        f1 = eps ** m * N ** (m - 1) * (N - m * eps * s) * (Keps + m * eps / (N - m * eps * s) * beta * delta.T).det()
        f2 = eps ** m * N ** (m - 1) * ((N - m * eps * s) * Keps.det() + m * eps * (delta.T * Keps.adjugate() * beta)[0, 0])
        print("   eps=%-12s N - m eps s %s 0; det K-hat = %+.6e; first form equal: %s; second form equal: %s"
              % (eps, ">" if N - m * eps * s > 0 else "<=", float(d), d == f1, d == f2))
