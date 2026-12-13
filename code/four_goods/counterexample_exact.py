"""Exact check of the four-good economy of Appendix B (Proposition on four goods, Section 6).

Reads data/four_good_economy.json (the rationals of Table 3), and in exact rational arithmetic:
checks the bounds and the pairwise condition, that p = 1 clears all markets exactly and every good is
owned, prints the rounded data of Table 1 and each agent's spending shares, computes K from the
Jacobian lemma, checks K1 = 0 and 1^T K = 0, and computes det K-hat for every choice of numeraire and
det K-hat / det S-hat (S the substitution matrix).  The eigenvalues of K-hat and the nearly null
direction are computed in floating point from the exact matrix.

Run from the repository root:  python3 -I -B code/four_goods/counterexample_exact.py
Needs: sympy, numpy.  Run time: a few seconds.
"""
import json
import os
from fractions import Fraction as Fr

import numpy as np
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = json.load(open(os.path.join(HERE, "..", "data", "four_good_economy.json"), encoding="utf-8"))
n = DATA["goods"]
agents = []
for ag in DATA["agents"]:
    sig = Fr(ag["sigma"])
    a = [sig * Fr(v) for v in ag["ahat"]]
    r = [Fr(v) for v in ag["r"]]
    x = [r[g] * a[g] for g in range(n)]          # consumption = expenditure at unit prices
    E = sum(x)
    home = ag["home"]
    om = [E if g == home - 1 else Fr(0) for g in range(n)]
    T = [x[g] - om[g] for g in range(n)]
    agents.append(dict(home=home, a=a, r=r, x=x, E=E, om=om, T=T))

print('Bounds: max RRA good 1 =', max(ag['r'][0] for ag in agents),
      '; max RRA goods 2-4 =', max(max(ag['r'][1:]) for ag in agents))
b6, bq = Fr(1, 6), 1 / Fr(239, 200)
print('1/6 + 200/239 - 1 =', b6 + bq - 1, '=', float(b6 + bq - 1), ' ; 2*200/239 - 1 =', 2 * bq - 1, '=', float(2 * bq - 1))
print('min RRA =', min(min(ag['r']) for ag in agents), '(all > 0: CRRA components with u\' > 0, u\'\' < 0, Inada)')

excess = [sum(ag['T'][g] for ag in agents) for g in range(n)]
print('aggregate excess demand at p = 1 (exact):', [str(v) for v in excess])
print('each good owned by some agent:', all(sum(ag['om'][g] for ag in agents) > 0 for g in range(n)))

print('\nTable 1 (rounded): endowment, consumption, RRA, spending shares')
for i, ag in enumerate(agents):
    shares = [float(v / ag['E']) for v in ag['x']]
    print(i + 1, 'endowment %.5g of good %d' % (float(ag['E']), ag['home']),
          ' x =', ['%.5g' % float(v) for v in ag['x']], ' r =', [str(v) for v in ag['r']],
          ' spending shares =', ['%.4f' % s for s in shares])

K = sp.zeros(n, n)
S = sp.zeros(n, n)
for ag in agents:
    a = sp.Matrix([sp.Rational(v.numerator, v.denominator) for v in ag['a']])
    T = sp.Matrix([sp.Rational(v.numerator, v.denominator) for v in ag['T']])
    A = sum(a)
    K += sp.diag(*a) - a * a.T / A + a * T.T / A
    S += sp.diag(*a) - a * a.T / A
print('\nK 1 = 0:', all(v == 0 for v in K * sp.ones(n, 1)), '; 1^T K = 0:', all(v == 0 for v in sp.ones(1, n) * K))
Kh = K[1:, 1:]
d = Kh.det()
print('det K-hat (numeraire good 1), exact rational, = %.15e' % float(d))
for s in range(n):
    idx = [g for g in range(n) if g != s]
    ds = K.extract(idx, idx).det()
    print('  numeraire %d: det = %.15e ; equal to the value above: %s' % (s + 1, float(ds), ds == d))
dS = S[1:, 1:].det()
print('det K-hat / det S-hat = %.6e' % float(d / dS))
Kf = np.array(Kh.evalf(30).tolist(), dtype=float)
ev, V = np.linalg.eig(Kf)
print('eigenvalues of K-hat:', np.sort(ev.real))
j = np.argmin(ev.real)
v = V[:, j].real
v = -v / v[np.argmax(np.abs(v))]
print('nearly null direction y (good 1 = 0, scaled so that its largest entry in absolute value is -1):', np.round(np.concatenate([[0], v]), 4))
print('diagonal of K:', ['%.6g' % float(K[g, g]) for g in range(n)])
