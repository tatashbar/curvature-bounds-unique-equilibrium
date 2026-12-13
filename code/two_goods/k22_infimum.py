"""The bound on K22 per unit of trade for two agents (Section 4, after the two-good sufficiency theorem).

If agent 1 buys the value S of good 2 from agent 2, then
  K22 = w1 (a11 + S) + w2 (a21 - S) >= S [min(1, 1/R2) + min(1, 1/R1) - 1],
and for R1, R2 >= 1 the bound S (1/R1 + 1/R2 - 1) is approached when agent 1 owns only good 1, agent 2 owns
only good 2, r12 = R2, r21 = R1, a11/a12 -> infinity and a22/a21 -> infinity.
Part 1 (floating point): 400,000 random two-agent configurations per pair (R1, R2); the smallest K22/S
found is compared with the bound (it must not lie below it).
Part 2 (exact rational arithmetic): K22/S along the limiting sequence a11/a12 = a22/a21 = 10^k.

Run from the repository root:  python3 -I -B code/two_goods/k22_infimum.py
Needs: numpy.  Run time: a few seconds.
"""
from fractions import Fraction as Fr

import numpy as np

rng = np.random.default_rng(2)


def sampled_min(R1, R2, N=400000):
    S = 1.0
    v1 = np.where(rng.random(N) < 0.5, 0.0, np.exp(rng.uniform(-8, 3, N)))   # value of agent 1's good-2 endowment
    v2 = np.where(rng.random(N) < 0.5, 0.0, np.exp(rng.uniform(-8, 3, N)))   # value of agent 2's good-1 endowment
    r12 = np.where(rng.random(N) < 0.5, R2, rng.uniform(0, R2, N))
    r21 = np.where(rng.random(N) < 0.5, R1, rng.uniform(0, R1, N))
    a12 = (S + v1) / r12
    a21 = (S + v2) / r21
    a11 = np.exp(rng.uniform(-10, 14, N))
    a22 = np.exp(rng.uniform(-10, 14, N))
    w1 = a12 / (a11 + a12)
    w2 = a22 / (a21 + a22)
    return (w1 * (a11 + S) + w2 * (a21 - S)).min() / S


def bound(R1, R2):
    return min(1, 1 / R2) + min(1, 1 / R1) - 1


print("Part 1: sampled minimum of K22/S against the bound min(1,1/R2) + min(1,1/R1) - 1")
for R1, R2 in ((1.5, 1.5), (2, 2), (3, 1.5), (1.2, 4), (2.5, 2.5), (1.0, 1.0), (0.5, 0.5), (4, 1.1)):
    m = sampled_min(R1, R2)
    print("  R=(%g,%g): sampled min %.6f ; bound %.6f ; min >= bound: %s" % (R1, R2, m, bound(R1, R2), m >= bound(R1, R2) - 1e-12))

print("Part 2: exact K22/S along the limiting sequence, S = 1")
for R1, R2 in ((Fr(3, 2), Fr(3, 2)), (Fr(2), Fr(2)), (Fr(3), Fr(3, 2)), (Fr(21, 10), Fr(2))):
    vals = []
    for k in (2, 4, 6, 8):
        a12, a21 = 1 / R2, 1 / R1
        a11, a22 = a12 * 10 ** k, a21 * 10 ** k
        K = a12 / (a11 + a12) * (a11 + 1) + a22 / (a21 + a22) * (a21 - 1)
        vals.append("%.9f" % float(K))
    print("  R=(%s,%s): 1/R1 + 1/R2 - 1 = %s ; K22/S for ratio 10^2, 10^4, 10^6, 10^8: %s"
          % (R1, R2, 1 / R1 + 1 / R2 - 1, ", ".join(vals)))
