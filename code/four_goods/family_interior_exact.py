"""Exact check of the interior four-good economies of Section 6 and Appendix C.

For each point (p, q) in data/four_good_family_points.json the program builds economies with six agents
(types A, B, C, D_1, D_2, D_3 of the family of Section 6, made fully interior) in two ways:
  construction I : A, B, C give share eps to the goods they do not buy (RRA eta there, RRA q on
                   good 1 for A and B); D_g gives share eps to good 0 at RRA p and eps^2 to the two other
                   goods at RRA eta; eps = 1/10^7, eta = 1/10^14;
  construction II: A, B, C give share eta = eps^2 to the goods they do not buy (RRA eta on the good
                   that is not bought, RRA 1 on the home good of A, B and on good 2 for C); D_g gives
                   share eps to good 0 at RRA p and eta to the two other goods at RRA eta; eps = 1/10^9.
Shares are shares of the curvature-weighted expenditure a_g = e_g / r_g in its total.  The masses of A,
B, C are the printed rationals (C = 1 - A - B); the masses of D_1, D_2, D_3 are solved exactly
(Cramer's rule over the rationals) so that goods 1, 2, 3 clear.  For each economy the program checks
in exact rational arithmetic that every share and every RRA value is positive, that the RRA values
respect the bounds (p on good 0, q on goods 1 to 3), that every good is owned, that every mass is
positive, and that all four markets clear; it then computes K from the Jacobian lemma (Section 3)
and det K-hat (good 0 as numeraire) exactly.

As a second, independent check it computes, for construction I, the excess demand of the CRRA economy
that realizes the configuration at unit prices (u_g(x) = e_g^r x^(1-r)/(1-r)), differentiates it by
central finite differences in 130-digit arithmetic and compares det of -(Dz)-hat with the exact value.

Run from the repository root:  python3 -I -B code/four_goods/family_interior_exact.py
Needs: mpmath (standard library fractions otherwise).  Run time: a few seconds.
"""
import json
import os
from fractions import Fraction as Fr

import mpmath as mp

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = json.load(open(os.path.join(HERE, "..", "data", "four_good_family_points.json"), encoding="utf-8"))
N = 4


def det3(M):
    return (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
            - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
            + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]))


def normalize(w):
    s = sum(w)
    return [v / s for v in w]


def make_agent(mass, shares, rra, home):
    a = [mass * s for s in shares]
    e = [rra[g] * a[g] for g in range(N)]
    E = sum(e)
    omega = [E if g == home else Fr(0) for g in range(N)]
    T = [e[g] - omega[g] for g in range(N)]
    return dict(mass=mass, w=shares, r=rra, home=home, a=a, e=e, E=E, omega=omega, T=T)


def specs(construction, P, Q, al, be, ga, eps):
    one = Fr(1)
    if construction == "I":
        eta = Fr(1, 10 ** 14)
        abc = [("A", normalize([eps, eps, al, 1 - al]), [eta, Q, Q, Q], 0),
               ("B", normalize([eps, be, eps, 1 - be]), [eta, Q, Q, Q], 0),
               ("C", normalize([ga, 1 - ga, eps, eps]), [P, Q, eta, Q], 2)]
        small = eps * eps
    else:
        eta = eps * eps
        abc = [("A", [eta, eta, al * (1 - 2 * eta), (1 - al) * (1 - 2 * eta)], [one, eta, Q, Q], 0),
               ("B", [eta, be * (1 - 2 * eta), eta, (1 - be) * (1 - 2 * eta)], [one, Q, eta, Q], 0),
               ("C", [ga * (1 - 2 * eta), (1 - ga) * (1 - 2 * eta), eta, eta], [P, Q, one, eta], 2)]
        small = eta
    ds = []
    for g in (1, 2, 3):
        w = [eps, small, small, small]
        w[g] = 1 - eps - 2 * small
        r = [P, eta, eta, eta]
        r[g] = eta if construction == "I" else one
        ds.append(("D%d" % g, w, r, g))
    return abc, ds


def build(construction, pt, eps):
    P, Q = Fr(pt["p"]), Fr(pt["q"])
    mA, mB = Fr(pt["A"]), Fr(pt["B"])
    masses = {"A": mA, "B": mB, "C": 1 - mA - mB}
    abc, ds = specs(construction, P, Q, Fr(pt["alpha"]), Fr(pt["beta"]), Fr(pt["gamma"]), eps)
    agents = {name: make_agent(masses[name], w, r, k) for (name, w, r, k) in abc}
    unit = [make_agent(Fr(1), w, r, k)["T"] for (_, w, r, k) in ds]
    base = [sum(ag["T"][h] for ag in agents.values()) for h in range(N)]
    M = [[unit[j][h] for j in range(3)] for h in (1, 2, 3)]
    rhs = [-base[h] for h in (1, 2, 3)]
    dM = det3(M)
    lam = []
    for j in range(3):
        Mj = [row[:] for row in M]
        for i in range(3):
            Mj[i][j] = rhs[i]
        lam.append(det3(Mj) / dM)
    for j, (name, w, r, k) in enumerate(ds):
        agents[name] = make_agent(lam[j], w, r, k)
    return P, Q, agents, lam


def K_exact(agents):
    K = [[Fr(0)] * N for _ in range(N)]
    for ag in agents.values():
        a, T = ag["a"], ag["T"]
        A = sum(a)
        for g in range(N):
            for h in range(N):
                K[g][h] += (a[g] if g == h else 0) - a[g] * a[h] / A + a[g] * T[h] / A
    return K


def fd_det(agents, digits=130):
    """det of -(Dz)-hat at unit prices for the CRRA realization, by central differences."""
    mp.mp.dps = digits
    ags = list(agents.values())
    mpf = lambda f: mp.mpf(f.numerator) / f.denominator
    pre = [([mpf(v) for v in ag["e"]], [mpf(v) for v in ag["r"]], [mpf(v) for v in ag["omega"]]) for ag in ags]

    def z(prices):
        out = [mp.mpf(0)] * N
        lp = [mp.log(v) for v in prices]
        for e, r, om in pre:
            wealth = sum(prices[g] * om[g] for g in range(N))
            L = mp.mpf(0)
            for _ in range(200):
                x = [e[g] * mp.exp(-(L + lp[g]) / r[g]) for g in range(N)]
                f = sum(prices[g] * x[g] for g in range(N)) - wealth
                df = -sum(prices[g] * x[g] / r[g] for g in range(N))
                step = f / df
                L -= step
                if abs(step) < mp.mpf(10) ** (-(digits - 5)):
                    break
            for g in range(N):
                out[g] += e[g] * mp.exp(-(L + lp[g]) / r[g]) - om[g]
        return out

    h = mp.mpf(10) ** (-50)
    J = [[None] * N for _ in range(N)]
    for k in range(N):
        pp = [mp.mpf(1)] * N
        pm = [mp.mpf(1)] * N
        pp[k] += h
        pm[k] -= h
        zp, zm = z(pp), z(pm)
        for g in range(N):
            J[g][k] = -(zp[g] - zm[g]) / (2 * h)
    z0 = z([mp.mpf(1)] * N)
    return mp.det(mp.matrix([[J[g][k] for k in range(1, N)] for g in range(1, N)])), max(abs(v) for v in z0)


def check(construction, pt, eps, fd=False):
    P, Q, agents, lam = build(construction, pt, eps)
    shares_ok = all(all(s > 0 for s in ag["w"]) and sum(ag["w"]) == 1 for ag in agents.values())
    rra_ok = all(all(v > 0 for v in ag["r"]) and ag["r"][0] <= P and all(v <= Q for v in ag["r"][1:])
                 for ag in agents.values())
    mass_ok = all(ag["mass"] > 0 for ag in agents.values())
    owned = all(sum(ag["omega"][g] for ag in agents.values()) > 0 for g in range(N))
    clear = all(sum(ag["T"][g] for ag in agents.values()) == 0 for g in range(N))
    K = K_exact(agents)
    rows0 = all(sum(K[g]) == 0 for g in range(N)) and all(sum(K[g][h] for g in range(N)) == 0 for h in range(N))
    d = det3([[K[g][h] for h in range(1, N)] for g in range(1, N)])
    print("  construction %-2s eps=%s: shares>0 %s, RRA within bounds %s, masses>0 %s, goods owned %s, "
          "markets clear %s, K1=0 and 1^T K=0 %s" % (construction, eps, shares_ok, rra_ok, mass_ok, owned, clear, rows0))
    print("      masses of D_1, D_2, D_3: %s" % ", ".join("%.6e" % float(v) for v in lam))
    print("      det K-hat (exact rational) = %.4e ; negative: %s" % (float(d), d < 0))
    ok = shares_ok and rra_ok and mass_ok and owned and clear and rows0 and d < 0
    if fd:
        dfd, zres = fd_det(agents)
        rel = abs(dfd - mp.mpf(d.numerator) / d.denominator) / abs(dfd)
        print("      CRRA realization: max |z(1)| = %s ; det of -(Dz)-hat by finite differences = %s ;"
              " relative difference %s" % (mp.nstr(zres, 3), mp.nstr(dfd, 12), mp.nstr(rel, 3)))
    return ok


allok = True
for pt in DATA["points"]:
    P, Q = Fr(pt["p"]), Fr(pt["q"])
    pw = P / (P - 1)
    gap = (pw - Q) / pw
    print("\n=== p = %s, q = %s ; p/(p-1) = %s ; relative gap (p/(p-1) - q)/(p/(p-1)) = %.6f percent"
          % (pt["p"], pt["q"], pw, float(100 * gap)))
    allok &= check("I", pt, Fr(1, 10 ** 7), fd=True)
    for k in (8, 9):
        allok &= check("II", pt, Fr(1, 10 ** k))
print("\nall economies satisfy the assumptions and have det K-hat < 0:", allok)
