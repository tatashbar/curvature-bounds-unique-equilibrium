"""Further equilibria of the four-good economy of Appendix B, certified by interval arithmetic.

Unknowns: log p_2, log p_3, log p_4 (p_1 = 1) and log mu_1, ..., log mu_7 (marginal utilities of income).
Demand of the CRRA economy: x_ig = xstar_ig * exp(-(L_i + P_g)/r_ig) (beta_ig = xstar_ig^r_ig).
Equations: budgets (divided by the value of the endowment) and market clearing of goods 2, 3, 4
(divided by the total endowment).  From each starting point the program refines a zero by Newton's
method in 60-digit arithmetic and then applies the Krawczyk test (python-flint, 400-bit balls) on a box
of radius 10^-30 around it: if K(X) lies in the interior of X, the box contains exactly one zero.  On
that box it encloses det K-hat (Jacobian lemma, good 1 as numeraire), whose sign is the index.
Finally it compares the exact det K-hat at p = 1 with a central finite-difference Jacobian of the
actual excess demand in 60-digit arithmetic (step 10^-20).

Run from the repository root:  python3 -I -B code/four_goods/counterexample_equilibria.py
Needs: mpmath, python-flint.  Run time: about 15 seconds.
"""
import json
import os
from fractions import Fraction as Fr
import mpmath as mp
from flint import arb, arb_mat, fmpq, ctx

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = json.load(open(os.path.join(HERE, "..", "data", "four_good_economy.json"), encoding="utf-8"))
agents = []
for ag in DATA["agents"]:
    sig = Fr(ag["sigma"])
    a = [sig * Fr(v) for v in ag["ahat"]]
    r = [Fr(v) for v in ag["r"]]
    x = [r[g] * a[g] for g in range(4)]
    E = sum(x)
    om = [E if g == ag["home"] - 1 else Fr(0) for g in range(4)]
    agents.append(dict(home=ag["home"], a=a, r=r, x=x, E=E, om=om))
n, I = 4, len(agents)
Xtot = [sum(ag['om'][g] for ag in agents) for g in range(n)]

mp.mp.dps = 60


def F_mp(v):
    P = [mp.mpf(0)] + [v[0], v[1], v[2]]
    L = v[3:]
    out = []
    X = [[mp.mpf(ag['x'][g].numerator)/ag['x'][g].denominator * mp.exp(-(L[i]+P[g])/(mp.mpf(ag['r'][g].numerator)/ag['r'][g].denominator))
          for g in range(n)] for i, ag in enumerate(agents)]
    for i, ag in enumerate(agents):
        h = ag['home']-1
        E = mp.mpf(ag['E'].numerator)/ag['E'].denominator
        out.append(sum(mp.exp(P[g]-P[h])*X[i][g] for g in range(n))/E - 1)
    for g in range(1, n):
        Xg = mp.mpf(Xtot[g].numerator)/Xtot[g].denominator
        out.append(sum(X[i][g] for i in range(I))/Xg - 1)
    return out


def solve_mu(P):
    # log mu_i for each agent given log prices P (len 4): budget is decreasing in L
    Ls = []
    for i, ag in enumerate(agents):
        h = ag['home']-1
        E = mp.mpf(ag['E'].numerator)/ag['E'].denominator
        f = lambda L: sum(mp.exp(P[g]-P[h])*mp.mpf(ag['x'][g].numerator)/ag['x'][g].denominator *
                          mp.exp(-(L+P[g])/(mp.mpf(ag['r'][g].numerator)/ag['r'][g].denominator)) for g in range(n))/E - 1
        lo, hi = mp.mpf(-50), mp.mpf(50)
        for _ in range(400):
            mid = (lo+hi)/2
            if f(mid) > 0:
                lo = mid
            else:
                hi = mid
        Ls.append((lo+hi)/2)
    return Ls


def refine(p_guess):
    P = [mp.mpf(0)] + [mp.log(v) for v in p_guess[1:]]
    L = solve_mu(P)
    v0 = P[1:] + L
    v = list(v0)
    for it in range(100):
        pt = [arb(arb(mp.nstr(x, 90)).mid()) for x in v]
        Fa, Ja, _, _ = F_and_J_arb(pt)
        Fm = mp.matrix([mp.mpf(f.mid().str(80, radius=False)) for f in Fa])
        Jm = mp.matrix([[mp.mpf(Ja[i][j].mid().str(80, radius=False)) for j in range(10)] for i in range(10)])
        dx = mp.lu_solve(Jm, Fm)
        v = [v[j]-dx[j] for j in range(10)]
        if mp.norm(dx) < mp.mpf(10)**(-55):
            break
    return v


# ---------------- interval part ----------------
ctx.prec = 400


def A(fr):
    return arb(fmpq(fr.numerator, fr.denominator))


def F_and_J_arb(V):
    """V: list of 10 arb. Returns F (list) and J (list of lists) in interval arithmetic."""
    P = [arb(0)] + V[0:3]
    L = V[3:]
    X = [[A(ag['x'][g]) * (-(L[i]+P[g])/A(ag['r'][g])).exp() for g in range(n)] for i, ag in enumerate(agents)]
    F = [None]*10
    J = [[arb(0)]*10 for _ in range(10)]
    for i, ag in enumerate(agents):
        h = ag['home']-1
        E = A(ag['E'])
        terms = [(P[g]-P[h]).exp()*X[i][g]/E for g in range(n)]
        F[i] = sum(terms, arb(0)) - 1
        # d/dL_i
        J[i][3+i] = sum([-terms[g]/A(ag['r'][g]) for g in range(n)], arb(0))
        for m in range(1, n):
            d = arb(0)
            for g in range(n):
                coef = (1 if g == m else 0) - (1 if h == m else 0)
                d += terms[g]*coef
                if g == m:
                    d -= terms[g]/A(ag['r'][g])
            J[i][m-1] = d
    for g in range(1, n):
        row = 7 + (g-1)
        Xg = A(Xtot[g])
        F[row] = sum([X[i][g] for i in range(I)], arb(0))/Xg - 1
        for i, ag in enumerate(agents):
            J[row][3+i] = -X[i][g]/A(ag['r'][g])/Xg
        J[row][g-1] = sum([-X[i][g]/A(agents[i]['r'][g]) for i in range(I)], arb(0))/Xg
    return F, J, X, P


def krawczyk(mid_float, rad):
    m = [arb(mp.nstr(v, 80)) for v in mid_float]          # exact binary midpoints (arb from string -> rounded ball);
    m = [arb(v.mid()) for v in m]                           # make them exact points
    Xbox = [arb(m[j].mid(), rad) for j in range(10)]
    Fm, _, _, _ = F_and_J_arb(m)
    _, JX, _, _ = F_and_J_arb(Xbox)
    # Y = approximate inverse of J(m), made exact
    _, Jm, _, _ = F_and_J_arb(m)
    Jm_mp = mp.matrix([[mp.mpf(Jm[i][j].mid().str(60, radius=False)) for j in range(10)] for i in range(10)])
    Y_mp = Jm_mp**-1
    Y = [[arb(arb(mp.nstr(Y_mp[i, j], 70)).mid()) for j in range(10)] for i in range(10)]
    Kx = []
    for i in range(10):
        s = m[i] - sum([Y[i][j]*Fm[j] for j in range(10)], arb(0))
        for j in range(10):
            cij = (arb(1) if i == j else arb(0)) - sum([Y[i][k]*JX[k][j] for k in range(10)], arb(0))
            s += cij*(Xbox[j]-m[j])
        Kx.append(s)
    inside = all(Xbox[j].contains_interior(Kx[j]) for j in range(10))
    return inside, Xbox, Kx


def index_at(Xbox):
    F, J, X, P = F_and_J_arb(Xbox)
    p = [Pg.exp() for Pg in P]
    K = [[arb(0)]*n for _ in range(n)]
    for i, ag in enumerate(agents):
        e = [p[g]*X[i][g] for g in range(n)]
        a = [e[g]/A(ag['r'][g]) for g in range(n)]
        om = [A(ag['om'][g]) for g in range(n)]
        T = [e[g]-p[g]*om[g] for g in range(n)]
        Ai = sum(a, arb(0))
        for g in range(n):
            for h in range(n):
                K[g][h] += (a[g] if g == h else arb(0)) - a[g]*a[h]/Ai + a[g]*T[h]/Ai
    Kh = arb_mat([[K[g][h] for h in range(1, n)] for g in range(1, n)])
    return Kh.det(), p


for guess in [(1, 0.28254, 0.96243, 1.25615), (1, 10.7775, 1.09655, 0.55551), (1, 1, 1, 1)]:
    sol = refine(guess)
    print('guess', guess)
    print('  refined p =', [mp.nstr(mp.exp(v), 12) for v in sol[:3]], ' max|F| =', mp.nstr(max(abs(f) for f in F_mp(sol)), 5))
    for rad in ['1e-30', '1e-25', '1e-20']:
        ok, Xbox, Kx = krawczyk(sol, arb(rad))
        print('  Krawczyk radius', rad, 'K(X) in interior of X:', ok)
        if ok:
            d, p = index_at(Xbox)
            print('  p in', [str(v) for v in p])
            print('  det Khat in', d, ' sign certified:', (d > 0) or (d < 0), ' index', '+1' if d > 0 else ('-1' if d < 0 else '?'))
            break

# high-precision finite-difference check of D Dz D = -K at p = 1
print('\nFinite-difference check of the Jacobian lemma at p = 1:')
mp.mp.dps = 60


def zfun(pv):
    P = [mp.log(v) for v in pv]
    L = solve_mu(P)
    z = []
    for g in range(n):
        s = mp.mpf(0)
        for i, ag in enumerate(agents):
            s += mp.mpf(ag['x'][g].numerator)/ag['x'][g].denominator*mp.exp(-(L[i]+P[g])/(mp.mpf(ag['r'][g].numerator)/ag['r'][g].denominator)) \
                 - mp.mpf(ag['om'][g].numerator)/ag['om'][g].denominator
        z.append(s)
    return z


hstep = mp.mpf(10)**(-20)
Kfd = [[None]*n for _ in range(n)]
for h in range(n):
    pp = [mp.mpf(1)]*n; pm = [mp.mpf(1)]*n
    pp[h] += hstep; pm[h] -= hstep
    zp, zm = zfun(pp), zfun(pm)
    for g in range(n):
        Kfd[g][h] = -(zp[g]-zm[g])/(2*hstep)
Kfd_hat = mp.matrix([[Kfd[g][h] for h in range(1, n)] for g in range(1, n)])
print('  det of -(Dz)hat by finite differences:', mp.nstr(mp.det(Kfd_hat), 20))
