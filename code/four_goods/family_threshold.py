"""The four-good family of limit configurations (Section 6): its determinant and the value q_fam(p).

Goods 0, 1, 2, 3; good 0 has bound p, goods 1-3 bound q. Limit agent types (flow form of Section 6):
  A: endowed with good 0, buys goods 2, 3 at RRA q with weights (alpha, 1 - alpha), mass A;
  B: endowed with good 0, buys goods 1, 3 at RRA q with weights (beta, 1 - beta), mass B;
  C: endowed with good 2, buys good 0 at RRA p and good 1 at RRA q with weights (gamma, 1 - gamma), mass C;
  D_g (g = 1, 2, 3): endowed with good g, consumes almost only good g and buys good 0 at RRA p; their
  volumes V_g are fixed by market clearing.
det K-hat (good 0 as numeraire) is computed symbolically.  q_fam(p) is defined here as the value of q at
which all six partial derivatives of the numerator of det K-hat (with respect to A, B, C, alpha, beta,
gamma) vanish, with C = 1 - A - B; it is computed by Newton's method in high-precision arithmetic and
continued in p from p = 3.  The program reports the smallest eigenvalue of the Hessian in
(A, B, alpha, beta, gamma) at the solution.  This is floating-point (high-precision) computation, not a proof.

Second part: for p = 3, 4, 6 it recomputes q_fam(p) to 110 digits and checks that the stated integer
polynomial of degree 9 is irreducible over the rationals (sympy) and vanishes at q_fam(p) to that precision.
These polynomials were found by an integer-relation search; the check does not prove that they are exact.

Run from the repository root:  python3 -I -B code/four_goods/family_threshold.py
Needs: sympy, mpmath.  Run time: about seven minutes.
"""
import sympy as sp
import mpmath as mp

p, q, al, be, ga, A, B, C = sp.symbols("p q alpha beta gamma A B C", positive=True)


def limit_type(k, w, r):
    """flow form K = diag(w) - w u^T, T = w - u with u_g = w_g (1 - r_g) off the home good k."""
    w = sp.Matrix(w)
    u = sp.Matrix([w[g] * (1 - r[g]) for g in range(4)])
    u[k] = 0
    u[k] = 1 - sum(u)
    return sp.diag(*w) - w * u.T, w - u


def D_type(g):
    """limit of an agent endowed with good g, own share -> 1, buying good 0 at RRA p, per unit volume."""
    K = sp.zeros(4, 4)
    K[g, 0] = 1 - 1 / p
    K[0, g] = -1 / p
    K[g, g] = -(1 - 1 / p)
    K[0, 0] = 1 / p
    T = sp.zeros(4, 1)
    T[0] = 1
    T[g] = -1
    return K, T


KA, TA = limit_type(0, [0, 0, al, 1 - al], [0, q, q, q])
KB, TB = limit_type(0, [0, be, 0, 1 - be], [0, q, q, q])
KC, TC = limit_type(2, [ga, 1 - ga, 0, 0], [p, q, 0, q])
K = A * KA + B * KB + C * KC
T = A * TA + B * TB + C * TC
V = [sp.simplify(T[g]) for g in (1, 2, 3)]
for g in (1, 2, 3):
    Kd, Td = D_type(g)
    K = K + V[g - 1] * Kd
    T = T + V[g - 1] * Td
assert all(sp.simplify(v) == 0 for v in T), "markets do not clear"
print("volumes of D_1, D_2, D_3:", V)
det = sp.factor(sp.expand(K[1:, 1:].det()))
num, den = sp.fraction(sp.together(det))
num = sp.expand(num)
print("denominator of det K-hat:", sp.factor(den), "(positive for p > 0)")
print("numerator: homogeneous of degree", sp.Poly(num, A, B, C).total_degree(), "in the masses A, B, C;",
      len(sp.Poly(num, A, B, C, al, be, ga, q, p).terms()), "terms")

X = (A, B, al, be, ga, q)
eqs = [sp.diff(num, v).subs(C, 1 - A - B) for v in (A, B, C, al, be, ga)]
F = sp.lambdify((p,) + X, eqs, "mpmath")
J = sp.lambdify((p,) + X, sp.Matrix(eqs).jacobian(X), "mpmath")
H = sp.lambdify((p,) + X, sp.hessian(num.subs(C, 1 - A - B), (A, B, al, be, ga)), "mpmath")


def newton(pv, x0, tol_digits):
    x = mp.matrix(x0)
    for _ in range(100):
        f = mp.matrix(F(pv, *x))
        if mp.norm(f) < mp.mpf(10) ** (-tol_digits):
            break
        x = x - mp.lu_solve(mp.matrix(J(pv, *x)), f)
    return x, mp.norm(mp.matrix(F(pv, *x)))


def report(pv, x, res):
    pw = pv / (pv - 1)
    ev = mp.eig(mp.matrix(H(pv, *x)))[0]
    mineig = min(mp.re(e) for e in ev)
    print("p=%-5s q_fam=%-24s p/(p-1)=%-13s gap=%-9s percent  residual=%-8s min Hessian eigenvalue=%s"
          % (mp.nstr(pv, 4), mp.nstr(x[5], 20), mp.nstr(pw, 10), mp.nstr((pw - x[5]) / pw * 100, 5),
             mp.nstr(res, 2), mp.nstr(mineig, 3)))


mp.mp.dps = 60
# starting point at p = 3 (A, B, alpha, beta, gamma, q)
x3 = [mp.mpf(v) for v in ["0.876196504", "0.0996066388", "0.747850473", "0.252149527", "0.795402371", "1.4959053"]]
x3, r3 = newton(mp.mpf(3), x3, 50)
sols = {3: x3}
report(mp.mpf(3), x3, r3)
for targets in ([3.5, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 20], [2.8, 2.5, 2.2, 2.1, 2.05]):
    pc, xc, hist = mp.mpf(3), x3, []
    for pt in targets:
        pt = mp.mpf(pt)
        n = max(1, int(abs(pt - pc) / (mp.mpf("0.02") * min(pc, pt))) + 1)
        for k in range(1, n + 1):
            pn = pc + (pt - pc) * k / n
            if len(hist) >= 2:
                (pa, xa), (pb, xb) = hist[-2], hist[-1]
                guess = [xb[i] + (xb[i] - xa[i]) * (pn - pb) / (pb - pa) for i in range(6)]
            else:
                guess = list(xc)
            xc, res = newton(pn, guess, 50)
            hist.append((pn, xc))
        pc = pt
        sols[float(pt)] = xc
        report(pt, xc, res)
        if abs(pt - 2) > 0.04:
            print("        gap / (p-2)^2 = %s" % mp.nstr(((pt / (pt - 1)) - xc[5]) / (pt / (pt - 1)) * 100 / (pt - 2) ** 2, 4))

print("\nCritical points used for the interior economies (rounded to 14 significant digits):")
for pv in (3, 4, 6):
    x = sols[pv]
    print("p=%d: A=%s B=%s alpha=%s beta=%s gamma=%s q_fam=%s" % tuple([pv] + [mp.nstr(v, 14) for v in x]))

print("\nDegree-9 polynomials (integer-relation search), checked at 110 digits:")
polys = {
    3: [2048, -9984, 5409, 27520, -21114, -35856, 28440, 13338, -5994, -3888],
    4: [27, -117, -185, 818, 190, -1910, 923, 589, -192, -144],
    6: [2000, -7200, -74544, 97240, 417060, -838620, 281565, 230958, -59940, -48600],
}
qs = sp.symbols("q")
for pv, c in polys.items():
    mp.mp.dps = 120
    x, res = newton(mp.mpf(pv), sols[pv], 112)
    mp.mp.dps = 110
    val = mp.polyval([mp.mpf(ci) for ci in c], x[5])
    scale = sum(abs(ci) * abs(x[5]) ** (len(c) - 1 - i) for i, ci in enumerate(c))
    Pq = sp.Poly(sum(ci * qs ** (len(c) - 1 - i) for i, ci in enumerate(c)), qs)
    print("p=%d: q_fam = %s ; Newton residual %s ; |P(q_fam)| / sum|c_i q^i| = %s ; irreducible over Q: %s ; degree %d"
          % (pv, mp.nstr(x[5], 30), mp.nstr(res, 3), mp.nstr(abs(val) / scale, 3), Pq.is_irreducible, Pq.degree()))
