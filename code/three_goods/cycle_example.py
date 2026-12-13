"""The three-agent trade cycle of Section 6 ("Between the endpoints"), computed from the Jacobian lemma.

Three goods with bounds R_1 = R > 2, R_2 = R_3 = R/(R-1).  Agent i (i = 1, 2, 3) is endowed with good i,
consumes one unit of good i at RRA delta and buys one unit of the next good in the cycle 1 -> 2 -> 3 -> 1
at the bound of that good; prices are 1.  In the first part each agent's share of the third good is 0
(a limit configuration); in the last part each agent also consumes theta = 10^-9 of the third good at RRA 1
(endowment of the home good raised by theta), which makes every consumption interior.

The program prints, symbolically in R and delta: the limits as delta -> 0 of y^T K y at y = (0, 1, 2)
and of det K-hat (good 1 as numeraire), the limit matrix K-hat, and the diagonal entries and determinant
of K-hat for delta > 0.  Then, in exact rational arithmetic for R in {3, 6} and delta in
{1/10, 1/1000, 10^-6}: the diagonal of K-hat, y^T K y, det K-hat, and a positive diagonal
P = diag(1, x) with P K-hat + K-hat^T P positive definite (checked by its leading principal minors).
For the limit K-hat it prints the maximum over x > 0 of det(P K-hat + K-hat^T P).

Run from the repository root:  python3 -I -B code/three_goods/cycle_example.py
Needs: sympy.  Run time: a few seconds.
"""
import sympy as sp

R, d = sp.symbols("R delta", positive=True)
CYCLE = [(0, 1), (1, 2), (2, 0)]


def K_matrix(Rv, dv, theta=0):
    bounds = [Rv, Rv / (Rv - 1), Rv / (Rv - 1)]
    K = sp.zeros(3, 3)
    T_total = sp.zeros(3, 1)
    for o, b in CYCLE:
        t = 3 - o - b
        e = [0, 0, 0]
        r = [1, 1, 1]
        e[o], e[b], e[t] = 1, 1, theta
        r[o], r[b], r[t] = dv, bounds[b], 1
        a = sp.Matrix([sp.sympify(e[g]) / r[g] for g in range(3)])
        T = sp.Matrix([0, 0, 0])
        T[o] = -1 - theta
        T[b] = 1
        T[t] = theta
        A = sum(a)
        K += sp.diag(*a) - a * a.T / A + a * T.T / A
        T_total += T
    assert all(v == 0 for v in T_total), "markets do not clear"
    return K


y = sp.Matrix([0, 1, 2])
K = K_matrix(R, d)
quad = sp.cancel((y.T * K * y)[0, 0])
print("lim_{delta->0} y^T K y at y = (0,1,2):", sp.factor(sp.cancel(quad.subs(d, 0))), " [= (1/2 - 1/R)(1 + 1 - 4)]")
Kl = K.applyfunc(lambda v: sp.cancel(sp.cancel(v).subs(d, 0)))
Khl = Kl[1:, 1:]
b = [1 / R, (R - 1) / R, (R - 1) / R]
print("lim det K-hat:", sp.factor(Khl.det()), "; (1-b1)(1-b2)(1-b3) + b1 b2 b3 =",
      sp.factor((1 - b[0]) * (1 - b[1]) * (1 - b[2]) + b[0] * b[1] * b[2]))
print("limit K-hat:", Khl.applyfunc(sp.factor).tolist())
Kh = K[1:, 1:]
print("diagonal of K-hat for delta > 0:", [sp.factor(sp.cancel(Kh[i, i])) for i in range(2)])
detd = sp.cancel(Kh[0, 0] * Kh[1, 1] - Kh[0, 1] * Kh[1, 0])
Pv = sp.symbols("P", nonnegative=True)
for name, expr in (("K-hat_22", Kh[0, 0]), ("K-hat_33", Kh[1, 1]), ("det K-hat", detd)):
    nu_, de_ = sp.fraction(sp.cancel(expr))
    cn = sp.Poly(sp.expand(nu_.subs(R, 2 + Pv)), Pv, d).coeffs()
    cd = sp.Poly(sp.expand(de_.subs(R, 2 + Pv)), Pv, d).coeffs()
    print("%s for delta > 0, R = 2 + P: numerator and denominator have only nonnegative coefficients in (P, delta): %s, %s"
          % (name, all(c >= 0 for c in cn), all(c >= 0 for c in cd)), "; numerator nonzero at P = 0:",
          sp.expand(nu_.subs(R, 2)) != 0)

xs = sp.symbols("x", positive=True)
print("\nexact values:")
for Rv in (sp.Integer(3), sp.Integer(6)):
    for dv in (sp.Rational(1, 10), sp.Rational(1, 1000), sp.Rational(1, 10 ** 6)):
        M = K_matrix(Rv, dv)[1:, 1:]
        Kf = K_matrix(Rv, dv)
        k11, k12, k21, k22 = M[0, 0], M[0, 1], M[1, 0], M[1, 1]
        # P = diag(1, x): det(PM + M^T P) = 4 x k11 k22 - (k12 + x k21)^2, maximal at x below
        x = (2 * k11 * k22 - k12 * k21) / k21 ** 2
        H = sp.diag(1, x) * M + M.T * sp.diag(1, x)
        pd = x > 0 and H[0, 0] > 0 and H.det() > 0
        print("R=%s delta=%s: diag K-hat = (%.6g, %.6g), y^T K y = %.6f, det K-hat = %.6f, x = %.6g, "
              "P K-hat + K-hat^T P positive definite: %s (det %.3e)"
              % (Rv, dv, float(k11), float(k22), float((y.T * Kf * y)[0, 0]), float(M.det()), float(x), pd, float(H.det())))
    M = Khl.subs(R, Rv)
    H = sp.diag(1, xs) * M + M.T * sp.diag(1, xs)
    dH = sp.expand(H.det())
    crit = sp.solve(sp.diff(dH, xs), xs)
    print("R=%s limit K-hat = %s ; max over x > 0 of det(P K-hat + K-hat^T P) = %s (at x = %s)"
          % (Rv, M.tolist(), [dH.subs(xs, c) for c in crit], crit))

print("\ninterior version, third-good share theta = 10^-9:")
for Rv in (sp.Integer(3), sp.Integer(6)):
    dv = sp.Rational(1, 1000)
    Kf = K_matrix(Rv, dv, sp.Rational(1, 10 ** 9))
    M = Kf[1:, 1:]
    print("R=%s delta=%s: y^T K y = %.6f, det K-hat = %.6f, diag K-hat = (%.6g, %.6g)"
          % (Rv, dv, float((y.T * Kf * y)[0, 0]), float(M.det()), float(M[0, 0]), float(M[1, 1])))
