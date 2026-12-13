"""Symbolic checks (sympy) of the algebra of Sections 3 to 5.

  - the Jacobian lemma: D Dx_i D = -K_i for one agent with a general separable utility, n = 2, 3, 4,
    derived from the first-order conditions and the budget;
  - the formula K22 = sum_i w_i (a_i1 + T_i2) for two goods;
  - the two values phi^(2), phi^(1) in the proof of the two-good sufficiency theorem, and rho - 1/r2;
  - K22 in the construction of the two-good necessity theorem and its limit 1/r + 1/s - 1;
  - the two identities in the proof of the key inequality (n = 2, 3, 4, every endowed good k) and the
    shift invariance of Q-tilde.

Run from the repository root:  python3 -I -B code/identities/symbolic_checks.py
Needs: sympy.  Run time: about 15 seconds.
"""
import sympy as sp

def check_jacobian(n):
    p = sp.symbols('p1:%d' % (n+1), positive=True)
    x = sp.symbols('x1:%d' % (n+1), positive=True)
    w = sp.symbols('w1:%d' % (n+1), nonnegative=True)   # endowment
    h = sp.symbols('h1:%d' % (n+1), positive=True)      # h_g = -u''_g(x_g) > 0
    mu = sp.symbols('mu', positive=True)
    dx = sp.symbols('dx1:%d' % (n+1))
    dmu = sp.symbols('dmu')
    dp = sp.symbols('dp1:%d' % (n+1))
    # FOC u'_g(x_g) = mu p_g  ->  u''_g dx_g = dmu p_g + mu dp_g ; u''=-h
    eqs = [sp.Eq(-h[g]*dx[g], dmu*p[g] + mu*dp[g]) for g in range(n)]
    # budget sum p_g x_g = sum p_g w_g
    eqs.append(sp.Eq(sum(p[g]*dx[g] + x[g]*dp[g] for g in range(n)), sum(w[g]*dp[g] for g in range(n))))
    sol = sp.solve(eqs, list(dx) + [dmu], dict=True)[0]
    # Jacobian dx_g/dp_h
    J = sp.Matrix(n, n, lambda g, hh: sp.diff(sol[dx[g]], dp[hh]))
    # objects of Section 2: u'_g = mu p_g, r_g = x_g h_g/(mu p_g), a_g = p_g x_g / r_g = mu p_g^2 / h_g
    a = [mu*p[g]**2/h[g] for g in range(n)]
    A = sum(a)
    T = [p[g]*(x[g]-w[g]) for g in range(n)]
    budget_sub = {w[n-1]: (sum(p[g]*x[g] for g in range(n)) - sum(p[g]*w[g] for g in range(n-1)))/p[n-1]}
    K = sp.Matrix(n, n, lambda g, hh: (a[g] if g == hh else 0) - a[g]*a[hh]/A + a[g]*T[hh]/A)
    D = sp.diag(*p)
    diff = (D*J*D + K).subs(budget_sub)
    diff = diff.applyfunc(lambda e: sp.simplify(sp.together(e)))
    return diff == sp.zeros(n, n)

print('Jacobian lemma, D Dx D = -K_i (n=2):', check_jacobian(2))
print('Jacobian lemma, D Dx D = -K_i (n=3):', check_jacobian(3))
print('Jacobian lemma, D Dx D = -K_i (n=4):', check_jacobian(4))

# eq (K22): K_22 = sum_i w_i (a_i1 + T_i2) for one agent
a1, a2, T2 = sp.symbols('a1 a2 T2', positive=True)
A = a1 + a2
K22 = a2 - a2**2/A + a2*T2/A
print('K22 = w(a1+T2):', sp.simplify(K22 - a2/A*(a1+T2)) == 0)

# two-good sufficiency theorem: phi^(2), phi^(1)
e1, e2, r1, r2, c = sp.symbols('e1 e2 r1 r2 c', positive=True)
a1v, a2v = e1/r1, e2/r2
wv = a2v/(a1v+a2v)
phi = lambda Tv: wv*a1v + (wv - c)*Tv
ph2 = phi(-e1)
ph1 = phi(e2)
print('phi^(2) formula:', sp.simplify(ph2 - e1*(c - wv*(1-1/r1))) == 0)
rho = (a1v+e2)/(r2*a1v+e2)
print('phi^(1) formula:', sp.simplify(ph1 - e2*(rho - c)) == 0)
print('rho - 1/r2 =', sp.factor(sp.simplify(rho - 1/r2)))

# two-good necessity theorem: K22 of the construction
S, al, M, r, s = sp.symbols('S alpha M r s', positive=True)
a_1 = (al*S, S/r); T12 = S
a_2 = (S/s, M*S); T22 = -S
K = sum(ai[1]/(ai[0]+ai[1])*(ai[0]+Ti) for ai, Ti in ((a_1, T12), (a_2, T22)))
print('necessity construction, K22 formula:', sp.simplify(K - S*((al+1)/(r*al+1) - M*(s-1)/(s*M+1))) == 0)
print('limit of K22/S:', sp.limit(sp.limit(K/S, al, sp.oo), M, sp.oo))

# key inequality: identity Qtilde/A = [sum (1-rho) v^2/varpi - R^2] + P^2, with y_k = 0, T = e - E delta_k
def check_key(n, k):
    a = sp.symbols('a1:%d' % (n+1), positive=True)
    rr = sp.symbols('r1:%d' % (n+1), positive=True)
    y = list(sp.symbols('y1:%d' % (n+1)))
    y[k] = 0
    e = [rr[g]*a[g] for g in range(n)]
    E = sum(e)
    A = sum(a)
    T = [e[g] - (E if g == k else 0) for g in range(n)]
    ay = sum(a[g]*y[g] for g in range(n))
    Ty = sum(T[g]*y[g] for g in range(n))
    Q = sum(a[g]*y[g]**2 for g in range(n)) - ay**2/A + ay*Ty/A
    Qt = Q - sp.Rational(1, 2)*sum(T[g]*y[g]**2 for g in range(n))
    rho = [rr[g]/2 for g in range(n)]
    vp = [a[g]/A for g in range(n)]
    v = [vp[g]*y[g] for g in range(n)]
    P = sum(rho[g]*v[g] for g in range(n))
    R = sum((1-rho[g])*v[g] for g in range(n))
    rhs = (sum((1-rho[g])*v[g]**2/vp[g] for g in range(n)) - R**2) + P**2
    # also the intermediate form
    mid = sum((a[g]-e[g]/2)*y[g]**2 for g in range(n)) + ay*(sum(e[g]*y[g] for g in range(n)) - ay)/A
    return sp.simplify(Qt/A - rhs) == 0, sp.simplify(Qt - mid) == 0

for n in (2, 3, 4):
    print('key inequality identities n=%d:' % n, [check_key(n, k) for k in range(n)])

# Shift invariance of Qtilde for general T with sum T = 0 (n=3)
n = 3
a = sp.symbols('a1:4', positive=True)
T = list(sp.symbols('T1:3')); T.append(-T[0]-T[1])
y = sp.symbols('y1:4'); sh = sp.symbols('sh')
def Qt(yy):
    A = sum(a); ay = sum(a[g]*yy[g] for g in range(n)); Ty = sum(T[g]*yy[g] for g in range(n))
    return sum(a[g]*yy[g]**2 for g in range(n)) - ay**2/A + ay*Ty/A - sp.Rational(1, 2)*sum(T[g]*yy[g]**2 for g in range(n))
print('shift invariance n=3:', sp.simplify(Qt([yi+sh for yi in y]) - Qt(list(y))) == 0)
