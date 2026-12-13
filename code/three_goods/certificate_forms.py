"""The 24 forms G_{k,S} of the three-good certificate (Appendix A), derived from the Jacobian lemma.

Starting point: K_i = diag(a) - a a^T/A + a T^T/A and the flow form of Section 6,
K_i = A[diag(w) - w u^T], T_i = A(w - u), u = w o (1 - r) + (sum r w) theta.
The program computes F_i = z^T K_i y + c.T_i directly from these matrices (not from formula (F)),
for an agent endowed with good k only, r_m in {0, R_m} for m != k and r_k symbolic (it drops out),
homogenises with (sum w)^2, and compares each form with Table 2, which is transcribed below.

Run from the repository root:  python3 -I -B code/three_goods/certificate_forms.py
Needs: sympy.  Run time: about 15 seconds.
"""
import sympy as sp
import itertools

ws, wa, wb, t, p = sp.symbols('w_s w_a w_b t p', positive=True)
rk = sp.symbols('r_k', positive=True)
nu = 1/(p-1)
q = p/(p-1)
R = [p, q, q]          # order (s, a, b)
W = [ws, wa, wb]
names = ['s', 'a', 'b']


def F_over_A(y, z, c, k, S):
    # agent endowed with good k only; r_m = R_m for m in S, 0 for other m != k, r_k symbolic
    r = []
    for m in range(3):
        if m == k:
            r.append(rk)
        elif m in S:
            r.append(R[m])
        else:
            r.append(0)
    w = sp.Matrix(W)
    sw = sum(W)
    # work with w not normalised: use w/sw, then multiply by sw^2 to homogenise
    wn = w / sw
    theta = sp.Matrix([1 if g == k else 0 for g in range(3)])
    rw = sum(r[m]*wn[m] for m in range(3))
    u = sp.Matrix([wn[g]*(1-r[g]) for g in range(3)]) + rw*theta
    Kn = sp.diag(*wn) - wn*u.T          # K/A
    Tn = wn - u                          # T/A
    yv, zv, cv = sp.Matrix(y), sp.Matrix(z), sp.Matrix(c)
    val = (zv.T*Kn*yv)[0, 0] + (cv.T*Tn)[0, 0]
    return sp.simplify(sp.factor(sp.together(val*sw**2)))


case1 = dict(y=[1, t, 0], z=[1, nu*t, 0], c=[-1/p, -t**2/p, 0])
case2 = dict(y=[t, 1, 0], z=[t, 1, 0], c=[-t**2/p, -(1+(p-2)*(1-t))/p, 0])

phi = (1-t)*(p-1-t)
# Table 2 of Appendix A, transcribed
T1 = {
    ('e',): nu*phi*ws*wa + ws*wb + nu*t**2*wa*wb,
    (0, (1,)): ws*wb + nu**2*phi*wa**2 + nu*wa*wb,
    (0, (2,)): nu*phi*ws*wa + nu**2*((p-1)*t**2 - p*t + p - 1)*wa*wb + nu*wb**2,
    (0, (1, 2)): nu**2*phi*wa**2 + nu**2*(p*(2-t)-2)*wa*wb + nu*wb**2,
    (1, (0,)): phi*ws**2 + t**2*ws*wb + nu*t**2*wa*wb,
    (1, (2,)): nu*phi*ws*wa + nu*phi*ws*wb + (p-2)*nu**2*t**2*wa*wb + nu*t**2*wb**2,
    (1, (0, 2)): phi*ws**2 - p*t*(1-t)*nu*ws*wb + (p-2)*nu**2*t**2*wa*wb + nu*t**2*wb**2,
    (2, (0,)): (p-1)*ws**2 + nu*t**2*ws*wa + nu*t**2*wa*wb,
    (2, (1,)): ws*wa + ws*wb + nu**2*t**2*wa**2,
    (2, (0, 1)): (p-1)*ws**2 + p*t*nu*ws*wa + nu**2*t**2*wa**2,
}
T2 = {
    ('e',): (1-t)**2*ws*wa + t**2*ws*wb + wa*wb,
    (0, (1,)): t**2*ws*wb + nu*(1-t)**2*wa**2 + nu*t*(p-2+t)*wa*wb,
    (0, (2,)): (1-t)**2*ws*wa + nu*phi*wa*wb + nu*t**2*wb**2,
    (0, (1, 2)): nu*((1-t)*wa - t*wb)**2,
    (1, (0,)): (p-1)*(1-t)**2*ws**2 + ((p-2)*(1-t)+1)*ws*wb + wa*wb,
    (1, (2,)): (1-t)**2*ws*(wa+wb) + nu*(p-2)*(1-t)*wa*wb + nu*((p-2)*(1-t)+1)*wb**2,
    (1, (0, 2)): (p-1)*(1-t)**2*ws**2 + p*(1-t)*ws*wb + nu*(p-2)*(1-t)*wa*wb + nu*((p-2)*(1-t)+1)*wb**2,
    (2, (0,)): (p-1)*t**2*ws**2 + ((p-2)*t+1)*ws*wa + wa*wb,
    (2, (1,)): t**2*ws*(wa+wb) + nu*((p-2)*t+1)*wa**2 + nu*(p-2)*t*wa*wb,
    (2, (0, 1)): (p-1)*t**2*ws**2 + p*t*ws*wa + nu*((p-2)*t+1)*wa**2 + nu*(p-2)*t*wa*wb,
}

allok = True
forms = {}
for cname, case, table in [('case1 (s extreme)', case1, T1), ('case2 (s middle)', case2, T2)]:
    print('=====', cname)
    for k in range(3):
        others = [m for m in range(3) if m != k]
        for sz in range(3):
            for S in itertools.combinations(others, sz):
                G = F_over_A(case['y'], case['z'], case['c'], k, S)
                assert rk not in G.free_symbols, ('r_k enters', k, S)
                key = ('e',) if len(S) == 0 else (k, S)
                ref = table[key]
                diff = sp.simplify(sp.expand(G - ref))
                ok = diff == 0
                allok &= ok
                forms[(cname, k, S)] = sp.expand(G)
                print(f'k={names[k]} S={{{",".join(names[m] for m in S)}}}: matches table: {ok}')
                if not ok:
                    print('   computed:', sp.factor(G))
                    print('   table   :', sp.factor(ref))
print('ALL 24 FORMS MATCH TABLE:', allok)

# print coefficients in the variables w, with P = p-2 >= 0, as functions of (t, P)
P = sp.symbols('P', nonnegative=True)
print()
print('Coefficients (times (p-1)^2), with p = 2+P:')
mons = [ws**2, wa**2, wb**2, ws*wa, ws*wb, wa*wb]
for key, G in forms.items():
    poly = sp.Poly(sp.expand(sp.together(G*(p-1)**2)).subs(p, 2+P), ws, wa, wb)
    co = {str(m): sp.factor(poly.coeff_monomial(m)) for m in mons if poly.coeff_monomial(m) != 0}
    print(key, co)
