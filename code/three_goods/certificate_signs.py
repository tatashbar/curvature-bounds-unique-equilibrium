"""Sign check of the 24 forms of the three-good certificate (forms recomputed by certificate_forms.py).

For each form G (times (p-1)^2), with p = 2 + P and t = a/(a+b) (P, a, b >= 0), every coefficient of
every monomial in (w, P, a, b) is checked for sign.  The two forms with a negative cross term are
handled separately: one is an exact square, the other is a nonnegative remainder plus a binary
quadratic form whose discriminant identity is checked.

Run from the repository root:  python3 -I -B code/three_goods/certificate_signs.py
Needs: sympy.  Run time: about 20 seconds (it reruns certificate_forms.py silently).
"""
import sympy as sp
import itertools, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util
spec = importlib.util.spec_from_file_location('forms', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'certificate_forms.py'))
import io, contextlib
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    c3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(c3)
forms = c3.forms
ws, wa, wb, t, p = c3.ws, c3.wa, c3.wb, c3.t, c3.p
P, a, b = sp.symbols('P a b', nonnegative=True)
bad = []
for key, G in forms.items():
    H = sp.expand(sp.together(G*(p-1)**2))
    H = sp.cancel(H.subs(p, 2+P).subs(t, a/(a+b))*(a+b)**4)
    H = sp.expand(H)
    poly = sp.Poly(H, ws, wa, wb, P, a, b)
    neg = [(m, c) for m, c in zip(poly.monoms(), poly.coeffs()) if c < 0]
    if neg:
        bad.append((key, H))
    print(key, 'all coefficients >= 0' if not neg else f'NEGATIVE coefficients: {len(neg)}')
print('\nforms needing a separate argument:', [k for k, _ in bad])
# separate arguments
nu = 1/(p-1)
G1 = forms[('case1 (s extreme)', 1, (0, 2))]
phi = (1-t)*(p-1-t)
rest = sp.expand(G1 - (phi*ws**2 - p*t*(1-t)*nu*ws*wb + nu*t**2*wb**2))
print('case1 k=a {s,b}: remainder after binary form =', sp.factor(rest), '(nonnegative)')
disc = sp.expand(4*phi*nu*t**2 - (p*t*(1-t)*nu)**2)
print('  4*A*C - B^2 =', sp.factor(disc))
print('  identity 4(p-1)(p-1-t) - p^2(1-t) == (p-2)(3p-2) + t(p-2)^2 :',
      sp.expand(4*(p-1)*(p-1-t) - p**2*(1-t) - ((p-2)*(3*p-2) + t*(p-2)**2)) == 0)
G2 = forms[('case2 (s middle)', 0, (1, 2))]
print('case2 k=s {a,b}: G - nu((1-t)w_a - t w_b)^2 =', sp.simplify(G2 - nu*((1-t)*wa - t*wb)**2))

# strictness: in the first case every form with k = s, in the second every form with k = a, has a
# coefficient on w_s w_b, w_a w_b or w_b^2 that is positive for t in [0,1], p >= 2 (printed factored)
print('\nstrictness coefficients (times (p-1)^2):')
for key, G in forms.items():
    cname, k, S = key
    if (cname.startswith('case1') and k == 0) or (cname.startswith('case2') and k == 1):
        poly = sp.Poly(sp.expand(sp.together(G*(p-1)**2)), ws, wa, wb)
        co = {str(m): sp.factor(poly.coeff_monomial(m)) for m in (ws*wb, wa*wb, wb**2)}
        print(key, co)
