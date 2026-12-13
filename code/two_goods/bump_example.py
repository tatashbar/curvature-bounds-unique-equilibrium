"""The numerical illustration after the two-good characterization (Section 4).

r_v(x) = 1.5 + 1.5 exp(-(log x)^2 / (2 * 0.05^2)), so v'(x) = exp(-G(log x)) with
G(L) = 1.5 L + 1.5 sigma sqrt(pi/2) erf(L / (sigma sqrt 2)), sigma = 0.05, v'(1) = 1; u(x) = -1/x,
alpha = 4, M = 20, x1* = x2* = 1 in the construction of the two-good necessity theorem.
The program prints the set where r_v > 2 (closed form), r_v - 1.5 at 0.8 and 1.25, the zeros of z_2
found on a grid of q in [10^-2, 10^2] (mpmath, 40 digits), agent 1's consumption of good 2 and its RRA
there, and, for each zero, signs of z_2 at q(1 -+ 10^-6) certified by interval arithmetic (python-flint).

Run from the repository root:  python3 -I -B code/two_goods/bump_example.py
Needs: mpmath, python-flint.  Run time: about 100 seconds.
"""
import mpmath as mp
from flint import arb, ctx
mp.mp.dps = 40; ctx.prec = 200
sig = mp.mpf('0.05'); al = 4; M = 20
G = lambda L: mp.mpf('1.5')*L + mp.mpf('1.5')*sig*mp.sqrt(mp.pi/2)*mp.erf(L/(sig*mp.sqrt(2)))
rv = lambda x: mp.mpf('1.5') + mp.mpf('1.5')*mp.exp(-mp.log(x)**2/(2*sig**2))

def x12(q):
    # alpha q / v'(x) + q x = alpha+1, increasing in L = log x
    f = lambda L: al*q*mp.exp(G(L)) + q*mp.exp(L) - (al+1)
    a, b = mp.mpf(-60), mp.mpf(60)
    for _ in range(300):
        m = (a+b)/2
        if f(m) < 0: a = m
        else: b = m
    return mp.exp((a+b)/2)

def z2(q):
    t = (-1 + mp.sqrt(1 + 4*M*q*(M+1)))/(2*M)
    return x12(q) + M*t**2/q - (M+1)

# RRA region claims
Lc = mp.sqrt(2*sig**2*mp.log(3))
print('r_v > 2 exactly for x in (%s, %s)' % (mp.nstr(mp.exp(-Lc), 6), mp.nstr(mp.exp(Lc), 6)))
print('r_v - 1.5 at x = 0.8 and 1.25: %s, %s' % (mp.nstr(rv(mp.mpf('0.8'))-1.5, 4), mp.nstr(rv(mp.mpf('1.25'))-1.5, 4)))
qs = [mp.mpf(10)**(mp.mpf(j)/200) for j in range(-400, 401)]
vals = [z2(q) for q in qs]
roots = []
for j in range(len(qs)-1):
    if vals[j] == 0: roots.append(qs[j])
    elif vals[j]*vals[j+1] < 0:
        roots.append(mp.findroot(z2, (qs[j], qs[j+1]), solver='anderson'))
print('roots q:', [mp.nstr(q, 6) for q in roots])
for q in roots:
    print('  q=%s: agent 1 consumption of good 2 = %s, r_v there = %s' % (mp.nstr(q, 6), mp.nstr(x12(q), 6), mp.nstr(rv(x12(q)), 5)))

# interval certification of sign changes at q*(1 -+ 1e-6)
def arb_z2_sign(qs_):
    q = arb(qs_)
    sg = arb('0.05'); two = arb(2)
    Ga = lambda L: arb('1.5')*L + arb('1.5')*sg*(arb.pi()/2).sqrt()*(L/(sg*two.sqrt())).erf()
    f = lambda L: 4*q*Ga(L).exp() + q*L.exp() - 5
    Lm = mp.log(x12(mp.mpf(qs_)))
    for d in ('1e-30', '1e-20', '1e-10'):
        La = arb(mp.nstr(Lm, 35)) - arb(d); Lb = arb(mp.nstr(Lm, 35)) + arb(d)
        if f(La) < 0 and f(Lb) > 0: break
    else:
        return 0
    t = (-1 + (1 + 4*20*q*21).sqrt())/(2*20)
    lo = La.exp() + 20*t*t/q - 21; hi = Lb.exp() + 20*t*t/q - 21
    if lo > 0: return 1
    if hi < 0: return -1
    return 0
for q in roots:
    qq = mp.mpf(1) if abs(q-1) < 1e-20 else q
    print('  certified sign z2 at q(1-1e-6), q(1+1e-6):', arb_z2_sign(mp.nstr(qq*(1-mp.mpf('1e-6')), 30)), arb_z2_sign(mp.nstr(qq*(1+mp.mpf('1e-6')), 30)))
