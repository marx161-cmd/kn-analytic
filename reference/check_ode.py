#!/usr/bin/env python3
"""Check kn_analytic against an independent tight-tolerance Mino-time ODE solve
(DOP853, rtol 1e-12) for pixels at the home pose. Run from the repo root."""
import os as _os, sys as _sys
REF = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(REF); _sys.path.insert(0, REF)
PATHS32 = _os.environ.get("KN_PATHS32", _os.path.join(ROOT, "data", "paths32.npy"))
import sys, time
import numpy as np
from scipy.integrate import solve_ivp
import kerr_bake as KB
import kn_analytic as KA

a = KB.A_STAR * KB.M
Q = KB.Q_STAR * KB.M
rng = np.random.default_rng(1)
P = np.load(PATHS32, mmap_mode="r")
cap = np.asarray(P[1, :, :, 3]) > 0.5
# edge pixels (capture flag changes next to them) + random pixels
edge = cap ^ np.roll(cap, 1, 0) | cap ^ np.roll(cap, 1, 1)
ey, ex = np.where(edge)
pick = rng.choice(len(ey), 60, replace=False)
ys = np.concatenate([ey[pick], rng.integers(0, 2410, 60)])
xs = np.concatenate([ex[pick], rng.integers(0, 2410, 60)])
d = KB.pixel_dirs(ys.astype(float), xs.astype(float))
l, q, r0, th0, ph0, rdot, thdot = KB.kerr_consts(-d, a)
n = len(l)
R = KA.Rays(l, q, np.full(n, r0), np.full(n, th0), np.full(n, ph0), np.sign(rdot), np.sign(thdot), a, Q)
print("cases:", {c: int((R.case == c).sum()) for c in (1, 2, 3, 4)}, " vortical:", int(R.vort.sum()))

def rhs(t, y, li, qi):
    return KB.deriv(y, li, qi, a)

worst = dict(r=0, th=0, ph=0)
t0 = time.time()
for j in range(n):
    if R.case[j] == 1:
        continue
    se = R.s_end[j]
    send = se * (0.999 if R.escapes[j] else 1.0)
    y0 = [r0, th0, ph0, rdot[j], thdot[j]]
    sol = solve_ivp(rhs, (0, -send), y0, method="DOP853", rtol=1e-12, atol=1e-12,
                    args=(l[j], q[j]), dense_output=True)
    sv = np.linspace(0, send, 400)
    yo = sol.sol(-sv)
    sel = np.array([j])
    rr = R.r_at(sel, -sv[None])[0]
    ct = R.costh_at(sel, -sv[None])[0]
    # phi on the same s values: integrate analytic rate with a fine sample then interpolate
    s_, r_, c_, p_ = R.sample(sel, n_int=4000)
    ph = np.interp(sv, s_[0], p_[0])
    # compare only where r < 1000 (ODE accuracy at huge r is meaningless for us)
    m = yo[0] < 1000
    er = np.max(np.abs(rr[m] - yo[0][m]) / np.maximum(1, yo[0][m]))
    eth = np.max(np.abs(ct[m] - np.cos(yo[1][m])))
    eph = np.max(np.abs(ph[m] - yo[2][m]))
    for k, v in (("r", er), ("th", eth), ("ph", eph)):
        if v > worst[k]:
            worst[k] = v
    if er > 1e-6 or eth > 1e-6 or eph > 1e-5:
        print(f"  ray {j} px ({ys[j]},{xs[j]}) case {R.case[j]} vort {R.vort[j]} esc {R.escapes[j]}: "
              f"r err {er:.2e} cos th err {eth:.2e} phi err {eph:.2e}")
print("worst rel r err %.2e   cos(theta) err %.2e   phi err %.2e rad   (%.1f s)" % (worst["r"], worst["th"], worst["ph"], time.time() - t0))
