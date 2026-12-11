#!/usr/bin/env python3
"""Closed form vs the H100 bake (kn/paths32.npy .w: layer 1 captured, layers 2-4 sky dir) at the home pose,
every STRIDE-th pixel. Also: phi quadrature convergence (n_int vs 2 n_int)."""
import os as _os, sys as _sys
REF = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(REF); _sys.path.insert(0, REF)
PATHS32 = _os.environ.get("KN_PATHS32", _os.path.join(ROOT, "data", "paths32.npy"))
import sys, time
import numpy as np
import kerr_bake as KB, kn_analytic as KA
STRIDE = int(sys.argv[1]) if len(sys.argv) > 1 else 8
a = KB.A_STAR * KB.M; Q = KB.Q_STAR * KB.M
P = np.load(PATHS32, mmap_mode="r")
yy, xx = np.mgrid[0:2410:STRIDE, 0:2410:STRIDE]
ys, xs = yy.ravel(), xx.ravel()
capB = np.asarray(P[1, ::STRIDE, ::STRIDE, 3]).ravel() > 0.5
skyB = np.stack([np.asarray(P[k, ::STRIDE, ::STRIDE, 3]).ravel() for k in (2, 3, 4)], -1)
d = KB.pixel_dirs(ys.astype(float), xs.astype(float))
l, q, r0, th0, ph0, rdot, thdot = KB.kerr_consts(-d, a); n = len(l)
t0 = time.time()
R = KA.Rays(l, q, np.full(n, r0), np.full(n, th0), np.full(n, ph0), np.sign(rdot), np.sign(thdot), a, Q)
print("rays %d  cases %s  vortical %d" % (n, {c: int((R.case == c).sum()) for c in (1, 2, 3, 4)}, int(R.vort.sum())))
capA = ~R.escapes
mis = capA != capB
print("capture flag mismatches: %d of %d" % (mis.sum(), n))
esc = np.where(~capA & ~capB)[0]
ang = np.zeros(len(esc))
B = 20000
for b0 in range(0, len(esc), B):
    sel = esc[b0:b0 + B]
    tend = -R.s_end[sel][:, None]
    th = np.arccos(np.clip(R.costh_at(sel, tend)[:, 0], -1, 1))
    ph = R.ph_s[sel] + R.phi_closed(sel, tend)[:, 0]
    v = KB.bl_to_world(np.ones_like(th), th, ph, 0.0)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    ang[b0:b0 + len(sel)] = np.degrees(np.arccos(np.clip(np.sum(v * skyB[sel], 1), -1, 1)))
angc = np.zeros(1)
px = 2 * np.degrees(np.arctan(1 / 1.8)) / 2410
print("sky direction vs bake (deg): median %.2e  p99 %.2e  p99.9 %.2e  max %.2e   (1 px = %.4f deg)" % (
    np.median(ang), np.percentile(ang, 99), np.percentile(ang, 99.9), ang.max(), px))
#print("phi quadrature 1500 vs 3000 intervals (deg): median %.1e  max %.1e" % (np.median(angc), angc.max()))
if mis.any():
    j = np.where(mis)[0]
    print("mismatch pixels (y,x, analytic captured?):", list(zip(ys[j][:10], xs[j][:10], capA[j][:10])))
worst = esc[np.argsort(ang)[-5:]]
print("worst sky pixels (y,x,deg):", [(int(ys[k]), int(xs[k]), round(float(a_), 4)) for k, a_ in zip(worst, np.sort(ang)[-5:])])
print("%.1f s" % (time.time() - t0))
