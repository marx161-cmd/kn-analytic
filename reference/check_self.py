#!/usr/bin/env python3
"""Self-consistency of the closed-form rays: (dr/dtau)^2 = R(r) and (dcos/dtau)^2 = Theta-in-cos form,
derivatives by 4th-order finite differences on a uniform tau grid (no reference solver involved)."""
import os as _os, sys as _sys
REF = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(REF); _sys.path.insert(0, REF)
PATHS32 = _os.environ.get("KN_PATHS32", _os.path.join(ROOT, "data", "paths32.npy"))
import sys
import numpy as np
import kerr_bake as KB, kn_analytic as KA
a = KB.A_STAR * KB.M; Q = KB.Q_STAR * KB.M
rng = np.random.default_rng(2)
ys = rng.integers(900, 1500, 4000).astype(float); xs = rng.integers(900, 1500, 4000).astype(float)
d = KB.pixel_dirs(ys, xs)
l, q, r0, th0, ph0, rdot, thdot = KB.kerr_consts(-d, a); n = len(l)
R = KA.Rays(l, q, np.full(n, r0), np.full(n, th0), np.full(n, ph0), np.sign(rdot), np.sign(thdot), a, Q)
print("cases:", {c: int((R.case == c).sum()) for c in (1, 2, 3, 4)})
T = 20001
u = np.linspace(0, 1, T)[None]
s = R.s_end[:, None] * u * 0.998
h = s[:, 1:2] - s[:, 0:1]
r = R.r_at(np.arange(n), -s); c = R.costh_at(np.arange(n), -s)
def d1(f):  # d/dtau with tau = -s, 4th order central
    g = (-f[:, 4:] + 8 * f[:, 3:-1] - 8 * f[:, 1:-3] + f[:, :-4]) / (12 * h)
    return -g
rr = r[:, 2:-2]; cc = c[:, 2:-2]
Rv = (rr*rr + a*a - a*l[:, None])**2 - (rr*rr - 2*KB.M*rr + a*a + Q*Q)*(q[:, None] + (l[:, None]-a)**2)
s2 = 1 - cc*cc
# (dcos/dtau)^2 = sin^2 * Theta
Tv = s2 * (q[:, None] + a*a*cc*cc - l[:, None]**2 * cc*cc / s2)
ok = (rr > 1.2 * R.rp) & (rr < 50)
er = np.abs(d1(r)**2 - Rv) / np.maximum(np.abs(Rv) + 1e-6, rr**2)
et = np.abs(d1(c)**2 - Tv) / np.maximum(np.abs(Tv) + 1e-6, 1e-2)
# initial sign + position
print("r(0) err max %.1e   cos(0) err max %.1e" % (np.max(np.abs(r[:, 0] - r0)), np.max(np.abs(c[:, 0] - np.cos(th0)))))
sgn_r = np.sign(d1(r)[:, 0]); sgn_c = np.sign(d1(c)[:, 0])
print("initial dr/dtau sign matches nu_r: %.4f   dcos sign matches -nu_th: %.4f" % (
    np.mean(sgn_r == np.sign(rdot)), np.mean(sgn_c == -np.sign(thdot))))
print("radial residual  median %.1e  p99.9 %.1e" % (np.median(er[ok]), np.percentile(er[ok], 99.9)))
print("polar residual   median %.1e  p99.9 %.1e" % (np.median(et[ok]), np.percentile(et[ok], 99.9)))
