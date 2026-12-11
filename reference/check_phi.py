#!/usr/bin/env python3
"""Closed-form phi vs the Gauss-Legendre quadrature of the same rays (home pose)."""
import os as _os, sys as _sys
REF = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(REF); _sys.path.insert(0, REF)
PATHS32 = _os.environ.get("KN_PATHS32", _os.path.join(ROOT, "data", "paths32.npy"))
import sys
import numpy as np
import kerr_bake as KB, kn_analytic as KA
a = KB.A_STAR * KB.M; Q = KB.Q_STAR * KB.M
rng = np.random.default_rng(3)
P = np.load(PATHS32, mmap_mode="r")
cap = np.asarray(P[1, :, :, 3]) > 0.5
edge = cap ^ np.roll(cap, 1, 0) | cap ^ np.roll(cap, 1, 1)
ey, ex = np.where(edge); pick = rng.choice(len(ey), 200, replace=False)
ys = np.concatenate([ey[pick], rng.integers(0, 2410, 200)]); xs = np.concatenate([ex[pick], rng.integers(0, 2410, 200)])
d = KB.pixel_dirs(ys.astype(float), xs.astype(float))
l, q, r0, th0, ph0, rdot, thdot = KB.kerr_consts(-d, a); n = len(l)
R = KA.Rays(l, q, np.full(n, r0), np.full(n, th0), np.full(n, ph0), np.sign(rdot), np.sign(thdot), a, Q)
sel = np.arange(n)
s_, r_, c_, p_ = R.sample(sel, n_int=6000, gl=8)
pc = R.ph_s[:, None] + R.phi_closed(sel, -s_)
err = np.abs(pc - p_)
ok = np.isfinite(r_) & (r_ > 1.2 * R.rp)
for c in (2, 3):
    m = (R.case == c)[:, None] & ok
    print("case %d: |phi closed - quadrature|  median %.1e  max %.1e rad" % (c, np.median(err[m]), np.max(err[m])))
m = (R.case == 2)
print("escape end (sky): max %.1e rad over %d rays" % (np.max(err[m, -1]), m.sum()))
