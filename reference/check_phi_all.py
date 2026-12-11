#!/usr/bin/env python3
"""Closed-form phi vs Gauss-Legendre quadrature, all ray cases, at the poses where they occur."""
import os as _os, sys as _sys
REF = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(REF); _sys.path.insert(0, REF)
PATHS32 = _os.environ.get("KN_PATHS32", _os.path.join(ROOT, "data", "paths32.npy"))
import sys
import numpy as np
import kn_analytic as KA
M = 0.5; a = 0.997 * M; Q = 0.07 * M
rng = np.random.default_rng(6)
N = 20000
v = rng.normal(size=(N, 3)); v /= np.linalg.norm(v, axis=1, keepdims=True)
for name, r, el in (("pole close 3/89.5", 3.0, 89.5), ("very close 2/5", 2.0, 5), ("near-pole 20/89.5", 20.0, 89.5)):
    th = np.radians(90 - el)
    l, q, nr, nt = KA.zamo_consts(r, th, v[:, 0], v[:, 1], v[:, 2], a, Q)
    R = KA.Rays(l, q, np.full(N, r), np.full(N, th), np.zeros(N), nr, nt, a, Q)
    for c in (2, 3, 4):
        for vt in (False, True):
            sel = np.where((R.case == c) & (R.vort == vt))[0][:300]
            if len(sel) == 0:
                continue
            s_, r_, c_, p_ = R.sample(sel, n_int=6000, gl=8)
            pc = R.phi_closed(sel, -s_)
            ok = np.isfinite(r_) & (r_ > 1.2 * R.rp)
            e = np.abs(pc - p_)[ok]
            print(f"{name:20s} case {c} vortical {vt!s:5}: n {len(sel):4d}  |closed - quad| median {np.median(e):.1e} max {np.max(e):.1e} rad")
