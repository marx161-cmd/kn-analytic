#!/usr/bin/env python3
"""
Bake REAL Kerr null geodesics, one per canvas pixel, for schwarz_orrery_v7_opt.

Decision record: scope.md 2026-09-21 "REAL Kerr bake for the live backdrop".

Why per pixel: a spinning hole has no spherical symmetry, so a path depends on
the full screen direction, and near the critical curve neighbouring rays wind
differently -- interpolating between them is exactly what shreds Einstein
rings wrong. The camera is locked, so every pixel's path is fixed.

Physics (units: Rs = 1, M = 0.5, a = a* M):
  * Carter-separated equations in Mino time, second-order form
        r''     = R'(r) / 2        R(r)     = (r^2 + a^2 - a l)^2 - Delta (q + (l - a)^2)
        theta'' = T'(theta) / 2    T(theta) = q + a^2 cos^2 - l^2 cot^2
        phi'    = a (r^2 + a^2 - a l) / Delta - a + l / sin^2
    (l = L/E, q = Q/E^2). The second-order form has no turning-point sign
    flips. RK4, float64.
  * Initial data from a ZAMO at the camera. The ARRIVING photon travels along
    -rd; it is traced BACKWARD (negative Mino time), so frame dragging has the
    right sense (the forward-trace-of-the-reversed-ray trap would flip it).
  * BH frame: z = spin axis = disk normal, x/y = the disk basis image.glsl uses
    (e1 = normalize(cross(nd, Z)), e2 = cross(nd, e1)), camera at polar angle
    90 deg - CAM_EL0 and azimuth CAM_AZ0 -- identical camera maths to image.glsl.

Output (all in Rs):
  <out>/kerr_paths.npy  float32 (N_S, H, W, 4), row 0 = BOTTOM (gl_FragCoord)
      .xyz = world position of sample i along the backward path
      .w   = per-ray data, by sample index:
               w[0] = l (= L/E, for the exact disk Doppler)
               w[1] = 1 if captured, 0 if escaped
               w[2..4] = sky exit direction (world, unit) for escaped rays
  <out>/kerr_const.glsl
Written through a memmap, so the ~3 GB table never sits in RAM.

    python3 kerr_bake.py --verify          # physics checks only
    python3 kerr_bake.py --rows 0:2410     # full bake (resumable by row range)
"""

import argparse
import os
import sys
import time

import numpy as np

# ---------------------------------------------------------------- constants
M = 0.5
A_STAR = 0.997
Q_STAR = 0.07                     # 2026-09-21: charge, Q / M (extremal limit 0.0774 at a* 0.997)
CAM_R = 42.657458                 # == GEO_CAM_R
CAM_AZ0 = -3.103562               # image.glsl
CAM_EL0 = 0.087266
FOCAL = 1.8                       # rdL = normalize(R*uv.x + U*uv.y + F*1.8)
DISK_TILT = np.array([0.34, 1.0, 0.13])
W = H = 2410
N_S = 32
R_PATH = 200.0                    # paths resampled out to here (scene < 169 Rs)
R_SKY = 1.0e6                     # integrate escaped rays this far for the sky dir
                                  # (5e3 left ~0.5 px of residual bend)
EPS = 0.02                        # relative step size


def nrm(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def frames():
    nd = DISK_TILT / np.linalg.norm(DISK_TILT)
    e1 = np.cross(nd, [0.0, 0.0, 1.0]); e1 /= np.linalg.norm(e1)
    e2 = np.cross(nd, e1)
    cam_dir = np.cos(CAM_EL0) * (np.cos(CAM_AZ0) * e1 + np.sin(CAM_AZ0) * e2) + np.sin(CAM_EL0) * nd
    cam_f = -cam_dir
    cam_r3 = np.cross(cam_f, nd); cam_r3 /= np.linalg.norm(cam_r3)
    cam_u = np.cross(cam_r3, cam_f)
    return nd, e1, e2, cam_dir, cam_f, cam_r3, cam_u


def pixel_dirs(ys, xs):
    """World ray directions for pixel centres, exactly as image.glsl."""
    _, _, _, _, cam_f, cam_r3, cam_u = frames()
    fx = xs + 0.5
    fy = ys + 0.5
    ux = (-W + 2.0 * fx) / H
    uy = (-H + 2.0 * fy) / H
    d = cam_r3[None] * ux[:, None] + cam_u[None] * uy[:, None] + cam_f[None] * FOCAL
    return nrm(d)


# ---------------------------------------------------------------- Kerr bits
def kerr_consts(n_world, a):
    """Photon constants (l, q) and Mino-time initial velocities for photons
    ARRIVING at the camera travelling along n_world (unit, world)."""
    nd, e1, e2, cam_dir, *_ = frames()
    r = CAM_R
    th = np.pi / 2 - CAM_EL0
    ph = CAM_AZ0
    # local orthonormal basis at the camera, BH frame -> world
    er = cam_dir
    eth = (np.cos(th) * np.cos(ph)) * e1 + (np.cos(th) * np.sin(ph)) * e2 - np.sin(th) * nd
    eph = -np.sin(ph) * e1 + np.cos(ph) * e2
    n_r = n_world @ er
    n_t = n_world @ eth
    n_p = n_world @ eph
    s, c = np.sin(th), np.cos(th)
    Qc = Q_STAR * M
    Sig = r * r + a * a * c * c
    Del = r * r - 2 * M * r + a * a + Qc * Qc
    A = (r * r + a * a) ** 2 - a * a * Del * s * s
    alpha = np.sqrt(Sig * Del / A)
    omega = a * (2 * M * r - Qc * Qc) / A
    varpi = np.sqrt(A / Sig) * s
    pt = 1.0 / alpha
    pp = omega / alpha + n_p / varpi
    pr = n_r * np.sqrt(Del / Sig)
    pth = n_t / np.sqrt(Sig)
    g_tt = -(1 - (2 * M * r - Qc * Qc) / Sig)
    g_tp = -a * (2 * M * r - Qc * Qc) * s * s / Sig
    g_pp = A * s * s / Sig
    E = -(g_tt * pt + g_tp * pp)
    L = g_tp * pt + g_pp * pp
    p_th = Sig * pth
    Q = p_th ** 2 + c * c * (L * L / (s * s) - a * a * E * E)
    l = L / E
    q = Q / E ** 2
    rdot = Sig * pr / E          # dr/d(Mino), arriving photon, forward time
    thdot = Sig * pth / E
    return l, q, r, th, ph, rdot, thdot


def deriv(y, l, q, a):
    r, th, ph, vr, vt = y
    s = np.sin(th); c = np.cos(th)
    s = np.where(np.abs(s) < 1e-9, np.copysign(1e-9, s), s)   # keep the sign
    Del = r * r - 2 * M * r + a * a + (Q_STAR * M) ** 2
    P = r * r + a * a - a * l
    dR = 4 * r * P - (2 * r - 2 * M) * (q + (l - a) ** 2)
    cot = c / s
    dT = -2 * a * a * c * s + 2 * l * l * cot / (s * s)
    dph = a * P / Del - a + l / (s * s)
    return np.stack([vr, vt, dph, 0.5 * dR, 0.5 * dT])


def bl_to_world(r, th, ph, a):
    nd, e1, e2, *_ = frames()
    rho = np.sqrt(r * r + a * a)
    x = rho * np.sin(th) * np.cos(ph)
    y = rho * np.sin(th) * np.sin(ph)
    z = r * np.cos(th)
    return x[..., None] * e1 + y[..., None] * e2 + z[..., None] * nd


def trace(view_dirs, a, max_steps=40000, keep=True):
    """Backward-trace the photons that arrive along each VIEW direction (camera
    -> scene). The photon itself travels along -view_dir. Returns per-ray
    dense samples (list of arrays), status, and the sky exit direction."""
    l, q, r0, th0, ph0, rdot, thdot = kerr_consts(-view_dirs, a)
    n = len(l)
    rh = M + np.sqrt(max(M * M - a * a - (Q_STAR * M) ** 2, 0.0))
    y = np.stack([np.full(n, r0), np.full(n, th0), np.full(n, ph0), rdot, thdot])
    alive = np.ones(n, bool)
    status = np.zeros(n, np.int8)            # 0 running, 1 captured, 2 escaped
    hist = [y[:3].copy()] if keep else None
    sky = np.zeros((n, 3))
    reached_path = np.zeros(n, bool)
    for step in range(max_steps):
        if not alive.any():
            break
        yi = y[:, alive]
        li, qi = l[alive], q[alive]
        d0 = deriv(yi, li, qi, a)
        # relative step, NEGATIVE Mino time (backward)
        # |phi'| UNscaled: near the spin axis's pole phi swings ~pi in a very
        # short stretch; scaling it by sin(theta) under-resolved that swing and
        # sent near-pole rays (the centre column) out in wrong directions.
        rate = np.abs(d0[0]) / yi[0] + np.abs(d0[1]) + np.abs(d0[2]) + 1e-12
        h = -EPS / rate
        k1 = d0
        k2 = deriv(yi + 0.5 * h * k1, li, qi, a)
        k3 = deriv(yi + 0.5 * h * k2, li, qi, a)
        k4 = deriv(yi + h * k3, li, qi, a)
        yn = yi + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        # Constraint projection: the second-order form does not enforce
        # r'^2 = R(r), theta'^2 = Theta(theta); step error near the horizon
        # let r' cross zero where R > 0 and faked a bounce (a centre ray
        # "escaped" from r = 0.58). Rescale magnitudes, keep the signs.
        rr_, tt_ = yn[0], yn[1]
        sn = np.sin(tt_); sn = np.where(np.abs(sn) < 1e-9, np.copysign(1e-9, sn), sn)
        Rv = (rr_ * rr_ + a * a - a * li) ** 2 - (rr_ * rr_ - 2 * M * rr_ + a * a + (Q_STAR * M) ** 2) * (qi + (li - a) ** 2)
        Tv = qi + a * a * np.cos(tt_) ** 2 - li * li * (np.cos(tt_) / sn) ** 2
        yn[3] = np.where(Rv > 0, np.sign(yn[3]) * np.sqrt(np.maximum(Rv, 0.0)), yn[3])
        yn[4] = np.where(Tv > 0, np.sign(yn[4]) * np.sqrt(np.maximum(Tv, 0.0)), yn[4])
        y[:, alive] = yn
        if keep:
            snap = np.full((3, n), np.nan)
            snap[:, alive] = yn[:3]
            hist.append(snap)
        idx = np.where(alive)[0]
        # 2026-09-21: was rh * 1.02 -- with charge the prograde photon orbits
        # sit just outside the 1.033 M horizon, so 2% could swallow rays that
        # still escape. Inward-moving rays this close cannot turn back.
        cap = (yn[0] < rh * (1.0 + 1e-4)) | ((yn[0] < rh * 1.01) & (-yn[3] < 0))
        # moving outward in the backward trace: dr along -Mino = -vr > 0
        esc = (yn[0] > R_SKY) & (-yn[3] > 0)
        if cap.any():
            status[idx[cap]] = 1
            alive[idx[cap]] = False
        if esc.any():
            e_idx = idx[esc]
            # direction of travel (backward) at huge r: finite difference in world
            p1 = bl_to_world(yn[0, esc], yn[1, esc], yn[2, esc], a)
            yb = yn[:, esc] + 1e-4 * h[esc] * deriv(yn[:, esc], l[e_idx], q[e_idx], a)
            p2 = bl_to_world(yb[0], yb[1], yb[2], a)
            sky[e_idx] = nrm(p2 - p1)
            status[e_idx] = 2
            alive[e_idx] = False
    return l, q, status, hist, sky


def resample(hist_cols, a, n_s=N_S, turn_weight=1.0):
    """hist_cols: (T, 3) BL samples of ONE ray (NaN after it stopped).
    Returns (n_s, 3) world points out to R_PATH, turn-weighted spacing."""
    h = hist_cols[~np.isnan(hist_cols[:, 0])]
    cut = np.where(h[:, 0] > R_PATH)[0]
    if len(cut):
        h = h[: cut[0] + 1]
    P = bl_to_world(h[:, 0], h[:, 1], h[:, 2], a)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] <= 0:
        return np.repeat(P[:1], n_s, 0)
    d = np.diff(P, axis=0)
    dn = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    ang = np.arccos(np.clip(np.einsum("ij,ij->i", dn[1:], dn[:-1]), -1, 1))
    turn = np.concatenate([[0.0, 0.0], np.cumsum(ang)])
    m = s / s[-1]
    if turn[-1] > 1e-3:
        m = (m + turn_weight * turn / turn[-1]) / (1 + turn_weight)
    want = np.linspace(0, 1, n_s)
    return np.stack([np.interp(want, m, P[:, k]) for k in range(3)], -1)


# ---------------------------------------------------------------- checks
def photon_orbit(r, a):
    """Spherical photon orbits for ANY Delta (Kerr-Newman included), from
    R = R' = 0 with K = q + (l-a)^2:  K = 16 r^2 Delta / Delta'^2,
    r^2 + a^2 - a l = 4 r Delta / Delta'."""
    Qc = Q_STAR * M
    Del = r * r - 2 * M * r + a * a + Qc * Qc
    dD = 2 * r - 2 * M
    K = 16 * r * r * Del / (dD * dD)
    l = (r * r + a * a - 4 * r * Del / dD) / a
    q = K - (l - a) ** 2
    return l, q


def bardeen(r, a):
    """Spherical photon orbit constants (E=1): l(r), q(r)."""
    l = -(r ** 3 - 3 * M * r * r + a * a * r + a * a * M) / (a * (r - M))
    q = r ** 3 * (4 * a * a * M - r * (r - 3 * M) ** 2) / (a * a * (r - M) ** 2)
    return l, q


def verify():
    a = A_STAR * M
    ok = True
    # 1. shadow edge: bisect along a few screen directions for the capture
    #    boundary, then check (l, q) of the edge ray lies on the Bardeen curve.
    _, _, _, _, cam_f, cam_r3, cam_u = frames()
    print("shadow edge vs spherical photon orbits R = R' = 0 (a* = %.3f, Q* = %.3f)" % (A_STAR, Q_STAR))
    rr = np.linspace(M * 0.5, 4.0 * M, 400001)
    lb, qb = photon_orbit(rr, a)
    for ang in np.radians([0, 45, 90, 135, 180, 225, 270, 315]):
        lo, hi = 0.0, 0.25           # uv radius: 0 = centre (captured)
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            d = nrm(cam_r3 * mid * np.cos(ang) + cam_u * mid * np.sin(ang) + cam_f * FOCAL)[None]
            _, _, st, _, _ = trace(d, a, keep=False)
            if st[0] == 1:
                lo = mid
            else:
                hi = mid
        d = nrm(cam_r3 * lo * np.cos(ang) + cam_u * lo * np.sin(ang) + cam_f * FOCAL)[None]
        l, q, *_ = kerr_consts(-d, a)
        # distance to the photon-orbit curve in the (l, q) plane (nearest-l
        # matching misfired on the D's flat side, where q varies at ~fixed l)
        dist = np.sqrt((lb - l[0]) ** 2 + (qb - q[0]) ** 2)
        i = np.argmin(dist)
        err = dist[i] / max(np.hypot(lb[i], qb[i]), 1e-9)
        print("  screen angle %5.1f deg: edge uv %.5f  l %+8.4f  q %8.4f  bardeen q %8.4f  rel err %.2e"
              % (np.degrees(ang), lo, l[0], q[0], qb[i], err))
        if err > 2e-3:
            ok = False
    # 2. a -> 0: deflection vs the Schwarzschild hp table (turning angle
    #    between arriving direction and sky exit, several impact parameters).
    print("\na* -> 0 vs the Schwarzschild bake (total deflection of escaped rays)")
    meta = np.load(os.path.join(os.path.dirname(__file__),
                                "textures/schwarz_orrery_v7_hp/meta.npy")).reshape(-1, 4)
    for b in (3.0, 4.0, 6.0, 10.0, 20.0):
        # ray with impact parameter b: sin(psi) = b sqrt(1 - 1/r) / r
        psi = np.arcsin(b * np.sqrt(1 - 1 / CAM_R) / CAM_R)
        d = nrm(cam_r3 * np.tan(psi) * FOCAL + cam_f * FOCAL)[None]
        _, _, st, _, sky = trace(d, 1e-9, keep=False)
        defl = np.arccos(np.clip(np.dot(sky[0], d[0]), -1, 1))
        i = np.argmin(np.abs(meta[:, 0] - b))
        print("  b %5.1f: kerr(a=0) deflection %.5f rad   (schwarzschild table row b=%.3f: %.5f to r_max 180)"
              % (b, defl, meta[i, 0], meta[i, 1]))
    print("\n" + ("SHADOW CHECK PASSED" if ok else "SHADOW CHECK FAILED"))
    return ok


# ---------------------------------------------------------------- bake
def bake_rows(y0, y1, out_dir):
    a = A_STAR * M
    path = os.path.join(out_dir, "kerr_paths.npy")
    if not os.path.exists(path):
        mm = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(N_S, H, W, 4))
        del mm
    mm = np.load(path, mmap_mode="r+")
    xs = np.arange(W)
    t0 = time.time()
    for y in range(y0, y1):
        d = pixel_dirs(np.full(W, y, float), xs.astype(float))
        l, q, st, hist, sky = trace(d, a)
        Hh = np.stack(hist)                    # (T, 3, W)
        out = np.zeros((N_S, W, 4), np.float32)
        for x in range(W):
            out[:, x, :3] = resample(Hh[:, :, x], a)
        out[0, :, 3] = l
        out[1, :, 3] = (st == 1)
        out[2:5, :, 3] = sky.T
        mm[:, y] = out
        if (y - y0) % 10 == 0:
            el = time.time() - t0
            print("row %d  (%.1f s/row, captured %d)" % (y, el / (y - y0 + 1), int((st == 1).sum())), flush=True)
    mm.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--rows", default=None)
    ap.add_argument("--out", default="textures/kerr_v7")
    a_ = ap.parse_args()
    if a_.verify:
        sys.exit(0 if verify() else 1)
    os.makedirs(a_.out, exist_ok=True)
    y0, y1 = (int(v) for v in a_.rows.split(":"))
    bake_rows(y0, y1, a_.out)


if __name__ == "__main__":
    main()
