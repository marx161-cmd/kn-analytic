#!/usr/bin/env python3
"""Check the GLSL closed form (kn_analytic.mp/common.glsl) for cameras INSIDE the photon shell -- radial case 1
(2026-10-26) -- against a tight Mino-time ODE (DOP853): path samples r / cos(theta) / phi along every ray and the
equatorial crossings (tau, r, phi) the thin disk uses. Also re-checks the other cases from the same camera radii.
Run: python3 reference/check_case1_gl.py (needs moderngl, scipy)
"""
import os, sys, time
import numpy as np
import moderngl
from scipy.integrate import solve_ivp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M, A, Q = 0.5, 0.997 * 0.5, 0.07 * 0.5
NS = 8          # path samples per ray
NC = 3          # crossing orders

KERNEL = """
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer In  { vec4 cam[]; };      // r, th, ph, 0
layout(std430, binding = 1) buffer In2 { vec4 dir[]; };      // n_r, n_th, n_ph, 0 (ZAMO frame)
layout(std430, binding = 2) buffer Out { float o[]; };
#define STRIDE (8 + 3 * NC + 4 * NS)
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= cam.length()) return;
    vec4 c = cam[i]; vec3 n = dir[i].xyz;
    KRay R = knSetup(c.x, c.y, c.z, n);
    uint b = i * uint(STRIDE);
    o[b + 0u] = R.lam; o[b + 1u] = R.eta; o[b + 2u] = float(R.rcase); o[b + 3u] = R.send;
    o[b + 4u] = R.escapes ? 1.0 : 0.0; o[b + 5u] = R.nur; o[b + 6u] = R.nuth; o[b + 7u] = R.vort ? 1.0 : 0.0;
    for (int k = 0; k < NC; k++) {
        float tc = knCrossTau(R, k);
        o[b + 8u + 3u * uint(k)] = tc;
        o[b + 9u + 3u * uint(k)] = (tc <= 0.0) ? knR(R, tc) : 0.0;
        o[b + 10u + 3u * uint(k)] = (tc <= 0.0) ? c.z + knDPhi(R, tc) : 0.0;
    }
    for (int k = 0; k < NS; k++) {
        float tau = -R.send * (float(k) + 0.5) / float(NS);
        uint q = b + 8u + 3u * uint(NC) + 4u * uint(k);
        o[q] = tau; o[q + 1u] = knR(R, tau); o[q + 2u] = knCosTh(R, tau); o[q + 3u] = c.z + knDPhi(R, tau);
    }
}
"""


def deriv(t, y, l, q):
    r, th, ph, vr, vt = y
    s, c = np.sin(th), np.cos(th)
    if abs(s) < 1e-9:
        s = np.copysign(1e-9, s)
    Del = r * r - 2 * M * r + A * A + Q * Q
    P = r * r + A * A - A * l
    dR = 4 * r * P - (2 * r - 2 * M) * (q + (l - A) ** 2)
    cot = c / s
    dT = -2 * A * A * c * s + 2 * l * l * cot / (s * s)
    dph = A * P / Del - A + l / (s * s)
    return [vr, vt, dph, 0.5 * dR, 0.5 * dT]


def main():
    rng = np.random.default_rng(3)
    rp = M + np.sqrt(M * M - A * A - Q * Q)
    n = 600
    r = np.concatenate([rng.uniform(rp * 1.005, 1.2, n // 2), rng.uniform(1.2, 2.6, n // 2)])
    th = np.arccos(rng.uniform(-0.95, 0.95, n))
    ph = rng.uniform(-np.pi, np.pi, n)
    d = rng.normal(size=(n, 3)); d /= np.linalg.norm(d, axis=1)[:, None]
    ctx = moderngl.create_standalone_context(require=430, backend="egl", device_index=int(os.environ.get("KN_EGL_DEVICE", "0")))
    src = "#version 430\n" + f"#define NC {NC}\n#define NS {NS}\n" + open(os.path.join(ROOT, "demo/kn-analytic.mp/common.glsl")).read() + KERNEL
    prog = ctx.compute_shader(src)
    cam = np.zeros((n, 4), np.float32); cam[:, 0] = r; cam[:, 1] = th; cam[:, 2] = ph
    dd = np.zeros((n, 4), np.float32); dd[:, :3] = d
    stride = 8 + 3 * NC + 4 * NS
    b0 = ctx.buffer(cam.tobytes()); b1 = ctx.buffer(dd.tobytes()); b2 = ctx.buffer(reserve=n * stride * 4)
    b0.bind_to_storage_buffer(0); b1.bind_to_storage_buffer(1); b2.bind_to_storage_buffer(2)
    prog.run((n + 63) // 64); ctx.finish()
    o = np.frombuffer(b2.read(), np.float32).reshape(n, stride)
    cases = o[:, 2].astype(int)
    print("cases:", {c: int((cases == c).sum()) for c in (1, 2, 3, 4)}, " vortical:", int(o[:, 7].sum()), " escaping:", int(o[:, 4].sum()))
    worst = {1: dict(r=0, c=0, p=0, xr=0, xp=0, xt=0), 0: dict(r=0, c=0, p=0, xr=0, xp=0, xt=0)}
    t0 = time.time(); bad = 0
    for j in range(n):
        lam, eta, case, send, esc, nur, nuth = o[j, :7]
        if case == 1 and not np.isfinite(send):
            print(f"  ray {j}: case 1 send not finite"); bad += 1; continue
        Rr = r[j] ** 4 + (A * A - eta - lam * lam) * r[j] ** 2 + 2 * M * (eta + (lam - A) ** 2) * r[j] - A * A * eta - Q * Q * (eta + (lam - A) ** 2)
        s2 = np.sin(th[j]) ** 2
        Th = eta + A * A * np.cos(th[j]) ** 2 - lam * lam * np.cos(th[j]) ** 2 / s2
        y0 = [r[j], th[j], ph[j], nur * np.sqrt(max(Rr, 0.0)), nuth * np.sqrt(max(Th, 0.0))]
        se = send * (0.999 if esc else 1.0)
        ev = lambda t, y, l, q: np.cos(y[1]); ev.direction = 0
        sol = solve_ivp(deriv, (0, -se), y0, method="DOP853", rtol=1e-11, atol=1e-12, args=(lam, eta), dense_output=True, events=ev)
        key = 1 if case == 1 else 0
        smp = o[j, 8 + 3 * NC:].reshape(NS, 4)
        yo = sol.sol(smp[:, 0])
        m = yo[0] < 1000
        er = np.max(np.abs(smp[m, 1] - yo[0][m]) / np.maximum(1, yo[0][m])) if m.any() else 0
        ec = np.max(np.abs(smp[m, 2] - np.cos(yo[1][m]))) if m.any() else 0
        ep = np.max(np.abs(np.angle(np.exp(1j * (smp[m, 3] - yo[2][m]))))) if m.any() else 0
        # crossings: ODE events in backward time, nearest first
        te = sol.t_events[0]; te = te[te < -1e-9]
        xs = o[j, 8:8 + 3 * NC].reshape(NC, 3)
        exr = exp_ = ext = 0
        for k in range(NC):
            if xs[k, 0] > 0:
                if k < len(te) and -te[k] < se * 0.999:
                    bad += 1; print(f"  ray {j} case {int(case)}: GL has no crossing {k}, ODE has one at tau {te[k]:.4f}")
                break
            if k >= len(te):
                bad += 1; print(f"  ray {j} case {int(case)}: GL crossing {k} at tau {xs[k,0]:.4f}, ODE has none"); break
            ye = sol.sol(te[k])
            ext = max(ext, abs(xs[k, 0] - te[k])); exr = max(exr, abs(xs[k, 1] - ye[0]))
            exp_ = max(exp_, abs(np.angle(np.exp(1j * (xs[k, 2] - ye[2])))))
        for kk, v in (("r", er), ("c", ec), ("p", ep), ("xr", exr), ("xp", exp_), ("xt", ext)):
            worst[key][kk] = max(worst[key][kk], v)
        if max(er, ec, exr) > 2e-4 or max(ep, exp_) > 2e-3:
            bad += 1
            print(f"  ray {j} case {int(case)} r0 {r[j]:.3f} send {send:.3f}: r {er:.1e} cos {ec:.1e} phi {ep:.1e} | cross r {exr:.1e} phi {exp_:.1e} tau {ext:.1e}")
    for key, name in ((1, "CASE 1"), (0, "cases 2-4")):
        w = worst[key]
        print(f"{name}: worst path err r {w['r']:.1e} cos {w['c']:.1e} phi {w['p']:.1e} rad | crossings r {w['xr']:.1e} phi {w['xp']:.1e} tau {w['xt']:.1e}")
    print(f"{bad} flagged rays of {n}  ({time.time() - t0:.1f} s)")


if __name__ == "__main__":
    main()
