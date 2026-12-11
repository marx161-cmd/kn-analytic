#!/usr/bin/env python3
"""GPU fp32 closed form (glsl/kn_geodesic.glsl) vs the float64 reference at FAR camera radii -- the
binary_hole.mp case (home 89 Rs, dolly out to ~316 Rs; scope.md 2026-11-01). Exit direction + capture flag per pixel,
camera looking at the hole, FOCAL 1, hole frame (z = spin axis). Usage: check_far_gl.py [r ...]"""
import os as _os, sys as _sys
REF = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(REF); _sys.path.insert(0, REF)
PATHS32 = _os.environ.get("KN_PATHS32", _os.path.join(ROOT, "data", "paths32.npy"))
import os, sys, time
import numpy as np
import moderngl, glcompile as renderer
import kn_analytic as KA
a = 0.997 * 0.5; Q = 0.07 * 0.5
ctx = renderer.context()
common = open(ROOT + "/glsl/kn_geodesic.glsl").read()
image = """
uniform float u_r, u_th, u_ph;
#define FOCAL 1.0
void mainImage(out vec4 o, in vec2 fragCoord) {
    vec2 uv = (fragCoord - 0.5 * iResolution.xy) / iResolution.y;
    float r = u_r, th = u_th, ph = u_ph;
    float sth = sin(th), cth = cos(th), sph = sin(ph), cph = cos(ph);
    vec3 er = vec3(sth * cph, sth * sph, cth), eth = vec3(cth * cph, cth * sph, -sth), eph = vec3(-sph, cph, 0.0);
    vec3 camF = -er; vec3 camR = cross(camF, vec3(0.0, 0.0, 1.0)); camR = length(camR) > 1e-3 ? normalize(camR) : eph;
    vec3 camU = cross(camR, camF);
    vec3 d = normalize(camR * uv.x + camU * uv.y + camF * FOCAL);
    vec3 n = -d;
    KRay R = knSetup(r, th, ph, vec3(dot(n, er), dot(n, eth), dot(n, eph)));
    if (!R.escapes || R.rcase == 1) { o = vec4(0.0); return; }
    float tau = -R.send;
    float c = clamp(knCosTh(R, tau), -1.0, 1.0), sn = sqrt(1.0 - c * c);
    float p = ph + knDPhi(R, tau);
    o = vec4(sn * cos(p), sn * sin(p), c, 1.0);
}
"""
prog = renderer.compile_mp_pass(ctx, common, image)
vbo = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype="f4").tobytes())
vao = ctx.vertex_array(prog, [(vbo, "2f", "in_pos")])
W, H = 640, 1428
tex = ctx.texture((W, H), 4, dtype="f4"); fbo = ctx.framebuffer(color_attachments=[tex])
prog["iResolution"].value = (W, H, 1.0)
th0 = np.radians(84.0); ph0 = 0.3
radii = [float(x) for x in sys.argv[1:]] or [42.66, 89.0, 180.0, 316.0]
STRIDE = 3
yy, xx = np.mgrid[0:H:STRIDE, 0:W:STRIDE]; ys, xs = yy.ravel(), xx.ravel()
for r0 in radii:
    prog["u_r"].value = r0; prog["u_th"].value = th0; prog["u_ph"].value = ph0
    fbo.use(); vao.render(moderngl.TRIANGLE_STRIP); ctx.finish()
    img = np.frombuffer(fbo.read(components=4, dtype="f4"), np.float32).reshape(H, W, 4)
    g = img[ys, xs].astype(np.float64)
    # the same camera rays in float64
    uvx = (xs + 0.5 - 0.5 * W) / H; uvy = (ys + 0.5 - 0.5 * H) / H
    sth, cth, sph, cph = np.sin(th0), np.cos(th0), np.sin(ph0), np.cos(ph0)
    er = np.array([sth * cph, sth * sph, cth]); eth = np.array([cth * cph, cth * sph, -sth]); eph = np.array([-sph, cph, 0.0])
    camF = -er; camR = np.cross(camF, [0, 0, 1.0]); camR /= np.linalg.norm(camR); camU = np.cross(camR, camF)
    d = camR[None] * uvx[:, None] + camU[None] * uvy[:, None] + camF[None]; d /= np.linalg.norm(d, axis=1, keepdims=True)
    n = -d
    lam, eta, nur, nuth = KA.zamo_consts(r0, th0, n @ er, n @ eth, n @ eph, a, Q)
    N = len(lam)
    R = KA.Rays(lam, eta, np.full(N, r0), np.full(N, th0), np.full(N, ph0), nur, nuth, a, Q)
    escR = R.escapes; escG = g[:, 3] > 0.5
    mism = (escR != escG).sum()
    both = np.where(escR & escG)[0]
    tend = -R.s_end[both][:, None]
    c = np.clip(R.costh_at(both, tend)[:, 0], -1, 1); p = ph0 + R.phi_closed(both, tend)[:, 0]
    sn = np.sqrt(1 - c * c)
    v = np.c_[sn * np.cos(p), sn * np.sin(p), c]
    gd = g[both, :3]; gd /= np.linalg.norm(gd, axis=1, keepdims=True)
    ang = np.degrees(np.arctan2(np.linalg.norm(np.cross(v, gd), axis=1), np.sum(v * gd, 1)))
    bad = ~np.isfinite(g[:, :3]).all(1)
    pxdeg = np.degrees(1.0 / H)
    print(f"r {r0:7.2f} Rs: {N} rays, captured ref {(~escR).sum()} gpu {(~escG).sum()}, flag mismatches {mism}, non-finite {bad.sum()}; "
          f"exit-dir error deg: median {np.median(ang):.4f} p99 {np.percentile(ang, 99):.4f} max {ang.max():.4f}  (1 px = {pxdeg:.3f} deg)")
