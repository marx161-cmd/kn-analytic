#!/usr/bin/env python3
"""GPU (GLSL, fp32) closed form vs the float64 numpy reference at the home pose: exit direction + capture
flag per pixel. Renders kn_analytic.mp with KN_DBG 1, KN_POSE 0 into an RGBA32F target on the dGPU."""
import os as _os, sys as _sys
REF = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(REF); _sys.path.insert(0, REF)
PATHS32 = _os.environ.get("KN_PATHS32", _os.path.join(ROOT, "data", "paths32.npy"))
import os, sys, time
import numpy as np
import moderngl, glcompile as renderer
import kerr_bake as KB, kn_analytic as KA
STRIDE = 4
ctx = renderer.context()
print("GL:", ctx.info["GL_RENDERER"])
mp = ROOT + "/demo/kn-analytic.mp"
common = "#define KN_DBG 1\n#define KN_POSE 0\n" + open(mp + "/common.glsl").read()
t0 = time.time()
prog = renderer.compile_mp_pass(ctx, common, open(mp + "/image.glsl").read())
print("compile %.1f s" % (time.time() - t0))
vbo = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype="f4").tobytes())
vao = ctx.vertex_array(prog, [(vbo, "2f", "in_pos")])
W = H = 2410
tex = ctx.texture((W, H), 4, dtype="f4"); fbo = ctx.framebuffer(color_attachments=[tex])
for k, v in (("iResolution", (W, H, 1.0)), ("iTime", 0.0)):
    if k in prog: prog[k].value = v
fbo.use(); t0 = time.time(); vao.render(moderngl.TRIANGLE_STRIP); ctx.finish()
print("render %.1f ms" % ((time.time() - t0) * 1e3))
img = np.frombuffer(fbo.read(components=4, dtype="f4"), np.float32).reshape(H, W, 4)   # row 0 = bottom
yy, xx = np.mgrid[0:H:STRIDE, 0:W:STRIDE]; ys, xs = yy.ravel(), xx.ravel()
g = img[ys, xs]
a = KB.A_STAR * KB.M; Q = KB.Q_STAR * KB.M
d = KB.pixel_dirs(ys.astype(float), xs.astype(float))
l, q, r0, th0, ph0, rdot, thdot = KB.kerr_consts(-d, a); n = len(l)
R = KA.Rays(l, q, np.full(n, r0), np.full(n, th0), np.full(n, ph0), np.sign(rdot), np.sign(thdot), a, Q)
escR = R.escapes; escG = g[:, 3] > 0.5
print("capture flag mismatches GPU vs ref: %d of %d" % ((escR != escG).sum(), n))
both = np.where(escR & escG)[0]
tend = -R.s_end[both][:, None]
th = np.arccos(np.clip(R.costh_at(both, tend)[:, 0], -1, 1)); ph = R.ph_s[both] + R.phi_closed(both, tend)[:, 0]
v = KB.bl_to_world(np.ones_like(th), th, ph, 0.0); v /= np.linalg.norm(v, axis=1, keepdims=True)
gd = g[both, :3].astype(np.float64); gd /= np.linalg.norm(gd, axis=1, keepdims=True)
ang = np.degrees(np.arctan2(np.linalg.norm(np.cross(v, gd), axis=1), np.sum(v * gd, 1)))
px = 2 * np.degrees(np.arctan(1 / 1.8)) / 2410
print("GPU vs ref sky dir (deg): median %.1e  p99 %.1e  p99.9 %.1e  max %.1e   (1 px %.4f deg)" % (
    np.median(ang), np.percentile(ang, 99), np.percentile(ang, 99.9), ang.max(), px))
bad = both[ang > px]
print("pixels off by > 1 px: %d (%.3f %%)" % (len(bad), 100 * len(bad) / len(both)))
if len(bad):
    rr = np.hypot(xs[bad] - 1205, ys[bad] - 1205)
    print("  their distance from frame centre (px): p10 %.0f median %.0f p90 %.0f" % tuple(np.percentile(rr, [10, 50, 90])))

cs = R.case[both]; vt = R.vort[both]
for c in (2, 3):
    m = cs == c
    if m.any(): print("case %d: n %d  >1px %.3f %%  median %.1e deg" % (c, m.sum(), 100 * np.mean(ang[m] > px), np.median(ang[m])))
w = both[np.argsort(ang)[-8:]]
print("worst:", [(int(ys[k]), int(xs[k]), int(R.case[k]), round(float(ang[i]), 3)) for k, i in zip(w, np.argsort(ang)[-8:])])
