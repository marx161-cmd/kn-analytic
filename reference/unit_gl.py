"""Unit-test the GLSL special functions (common.glsl of kn_analytic.mp) against scipy, on the GPU."""
import os as _os, sys as _sys
REF = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(REF); _sys.path.insert(0, REF)
PATHS32 = _os.environ.get("KN_PATHS32", _os.path.join(ROOT, "data", "paths32.npy"))
import sys
import numpy as np, moderngl
from scipy.special import elliprf, elliprj, ellipkinc, ellipj
import kn_analytic as KA
ctx = __import__("glcompile").context()
common = open(ROOT + "/demo/kn-analytic.mp/common.glsl").read()
N = 4096
rng = np.random.default_rng(0)
tests = {
 "RF":   ("RF(a.x, a.y, a.z)", lambda A: elliprf(A[:,0], A[:,1], A[:,2]),
          np.c_[rng.uniform(0, 3, N), rng.uniform(0.01, 3, N), rng.uniform(0.01, 3, N), np.zeros(N)]),
 "RJpos":("RJ(a.x, a.y, a.z, a.w)", lambda A: elliprj(A[:,0], A[:,1], A[:,2], A[:,3]),
          np.c_[rng.uniform(0, 3, N), rng.uniform(0.01, 3, N), rng.uniform(0.01, 3, N), rng.uniform(0.05, 3, N)]),
 "RJneg":("RJ(a.x, a.y, a.z, a.w)", lambda A: elliprj(A[:,0], A[:,1], A[:,2], A[:,3]),
          np.c_[rng.uniform(0, 3, N), rng.uniform(0.01, 3, N), rng.uniform(0.01, 3, N), -rng.uniform(0.05, 3, N)]),
 "F":    ("ellF(a.x, a.y)", lambda A: ellipkinc(A[:,0], A[:,1]),
          np.c_[rng.uniform(-4, 4, N), rng.uniform(-50, 0.99, N), np.zeros(N), np.zeros(N)]),
 "Pi":   ("ellPi(a.z, a.x, a.y)", lambda A: KA.Pi_inc(A[:,2], A[:,0], A[:,1]),
          np.c_[rng.uniform(-4, 4, N), rng.uniform(-50, 0.99, N), rng.uniform(-5, 0.95, N), np.zeros(N)]),
 "sn":   ("jacobi(a.x, a.y).x", lambda A: KA.jacobi(A[:,0], A[:,1])[0],
          np.c_[rng.uniform(-30, 30, N), rng.uniform(-50, 0.99, N), np.zeros(N), np.zeros(N)]),
 "sn01": ("jacobi(a.x, a.y).x", lambda A: KA.jacobi(A[:,0], A[:,1])[0],
          np.c_[rng.uniform(-30, 30, N), rng.uniform(0, 0.9999, N), np.zeros(N), np.zeros(N)]),
 "dn":   ("jacobi(a.x, a.y).z", lambda A: KA.jacobi(A[:,0], A[:,1])[2],
          np.c_[rng.uniform(-30, 30, N), rng.uniform(-50, 0.9999, N), np.zeros(N), np.zeros(N)]),
 "am":   ("jacobi(a.x, a.y).w", lambda A: KA.am(A[:,0], A[:,1]),
          np.c_[rng.uniform(-30, 30, N), rng.uniform(-50, 0.99, N), np.zeros(N), np.zeros(N)]),
}
for name, (expr, ref, A) in tests.items():
    A = A.astype(np.float32)
    src = common + f"""
uniform sampler2D u_args;
out vec4 o;
void main() {{ vec4 a = texelFetch(u_args, ivec2(gl_FragCoord.xy), 0); o = vec4({expr}, 0.0, 0.0, 1.0); }}"""
    prog = ctx.program(vertex_shader="#version 330\nin vec2 p; void main(){gl_Position=vec4(p,0,1);}",
                       fragment_shader="#version 330\n" + src)
    tex = ctx.texture((N, 1), 4, A.tobytes(), dtype="f4"); tex.use(0); prog["u_args"].value = 0
    out = ctx.texture((N, 1), 4, dtype="f4"); fbo = ctx.framebuffer([out]); fbo.use()
    vbo = ctx.buffer(np.array([-1,-1,1,-1,-1,1,1,1], "f4").tobytes())
    ctx.vertex_array(prog, [(vbo, "2f", "p")]).render(moderngl.TRIANGLE_STRIP)
    g = np.frombuffer(fbo.read(components=4, dtype="f4"), np.float32).reshape(N, 4)[:, 0].astype(float)
    r = ref(A.astype(float))
    e = np.abs(g - r) / np.maximum(1, np.abs(r))
    bad = np.argmax(e)
    print(f"{name:6s} rel err median {np.median(e):.1e}  p99 {np.percentile(e,99):.1e}  max {e.max():.1e}  nan {np.isnan(g).sum()}"
          f"   worst args {A[bad]} gpu {g[bad]:.6g} ref {r[bad]:.6g}")
