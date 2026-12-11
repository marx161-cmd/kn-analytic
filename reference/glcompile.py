"""Minimal Shadertoy-style pass compiler for the GPU checks (moderngl, GLSL 3.30)."""
import os
import moderngl

UNIFORMS = """
uniform float iTime;
uniform float iTimeDelta;
uniform int iFrame;
uniform vec3 iResolution;
uniform vec4 iMouse;
uniform sampler2D iChannel0;
uniform sampler2D iChannel1;
uniform sampler2D iChannel2;
uniform sampler2D iChannel3;
out vec4 fragColor;
"""


def context():
    """Headless EGL context; KN_EGL_DEVICE picks the GPU (default 0)."""
    return moderngl.create_standalone_context(require=330, backend="egl",
                                              device_index=int(os.environ.get("KN_EGL_DEVICE", "0")))


def compile_mp_pass(ctx, common_src, code_src):
    src = ("#if defined VERTEX_SHADER\nin vec2 in_pos;\nvoid main() { gl_Position = vec4(in_pos, 0.0, 1.0); }\n"
           "#elif defined FRAGMENT_SHADER\n" + UNIFORMS + "\n" + common_src + "\n" + code_src +
           "\nvoid main() { mainImage(fragColor, gl_FragCoord.xy); }\n#endif\n")
    return ctx.program(vertex_shader="#version 330\n#define VERTEX_SHADER 1\n" + src,
                       fragment_shader="#version 330\n#define FRAGMENT_SHADER 1\n" + src)
