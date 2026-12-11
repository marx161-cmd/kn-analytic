// KN-Analytic: Buffer A, the scene: closed-form Kerr-Newman rays per pixel (glsl/kn_geodesic.glsl), thin disk, sky.

#ifndef KN_DBG
#define KN_DBG 0
#endif
#ifndef KN_POSE
#define KN_POSE 2
#endif
#define FOCAL 1.8
uniform samplerCube u_skycube;
uniform vec4 u_cam_pose;
uniform vec2 u_kn_look;
uniform float u_diskClock;
uniform float u_presence, u_brilliance;

// @lib kn_disk begin (thin-disk shading helpers)
uniform sampler2D u_kntable;
#ifndef DISK_ON
#define DISK_ON      1
#endif
#ifndef DISK_RIN
#define DISK_RIN     0.5726
#endif
#ifndef DISK_ROUT
#define DISK_ROUT    20.0
#endif
#ifndef DISK_ORDERS
#define DISK_ORDERS  4
#endif
#ifndef DISK_ALPHA
#define DISK_ALPHA   1.0
#endif
#ifndef DISK_TPEAK
#define DISK_TPEAK   6500.0
#endif
#ifndef DISK_GAIN
#define DISK_GAIN    3.0
#endif
#ifndef DISK_TONE_K
#define DISK_TONE_K  40.0
#endif
#ifndef DISK_TEX
#define DISK_TEX     0.35
#endif
#ifndef DISK_TIME
#define DISK_TIME    2.0
#endif
#ifndef TAB_RIN
#define TAB_RIN      0.572600
#endif
#ifndef TAB_ROUT
#define TAB_ROUT     20.0
#endif

vec3 kelvinToRgb(float k) {
    k = clamp(k, 1000.0, 40000.0) * 0.01;
    float r = (k <= 66.0) ? 255.0 : 329.698727446 * pow(max(k - 60.0, 1e-3), -0.1332047592);
    float g = (k <= 66.0) ? 99.4708025861 * log(max(k, 1.0)) - 161.1195681661
                          : 288.1221695283 * pow(max(k - 60.0, 1e-3), -0.0755148492);
    float b = (k >= 66.0) ? 255.0 : (k <= 19.0) ? 0.0 : 138.5177312231 * log(max(k - 10.0, 1e-3)) - 305.0447927307;
    return clamp(vec3(r, g, b) / 255.0, 0.0, 1.0);
}
float dHash(vec3 p) { p = fract(p * vec3(0.1031, 0.1030, 0.0973)); p += dot(p, p.yxz + 33.33); return fract((p.x + p.y) * p.z); }
float dNoise(vec3 p) {
    vec3 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(dHash(i), dHash(i + vec3(1, 0, 0)), f.x), mix(dHash(i + vec3(0, 1, 0)), dHash(i + vec3(1, 1, 0)), f.x), f.y),
               mix(mix(dHash(i + vec3(0, 0, 1)), dHash(i + vec3(1, 0, 1)), f.x), mix(dHash(i + vec3(0, 1, 1)), dHash(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}
float diskTex(float r, float ph, float Om, float t) {
    float P = 6.0;
    float acc = 0.0;
    for (int k = 0; k < 2; k++) {
        float tk = mod(t + float(k) * 0.5 * P, P);
        float w = 1.0 - abs(2.0 * tk / P - 1.0);
        float pc = ph - Om * tk;
        vec3 q = vec3(cos(pc) * 3.0, sin(pc) * 3.0, log(r) * 9.0 + float(k) * 17.0);
        float n = 0.6 * dNoise(q) + 0.3 * dNoise(q * 2.1) + 0.1 * dNoise(q * 4.3);
        acc += w * n;
    }
    return acc;
}
vec3 diskEmit(float r, float ph, float lam, float t) {
    float v = (log(r) - log(TAB_RIN)) / (log(TAB_ROUT) - log(TAB_RIN));
    vec4 T = texture(u_kntable, vec2(clamp(v, 0.0, 1.0), 0.5));
    float g = 1.0 / (T.y * (1.0 - T.x * lam));
    float F = max(T.z, 0.0);
    float tex = 1.0 + DISK_TEX * 2.0 * (diskTex(r, ph, T.x, t) - 0.5);
    vec3 c = kelvinToRgb(g * DISK_TPEAK * pow(F, 0.25));
    vec3 e = c * (g * g * g * g) * F * tex * DISK_GAIN;
    float L = max(max(e.r, e.g), max(e.b, 1e-6));
    return e * (log(1.0 + DISK_TONE_K * L) / (log(1.0 + DISK_TONE_K) * L));
}

#ifndef DISK_LOOK
#define DISK_LOOK    2
#endif
#if DISK_LOOK == 4
uniform sampler3D u_diskvol;
float gVolLod = 0.0;
#ifndef VOL_ABS
#define VOL_ABS      0
#endif
#ifndef VOL_RIN
#define VOL_RIN      2.0
#endif
#ifndef VOL_ROUT
#define VOL_ROUT     12.0
#endif
#ifndef VOL_U0
#define VOL_U0       0.16
#endif
#ifndef VOL_U1
#define VOL_U1       0.90
#endif
#ifndef VOL_ZMAX
#define VOL_ZMAX     2.0
#endif
#ifndef VOL_GAIN
#define VOL_GAIN     2.5
#endif
#endif
#ifndef KL_THIN
#define KL_THIN      0.75
#endif
#ifndef KL_HOPPER
#define KL_HOPPER    0.24
#endif
#ifndef KL_DARK
#define KL_DARK      0.5
#endif
#ifndef KL_REDDEN
#define KL_REDDEN    0.3
#endif
#ifndef KL_BB_EXP
#define KL_BB_EXP    0.5
#endif
#ifndef KL_RS_COL
#define KL_RS_COL    0.75
#endif
#ifndef KL_RS_INT
#define KL_RS_INT    3.0
#endif
#ifndef KL_SHIFTMAX
#define KL_SHIFTMAX  1.0
#endif
#ifndef KL_PR_BOOST
#define KL_PR_BOOST  7.0
#endif
#ifndef KL_PR_TEMP
#define KL_PR_TEMP   2.0
#endif
#ifndef KL_PR_O1
#define KL_PR_O1     0.0
#endif
#ifndef KL_TIME
#define KL_TIME      0.6
#endif
#ifndef KL_PEAKT
#define KL_PEAKT     9000.0
#endif
#ifndef KL_DIRY
#define KL_DIRY      0.5
#endif
#ifndef KL_NY
#define KL_NY        12
#endif
#ifndef KL_DETAIL
#define KL_DETAIL    1.5
#endif
#ifndef KV_DIFF
#define KV_DIFF      1
#endif
#ifndef KV_ROT_P
#define KV_ROT_P     12.0
#endif
#ifndef SPLIT_N
#define SPLIT_N      5
#endif
#ifndef SPLIT_SIGMA
#define SPLIT_SIGMA  0.55
#endif
#ifndef SPLIT_GAIN
#define SPLIT_GAIN   0.35
#endif
#ifndef KV_SS_MIN
#define KV_SS_MIN    3
#endif
#ifndef KV_SS
#define KV_SS        2
#endif
#ifndef KL_COS_MIN
#define KL_COS_MIN   0.08
#endif
#ifndef KL_T_SLOPE
#define KL_T_SLOPE   0.6
#endif
#ifndef KL_GAIN
#define KL_GAIN      3.0
#endif
#ifndef KL_OPAQ
#define KL_OPAQ      1.0
#endif
#ifndef KL_DILUTE
#define KL_DILUTE    1.5873
#endif

float klCubic(float x) { return 3.0 * x * x - 2.0 * x * x * x; }
float klPerlin(vec3 P) {
    vec3 i = floor(P), f = fract(P);
    float Sx = klCubic(f.x), Sy = klCubic(f.y), Sz = klCubic(f.z);
    #define KLH(o) (2.0 * fract(sin(dot(i + o, vec3(12.9898, 78.233, 213.765))) * 43758.5453) - 1.0)
    float v000 = KLH(vec3(0, 0, 0)), v100 = KLH(vec3(1, 0, 0)), v010 = KLH(vec3(0, 1, 0)), v110 = KLH(vec3(1, 1, 0));
    float v001 = KLH(vec3(0, 0, 1)), v101 = KLH(vec3(1, 0, 1)), v011 = KLH(vec3(0, 1, 1)), v111 = KLH(vec3(1, 1, 1));
    #undef KLH
    return mix(mix(mix(v000, v100, Sx), mix(v010, v110, Sx), Sy), mix(mix(v001, v101, Sx), mix(v011, v111, Sx), Sy), Sz);
}
float klSoftSat(float x) { return 1.0 - 1.0 / (max(x, 0.0) + 1.0); }
float klDiskNoise(vec3 P, float s0, float s1, float con) {
    float acc = 10.0;
    int i0 = int(floor(s0)), i1 = int(ceil(s1));
    for (int d = 0; d < i1 - i0; d++) {
        float fi = float(i0 + d);
        float w = max(0.0, min(s1, fi + 1.0) - max(s0, fi));
        if (w <= 0.0) continue;
        acc *= 1.0 + 0.1 * klPerlin(pow(3.0, fi) * P) * w;
    }
    return log(1.0 + pow(0.1 * acc, con));
}
float klShape(float x, float A, float B) {
    float k = pow(A + B, A + B) / (pow(A, A) * pow(B, B));
    return k * pow(max(x, 0.0), A) * pow(max(1.0 - x, 0.0), B);
}
vec3 klKelvin(float K) {
    if (K < 400.01) return vec3(0.0);
    float Te = (K - 6500.0) / (6500.0 * K * 2.2);
    vec3 c = vec3(exp(2.05539304e4 * Te), exp(2.63463675e4 * Te), exp(3.30145739e4 * Te));
    float s = 1.0 / max(max(1.5 * c.r, c.g), c.b);
    if (K < 1000.0) s *= (K - 400.0) / 600.0;
    return c * s;
}
float klWrap(float a) { return a - TAU * floor((a + PI) / TAU); }
float klSpiral(float r) {
    float u = sqrt(max(r, 1e-6)), k3 = KN_A * 0.70710678;
    float c = sign(k3) * pow(abs(k3), 0.33333333);
    return (5.6568542 / c) * (0.5 * log(max(1e-9, (r - c * u + c * c) / max(1e-9, (u + c) * (u + c))))
            + 1.7320508 * (atan(2.0 * u - c, 1.7320508 * c) - 1.5707963));
}
vec3 kvCrossSlope(KRay R, float r) {
    float a = KN_A, Q = KN_Q, M = KN_M;
    float Del = r * r - 2.0 * M * r + a * a + Q * Q;
    float P = r * r + a * a - a * R.lam;
    float Rr = max(P * P - Del * (R.eta + (R.lam - a) * (R.lam - a)), 0.0);
    float rate = a * (2.0 * M * r - Q * Q - a * R.lam) / Del + R.lam;
    float dz = max(r * sqrt(max(R.eta, 0.0)), 1e-6);
    float cosA = dz / max(sqrt(Rr + dz * dz + r * r * rate * rate), 1e-6);
    return vec3(cosA, sqrt(Rr) / dz, rate / dz);
}
vec4 diskEmitKN(float r, float ph, float lam, int order, float t, vec3 slope, float jit) {
    float cosA = slope.x;
    float v = (log(r) - log(TAB_RIN)) / (log(TAB_ROUT) - log(TAB_RIN));
    vec4 T = texture(u_kntable, vec2(clamp(v, 0.0, 1.0), 0.5));
    float g = 1.0 / (T.y * (1.0 - T.x * lam));
    float F = max(T.z, 0.0);
    float Rin = DISK_RIN, Rout = DISK_ROUT;
    float et = t;
    float gthin = KL_THIN + max(0.0, (r - 3.0) * KL_HOPPER);
    float nl = max(0.0, 2.0 - 0.6 * gthin);
    float x = (r - Rin) / max(1e-6, Rout - Rin);
    float ap = max(1.0, (Rout - Rin) / 10.0);
    float er = (ap == 1.0) ? x : (-1.0 + sqrt(max(0.0, 1.0 + 4.0 * ap * ap * x - 4.0 * x * ap))) / (2.0 * ap - 2.0);
    float dens = klShape(er, 0.9, 1.5);
    float posTh = klWrap(-klSpiral(r) - ph);
    float posLog = klWrap(-2.0 * log(max(r, 1e-6)) - ph);
    float lm = 0.91 * log(1.0 + (0.06 / 0.91 * max(0.0, min(1000.0, r) - 10.0)));
    float cm = 80.0 * log(1.0 + (0.1 * 0.06 * max(0.0, r - 10.0)));
    float rk = 0.02 * pow(Rout, 0.7);
    float tk = 0.4 + 0.6 * clamp(gthin - 0.5, 0.0, 2.5) / 2.5;
    float PT = max(1e-6, gthin * dens * (tk + (1.0 - tk) * klSoftSat(klDiskNoise(vec3(1.5 * posLog, r + 0.25 / 3.0 * et, 0.0), -0.7 + nl, 1.3 + nl, 80.0))));
    float tex = 0.0, texA = 0.0;
    for (int k = 0; k < KL_NY; k++) {
        float zf = -1.0 + (2.0 * float(k) + 2.0 * jit) / float(KL_NY);
        float yf = abs(zf);
        float y = zf * PT;
        float slantK = cosA / max(cosA, KL_COS_MIN);
        float rs_ = max(r + y * slope.y * slantK, 0.3);
        float phs = ph + y * slope.z * slantK;
        float posLogS = klWrap(-2.0 * log(rs_) - phs);
        float n = 0.0;
        for (int kc = 0; kc <= KV_DIFF; kc++) {
            float tk = (KV_DIFF == 1) ? mod(et + float(kc) * 0.5 * KV_ROT_P, KV_ROT_P) : 0.0;
            float wk = (KV_DIFF == 1) ? 1.0 - abs(2.0 * tk / KV_ROT_P - 1.0) : 1.0;
#if DISK_LOOK == 4
            float phiRot = phs - T.x * tk;
            float vu = (VOL_ABS == 1) ? clamp((rs_ - VOL_RIN) / (VOL_ROUT - VOL_RIN), 0.0, 1.0)
                                      : mix(VOL_U0, VOL_U1, clamp((rs_ - Rin) / max(Rout - Rin, 1e-6), 0.0, 1.0));
            vec3 vuv = vec3(vu, fract(-phiRot / TAU), clamp(0.5 + 0.5 * (y / max(gthin, 1e-3)) / VOL_ZMAX, 0.0, 1.0));
            float nk = textureLod(u_diskvol, vuv, gVolLod).r * VOL_GAIN;
#else
            float posThS = klWrap(-klSpiral(rs_) - (phs - T.x * tk));
            float nk = klDiskNoise(vec3(0.1 * (rs_ + 0.25 / 3.0 * et), 0.1 * y, rk * posThS), nl + 2.0 - lm, nl + 4.0 - lm + KL_DETAIL, 80.0 - cm);
            if (posThS + PI < 0.1 * PI) {
                float w = (posThS + PI) / (0.1 * PI);
                nk = w * nk + (1.0 - w) * klDiskNoise(vec3(0.1 * (rs_ + 0.25 / 3.0 * et), 0.1 * y, rk * (posThS + TAU)), nl + 2.0 - lm, nl + 4.0 - lm + KL_DETAIL, 80.0 - cm);
            }
#endif
            n += wk * nk;
        }
#if DISK_LOOK != 4
        if (rs_ > max(0.15379 * Rout, 0.15379 * 64.0)) {
            float tr = rs_ * 4.65114e-6 - 0.1 / 3.0 * et;
            float sp = klDiskNoise(vec3(0.1 * (tr - 0.08 * Rout * posLogS), 0.1 * y, rk * posLogS), nl + 2.0 - lm, nl + 3.0 - lm, 80.0 - cm);
            if (posLogS + PI < 0.1 * PI) {
                float w = (posLogS + PI) / (0.1 * PI);
                sp = w * sp + (1.0 - w) * klDiskNoise(vec3(0.1 * (tr - 0.08 * Rout * (posLogS + TAU)), 0.1 * y, rk * (posLogS + TAU)), nl + 2.0 - lm, nl + 3.0 - lm, 80.0 - cm);
            }
            n *= mix(1.0, clamp(0.7 * sp * 1.5 - 0.5, 0.0, 3.0), 0.5 + 0.5 * max(-1.0, 1.0 - exp(-1.5 * 0.1 * (100.0 * rs_ / max(Rout, 64.0) - 20.0))));
        }
#endif
        float dy = 0.7 * (1.0 - yf);
        tex  += n * dy * (0.2 + 2.0 * sqrt(yf * yf + 0.001));
        texA += n * dy * dy;
    }
    float dcol = 2.0 * PT / float(KL_NY) / max(cosA, KL_COS_MIN);
    tex *= dcol; texA *= dcol;
    float Temit = KL_PEAKT * pow(F, 0.25 * KL_T_SLOPE);
    float shell = order >= 2 ? 1.0 : (order == 1 ? KL_PR_O1 : 0.0);
    float Tvis = Temit * pow(g, KL_RS_COL) * (1.0 + KL_PR_TEMP * shell);
    float bright = (0.05 * min(Rout / 1000.0, 1000.0 / Rout) + 0.55 / exp(5.0 * er) * mix(0.2 + 0.8 * KL_DIRY, 1.0, clamp(gthin - 0.8, 0.2, 1.0)))
                 * pow(Temit / KL_PEAKT, KL_BB_EXP);
    float ib = 1.0 - clamp(6.0 * (r - Rin) / (Rout - Rin), 0.0, 1.0); ib *= ib;
    float fade = clamp(1.3 * (Rout - r) / (Rout - Rin), 0.0, 1.0);
    vec3 e = vec3(tex) * dens * 1.4 * (1.0 + KL_PR_BOOST * shell)
           * bright * klKelvin(Tvis) * min(pow(g, KL_RS_INT), KL_SHIFTMAX) * fade * KL_DILUTE * (1.0 + 3.0 * ib) * KL_GAIN;
    float a = clamp(texA * dens * dens / 0.3 * 0.125 * KL_DARK * (1.0 + 4.0 * ib) * KL_OPAQ, 0.0, 1.0);
    return vec4(e, a);
}
// @lib kn_disk end
#define KV_SKY      0.35
#define SKY_G_EXP   4.0
#define SKY_G_CAP   400.0
#define SKY_G_TINT  0.35
#define KV_N        32
#define KV_RB       (DISK_ROUT * 1.1 + KL_THIN + KL_HOPPER * DISK_ROUT)
#define KV_T_NT     1
#define KV_SAT      0.5
#define KV_TAA      0.5
#define KV_SHELL_R  2.6
#define KV_INNERCLOUD 1

float kvHash(vec2 p, float seed) { return fract(sin(dot(p + fract(11.4514 * sin(seed)), vec2(12.9898, 78.233))) * 43758.5453); }

void kvComposite(inout vec4 acc, vec4 stepC) {
    float aR = 1.0, aG = 1.0 + KL_REDDEN * 2.0, aB = 1.0 + KL_REDDEN * 5.0;
    float A = acc.a;
    vec3 w = vec3(stepC.r * pow(1.0 - A, aR), stepC.g * pow(1.0 - A, aG), stepC.b * pow(1.0 - A, aB));
    float den = w.r + w.g + w.b;
    if (den > 1e-6) {
        float sum = (stepC.r + stepC.g + stepC.b) * pow(1.0 - A, aG);
        vec3 c = sum * w / den;
        vec3 share = c / max(c.r + c.g + c.b, 1e-9);
        acc.rgb += c * pow(3.0 * share, vec3(KV_SAT));
    }
    acc.a += stepC.a * (1.0 - A);
}

vec4 kvSample(float r, float rho, float z, float ph, float lam, float ds, float dirY, float shell, float t) {
    float Rin = DISK_RIN, Rout = DISK_ROUT, Thin = KL_THIN, Hopper = KL_HOPPER;
    float et = KL_TIME * t;
    float gthin = Thin + max(0.0, (rho - 3.0) * Hopper);
    float innerCloud = max(gthin, Thin) * max(0.0, 1.0 - 5.0 * pow((r - Rin) / min(Rout - Rin, 12.0), 2.0));
    if (!(abs(z) < max(gthin * 1.5, max(0.0, innerCloud)) && r < Rout && r > Rin)) return vec4(0.0);
    float nl = max(0.0, 2.0 - 0.6 * gthin);
    float x = (r - Rin) / max(1e-6, Rout - Rin);
    float ap = max(1.0, (Rout - Rin) / 10.0);
    float er = (ap == 1.0) ? x : (-1.0 + sqrt(max(0.0, 1.0 + 4.0 * ap * ap * x - 4.0 * x * ap))) / (2.0 * ap - 2.0);
    float dens0 = klShape(er, 0.9, 1.5);
    float posLog = klWrap(-2.0 * log(max(r, 1e-6)) - ph);
    float tk = 0.4 + 0.6 * clamp(gthin - 0.5, 0.0, 2.5) / 2.5;
    float PT = max(1e-6, gthin * dens0 * (tk + (1.0 - tk) * klSoftSat(klDiskNoise(vec3(1.5 * posLog, r + 0.25 / 3.0 * et, 0.0), -0.7 + nl, 1.3 + nl, 80.0))));
    if (!(abs(z) < PT || abs(z) < innerCloud)) return vec4(0.0);
    float v = (log(max(rho, TAB_RIN)) - log(TAB_RIN)) / (log(TAB_ROUT) - log(TAB_RIN));
    vec4 T = texture(u_kntable, vec2(clamp(v, 0.0, 1.0), 0.5));
    float g = 1.0 / max(1e-3, T.y * (1.0 - T.x * lam));
    float F = max(T.z, 0.0);
    float posTh = klWrap(-klSpiral(r) - ph);
    float lm = 0.91 * log(1.0 + (0.06 / 0.91 * max(0.0, min(1000.0, r) - 10.0)));
    float cm = 80.0 * log(1.0 + (0.1 * 0.06 * max(0.0, r - 10.0)));
    float rk = 0.02 * pow(Rout, 0.7);
#if KV_T_NT == 1
    float Temit = KL_PEAKT * pow(F, 0.25);
#else
    float Temit = pow(1.0360e20 * pow(1.0 / max(1e-6, r), 3.0) * max(1.0 - sqrt(Rin / max(1e-6, r)), 1e-6), 0.25);
#endif
    float Tvis = Temit * pow(g, KL_RS_COL);
    float bright = (0.05 * min(Rout / 1000.0, 1000.0 / Rout) + 0.55 / exp(5.0 * er) * mix(0.2 + 0.8 * dirY, 1.0, clamp(gthin - 0.8, 0.2, 1.0)))
                 * pow(Temit / KL_PEAKT, KL_BB_EXP);
    float dens = dens0;
    vec4 sc = vec4(0.0);
    if (abs(z) < PT) {
        float n = klDiskNoise(vec3(0.1 * (r + 0.25 / 3.0 * et), 0.1 * z, rk * posTh), nl + 2.0 - lm, nl + 4.0 - lm, 80.0 - cm);
        if (posTh + PI < 0.1 * PI) {
            float w = (posTh + PI) / (0.1 * PI);
            n = w * n + (1.0 - w) * klDiskNoise(vec3(0.1 * (r + 0.25 / 3.0 * et), 0.1 * z, rk * (posTh + TAU)), nl + 2.0 - lm, nl + 4.0 - lm, 80.0 - cm);
        }
        if (r > max(0.15379 * Rout, 0.15379 * 64.0)) {
            float tr = r * 4.65114e-6 - 0.1 / 3.0 * et;
            float sp = klDiskNoise(vec3(0.1 * (tr - 0.08 * Rout * posLog), 0.1 * z, rk * posLog), nl + 2.0 - lm, nl + 3.0 - lm, 80.0 - cm);
            if (posLog + PI < 0.1 * PI) {
                float w = (posLog + PI) / (0.1 * PI);
                sp = w * sp + (1.0 - w) * klDiskNoise(vec3(0.1 * (tr - 0.08 * Rout * (posLog + TAU)), 0.1 * z, rk * (posLog + TAU)), nl + 2.0 - lm, nl + 3.0 - lm, 80.0 - cm);
            }
            n *= mix(1.0, clamp(0.7 * sp * 1.5 - 0.5, 0.0, 3.0), 0.5 + 0.5 * max(-1.0, 1.0 - exp(-1.5 * 0.1 * (100.0 * r / max(Rout, 64.0) - 20.0))));
        }
        sc = vec4(n);
        dens *= 0.7 * max(0.0, 1.0 - abs(z) / PT);
        float yf = clamp(abs(z) / PT, 0.0, 1.0);
        sc.xyz *= dens * 1.4 * max(0.0, 0.2 + 2.0 * sqrt(yf * yf + 0.001));
        sc.a *= (dens * dens) / 0.3;
    }
    float sb = clamp(0.3 * shell - 0.1, 0.0, 1.0);
    sc.xyz *= 1.0 + KL_PR_BOOST * sb;
    Tvis *= 1.0 + KL_PR_TEMP * sb;
#if KV_INNERCLOUD == 1
    if (abs(z) < innerCloud) {
        float Om3 = T.x;
        float icp = Om3 * et;
        float dust = max(1.0 - pow(z / (gthin * max(1.0 - 5.0 * pow((r - Rin) / min(Rout - Rin, 12.0), 2.0), 0.0001)), 2.0), 0.0);
        if (dust > 0.0) {
            float ang = 1.5 * fract((1.5 * klWrap(-0.666666 * icp - ph) + icp) / TAU) * TAU;
            float dn = klDiskNoise(vec3(ang, r, z), 0.0, 6.0, 80.0);
            sc += 0.02 * vec4(vec3(dust * dn), 0.2 * dust * dn) * sqrt(max(0.0, 1.0001 - dirY * dirY));
        }
    }
#endif
    sc.xyz *= bright * klKelvin(Tvis) * min(pow(g, KL_RS_INT), KL_SHIFTMAX) * clamp(1.3 * (Rout - r) / (Rout - Rin), 0.0, 1.0);
    sc.a *= 0.125;
    float dil = mix(min(Rout, 25.0), Rout, smoothstep(6.0, max(0.05 * Rout, 12.0), r));
    vec4 dilF = max(mix(vec4(5.0 / (max(Thin, 0.2) + (Hopper * 0.5) * dil)), vec4(vec3(0.3 + 0.7 * 5.0 / (Thin + (Hopper * 0.5) * dil)), 1.0), 0.0),
                    mix(vec4(100.0 / dil), vec4(vec3(0.3 + 0.7 * 100.0 / dil), 1.0), exp(-pow(20.0 * r / dil, 2.0))));
    sc *= dilF;
    float ibf = mix(3.0, 2.0, clamp((Rout - 50.0) / 50.0, 0.0, 1.0));
    float ib = 1.0 - clamp(6.0 * (r - Rin) / (Rout - Rin), 0.0, 1.0); ib *= ib;
    sc.xyz *= mix(1.0, max(1.0, dirY / 0.2), clamp(0.3 - 0.6 * (PT / max(1e-6, dens) - 1.0), 0.0, 0.3))
            * (1.0 + 1.2 * max(0.0, min(1.0, 3.0 - 2.0 * Thin) * min(0.5, 1.0 - 5.0 * Hopper))) * (1.0 + ibf * ib) * KL_GAIN;
    sc.a *= KL_DARK * (1.0 + (1.0 + ibf) * ib) * KL_OPAQ;
    return sc * ds;
}

void kvMarch(KRay R, float r0, float th0, float ph0, float jit, inout vec4 acc) {
    if (R.rcase == 1) return;
    float RB = KV_RB;
    vec2 tf = knTauAtR(R, RB);
    float ta = 0.0;
    if (r0 > RB) { if (!(tf.x < 0.0)) return; ta = tf.x; }
    float tb = (tf.y < 0.0 && tf.y < ta) ? tf.y : -R.send * 0.999;
    if (!(tb < ta)) return;
    float phi = ph0, ra = r0, ca = cos(th0);
    if (ta < 0.0) { phi = ph0 + knDPhi(R, ta); ra = knR(R, ta); ca = clamp(knCosTh(R, ta), -1.0, 1.0); }
    float rate0 = knPhiRate(R, ra, ca);
    float sa = sqrt(max(1.0 - ca * ca, 0.0));
    vec3 prev = vec3(ra * sa * cos(phi), ra * sa * sin(phi), ra * ca);
    float rprev = ra, tq = ta, shell = 0.0, cprev = ca, phprev = phi, rhoprev = ra * sa;
    float hor = knHorizon() * 1.05;
    for (int i = 1; i <= KV_N; i++) {
        float t = mix(ta, tb, (float(i) - jit) / float(KV_N));
        float ri = knR(R, t);
        float ci = clamp(knCosTh(R, t), -1.0, 1.0);
        float rate1 = knPhiRate(R, ri, ci);
        phi += 0.5 * (rate0 + rate1) * (t - tq); rate0 = rate1; tq = t;
        float si = sqrt(max(1.0 - ci * ci, 0.0));
        float rho = ri * si, z = ri * ci;
        vec3 cur = vec3(rho * cos(phi), rho * sin(phi), z);
        float dth = kacos(ci) - kacos(cprev);
        float dph = klWrap(phi - phprev);
        float rbar = 0.5 * (ri + rprev), rhobar = 0.5 * (rho + rhoprev);
        float ds = max(sqrt((ri - rprev) * (ri - rprev) + rbar * rbar * dth * dth + rhobar * rhobar * dph * dph), 1e-5);
        float dirY = min(abs(cur.z - prev.z) / ds, 1.0);
        if (ri < KV_SHELL_R) {
            float drds = abs(ri - rprev) / ds;
            shell += ds / max(0.5 * (ri + rprev), 1e-3) / (1.0 + 1000.0 * drds * drds);
        }
        prev = cur; rprev = ri; cprev = ci; phprev = phi; rhoprev = rho;
        if (ri < hor) break;
        vec4 sc = kvSample(ri, rho, z, phi, R.lam, ds, dirY, shell, iTime);
        if (sc.a > 0.0 || dot(sc.rgb, vec3(1.0)) > 0.0) kvComposite(acc, sc);
        if (acc.a > 0.99) break;
    }
}
vec4 kvToneMap(vec4 Rz, float shift) {
    float S = Rz.r + Rz.g + Rz.b + 1e-6;
    float RF = 3.0 * Rz.r / S, GF = 3.0 * Rz.g / S, BF = 3.0 * Rz.b / S;
    float BloomMax = max(8.0, shift) + log(max(shift - 8.0 + 1.0, 1.0));
    vec4 M;
    M.r = min(-4.0 * log(1.0 - pow(clamp(Rz.r, 0.0, 0.999), 2.2)), BloomMax * RF);
    M.g = min(-4.0 * log(1.0 - pow(clamp(Rz.g, 0.0, 0.999), 2.2)), BloomMax * GF);
    M.b = min(-4.0 * log(1.0 - pow(clamp(Rz.b, 0.0, 0.999), 2.2)), BloomMax * BF);
    M.a = min(-4.0 * log(1.0 - pow(clamp(Rz.a, 0.0, 0.999), 2.2)), 4.0);
    return M;
}

const vec3 DISK_TILT = vec3(0.34, 1.0, 0.13);

void knPose(float t, out float r, out float th, out float ph, out vec3 fwd, out vec3 up) {
    vec3 nd = normalize(DISK_TILT);
    if (KN_POSE == 0) {
        r = 42.657458; th = 0.5 * PI - 0.087266; ph = -3.103562;
    } else if (KN_POSE == 2) {
        r = max(u_cam_pose.x, knHorizon() * 1.005); th = clamp(u_cam_pose.y, 0.02, PI - 0.02); ph = u_cam_pose.z;
    } else {
        float u = t / 60.0 * TAU;
        r  = mix(3.0, 42.657458, 0.5 + 0.5 * cos(u));
        th = 0.5 * PI - 1.45 * sin(0.5 * u);
        ph = -3.103562 + 0.8 * u;
    }
    fwd = vec3(0.0); up = nd;
}

uniform sampler2D u_nebula;
#define SKY_ALIGN   1
#define SKY_NEB_A   vec2(-167.0, -2.0)
#define SKY_NEB_B   vec2(-21.0, -22.0)
vec3 skyDirLL(vec2 ll) { float lo = radians(ll.x), la = radians(ll.y); return vec3(cos(la) * cos(lo), sin(la), cos(la) * sin(lo)); }
mat3 skyQ() { vec3 A = skyDirLL(SKY_NEB_A), B = skyDirLL(SKY_NEB_B); vec3 P = normalize(cross(A, B)); return mat3(A, cross(P, A), P); }
#if SKY_ALIGN == 1
#define SKY_Q skyQ()
#else
#define SKY_Q mat3(-0.3044324, 0.9028025, -0.3808417, 0.4184483, -0.1482536, -0.8665041, -0.8435236, -0.4137036, -0.3302147)
#endif
#define SKY64_GAIN      6.0
#define SKY64_SHARP     0.5
#define SKY64_MAXGRAD   0.026
#define SKY_LOD_OPEN    2.0
#define SKY_LOD_RING    0.5
#define SKY_MEAN_DISP   0.086
#define SKY_MEAN_OCT    2.0
#define SKY_STREAK_GAIN 2.0
#define SKY_STREAK_RATIO 8.0
#define SKY_STREAK_TAPS 5
#define SKY_STAR_GCUT   11.0
#define SKY_GAIN        3.20
#define SKY_CAPTURE     2.6
#define NEB_W           16383.0
#define NEB_GAIN        1.0
#define NEB_DUST        1.0
#define GRADE_CONTRAST  1.4
#define GRADE_SATURATION 1.2
#define GRADE_BLACK     -0.02
float wrapU(float u, float w) { return (0.5 + fract(u) * w) / (w + 1.0); }
vec3 skyGrade(vec3 c) {
    c = max(c, 0.0);
    c = 0.18 * pow(c / 0.18 + 1e-6, vec3(GRADE_CONTRAST));
    float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
    c = max(mix(vec3(l), c, GRADE_SATURATION), 0.0);
    return max(c + GRADE_BLACK, 0.0);
}
vec3 skyRead(vec3 d, float L) { return textureLod(u_skycube, d, L).rgb * SKY64_GAIN; }
vec3 skyTuned(vec3 dir, float b, vec3 dStraight, float disp, float lodIn, out float lodOut, out float meanW) {
    vec3 d = SKY_Q * dir;
    meanW = 0.0;
    float L = lodIn; float prox = 1.0 - smoothstep(SKY_CAPTURE * 1.05, SKY_CAPTURE * 3.0, b);
    vec3 gx = vec3(0.0), gy = vec3(0.0);
    if (lodIn < 0.0) {
        gx = dFdx(d) * SKY64_SHARP; gy = dFdy(d) * SKY64_SHARP;
        float ga = dot(gx, gx), gb = dot(gx, gy), gc = dot(gy, gy), gtr = 0.5 * (ga + gc);
        float gMajor = sqrt(gtr + sqrt(max(gtr * gtr - (ga * gc - gb * gb), 0.0)));
        if (gMajor > SKY64_MAXGRAD) { float k = SKY64_MAXGRAD / gMajor; gx *= k; gy *= k; gMajor = SKY64_MAXGRAD; }
        float texel = 1.5708 / 16384.0;
        float Lt = log2(max(gMajor / SKY64_SHARP, 1e-9) / texel);
        float Lmax = SKY_LOD_OPEN + SKY_LOD_RING * prox;
        L = clamp(Lt, 0.0, Lmax);
        meanW = clamp((Lt - Lmax) / SKY_MEAN_OCT, 0.0, 1.0);
    }
    lodOut = L;
    vec3 c;
    if (disp < 1e-3) {
        c = skyRead(d, L);
    } else {
        vec3 bend = dir - dStraight;
        vec3 acc = vec3(0.0), wsum = vec3(0.0);
        for (int k = 0; k < SPLIT_N; k++) {
            float tt = 1.0 - 2.0 * float(k) / float(SPLIT_N - 1);
            vec3 w = vec3(exp(-pow((tt - 0.75) / SPLIT_SIGMA, 2.0)), exp(-pow(tt / SPLIT_SIGMA, 2.0)), exp(-pow((tt + 0.75) / SPLIT_SIGMA, 2.0)));
            acc += w * skyRead(SKY_Q * normalize(dStraight + bend * (1.0 + tt * disp)), L);
            wsum += w;
        }
        c = acc / wsum;
    }
    if (lodIn < 0.0 && prox > 0.001) {
        float texel = 1.5708 / 16384.0;
        vec3 jx = gx / SKY64_SHARP, jy = gy / SKY64_SHARP;
        float a = dot(jx, jx), bb = dot(jx, jy), cc = dot(jy, jy);
        float tr = 0.5 * (a + cc), dt = sqrt(max(tr * tr - (a * cc - bb * bb), 0.0));
        float l1 = tr + dt;
        vec2 v1 = (abs(bb) > 1e-20) ? normalize(vec2(bb, l1 - a)) : ((a >= cc) ? vec2(1, 0) : vec2(0, 1));
        vec3 ax = jx * v1.x + jy * v1.y;
        float axl = length(ax);
        if (axl > 1e-12) {
            ax /= axl;
            float half_ = 0.5 * min(sqrt(l1), texel * exp2(L) * SKY_STREAK_RATIO);
            vec3 acc = vec3(0.0); float wt = 0.0;
            for (int i = -SKY_STREAK_TAPS; i <= SKY_STREAK_TAPS; i++) {
                float f = float(i) / float(SKY_STREAK_TAPS);
                float w = exp(-2.5 * f * f);
                acc += w * skyRead(normalize(d + ax * (f * half_)), L);
                wt += w;
            }
            c = mix(c, acc / wt * SKY_STREAK_GAIN, smoothstep(0.05, 0.9, prox));
        }
    }
    float pk = max(c.r, max(c.g, c.b)) / SKY64_GAIN;
    float thr = 0.5 * 0.13 * pow(10.0, 0.148 * (11.7 - SKY_STAR_GCUT));
    c *= smoothstep(thr * 0.5, thr * 1.5, pk);
    c *= SKY_GAIN;
    float lensStress = smoothstep(SKY_CAPTURE * 1.05, SKY_CAPTURE * 2.5, b);
    c = mix(vec3(dot(c, vec3(0.299, 0.587, 0.114))), c, clamp(lensStress, 0.35, 1.0));
    vec2 nuv = vec2(atan(d.z, d.x) / TAU + 0.5, 1.0 - acos(clamp(d.y, -1.0, 1.0)) / PI);
    vec4 neb = texture(u_nebula, vec2(wrapU(nuv.x, NEB_W), nuv.y));
    float ext = clamp(neb.a * NEB_DUST, 0.0, 1.0);
    return mix(skyGrade(c * (1.0 - ext) + neb.rgb * NEB_GAIN), vec3(SKY_MEAN_DISP), meanW);
}

vec4 kvRay(vec2 uv, float kvJit, float r, float th, float ph, vec3 nd, vec3 e1, vec3 e2, vec3 er, vec3 eth, vec3 eph,
           vec3 camR, vec3 camU, vec3 camF, float lodIn, out float lodOut, out int ncross) {
    ncross = 0; lodOut = lodIn;
    vec3 d = normalize(camR * uv.x + camU * uv.y + camF * FOCAL);
    vec3 n = -d;
    KRay R = knSetup(r, th, ph, vec3(dot(n, er), dot(n, eth), dot(n, eph)));
    vec3 col = vec3(0.0);
    vec3 dir = vec3(0.0);
    float Tr = 1.0;
    vec3 TrC = vec3(1.0);
#if DISK_ON == 1 && DISK_LOOK == 3
    vec4 kvAcc = vec4(0.0);
    kvMarch(R, r, th, ph, kvJit, kvAcc);
    col = kvAcc.rgb;
    Tr = 1.0 - kvAcc.a;
    TrC = pow(vec3(Tr), vec3(1.0, 1.0 + 2.0 * KL_REDDEN, 1.0 + 5.0 * KL_REDDEN));
#elif DISK_ON == 1
    for (int i = 0; i < DISK_ORDERS; i++) {
        float tc = knCrossTau(R, i);
        if (tc > 0.0) break;
        float rc = knR(R, tc);
        if (rc < DISK_RIN || rc > DISK_ROUT) continue;
        ncross = i + 1;
        float pc = ph + knDPhi(R, tc);
#if DISK_LOOK == 2
        vec4 dk = diskEmitKN(rc, pc, R.lam, i, u_diskClock, kvCrossSlope(R, rc), kvJit);
        col += pow(vec3(Tr), vec3(1.0, 1.0 + 2.0 * KL_REDDEN, 1.0 + 5.0 * KL_REDDEN)) * dk.rgb;
        Tr *= 1.0 - dk.a;
#else
        col += Tr * DISK_ALPHA * diskEmit(rc, pc, R.lam, iTime * DISK_TIME);
        Tr *= 1.0 - DISK_ALPHA;
#endif
        if (Tr < 1e-3) break;
    }
#if DISK_LOOK == 2
    TrC = pow(vec3(Tr), vec3(1.0, 1.0 + 2.0 * KL_REDDEN, 1.0 + 5.0 * KL_REDDEN));
#endif
#endif
    if (R.rcase != 1 && R.escapes && Tr > 1e-3) {
        float tau = -R.send;
        float c = clamp(knCosTh(R, tau), -1.0, 1.0), sn = sqrt(1.0 - c * c);
        float p = ph + knDPhi(R, tau);
        vec3 dirH = vec3(sn * cos(p), sn * sin(p), c);
        vec3 dH = vec3(dot(d, e1), dot(d, e2), dot(d, nd));
        vec3 relR = r * vec3(dot(er, e1), dot(er, e2), dot(er, nd));
        float tch = max(dot(-relR, dH), 0.0);
        float bImp = length(-relR - dH * tch);
#if DISK_LOOK >= 2
        float treble = clamp(max(u_presence, u_brilliance), 0.0, 1.0);
        float disp = SPLIT_GAIN * treble;
        float g4 = pow(R.gsky, SKY_G_EXP);
        float gb = g4 / (1.0 + g4 / SKY_G_CAP);
        vec3 tint = mix(vec3(1.0), vec3(0.75, 0.92, 1.3), clamp(SKY_G_TINT * log(max(R.gsky, 1.0)) / log(4.0), 0.0, 1.0));
        float mw;
        col += TrC * pow(skyTuned(dirH, bImp, dH, disp, lodIn, lodOut, mw), vec3(2.2)) * KV_SKY * gb * tint;
#else
        float mw;
        col += Tr * pow(skyTuned(dirH, bImp, dH, 0.0, lodIn, lodOut, mw), vec3(2.2));
#endif
    }
    return vec4(col, Tr);
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    float r, th, ph; vec3 fwd, up;
    knPose(iTime, r, th, ph, fwd, up);
    vec3 nd = normalize(DISK_TILT);
    vec3 e1 = normalize(cross(nd, vec3(0.0, 0.0, 1.0))), e2 = cross(nd, e1);
    vec3 er = sin(th) * (cos(ph) * e1 + sin(ph) * e2) + cos(th) * nd;
    vec3 eth = cos(th) * (cos(ph) * e1 + sin(ph) * e2) - sin(th) * nd;
    vec3 eph = -sin(ph) * e1 + cos(ph) * e2;
    vec3 camF = -er;
    vec3 camR = cross(camF, nd);
    camR = length(camR) > 1e-3 ? normalize(camR) : eph;
    vec3 camU = cross(camR, camF);
#if KN_POSE == 2
    {
        float cy = cos(u_kn_look.x), sy = sin(u_kn_look.x);
        vec3 F2 = cy * camF + sy * camR, R2 = -sy * camF + cy * camR;
        camF = F2; camR = R2;
        float cp = cos(u_kn_look.y), sp = sin(u_kn_look.y);
        vec3 F3 = cp * camF + sp * camU, U3 = -sp * camF + cp * camU;
        camF = F3; camU = U3;
    }
    {
        float cr = cos(u_cam_pose.w), sr = sin(u_cam_pose.w);
        vec3 R2 = cr * camR + sr * camU, U2 = -sr * camR + cr * camU;
        camR = R2; camU = U2;
    }
#endif
#if DISK_LOOK >= 2
    float kvJit = kvHash(fragCoord / iResolution.xy, fract(iTime + 0.5));
    vec2 jitPx = vec2(kvHash(fragCoord / iResolution.xy, fract(iTime * 1.0 + 0.5)), kvHash(fragCoord / iResolution.xy, fract(iTime * 1.0))) - 0.5;
    vec2 uv = (2.0 * (fragCoord + 0.5 * jitPx) - iResolution.xy) / iResolution.y;
#else
    float kvJit = 0.5; vec2 jitPx = vec2(0.0);
    vec2 uv = (2.0 * fragCoord - iResolution.xy) / iResolution.y;
#endif
    float lod0 = -1.0; int ncross = 0; int nss = 0; vec4 acc = vec4(0.0);
    for (int si = 0; si < KV_SS * KV_SS; si++) {
        vec2 off = (si == 0) ? vec2(0.0) : (vec2(float(si % KV_SS), float(si / KV_SS)) + 0.5) / float(KV_SS) - 0.5;
        vec2 uvs = (2.0 * (fragCoord + off + 0.5 * jitPx) - iResolution.xy) / iResolution.y;
        float lodd; int nc;
        acc += kvRay(uvs, kvJit, r, th, ph, nd, e1, e2, er, eth, eph, camR, camU, camF, lod0, lodd, nc); nss++;
        if (si == 0) { lod0 = lodd; ncross = nc; if (ncross < KV_SS_MIN) break; }
    }
    vec4 cr = acc / float(nss);
    vec3 col = cr.rgb; float Tr = cr.a;
#if KN_DBG != 0
#error "KN_DBG modes predate the supersampled kvRay routine: use git show 2c4c946:shaders/kn_analytic.mp/buffer_a.glsl"
#elif DISK_LOOK >= 2
    vec4 F = kvToneMap(vec4(col, 1.0 - Tr), 1.0);
    vec4 Pv = (iFrame > 0) ? texelFetch(iChannel3, ivec2(fragCoord.xy), 0) : F;
    if (any(isnan(Pv)) || any(isinf(Pv))) Pv = F;
    fragColor = KV_TAA * F + (1.0 - KV_TAA) * Pv;
#else
    col = col / (1.0 + col);
    fragColor = vec4(pow(col, vec3(1.0 / 2.2)), 1.0);
#endif
}
