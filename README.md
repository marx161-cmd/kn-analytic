# kn-analytic — closed-form Kerr-Newman light paths in GLSL

Exact null geodesics around a charged, spinning black hole, **per pixel, at any camera pose, with no ray
marching and no bake**: every point along a light ray is a formula in Mino time. A GLSL (fp32) translation of
Gralla & Lupsasca's closed-form solution for Kerr, carried over to Kerr-Newman, validated against a float64
reference and an ODE solver.

- `glsl/kn_geodesic.glsl` — the library (drop-in, GLSL 3.30). API notes at the top of the file.
- `reference/` — the float64 NumPy reference (`kn_analytic.py`), an independent RK4 integrator
  (`kerr_bake.py`) and the checks below.
- `demo/kn-analytic.mp` — a free-camera black hole (thin disk, Gaia sky) for the
  [audio-reactive-shaders](https://github.com/marx161-cmd/audio-reactive-shaders) renderer.

## The math in one paragraph

Gralla & Lupsasca (2020) solve Kerr null geodesics in closed form: r(τ) by the four radial-root cases,
θ(τ) for ordinary and vortical motion, φ(τ) through elliptic integrals of the third kind. For Kerr-Newman,
Δ = r² − 2Mr + a² + Q², which only changes the radial quartic's constant term
(C = −a²η − Q²ζ, ζ = η + (λ − a)²) and the horizons; the radial φ integrand becomes a(2Mr − Q² − aλ)/Δ, and
the θ motion is unchanged. Two places where the paper's printed formulas did not check out numerically were
re-derived: f₂ in S₁ (B95) and the case-4 I± integrals (B114/B116, by partial fractions in ψ = am X).
Radial case 1 (camera inside the photon shell, close to the horizon) uses the Byrd & Friedman 254
substitution.

## fp32 on the GPU

What it took to get float32 to sub-pixel accuracy, each step measured:
stable polar quadratic (u₊u₋ = −η/a²); Newton polish of the resolvent root and the real radial roots;
`katan2` with one Newton step (Mesa's asin/acos are only ~2e-4 accurate); Jacobi functions by argument
reduction + fixed 6-step Landen, dn from the accurate amplitude; Carlson R_F / R_J with R_J's principal value
by the Numerical Recipes transformation; R_C in closed form with a series near x = y; fixed loop counts
everywhere. Two exact rewrites (checked to 1e-9) handle near-pole rays (λ → 0) and a radial root on the
horizon. Paths sampled at even Mino steps use the Jacobi addition theorem (DLMF 22.8) — about 5x cheaper per
sample, exact re-anchor every 8 steps.

## Validation (run 2026-12-11 on an RX 9060 XT; a* = 0.997, Q* = 0.07)

| check | result |
|---|---|
| `check_self.py` — closed forms satisfy r′² = R(r), cos θ′² = Θ, no solver | residual median ~2e-12, p99.9 ≤ 1e-9 |
| `check_phi_all.py` — closed-form φ vs Gauss-Legendre quadrature, all radial/polar cases | median 1e-11 … 1e-15 rad |
| `unit_gl.py` — GPU R_J, F, Π, sn, dn, am vs SciPy | relative error median ≤ 2e-6, no NaN |
| `check_gl.py` — GPU fp32 vs float64, 363,609 rays at the home pose (42.7 Rs) | 0 capture mismatches, **0 pixels off by more than 1 px** |
| `check_far_gl.py` — the same at 42.7 / 89 / 180 / 316 Rs | 0 capture mismatches, exit direction p99 1e-4° (1 px = 0.04°) |
| `check_case1_gl.py` — cameras inside the photon shell vs a DOP853 ODE | case 1 worst r error 5.7e-5 Rs. The same run re-checks cases 2-4 from these very close cameras (just outside the horizon to 2.6 Rs) and flags 38 of 600 rays with large differences — **open**, not yet settled whether the closed form or the ODE is at fault there. |

Optional, against the original 3 GB path bake (`textures/kerr_v7/kn/paths32.npy` in the
[HF dataset](https://huggingface.co/datasets/marx161-cmd/audio-reactive-shaders-data); set `KN_PATHS32`):
`check_bake.py`, `check_ode.py`, `check_phi.py`. Earlier result: 0 capture mismatches, sky direction median
0.0003°, and vs the ODE the gap shrinks as the ODE tolerance tightens (the ODE is the error source).

Run: `pip install numpy scipy moderngl`, then `python3 reference/<check>.py` (GPU checks use EGL;
`KN_EGL_DEVICE` picks the GPU).

## Running the demo

1. Clone [audio-reactive-shaders](https://github.com/marx161-cmd/audio-reactive-shaders) and set up its renderer.
2. Copy `demo/kn-analytic.mp` into its `shaders/`.
3. `python3 fetch_demo_data.py /path/to/audio-reactive-shaders` (~3.2 GB: Gaia star cube, nebula map, disk table).

Camera: by default an automatic director flies it to the music (scripted flights in `flights.json`, anchored
on drops and section changes). Manual: Xbox-style pad (right stick orbit, left stick / triggers dolly, D-pad free look) or a `pose.txt` next to
the shader (`r elevation_deg azimuth_deg [yaw pitch]`).

## References & credits

- S. E. Gralla, A. Lupsasca, *Null geodesics of the Kerr exterior*, Phys. Rev. D 101, 044032 (2020),
  [arXiv:1910.12881](https://arxiv.org/abs/1910.12881) — the closed-form solution this translates.
- B. C. Carlson, *Numerical computation of real or complex elliptic integrals*, Numer. Algorithms 10 (1995) —
  R_F, R_J, R_C.
- P. F. Byrd, M. D. Friedman, *Handbook of Elliptic Integrals for Engineers and Scientists* — substitution 254.
- NIST DLMF §22.8 — Jacobi addition theorems.
- Demo sky: ESA/Gaia/DPAC, Gaia DR3 (CC BY-SA 3.0 IGO); Milky Way ESO/S. Brunier eso0932a (CC BY 4.0) and
  ESA nebulae (CC BY 4.0), edited — see the dataset card.

Licence: GPL-3.0-or-later (`LICENSE`). Proof of concept, not maintained.
