# 3D Vector Kerr Ergosphere Superradiance

[![CI](https://github.com/ZacharySharp/kerr-superradiance-3d/actions/workflows/ci.yml/badge.svg)](https://github.com/ZacharySharp/kerr-superradiance-3d/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Zenodo DOI (Pending Release)](https://img.shields.io/badge/Zenodo-DOI%20pending%20v1.0.0%20release-lightgrey.svg)](CITATION.cff)

**Exact 3D Vector Spherical Harmonic Floquet-Mie Theory, Strictly Hamiltonian 3D Stiffness-ADE FDTD, and Equatorial Whispering-Gallery Mode (WGM) Stability Limits for Non-Magnetic Analogue Kerr Ergospheres.**

<p align="center">
  <img src="docs/figures/kerr_3d_cycles_hero.png" alt="Blender 5.3 Cycles render of the 96^3 m=+1 3D FDTD superradiant rebound wave around a 6-shell cutaway Kerr ergosphere" width="90%">
</p>
<p align="center">
  <em>Blender 5.3 Cycles GPU render (OpenVDB + AgX) directly from the saved <code>96³</code> 3D Stiffness-ADE FDTD <code>m = +1</code> superradiant rebound snapshot at <code>t = 65.67 T₀</code> (<code>w35_unif_TE</code>, 95° cutaway across the 6 concentric dielectric/modulated shells, showing co-polarized cyan/gold <code>TE</code> spiral arms and cross-polarized magenta <code>(l=2, m=-1, TM)</code> quadrupole idler lobes).</em>
</p>

---

> ### Transparency, Methodology & Scope Notice
>
> **Development Disclosure:** This repository was created through an AI-assisted computational research workflow (**Google Antigravity / Gemini Neon**) steered, constrained, and reviewed by an independent researcher (**Zachary Sharp**). All governing equations, boundary conditions, conservation laws, and FDTD implementations are open-source and self-contained here; **adversarial audits of the mathematics, discrete operators, Nyquist stability contours, and time-domain cross-checks are explicitly invited.**
>
> **Key Physical & Numerical Caveats (Read Before Interpreting Gains):**
> 1. **Theoretical / RF-Analogue Regime (Not Optical Bulk Crystals):** All models assume strictly non-magnetic ($\mu = 1$), azimuthally traveling Hamiltonian Lorentzian stiffness modulation $|\delta\omega_{\mathrm{res}}^2|/\omega_{\mathrm{res},0}^2 \le 0.25$ at pump frequency $\Omega = 1.80\,\omega_0$. While directly analogous to RF/microwave time-varying varactor networks or acoustic/polaritonic meta-atoms, such deep dispersive modulation is **not** physically realizable in bulk optical crystals at $\sim 350\text{ THz}$.
> 2. **Finite-Mesh Gap Between `113³` 3D FDTD and Continuum Floquet-Mie:** For the narrowband (`Q ~ 83`) 6-shell `w35_unif_TE` sphere, `113³` (`dx = 0.036 lam0`) 3D Yee FDTD measures CW fundamental gain `G_+1 = +0.82 dB` (`R_tot+ = 2.43`, `XPol = 21.70%`), leaving an honest **`~1.5 dB` discretization gap** below the continuum Floquet-Mie solution (`+2.34 dB`, `R_tot+ = 3.52`). Across `75³ -> 81³ -> 113³`, `R_tot+`, `P_idler`, `TE <-> TM` quadrupole power, and counter-rotating `A_-1` converge monotonically toward Floquet, with nominal-vs-`1.5x` `G_+1` agreement of `3.44%`.
> 3. **Polar Profile Smoothness (`uniform` vs. `sin² θ`):** The headline `+2.34 dB` sphere (`w35_unif_TE`) uses a piecewise-uniform polar profile ($g(\theta)=1$, which has a $C^0$ $\cos(2\phi)$ azimuthal pinch at the poles $\theta = 0, \pi$). Requiring a $C^\infty$-smooth everywhere profile ($g(\theta) = \sin^2\theta$, `w35_sin2_TE`) yields `+1.47 dB` Floquet gain (`R_tot+ = 2.75`, `0/28` all-$m$ Nyquist unstable).

---

## Executive Dashboard

![Phase 15 3D Vector Kerr Superradiance Dashboard](docs/figures/phase15_kerr_3d_dashboard.png)

*(a) 2D vs. 3D superradiant gain and the Equatorial WGM polar-profile hierarchy; (b) 3D vector `TE <-> TM` multipole spectrum showing `47.1–48.9 dB` Reststrahlen upper-sideband rejection; (c) monotonic `75³ -> 81³ -> 113³` 3D FDTD mesh convergence toward continuum Floquet-Mie; (d) `100`-period zero-input 3D FDTD stability across `16/16` WGM-safe runs vs. naive `m0 >= 5` WGM lasing vs. the $\omega_{\mathrm{res}} < \Omega$ causal cliff; (e–f) real-space `113³` chiral vector vortex pulse ledger (`1.2831` vs. `0.5044` = `2.54x` contrast).*

---

## Verified 2D-vs-3D Scorecard

All results enforce **$\mu \equiv 1$**, **Hamiltonian Lorentzian stiffness modulation** ($\omega_{\mathrm{res}}^2(r,\theta,\phi,t) = \omega_{\mathrm{res},0}^2 - \delta\omega_{\mathrm{res}}^2(r)\,g(\theta)\cos(2\phi - \Omega t)$ with $|\delta\omega_{\mathrm{res}}^2|/\omega_{\mathrm{res},0}^2 \le 0.25$, $\gamma_L/\omega_{\mathrm{res},0} \ge 0.02$, $\Omega = 1.80\,\omega_0$), and full stability gating across **every azimuthal sector $m_0 \in \{0,1,\dots,6\}$**.

| Regime / Solver | Design (`w_res`, Profile) | `G_+1` (dB) | `R_tot+` (Total Out) | `A_-1` (%) | Chiral Iso (dB) | `TE <-> TM` XPol (%) | Upper SB Suppr. (dB) | Energy Balance / Conservation | All-$m$ Stability |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **Phase 12C 2D Floquet** (`TM_z`, $R=1.50\,\lambda_0$) | `stiff_w35` (`3.5 w0`, 2D) | **+4.36** | 5.41 | 95.21% | +17.55 | 0.0% (scalar) | — | MR `7.92e-13` | `AUTO(26) = 0`, 360p damped |
| **Phase 12C 2D FDTD** (`dx=0.015`, `TM_z`) | `stiff_w35` / `stiff_w20` | **+4.33 / +4.26** | — | 92.7% / 94.7% | — | 0.0% (scalar) | — | `bal = 0.026% / 0.019%` | `360p` `gamma = -0.013` |
| **Naive `#644` 3D (UNSTABLE)** (`m0=0..1` only!) | `w20_sin2_naive` (`2.0 w0`) | +3.75 *(lasing)* | 4.30 | 90.18% | +16.41 | 21.75% | 54.1 | MR `1.56e-12` | **FAILS**: `m0=5,6` WGM `+0.135/+0.177` |
| **Phase 15 3D Floquet** (`(l=1,TE)`, $R=1.162$) | **`w35_unif_TE`** (`3.5 w0`, `uniform`) | **+2.34** | **3.52** | **81.49%** | **+12.79** | **18.96%** | 29.28 | MR `1.21e-12` | **PASS `0/28` Nyq, `8/8` 100p FDTD** |
| **Phase 15 3D Floquet** (`(l=1,TE)`, $R=1.154$) | `w35_sin2_TE` (`3.5 w0`, `sin² θ`) | **+1.47** | 2.75 | 75.96% | +10.59 | 17.21% | 19.13 | MR `1.72e-12` | **PASS `0/28` Nyq, `4/4` 100p FDTD** |
| **Phase 15 3D Floquet** (`(l=1,TE)`, $R=1.176$) | `w20_unif_TE` (`2.0 w0`, Reststrahlen) | -0.89 | **1.54** | 81.64% | +9.25 | 15.71% | **47.10** | MR `6.09e-13` | **PASS `0/28` Nyq, `4/4` 100p FDTD** |
| **Phase 15 `113³` 3D FDTD CW** (`dx=0.036`) | **`w35_unif_TE`** (`uniform`) | **+0.82** | **2.43** | 70.49% | +9.15 | **21.70%** | 15.86 | `121³` `bal_mid = 0.126%` | `1.5x` `|dG_+1| = 3.44%` |
| **Phase 15 `85³` 3D FDTD CW** (`dx=0.050`) | `w20_unif_TE` (`2.0 w0`, Reststrahlen) | -0.48 | **1.32** | 56.76% | +4.85 | 18.61% | **48.87** | — | Monotonic convergence |
| **Phase 15 `113³` 3D Vortex Pulse** (`108 T_0`) | **`w35_unif_TE`** (`m=+1` vs `m=-1`) | — | **`E_out/E_in = 1.2831`** vs **`0.5044`** | — | **+4.05 dB (`2.54x`)** | **15.20%** vs 1.82% | — | **`bal_mid = 0.0027%`** (`2.68e-5`) | `E_pump/E_in = +1.410` vs `+0.087` |

---

## Core Physics Discoveries

### 1. The Equatorial WGM Angular-Overlap Theorem (`3D` vs. `2D`)
In 2D ($z$-invariant cylinder), helical stability sectors wrap modulo $p$. In a 3D spinning sphere ($\cos(2\phi - \Omega t)$), **every azimuthal sector $m_0 \in \{0, 1, 2, \dots, m_{\mathrm{WGM}}\}$ is an independent stability channel**. High-angular-momentum equatorial whispering-gallery modes ($\ell = |m| \ge 5$) hug the equator ($\theta = \pi/2$), giving them an inherent angular-overlap advantage over the target $(l=1, \mathrm{TE})$ dipole ($|\mathbf{X}_{1,\pm 1}|^2 \propto 1 + \cos^2\theta$):

$$\langle \sin^2\theta \rangle_{\mathrm{WGM}} \approx 0.94 \quad\text{vs.}\quad \langle \sin^2\theta \rangle_{(1,\mathrm{TE})} = 0.60 \;\; (\mathbf{1.57\times\text{ WGM bias}}), \qquad \langle \sin^4\theta \rangle_{\mathrm{WGM}} \approx 0.89 \quad\text{vs.}\quad 0.43 \;\; (\mathbf{2.07\times\text{ bias}}).$$

- An initial `2.0 w0` `sin² θ` candidate (`#644`, `G_+1 = +3.75 dB`) passed $m_0 \in \{0, +1\}$ Nyquist checks (`0/8` unstable) yet harbored supercritical equatorial WGM lasing **`(l=7, m=+7, TE) <-> (l=5, m=+5, TE)`**, caught independently by `100`-period zero-input 3D FDTD (`gamma = +0.1354 / +0.1768`) and full-$m$ Nyquist (`m0 = 5, 6` LHP poles at `(0.9871 - 0.0235i) w0` and `(0.9881 - 0.0292i) w0`).
- Once outer Bragg shell damping suppresses all $m_0 \ge 2$ WGMs (`nyq_unstable = 0/28` for $m_0 = 0\dots 6$), the hierarchy flips cleanly to **`uniform` (`+2.34 dB`) > `sin² θ` (`+1.47 dB`) > `sin⁴ θ` (`equatorial_belt`)**, imposing an honest **`-2.02 dB` 3D WGM-safe penalty** relative to 2D (`+4.36 dB`).
- Shifting $\omega_{\mathrm{res},0} < \Omega = 1.80\,\omega_0$ triggers the true **3D causal speed-limit cliff** in both Floquet (`nyq_unstable = 2`) and 3D FDTD (`w35_unif_TE @ 1.25 w0`: `gamma = +0.0363`, oscillating at exact parametric subharmonic $\omega = 0.901\,\omega_0 \approx \Omega/2$).

### 2. Intrinsic 3D Vector `TE <-> TM` Depolarization & Parity Selection
- Azimuthal $p=2$ modulation preserves exact equatorial reflection parity ($z \to -z$): `parity = -1` couples $(l=1, m=+1, \mathrm{TE})$ at $+\omega_0$ to $(l=1, m=-1, \mathrm{TE})$ **and** the cross-polarized electric-quadrupole idler **`(l=2, m=-1, TM)`** at $-\omega_{\mathrm{idler}} = -0.80\,\omega_0$.
- Cross-polarized `TM` radiation accounts for **`18.96%`** of total radiated power in `w35_unif_TE` Floquet (`P = 0.625` in `(l=2, m=-1, TM)`), **`21.70%`** in `113³` 3D FDTD CW, and **`15.20%`** in the real-space `m = +1` vortex pulse (`1.82%` for `m = -1`).
- Injecting `(l=1, TM)` (`parity = +1`) on the exact same `w35_unif_TE` sphere drops `G_+1` by **`-3.78 dB`** (`-1.43 dB` vs. `+2.34 dB`) due to `TM` radial depolarization inside the spherical core.

### 3. Reststrahlen Upper-Sideband Suppression & Phase 12C Constitutive Self-Audit
- Earlier Phase 12B work modulated the oscillator strength $\omega_p^2(t)$ on the RHS, producing an apparent `+6.21 dB` gain spike at $2.0\,\omega_0$. In Phase 12C, switching to **exact Hamiltonian varactor-stiffness modulation** ($\omega_{\mathrm{res}}^2(t)$) caused that RHS peak to collapse **`-24.73 dB` to `-18.52 dB`**, proving it was a non-Hamiltonian Reststrahlen plasmon artifact.
- Re-optimizing inside the exact Hermitian stiffness PDE restores genuine causal Reststrahlen superradiance with massive $+2.8\,\omega_0$ upper-sideband rejection: `+4.16 dB` (`A_-1 = 94.51%`) in 2D and **`R_tot+ = 1.54` (`+54%` net power extraction, `UpSup = 47.10 dB` Floquet / `48.87 dB` 3D FDTD)** in WGM-safe 3D.

---

## Repository Structure & Quickstart

```text
kerr-superradiance-3d/
├── pyproject.toml                   # Package metadata & pytest configuration
├── CITATION.cff                     # Machine-readable software citation (CFF 1.2.0)
├── README.md / REPRODUCE.md         # Findings, caveats, and exact reproduction workflows
├── src/
│   ├── units.py                     # Normalized Maxwell units (c = eps0 = mu0 = 1)
│   ├── fdtd3d/                      # 3D Yee grid, CPML, solver, TFSF & StiffnessADE3D
│   └── exotic/                      # black_hole_math, 2D & 3D Floquet-Mie + FDTD harnesses
├── tests/                           # Deterministic verification suite (zero skipped/xfail)
├── experiments/
│   ├── phase12c_2d_baseline/        # 2D Hamiltonian stiffness baseline & RHS forensics
│   └── phase15_kerr_3d/             # 3D VSH Floquet-Mie, opt, FDTD audit & Blender script
└── docs/figures/                    # Publication dashboard & Blender 5.3 Cycles render
```

### Installation & Fast Verification (`< 60 s`)

```bash
git clone https://github.com/ZacharySharp/kerr-superradiance-3d.git
cd kerr-superradiance-3d
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v
```

### Heavy Release Assets (GitHub Releases `v1.0.0`)

Large binary datasets (`> 100 MB` combined: `vortex_3d_frames.npz`, `hero_rebound_snapshot_3d.npz`, `kerr_3d_chiral_vortex.gif`, `kerr_3d_slowmo_10x.mp4`, and `kerr_3d_hero.blend`) are excluded from Git tracking and hosted as attached assets under **GitHub Release `v1.0.0`** (`https://github.com/ZacharySharp/kerr-superradiance-3d/releases/tag/v1.0.0`). See [`REPRODUCE.md`](REPRODUCE.md) for instructions to regenerate every dataset and render from scratch.

---

## Citation

If you build on this code, solver derivations, or benchmark designs, please cite [`CITATION.cff`](CITATION.cff):

```bibtex
@software{sharp2026kerr3d,
  author       = {Sharp, Zachary},
  title        = {3D Vector Kerr Ergosphere Superradiance: Exact Floquet-Mie Theory, Hamiltonian Stiffness-ADE FDTD & Equatorial WGM Stability Limits},
  year         = {2026},
  version      = {1.0.0},
  url          = {https://github.com/ZacharySharp/kerr-superradiance-3d},
  license      = {MIT}
}
```
