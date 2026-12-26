# Reproducing Every Number & Figure

All core physics solvers (`src/exotic/kerr_floquet_2d.py`, `src/exotic/kerr_fdtd_2d.py`, `src/exotic/kerr_floquet_3d.py`, `src/exotic/kerr_fdtd_3d.py`, `src/fdtd3d/stiffness_ade.py`) depend strictly on NumPy, SciPy, Matplotlib, Pillow, and PyYAML (no external EM solvers).

Set single-threaded BLAS for deterministic numerics and clean multicore workers:
- **Linux / macOS:** `export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`
- **Windows PowerShell:** `$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'`

---

## Reproduction Runtime Summary

| Step | Command | Expected Runtime | What It Verifies / Produces |
| :--- | :--- | :---: | :--- |
| **1. Full Pytest Verification Gate** | `pytest -v` | **`< 60 s`** | All unit, Mie, 2D & 3D Manley-Rowe conservation, closed-box Stiffness-ADE energy (`< 1e-10` `float64`, `< 0.25%` `float32`), Nyquist, `.npz` round-trip, and `CITATION.cff` hygiene checks (`0` skipped). |
| **2. 3D Floquet-Mie Analytical Gates** | `python experiments/phase15_kerr_3d/run_task1_floquet_3d_gates.py` | **~60–75 s** | Zero-mod Mie (`< 1e-14`), 24-case lossless 3D Manley-Rowe (`< 1e-10`), `kappa`-invariance (`~2e-14`), $L_{\max}$ convergence, and `m0` Nyquist poles -> `task1_floquet_3d_gates.json`. |
| **3. Phase 12C 2D Hamiltonian Baseline** | `python experiments/phase12c_2d_baseline/run_task1_rhs_forensics.py` and `run_task3_stiffness_opt.py` + `run_task3_stiffness_fdtd.py` | **~1–7 min** | Proves RHS $\omega_p^2(t)$ `2.0 w0` artifact (`-24.73 dB` collapse), exports 2D stiffness designs (`+4.36 / +4.16 dB`), and runs `dx=0.015` 2D Stiffness-ADE FDTD (`< 0.03%` energy balance). |
| **4. 3D WGM-Safe Ergosphere Design** | `python experiments/phase15_kerr_3d/run_task2_3d_ergosphere_opt.py` | **~6–10 min** | Runs `3.5 w0` & `2.0 w0` evaluations, full-$m$ (`m0=0..6`) 3D Nyquist stability, `100p` 3D FDTD stability, `#644` WGM-lasing case study, and `1.5/1.25 w0` causal cliff -> `.npz` + `task2_3d_opt.json`. |
| **5. Full 3D FDTD `1.5x` & Vortex Audit** | `python experiments/phase15_kerr_3d/run_task3_3d_fdtd_audit.py` | **~12–18 min** | Sequential `75³ -> 81³ -> 113³` (`1.5x`) CW cross-check (`3.44%` delta), `121³` closed-box `bal_mid = 0.126%`, `16/16` `100p` stability, causal cliff, and `113³` chiral vortex pulse (`1.283` vs `0.504`) -> `task3_3d_fdtd_audit.json` + `vortex_3d_frames.npz`. |
| **6. Blender 5.3 Cycles Hero Render** | `blender --background --python experiments/phase15_kerr_3d/render_blender_hero.py` | **~55 s** (GPU) / **~5 min** (CPU) | Builds 6 watertight beveled `95°` cutaway glass/helical shells, imports `hero_rebound_snapshot_3d.npz` (`96³`), and renders `1920x1080` Cycles OpenVDB/AgX hero image + `kerr_3d_hero.blend`. |

---

## Step-by-Step Instructions

### Step 1 — Clean Environment & Fast Gate Verification

```bash
python -m venv .venv
source .venv/bin/activate   # or .venv\Scripts\Activate.ps1 on Windows
pip install -e ".[dev]"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v
```

Confirm all tests pass with **0 failed, 0 skipped, 0 xfailed**.

### Step 2 — Re-Run Continuum 3D Floquet-Mie & 2D Baseline Scripts

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python experiments/phase15_kerr_3d/run_task1_floquet_3d_gates.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python experiments/phase12c_2d_baseline/run_task1_rhs_forensics.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python experiments/phase12c_2d_baseline/run_task3_stiffness_opt.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python experiments/phase12c_2d_baseline/run_task3_stiffness_fdtd.py
```

### Step 3 — Re-Run Full-`m` 3D Optimization & `113³` 3D Vector FDTD Audit

> **Memory Note:** `run_task3_3d_fdtd_audit.py` runs the `113³` and `121³` 3D FDTD simulations **sequentially** in `float32` (fields) + `float64` (energy accumulators) to keep peak RAM under `~250 MB`.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python experiments/phase15_kerr_3d/run_task2_3d_ergosphere_opt.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python experiments/phase15_kerr_3d/run_task3_3d_fdtd_audit.py
```

### Step 4 — Optional Blender 5.3 Cycles Hero Render

Requires Blender 5.3+ (tested on `5.3.0` with `CYCLES` `HIP` GPU and native `openvdb`; automatically falls back to CPU + translucent multi-shell isosurfaces if `HIP` or `openvdb` is unavailable). Place `hero_rebound_snapshot_3d.npz` from GitHub Releases `v1.0.0` into `experiments/phase15_kerr_3d/` or `release_assets/`:

```bash
export BLENDER_EXE=/path/to/blender   # or ensure `blender` is on PATH
blender --background --python experiments/phase15_kerr_3d/render_blender_hero.py
```
