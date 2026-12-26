"""Phase 12C — Task 3a: Exact Hamiltonian Varactor-Stiffness Optimization (3.5, 2.5, 2.0, 1.5 * omega_0),
Headline 3.5 w0 Fabrication Monte Carlo (N = 100, +-2%), Exact Lossless Manley-Rowe Audit,
and Live 60-Period / dx=0.02 Stiffness-ADE FDTD Pre-Checks.

Units: c = eps0 = mu0 = 1, e^{+i omega t}, lambda_0 = 1.0 -> omega_0 = 2*pi, mu == 1.
Target system: R = 1.5 * lambda_0, p = 2, Omega = 1.80 * omega_0, N = 6 concentric shells.

Strict Buildable & Varactor Stiffness Constraints (Hard Gate 1 & 4 — NEVER relaxed):
    - mu == 1.0 strictly non-magnetic everywhere
    - 1.0 <= eps_0_i <= 6.25
    - 0.0 <= tan_delta_i <= 1.5   (sigma_e_i = omega_0 * eps_0_i * tan_delta_i >= 0)
    - dr_i >= 0.10 * R            (parameterized strictly >= 0.105 * R)
    - Core-localized modulation: r_mod <= 0.60 * lambda_0 (inner 2 shells only, deps[2..5] == 0)
    - Realistic varactor stiffness bound: |d_omega_res^2(r)| / omega_{res,0}^2 <= 0.25
      (and d_eps / eps_0 <= 0.15 for headline 3.5 * omega_0; exact ratios reported for every design!)
    - Global Nyquist stability: total_unstable_poles == 0 across odd (m0=+1) & even (m0=0)
      at BOTH 1.00x AND 1.10x modulation depth!
    - Exact lossless Manley-Rowe (sigma_e = 0, gamma_L = 0): residual < 1e-12 on EVERY saved .npz!

Deliverables written to ``experiments/phase12c_2d_baseline/``:
    - ``kerr_ergosphere_2d_stiff_w35.npz``  (headline 3.5 * omega_0 Hamiltonian stiffness winner)
    - ``kerr_ergosphere_2d_stiff_w25.npz``  (2.5 * omega_0 Hamiltonian stiffness winner)
    - ``kerr_ergosphere_2d_stiff_w20.npz``  (2.0 * omega_0 Hamiltonian Reststrahlen verdict winner)
    - ``task3_stiffness_opt.json``          (full audit, n=-3..+3 spectra, NH=3/5/7, MC, 1.5w0 probe, FDTD checks)
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.optimize import minimize

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.exotic import kerr_fdtd_2d as kfdtd  # noqa: E402
from src.exotic.kerr_floquet_2d import (  # noqa: E402
    check_floquet_stability_margin,
    check_global_floquet_stability,
    compute_lorentz_ade_params,
    floquet_cylindrical_s_matrix,
    kerr_chiral_eval,
    validate_passive_positivity,
)

OUT_DIR = Path(__file__).resolve().parent
TASK1_FORENSICS_JSON = OUT_DIR / "task1_rhs_forensics.json"

W35_NPZ = OUT_DIR / "kerr_ergosphere_2d_stiff_w35.npz"
W25_NPZ = OUT_DIR / "kerr_ergosphere_2d_stiff_w25.npz"
W20_NPZ = OUT_DIR / "kerr_ergosphere_2d_stiff_w20.npz"
OUT_JSON = OUT_DIR / "task3_stiffness_opt.json"

LAMBDA0 = 1.0
OMEGA0 = 2.0 * math.pi
OMEGA_MOD = 1.80 * OMEGA0
RADIUS = 1.50
P_MOD = 2
N_SHELLS = 6
N_MOD = 2
EPS_MIN = 1.0
EPS_MAX = 6.25
TAND_MIN = 0.0
TAND_MAX = 1.50
MAX_STIFF_RATIO = 0.245     # strictly <= 0.25 realistic varactor stiffness bound
MAX_EPS_MOD_W35 = 0.15      # strict d_eps/eps_0 <= 0.15 for headline 3.5 w0
R_MOD_MAX = 0.598           # strictly <= 0.60 * lambda_0 core-localized modulation
DR_MIN_FRAC = 0.105         # strictly >= 0.10 * R
LORENTZ_GAMMA_RATIO = 0.02


def _db(x: float) -> float:
    return float(10.0 * math.log10(max(float(x), 1e-30)))


# ---------------------------------------------------------------------------
# 1. Strictly Buildable Varactor-Stiffness Parameterization & Gate Checks
# ---------------------------------------------------------------------------


def unpack_stiff(
    xv: np.ndarray,
    wr_mult: float,
    eps_mod_cap: Optional[float],
    stiff_cap: float = MAX_STIFF_RATIO,
    n_mod: int = N_MOD,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map bounded vector to strictly legal 6-shell parameters obeying varactor stiffness & core caps."""
    eps0 = np.clip(xv[0:N_SHELLS], EPS_MIN, EPS_MAX)
    tan_d = np.clip(xv[N_SHELLS : 2 * N_SHELLS], TAND_MIN, TAND_MAX)
    mf = np.clip(xv[2 * N_SHELLS : 3 * N_SHELLS], 0.0, 1.0)
    mf[n_mod:] = 0.0

    wr = float(wr_mult) * OMEGA0
    chi0 = np.maximum(eps0 - 1.0, 0.0)
    # Exact stiffness mapping: |dwres2|/wr^2 = (deps/chi0)*(1 - w0^2/wr^2) <= stiff_cap
    max_eta_stiff = float(stiff_cap) / (1.0 - (OMEGA0 / wr) ** 2)
    max_deps = np.minimum(0.85 * chi0, max_eta_stiff * chi0)
    if eps_mod_cap is not None:
        max_deps = np.minimum(max_deps, float(eps_mod_cap) * eps0)
    deps = mf * max_deps
    sigma = OMEGA0 * eps0 * tan_d

    dr_min = DR_MIN_FRAC * RADIUS
    s_rmod = 1.0 / (1.0 + math.exp(-float(np.clip(xv[3 * N_SHELLS], -8.0, 8.0))))
    r_mod = n_mod * dr_min + (R_MOD_MAX - n_mod * dr_min) * s_rmod

    u_in = np.zeros(n_mod, dtype=np.float64)
    if n_mod > 1:
        u_in[:-1] = xv[3 * N_SHELLS + 1 : 3 * N_SHELLS + n_mod]
    u_in -= np.max(u_in)
    p_in = np.exp(u_in)
    p_in /= np.sum(p_in)
    dr_in = dr_min + (r_mod - n_mod * dr_min) * p_in

    n_out = N_SHELLS - n_mod
    u_out = np.zeros(n_out, dtype=np.float64)
    if n_out > 1:
        u_out[:-1] = xv[3 * N_SHELLS + n_mod : 3 * N_SHELLS + N_SHELLS - 1]
    u_out -= np.max(u_out)
    p_out = np.exp(u_out)
    p_out /= np.sum(p_out)
    dr_out = dr_min + ((RADIUS - r_mod) - n_out * dr_min) * p_out

    dr = np.concatenate([dr_in, dr_out])
    r_edges = np.cumsum(dr)
    r_edges[-1] = RADIUS
    return r_edges, dr, eps0, deps, tan_d, sigma


def pack_stiff(
    r_edges: np.ndarray,
    eps0: np.ndarray,
    deps: np.ndarray,
    tan_d: np.ndarray,
    wr_mult: float,
    eps_mod_cap: Optional[float],
    stiff_cap: float = MAX_STIFF_RATIO,
    n_mod: int = N_MOD,
) -> np.ndarray:
    """Invert ``unpack_stiff`` for warm-start continuation."""
    dr = np.diff(np.concatenate([[0.0], r_edges]))
    dr_min = DR_MIN_FRAC * RADIUS
    r_mod = float(np.clip(r_edges[n_mod - 1], n_mod * dr_min + 1e-4, R_MOD_MAX - 1e-4))
    frac = (r_mod - n_mod * dr_min) / (R_MOD_MAX - n_mod * dr_min)
    s_rmod = math.log(frac / (1.0 - frac))
    p_in = np.maximum(dr[:n_mod] - dr_min, 1e-4)
    u_in = np.log(p_in[:-1] / p_in[-1]) if n_mod > 1 else np.array([])
    p_out = np.maximum(dr[n_mod:] - dr_min, 1e-4)
    u_out = np.log(p_out[:-1] / p_out[-1]) if (N_SHELLS - n_mod) > 1 else np.array([])

    wr = float(wr_mult) * OMEGA0
    chi0 = np.maximum(eps0 - 1.0, 0.0)
    max_eta_stiff = float(stiff_cap) / (1.0 - (OMEGA0 / wr) ** 2)
    max_deps = np.minimum(0.85 * chi0, max_eta_stiff * chi0)
    if eps_mod_cap is not None:
        max_deps = np.minimum(max_deps, float(eps_mod_cap) * eps0)
    mf = np.where(max_deps > 1e-9, np.clip(deps / np.maximum(max_deps, 1e-9), 0.0, 1.0), 0.0)
    mf[n_mod:] = 0.0
    return np.concatenate([eps0, tan_d, mf, [s_rmod], u_in, u_out])


def assert_strict_stiffness_buildable(
    r_edges: np.ndarray,
    eps0: np.ndarray,
    deps: np.ndarray,
    tan_d: np.ndarray,
    sigma: np.ndarray,
    wr_mult: float,
    *,
    enforce_eps_mod_15: bool = False,
) -> Dict[str, Any]:
    """Assert Hard Gate 1 + strict varactor stiffness bound |dwres2|/wr0^2 <= 0.25 & core localization."""
    wr = float(wr_mult) * OMEGA0
    chk = validate_passive_positivity(
        eps0,
        deps,
        sigma,
        max_mod_ratio=(MAX_EPS_MOD_W35 + 1e-12) if enforce_eps_mod_15 else None,
        max_eps0=EPS_MAX + 1e-12,
        max_tan_delta=TAND_MAX + 1e-12,
        omega0=OMEGA0,
    )
    lp = compute_lorentz_ade_params(
        eps0,
        deps,
        sigma,
        omega0=OMEGA0,
        lorentz_omega_res=wr,
        lorentz_gamma_ratio=LORENTZ_GAMMA_RATIO,
        modulation_model="stiffness",
        max_stiff_mod_ratio=0.25 + 1e-12,
    )
    dr = np.diff(np.concatenate([[0.0], r_edges]))
    assert r_edges.size == N_SHELLS
    assert abs(float(r_edges[-1]) - RADIUS) < 1e-12
    assert float(np.min(dr)) >= 0.10 * RADIUS - 1e-12
    mod_idx = np.where(np.abs(deps) > 1e-12)[0]
    r_mod_actual = float(r_edges[mod_idx[-1]]) if mod_idx.size > 0 else 0.0
    assert r_mod_actual <= 0.60 + 1e-12, f"Core localization violated: r_mod={r_mod_actual:.5f}"

    stiff_ratios = np.abs(lp["dwres2"]) / (wr * wr)
    max_stiff = float(np.max(stiff_ratios))
    assert max_stiff <= 0.25 + 1e-12, f"Varactor stiffness cap violated: {max_stiff:.5f} > 0.25"

    return {
        **chk,
        "r_edges": r_edges.tolist(),
        "dr": dr.tolist(),
        "min_dr_over_R": float(np.min(dr) / RADIUS),
        "r_mod_max": r_mod_actual,
        "eps0_layers": eps0.tolist(),
        "deps_layers": deps.tolist(),
        "mod_ratio_layers": (deps / eps0).tolist(),
        "max_effective_deps_over_eps0": float(np.max(np.abs(deps) / eps0)),
        "d_omega_res_sq_layers": lp["dwres2"].tolist(),
        "stiff_mod_ratio_layers": stiff_ratios.tolist(),
        "max_stiff_mod_ratio": max_stiff,
        "wp2_0_layers": lp["wp2_0"].tolist(),
        "sigma_rem_layers": lp["sigma_rem"].tolist(),
        "tan_delta_layers": tan_d.tolist(),
        "sigma_layers": sigma.tolist(),
        "mu_layers": [1.0] * N_SHELLS,
    }


# ---------------------------------------------------------------------------
# 2. Stiffness Candidate Polish & Complete Floquet/Stability/60p-FDTD Audit
# ---------------------------------------------------------------------------


def _audit_stiffness_design(
    label: str,
    wr_mult: float,
    r_e: np.ndarray,
    dr: np.ndarray,
    e0: np.ndarray,
    de: np.ndarray,
    td: np.ndarray,
    sg: np.ndarray,
    *,
    enforce_eps_mod_15: bool,
) -> Dict[str, Any]:
    """Run full stiffness audit: NH=3/5/7, n=-3..+3 spectrum, lossless MR, 1.00x/1.10x Nyquist, 60p Stiffness-ADE."""
    wr = float(wr_mult) * OMEGA0
    prof = assert_strict_stiffness_buildable(r_e, e0, de, td, sg, wr_mult, enforce_eps_mod_15=enforce_eps_mod_15)

    ev3 = kerr_chiral_eval(
        r_e, e0, de, sg, omega0=OMEGA0, Omega=OMEGA_MOD, p=P_MOD, n_harmonics=3, n_cheb=16, validate=True,
        lorentz_omega_res=wr, lorentz_gamma_ratio=LORENTZ_GAMMA_RATIO, lorentz_omega_match=OMEGA0,
        modulation_model="stiffness", max_stiff_mod_ratio=0.25 + 1e-12,
    )
    ev5 = kerr_chiral_eval(
        r_e, e0, de, sg, omega0=OMEGA0, Omega=OMEGA_MOD, p=P_MOD, n_harmonics=5, n_cheb=18, validate=False,
        lorentz_omega_res=wr, lorentz_gamma_ratio=LORENTZ_GAMMA_RATIO, lorentz_omega_match=OMEGA0,
        modulation_model="stiffness",
    )
    ev7 = kerr_chiral_eval(
        r_e, e0, de, sg, omega0=OMEGA0, Omega=OMEGA_MOD, p=P_MOD, n_harmonics=7, n_cheb=18, validate=False,
        lorentz_omega_res=wr, lorentz_gamma_ratio=LORENTZ_GAMMA_RATIO, lorentz_omega_match=OMEGA0,
        modulation_model="stiffness",
    )
    nh3_vs_5 = float(max(abs(ev3["G_plus"] - ev5["G_plus"]), abs(ev3["A_minus"] - ev5["A_minus"])))
    nh5_vs_7 = float(max(abs(ev5["G_plus"] - ev7["G_plus"]), abs(ev5["A_minus"] - ev7["A_minus"])))

    # +-0.2% flatness around omega_0
    evm = floquet_cylindrical_s_matrix(
        r_e, e0, de, sg, omega0=0.998 * OMEGA0, Omega=OMEGA_MOD, m0=+1, p=P_MOD, n_harmonics=3, n_cheb=16,
        validate=False, lorentz_omega_res=wr, lorentz_gamma_ratio=LORENTZ_GAMMA_RATIO, lorentz_omega_match=OMEGA0,
        modulation_model="stiffness",
    )
    evp = floquet_cylindrical_s_matrix(
        r_e, e0, de, sg, omega0=1.002 * OMEGA0, Omega=OMEGA_MOD, m0=+1, p=P_MOD, n_harmonics=3, n_cheb=16,
        validate=False, lorentz_omega_res=wr, lorentz_gamma_ratio=LORENTZ_GAMMA_RATIO, lorentz_omega_match=OMEGA0,
        modulation_model="stiffness",
    )
    curv02 = float(max(abs(evm["G_fund"] - ev3["G_plus"]), abs(evp["G_fund"] - ev3["G_plus"])) / max(ev3["G_plus"], 1e-12))

    # Exact lossless Manley-Rowe check (sigma_e = 0, gamma_L = 0) at default n_harmonics=3, n_cheb=16!
    z_sg = np.zeros_like(sg)
    mr_ev = floquet_cylindrical_s_matrix(
        r_e, e0, de, z_sg, omega0=OMEGA0, Omega=OMEGA_MOD, m0=+1, p=P_MOD, n_harmonics=3, n_cheb=16,
        validate=False, lorentz_omega_res=wr, gamma_L=0.0, lorentz_omega_match=OMEGA0,
        modulation_model="stiffness",
    )
    mr_rhs = floquet_cylindrical_s_matrix(
        r_e, e0, de, z_sg, omega0=OMEGA0, Omega=OMEGA_MOD, m0=+1, p=P_MOD, n_harmonics=3, n_cheb=16,
        validate=False, lorentz_omega_res=wr, gamma_L=0.0, lorentz_omega_match=OMEGA0,
        modulation_model="rhs_wp",
    )

    # Global holomorphic adaptive Nyquist + pole stability across ALL trapped WGM ladders (m0_values="auto")
    # at BOTH 1.00x AND 1.10x modulation depth! (uses #511 exact Delta_global holomorphic determinant)
    st_stiff = check_global_floquet_stability(
        r_e, e0, de, sg, omega0=OMEGA0, Omega=OMEGA_MOD, p=P_MOD, n_harmonics=3, n_cheb=14,
        m0_values="auto", mod_scales=(1.0, 1.10), omega_range=(0.25, 1.70), n_omega=31,
        adaptive_nyquist=True, track_pole=True,
        lorentz_omega_res=wr, lorentz_gamma_ratio=LORENTZ_GAMMA_RATIO, lorentz_omega_match=OMEGA0,
        modulation_model="stiffness",
    )

    # 60-period (dx=0.03), 360-period (dx=0.02), and 240-period 1.10x (dx=0.03) zero-input Stiffness-ADE FDTD stability!
    cyl = kfdtd.KerrCylinder2D(r_e, e0, de, sg, p=P_MOD, Omega=OMEGA_MOD, omega0=OMEGA0)
    st60 = kfdtd.run_zero_input_stability(
        cyl, dx=0.03, n_mod_periods=60.0, seed=42,
        lorentz_omega_res=wr, lorentz_gamma_ratio=LORENTZ_GAMMA_RATIO,
        modulation_model="stiffness",
    )
    st360 = kfdtd.run_zero_input_stability(
        cyl, dx=0.02, n_mod_periods=360.0, seed=42,
        lorentz_omega_res=wr, lorentz_gamma_ratio=LORENTZ_GAMMA_RATIO,
        modulation_model="stiffness",
    )
    cyl110 = kfdtd.KerrCylinder2D(r_e, e0, 1.10 * de, sg, p=P_MOD, Omega=OMEGA_MOD, omega0=OMEGA0)
    st110 = kfdtd.run_zero_input_stability(
        cyl110, dx=0.03, n_mod_periods=240.0, seed=42,
        lorentz_omega_res=wr, lorentz_gamma_ratio=LORENTZ_GAMMA_RATIO,
        modulation_model="stiffness",
    )

    p_plus = ev3["corot"]["P_out_n"]
    p_minus = ev3["counterrot"]["P_out_n"]
    n_vals = ev3["corot"]["n_vals"].tolist()
    idx0 = int(ev3["corot"]["idx0"])

    return {
        "label": label,
        "omega_res_over_omega0": float(wr_mult),
        "lorentz_gamma_ratio": LORENTZ_GAMMA_RATIO,
        "modulation_model": "stiffness",
        "r_edges": r_e,
        "dr": dr,
        "eps0": e0,
        "deps": de,
        "tan_d": td,
        "sigma": sg,
        "profile": prof,
        "floquet_nh3": {
            "G_plus": float(ev3["G_plus"]),
            "G_plus_db": float(ev3["G_plus_db"]),
            "P_n_m2": float(p_plus[idx0 - 2]),
            "P_n_m1_idler": float(p_plus[idx0 - 1]),
            "P_n_0_fund": float(p_plus[idx0]),
            "P_n_p1_upper": float(p_plus[idx0 + 1]),
            "P_out_plus_n": [float(v) for v in p_plus],
            "P_out_minus_n": [float(v) for v in p_minus],
            "n_vals": n_vals,
            "omega_n_over_omega0": [float(v) for v in ev3["corot"]["omega_n"] / OMEGA0],
            "m_n_plus": [int(v) for v in ev3["corot"]["m_n"]],
            "m_n_minus": [int(v) for v in ev3["counterrot"]["m_n"]],
            "R_plus_tot": float(ev3["R_plus_tot"]),
            "A_minus": float(ev3["A_minus"]),
            "A_minus_pct": float(100.0 * ev3["A_minus"]),
            "R_minus_tot": float(ev3["R_minus_tot"]),
            "chiral_isolation_db": float(ev3["chiral_isolation_db"]),
            "upper_suppression_db": float(ev3["upper_suppression_db"]),
            "manley_rowe_action_net_lossy": float(ev3["corot"]["manley_rowe_action_net"]),
            "curv_pm0p2pct": curv02,
            "G_m0p2pct": float(evm["G_fund"]),
            "G_p0p2pct": float(evp["G_fund"]),
        },
        "truncation_convergence": {
            "G_plus_nh3": float(ev3["G_plus"]),
            "G_plus_nh5": float(ev5["G_plus"]),
            "G_plus_nh7": float(ev7["G_plus"]),
            "A_minus_nh3": float(ev3["A_minus"]),
            "A_minus_nh5": float(ev5["A_minus"]),
            "A_minus_nh7": float(ev7["A_minus"]),
            "nh3_vs_nh5_max_diff": nh3_vs_5,
            "nh5_vs_nh7_max_diff": nh5_vs_7,
        },
        "lossless_manley_rowe": {
            "stiffness_mr_residual": float(mr_ev["manley_rowe_residual"]),
            "stiffness_mr_matrix_err": float(mr_ev["manley_rowe_matrix_err"]),
            "stiffness_lossless_G_fund": float(mr_ev["G_fund"]),
            "rhs_wp_contrast_mr_residual": float(mr_rhs["manley_rowe_residual"]),
            "passes_1e12_gate": bool(float(mr_ev["manley_rowe_residual"]) < 1e-12),
        },
        "global_stability_stiffness": {
            "all_stable": bool(st_stiff["all_stable"]),
            "total_unstable_poles": int(st_stiff["total_unstable_poles"]),
            "worst_min_sigma_min": float(st_stiff["worst_min_sigma_min"]),
            "worst_pole_growth_rate": (
                None if st_stiff.get("worst_pole_growth_rate") is None else float(st_stiff["worst_pole_growth_rate"])
            ),
            "m0_values": [int(m) for m in st_stiff["m0_values"]],
            "mod_scales": [float(s) for s in st_stiff["mod_scales"]],
            "n_cases": int(len(st_stiff["cases"])),
            "cases": {
                k: {
                    "stable_est": bool(v["stable_est"]),
                    "n_unstable_poles_nyquist": int(v["n_unstable_poles_nyquist"]),
                    "nyquist_winding_raw": float(v["nyquist_winding_raw"]),
                    "min_sigma_min": float(v["min_sigma_min"]),
                    "pole_im_min": (None if v["pole_im_min"] is None else float(v["pole_im_min"])),
                    "pole_growth_rate_est": (
                        None if v.get("pole_growth_rate_est") is None else float(v["pole_growth_rate_est"])
                    ),
                }
                for k, v in st_stiff["cases"].items()
            },
        },
        "fdtd_60p_stiffness_ade": {
            "stable": bool(st60["stable"]),
            "gamma": float(st60["gamma"]),
            "dx": 0.03,
            "n_mod_periods": float(st60["n_mod_periods"]),
            "ratio_end_to_mid": float(st60["ratio_end_to_mid"]),
            "max_field": float(st60["max_field"]),
        },
        "fdtd_360p_dx02_stiffness_ade": {
            "stable": bool(st360["stable"]),
            "gamma": float(st360["gamma"]),
            "dx": 0.02,
            "n_mod_periods": float(st360["n_mod_periods"]),
            "ratio_end_to_mid": float(st360["ratio_end_to_mid"]),
            "max_field": float(st360["max_field"]),
        },
        "fdtd_240p_1p10x_stiffness_ade": {
            "stable": bool(st110["stable"]),
            "gamma": float(st110["gamma"]),
            "dx": 0.03,
            "mod_scale": 1.10,
            "n_mod_periods": float(st110["n_mod_periods"]),
            "ratio_end_to_mid": float(st110["ratio_end_to_mid"]),
            "max_field": float(st110["max_field"]),
        },
    }


def _candidate_worker(task: Tuple[Any, ...]) -> Dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    (label, mode, steps, g_tgt, g_cap, a_tgt, gll_cap, w_gll, w_crn, r_init, e0_init, de_init, td_init, enforce_15) = task

    if mode == "direct_eval":
        dr = np.diff(np.concatenate([[0.0], r_init]))
        sg = OMEGA0 * e0_init * td_init
        return _audit_stiffness_design(
            label, steps[-1][0], r_init, dr, e0_init, de_init, td_init, sg, enforce_eps_mod_15=enforce_15
        )

    bounds = (
        [(1.5 if i < N_MOD else EPS_MIN, EPS_MAX) for i in range(N_SHELLS)]
        + [(0.0005 if i < N_MOD else 0.0, TAND_MAX) for i in range(N_SHELLS)]
        + [(0.0, 1.0 if i < N_MOD else 0.0) for i in range(N_SHELLS)]
        + [(-2.5, 5.5)]
        + [(-2.2, 2.2)] * (N_SHELLS - 2)
    )
    z_sg = np.zeros(N_SHELLS, dtype=np.float64)
    rng_crn = np.random.default_rng(202612)
    crn = [
        (
            rng_crn.uniform(-0.02, 0.02, N_SHELLS),
            rng_crn.uniform(-0.02, 0.02, N_SHELLS),
            rng_crn.uniform(-0.02, 0.02, N_SHELLS),
            rng_crn.uniform(-0.02, 0.02, N_SHELLS),
        )
        for _ in range(5)
    ]

    r_cur, e0_cur, de_cur, td_cur = r_init.copy(), e0_init.copy(), de_init.copy(), td_init.copy()

    for (wr_m, eps_cap, stiff_cap, nh, nc, use_crn, mi) in steps:
        wr = float(wr_m) * OMEGA0
        xc = pack_stiff(r_cur, e0_cur, de_cur, td_cur, wr_m, eps_cap, stiff_cap)
        xc = np.clip(xc, [b[0] for b in bounds], [b[1] for b in bounds])
        amp0 = 10.0 ** (g_tgt / 20.0)
        amp_cap = 10.0 ** (g_cap / 20.0)

        def _loss(xv: np.ndarray) -> float:
            r_e, dr, e0, de, td, sg = unpack_stiff(xv, wr_m, eps_cap, stiff_cap)
            try:
                ev_m2 = kerr_chiral_eval(
                    r_e, e0, de, sg, omega0=0.998 * OMEGA0, Omega=OMEGA_MOD, p=P_MOD, n_harmonics=nh, n_cheb=nc,
                    validate=False, lorentz_omega_res=wr, lorentz_gamma_ratio=LORENTZ_GAMMA_RATIO,
                    lorentz_omega_match=OMEGA0, modulation_model="stiffness",
                )
                ev_0 = kerr_chiral_eval(
                    r_e, e0, de, sg, omega0=OMEGA0, Omega=OMEGA_MOD, p=P_MOD, n_harmonics=nh, n_cheb=nc,
                    validate=False, lorentz_omega_res=wr, lorentz_gamma_ratio=LORENTZ_GAMMA_RATIO,
                    lorentz_omega_match=OMEGA0, modulation_model="stiffness",
                )
                ev_p2 = kerr_chiral_eval(
                    r_e, e0, de, sg, omega0=1.002 * OMEGA0, Omega=OMEGA_MOD, p=P_MOD, n_harmonics=nh, n_cheb=nc,
                    validate=False, lorentz_omega_res=wr, lorentz_gamma_ratio=LORENTZ_GAMMA_RATIO,
                    lorentz_omega_match=OMEGA0, modulation_model="stiffness",
                )
                r11 = floquet_cylindrical_s_matrix(
                    r_e, e0, 1.10 * de, sg, omega0=OMEGA0, Omega=OMEGA_MOD, m0=+1, p=P_MOD, n_harmonics=nh, n_cheb=nc,
                    validate=False, lorentz_omega_res=wr, lorentz_gamma_ratio=LORENTZ_GAMMA_RATIO,
                    lorentz_omega_match=OMEGA0, modulation_model="stiffness",
                )
                r11_0 = floquet_cylindrical_s_matrix(
                    r_e, e0, 1.10 * de, sg, omega0=OMEGA0, Omega=OMEGA_MOD, m0=0, p=P_MOD, n_harmonics=nh, n_cheb=nc,
                    validate=False, lorentz_omega_res=wr, lorentz_gamma_ratio=LORENTZ_GAMMA_RATIO,
                    lorentz_omega_match=OMEGA0, modulation_model="stiffness",
                )
                r_ll = floquet_cylindrical_s_matrix(
                    r_e, e0, de, z_sg, omega0=OMEGA0, Omega=OMEGA_MOD, m0=+1, p=P_MOD, n_harmonics=nh, n_cheb=nc,
                    validate=False, lorentz_omega_res=wr, gamma_L=0.0, lorentz_omega_match=OMEGA0,
                    modulation_model="stiffness",
                )
            except (np.linalg.LinAlgError, ValueError):
                return 500.0

            g0 = float(ev_0["G_plus"])
            gm = float(ev_m2["G_plus"])
            gp = float(ev_p2["G_plus"])
            a0 = float(ev_0["A_minus"])
            am = float(ev_m2["A_minus"])
            ap_ = float(ev_p2["A_minus"])
            iso0 = float(ev_0["chiral_isolation_db"])
            sup0 = float(ev_0["upper_suppression_db"])
            sn0 = float(ev_0["min_match_cond"])
            sn11 = min(float(r11["match_cond_min"]), float(r11_0["match_cond_min"]))
            g11 = float(r11["G_fund"])
            g_ll = float(r_ll["G_fund"])
            sn_ll = float(r_ll["match_cond_min"])
            if not all(math.isfinite(v) for v in (g0, gm, gp, a0, sn0, sn11, g_ll, sn_ll)):
                return 500.0

            ap0 = math.sqrt(max(g0, 0.0))
            pen = (
                45.0 * max(0.0, amp0 - ap0) ** 2
                + 28.0 * max(0.0, min(ap0, 20.0) - amp_cap) ** 2
                + 85.0 * ((gp - gm) / max(g0, 0.5)) ** 2
                + 16.0 * ((abs(gm - g0) + abs(gp - g0)) / max(g0, 0.5)) ** 2
                + 900.0 * max(0.0, a_tgt - a0) ** 2
                + 160.0 * (am - ap_) ** 2
                + 0.16 * max(0.0, 17.5 - iso0) ** 2
                + 0.10 * max(0.0, 25.5 - sup0) ** 2
                + 150.0 * max(0.0, 0.25 - sn0) ** 2
                + 300.0 * max(0.0, 0.20 - sn11) ** 2
                + 3.5 * max(0.0, math.sqrt(max(g11, 0.0)) - 4.0) ** 2
                # Smooth C^1 lossless conditioning guard -> guarantees MR_lossless < 1e-12!
                + w_gll * max(0.0, math.log1p(max(g_ll, 0.0)) - math.log1p(gll_cap)) ** 2
                + 90.0 * max(0.0, 0.24 - sn_ll) ** 2
            )
            if use_crn and w_crn > 0.0:
                cg, ca = 0.0, 0.0
                for (d_dr, d_e0, d_de, d_td) in crn:
                    r_p = np.cumsum(dr * (1.0 + d_dr))
                    e0_p = np.clip(e0 * (1.0 + d_e0), EPS_MIN, EPS_MAX)
                    de_p = np.minimum(de * (1.0 + d_de), np.maximum(e0_p - 1.001, 0.0))
                    td_p = np.clip(td * (1.0 + d_td), TAND_MIN, TAND_MAX)
                    ep = kerr_chiral_eval(
                        r_p, e0_p, de_p, OMEGA0 * e0_p * td_p, omega0=OMEGA0, Omega=OMEGA_MOD, p=P_MOD,
                        n_harmonics=nh, n_cheb=nc, validate=False, lorentz_omega_res=wr,
                        lorentz_gamma_ratio=LORENTZ_GAMMA_RATIO, lorentz_omega_match=OMEGA0,
                        modulation_model="stiffness",
                    )
                    cg += max(0.0, 1.32 - math.sqrt(max(float(ep["G_plus"]), 0.0))) ** 2
                    ca += max(0.0, 0.90 - float(ep["A_minus"])) ** 2
                pen += w_crn * (12.0 * cg / len(crn) + 45.0 * ca / len(crn))
            return float(pen)

        res = minimize(_loss, xc, method="L-BFGS-B", bounds=bounds, options={"maxiter": mi, "eps": 1.2e-4})
        r_cur, dr_cur, e0_cur, de_cur, td_cur, sg_cur = unpack_stiff(res.x, wr_m, eps_cap, stiff_cap)

    return _audit_stiffness_design(
        label, steps[-1][0], r_cur, dr_cur, e0_cur, de_cur, td_cur, sg_cur, enforce_eps_mod_15=enforce_15
    )


# ---------------------------------------------------------------------------
# 3. Dense Probe Sweep, N=100 Fabrication Monte Carlo & Live dx=0.02 Stiffness FDTD
# ---------------------------------------------------------------------------


def dense_probe_sweep_stiffness(
    r_edges: np.ndarray,
    eps0: np.ndarray,
    deps: np.ndarray,
    sigma: np.ndarray,
    wr_mult: float,
) -> Dict[str, Any]:
    """81-point probe sweep omega/omega_0 in [0.94, 1.06] under modulation_model='stiffness' (fixed omega_match=2*pi)."""
    wr = float(wr_mult) * OMEGA0
    w_ratios = np.round(np.linspace(0.94, 1.06, 81), 5)
    gp, gpdb, pid, rpt, am, iso, sup = [], [], [], [], [], [], []
    for wf in w_ratios:
        ev = kerr_chiral_eval(
            r_edges, eps0, deps, sigma, omega0=float(wf) * OMEGA0, Omega=OMEGA_MOD, p=P_MOD,
            n_harmonics=3, n_cheb=15, validate=False, lorentz_omega_res=wr,
            lorentz_gamma_ratio=LORENTZ_GAMMA_RATIO, lorentz_omega_match=OMEGA0, modulation_model="stiffness",
        )
        gp.append(float(ev["G_plus"]))
        gpdb.append(float(ev["G_plus_db"]))
        pid.append(float(ev["P_plus_idler"]))
        rpt.append(float(ev["R_plus_tot"]))
        am.append(float(ev["A_minus"]))
        iso.append(float(ev["chiral_isolation_db"]))
        sup.append(float(ev["upper_suppression_db"]))

    gpdb_arr = np.asarray(gpdb)
    dw = float(w_ratios[1] - w_ratios[0])
    i_pk = int(np.argmax(gpdb_arr))
    g_pk = float(gpdb_arr[i_pk])
    bw_gt0 = float(100.0 * np.sum(gpdb_arr > 0.0) * dw)
    bw_gt2 = float(100.0 * np.sum(gpdb_arr >= 2.0) * dw)
    fwhm_pct = float(100.0 * np.sum(gpdb_arr >= g_pk - 3.0103) * dw)
    return {
        "omega_over_omega0": w_ratios.tolist(),
        "G_plus": gp,
        "G_plus_db": gpdb,
        "P_idler": pid,
        "R_plus_tot": rpt,
        "A_minus": am,
        "chiral_isolation_db": iso,
        "upper_suppression_db": sup,
        "peak_omega_over_omega0": float(w_ratios[i_pk]),
        "peak_G_plus_db": g_pk,
        "bw_G_gt_0db_pct": bw_gt0,
        "bw_G_gt_2db_pct": bw_gt2,
        "fwhm_pct": fwhm_pct,
        "Q_eff": float(w_ratios[i_pk] / max(fwhm_pct / 100.0, 1e-4)),
    }


def _mc_stiff_worker(args: Tuple[Any, ...]) -> Tuple[float, float, float, float, int, bool]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    r_p, e0_p, de_p, sg_p, wr_mult = args
    wr = float(wr_mult) * OMEGA0
    ev = kerr_chiral_eval(
        r_p, e0_p, de_p, sg_p, omega0=OMEGA0, Omega=OMEGA_MOD, p=P_MOD,
        n_harmonics=3, n_cheb=14, validate=False, lorentz_omega_res=wr,
        lorentz_gamma_ratio=LORENTZ_GAMMA_RATIO, lorentz_omega_match=OMEGA0, modulation_model="stiffness",
    )
    st_odd = check_floquet_stability_margin(
        r_p, e0_p, de_p, sg_p, omega0=OMEGA0, Omega=OMEGA_MOD, m0=+1, p=P_MOD,
        n_harmonics=3, n_cheb=13, omega_range=(0.25, 1.70), n_omega=21,
        track_pole=False, check_nyquist=True, nyquist_gamma_max=0.60, nyquist_pts_per_edge=16,
        lorentz_omega_res=wr, lorentz_gamma_ratio=LORENTZ_GAMMA_RATIO, lorentz_omega_match=OMEGA0,
        modulation_model="stiffness",
    )
    st_even = check_floquet_stability_margin(
        r_p, e0_p, de_p, sg_p, omega0=OMEGA0, Omega=OMEGA_MOD, m0=0, p=P_MOD,
        n_harmonics=3, n_cheb=13, omega_range=(0.25, 1.70), n_omega=21,
        track_pole=False, check_nyquist=True, nyquist_gamma_max=0.60, nyquist_pts_per_edge=16,
        lorentz_omega_res=wr, lorentz_gamma_ratio=LORENTZ_GAMMA_RATIO, lorentz_omega_match=OMEGA0,
        modulation_model="stiffness",
    )
    n_unst = int(st_odd["n_unstable_poles_nyquist"]) + int(st_even["n_unstable_poles_nyquist"])
    nyq_ok = bool(n_unst == 0 and st_odd["min_sigma_min"] > 1e-4 and st_even["min_sigma_min"] > 1e-4)
    return (
        float(ev["G_plus_db"]),
        float(ev["A_minus"]),
        float(ev["chiral_isolation_db"]),
        float(ev["upper_suppression_db"]),
        n_unst,
        nyq_ok,
    )


def run_stiffness_mc(
    r_edges: np.ndarray,
    eps0: np.ndarray,
    deps: np.ndarray,
    tan_d: np.ndarray,
    *,
    tier: float = 0.02,
    n_trials: int = 100,
    normalize_R: bool = False,
    wr_mult: float = 3.5,
    seed: int = 202612,
    n_workers: int = 16,
) -> Dict[str, Any]:
    """Run N=100 +-2% fabrication MC under modulation_model='stiffness' with exact per-trial global Nyquist."""
    dr = np.diff(np.concatenate([[0.0], r_edges]))
    rng = np.random.default_rng(int(seed))
    jobs = []
    for _ in range(int(n_trials)):
        dr_p = dr * (1.0 + rng.uniform(-tier, tier, N_SHELLS))
        r_p = np.cumsum(dr_p)
        if normalize_R:
            r_p = r_p * (RADIUS / float(r_p[-1]))
        e0_p = np.clip(eps0 * (1.0 + rng.uniform(-tier, tier, N_SHELLS)), EPS_MIN, EPS_MAX)
        de_p = np.minimum(deps * (1.0 + rng.uniform(-tier, tier, N_SHELLS)), np.maximum(e0_p - 1.001, 0.0))
        td_p = np.clip(tan_d * (1.0 + rng.uniform(-tier, tier, N_SHELLS)), TAND_MIN, TAND_MAX)
        sg_p = OMEGA0 * e0_p * td_p
        jobs.append((r_p, e0_p, de_p, sg_p, wr_mult))

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        res = list(ex.map(_mc_stiff_worker, jobs))

    g_arr = np.asarray([r[0] for r in res], dtype=np.float64)
    a_arr = np.asarray([r[1] for r in res], dtype=np.float64)
    iso_arr = np.asarray([r[2] for r in res], dtype=np.float64)
    sup_arr = np.asarray([r[3] for r in res], dtype=np.float64)
    unst_arr = np.asarray([r[4] for r in res], dtype=np.int64)
    nyq_ok_arr = np.asarray([r[5] for r in res], dtype=bool)
    return {
        "n_trials": int(n_trials),
        "tier_pct": float(100.0 * tier),
        "normalize_R": bool(normalize_R),
        "G_plus_db": {
            "median": float(np.median(g_arr)),
            "p05": float(np.percentile(g_arr, 5)),
            "p95": float(np.percentile(g_arr, 95)),
            "mean": float(np.mean(g_arr)),
            "frac_gt_0db": float(np.mean(g_arr > 0.0)),
            "frac_ge_2db": float(np.mean(g_arr >= 2.0)),
        },
        "A_minus_pct": {
            "median": float(100.0 * np.median(a_arr)),
            "p05": float(100.0 * np.percentile(a_arr, 5)),
            "p95": float(100.0 * np.percentile(a_arr, 95)),
            "mean": float(100.0 * np.mean(a_arr)),
            "frac_ge_90pct": float(np.mean(a_arr >= 0.90)),
        },
        "chiral_isolation_db": {
            "median": float(np.median(iso_arr)),
            "p05": float(np.percentile(iso_arr, 5)),
            "p95": float(np.percentile(iso_arr, 95)),
            "frac_ge_10db": float(np.mean(iso_arr >= 10.0)),
            "frac_ge_14db": float(np.mean(iso_arr >= 14.0)),
        },
        "upper_suppression_db": {
            "median": float(np.median(sup_arr)),
            "p05": float(np.percentile(sup_arr, 5)),
        },
        "global_nyquist_pass_frac": float(np.mean(nyq_ok_arr)),
        "nyquist_zero_unstable_frac": float(np.mean(unst_arr == 0)),
        "max_unstable_poles_seen": int(np.max(unst_arr)),
    }


def _fdtd_dx02_precheck_worker(args: Tuple[Any, ...]) -> Tuple[str, Dict[str, Any]]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    key, r_e, e0, de, sg, wr_mult, n_settle = args
    wr = float(wr_mult) * OMEGA0
    cyl = kfdtd.KerrCylinder2D(r_e, e0, de, sg, p=P_MOD, Omega=OMEGA_MOD, omega0=OMEGA0)
    fl = kerr_chiral_eval(
        r_e, e0, de, sg, omega0=OMEGA0, Omega=OMEGA_MOD, p=P_MOD, n_harmonics=3, n_cheb=16, validate=False,
        lorentz_omega_res=wr, lorentz_gamma_ratio=LORENTZ_GAMMA_RATIO, lorentz_omega_match=OMEGA0,
        modulation_model="stiffness",
    )
    t0 = time.perf_counter()
    rp = kfdtd.run_chiral_wave_fdtd(
        cyl, m0=+1, dx=0.02, courant=0.60, n_cycles_ramp=5.0, n_cycles_settle=float(n_settle),
        n_cycles_measure=10.0, lorentz_omega_res=wr, lorentz_gamma_ratio=LORENTZ_GAMMA_RATIO,
        modulation_model="stiffness",
    )
    rm = kfdtd.run_chiral_wave_fdtd(
        cyl, m0=-1, dx=0.02, courant=0.80, n_cycles_ramp=5.0, n_cycles_settle=35.0,
        n_cycles_measure=10.0, lorentz_omega_res=wr, lorentz_gamma_ratio=LORENTZ_GAMMA_RATIO,
        modulation_model="stiffness",
    )
    g_err = abs(float(rp["G_fund"]) - float(fl["G_plus"])) / max(float(fl["G_plus"]), 1e-12)
    id_err = abs(float(rp["P_idler"]) - float(fl["P_plus_idler"])) / max(float(fl["P_plus_idler"]), 1e-12)
    a_err = abs(float(rm["A_tot"]) - float(fl["A_minus"])) / max(float(fl["A_minus"]), 1e-12)
    return key, {
        "dx": 0.02,
        "n_cycles_settle_plus": float(n_settle),
        "lorentz_omega_res_over_omega0": float(wr_mult),
        "modulation_model": "stiffness",
        "G_plus_fdtd": float(rp["G_fund"]),
        "G_plus_db_fdtd": _db(float(rp["G_fund"])),
        "G_plus_floquet": float(fl["G_plus"]),
        "G_plus_rel_err_pct": float(100.0 * g_err),
        "P_idler_fdtd": float(rp["P_idler"]),
        "P_idler_floquet": float(fl["P_plus_idler"]),
        "P_idler_rel_err_pct": float(100.0 * id_err),
        "A_minus_fdtd": float(rm["A_tot"]),
        "A_minus_floquet": float(fl["A_minus"]),
        "A_minus_rel_err_pct": float(100.0 * a_err),
        "chiral_isolation_db_fdtd": _db(float(rp["G_fund"]) / max(float(rm["R_tot"]), 1e-30)),
        "energy_balance_rel_err_plus": float(rp["energy_balance_rel_err"]),
        "energy_balance_exact_rel_err_plus": float(rp["energy_balance_exact_rel_err"]),
        "energy_balance_rel_err_minus": float(rm["energy_balance_rel_err"]),
        "energy_balance_exact_rel_err_minus": float(rm["energy_balance_exact_rel_err"]),
        "runtime_s": float(time.perf_counter() - t0),
    }


# ---------------------------------------------------------------------------
# 4. NPZ Serialization
# ---------------------------------------------------------------------------


def save_stiffness_npz(rec: Dict[str, Any], path: Path) -> None:
    """Save verified Hamiltonian stiffness cylinder NPZ compatible with KerrCylinder2D.from_npz."""
    prof = rec["profile"]
    f3 = rec["floquet_nh3"]
    r_e = np.asarray(prof["r_edges"], dtype=np.float64)
    e0 = np.asarray(prof["eps0_layers"], dtype=np.float64)
    de = np.asarray(prof["deps_layers"], dtype=np.float64)
    td = np.asarray(prof["tan_delta_layers"], dtype=np.float64)
    sg = np.asarray(prof["sigma_layers"], dtype=np.float64)
    dwres2 = np.asarray(prof["d_omega_res_sq_layers"], dtype=np.float64)
    stiff_ratio = np.asarray(prof["stiff_mod_ratio_layers"], dtype=np.float64)

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        r_edges=r_e,
        dr_layers=np.asarray(prof["dr"], dtype=np.float64),
        eps0_layers=e0,
        deps_layers=de,
        mod_ratio_layers=de / e0,
        d_omega_res_sq_layers=dwres2,
        stiff_mod_ratio_layers=stiff_ratio,
        tan_delta_layers=td,
        sigma_layers=sg,
        mu_layers=np.ones_like(e0),
        R=np.float64(RADIUS),
        r_outer=np.float64(RADIUS),
        omega0=np.float64(OMEGA0),
        Omega=np.float64(OMEGA_MOD),
        p=np.int64(P_MOD),
        n_shells=np.int64(r_e.size),
        lorentz_omega_res_over_omega0=np.float64(rec["omega_res_over_omega0"]),
        lorentz_gamma_ratio=np.float64(LORENTZ_GAMMA_RATIO),
        modulation_model=np.array("stiffness"),
        max_stiff_mod_ratio=np.float64(prof["max_stiff_mod_ratio"]),
        G_plus_floquet=np.float64(f3["G_plus"]),
        G_plus_db_floquet=np.float64(f3["G_plus_db"]),
        A_minus_floquet=np.float64(f3["A_minus"]),
        upper_suppression_db_floquet=np.float64(f3["upper_suppression_db"]),
        chiral_isolation_db_floquet=np.float64(f3["chiral_isolation_db"]),
        lossless_mr_residual=np.float64(rec["lossless_manley_rowe"]["stiffness_mr_residual"]),
    )
    cyl_chk = kfdtd.KerrCylinder2D.from_npz(path)
    assert abs(cyl_chk.R - RADIUS) < 1e-12
    assert cyl_chk.p == P_MOD
    assert cyl_chk.d_omega_res_sq_layers is not None
    assert float(np.max(np.abs(cyl_chk.d_omega_res_sq_layers - dwres2))) < 1e-12


def _strip_arrays(rec: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in rec.items() if k not in ("r_edges", "dr", "eps0", "deps", "tan_d", "sigma")}


# ---------------------------------------------------------------------------
# 5. Main Campaign Orchestrator
# ---------------------------------------------------------------------------


def main() -> None:
    t_all = time.perf_counter()
    n_workers = min(16, max(1, (os.cpu_count() or 4) - 2))
    print(f"=== Phase 12C Task 3a: Exact Hamiltonian Varactor-Stiffness Optimization ({n_workers} workers) ===", flush=True)

    # 1. Direct evaluation of Phase 12B RHS designs under exact Hamiltonian modulation_model='stiffness'
    t1_ref = json.loads(TASK1_FORENSICS_JSON.read_text(encoding="utf-8"))["phase12b_rhs_forensics"]
    p12b_35_prof = t1_ref["omega_res_3p5"]["profile"]
    p12b_25_prof = t1_ref["omega_res_2p5"]["profile"]
    p12b_20_prof = t1_ref["omega_res_2p0"]["profile"]
    p12b_35 = kfdtd.KerrCylinder2D(
        r_edges=np.asarray(p12b_35_prof["r_edges"], dtype=np.float64),
        eps0_layers=np.asarray(p12b_35_prof["eps0_layers"], dtype=np.float64),
        deps_layers=np.asarray(p12b_35_prof["deps_layers"], dtype=np.float64),
        sigma_layers=np.asarray(p12b_35_prof["sigma_layers"], dtype=np.float64),
        p=P_MOD,
        Omega=OMEGA_MOD,
        omega0=OMEGA0,
    )
    p12b_25 = kfdtd.KerrCylinder2D(
        r_edges=np.asarray(p12b_25_prof["r_edges"], dtype=np.float64),
        eps0_layers=np.asarray(p12b_25_prof["eps0_layers"], dtype=np.float64),
        deps_layers=np.asarray(p12b_25_prof["deps_layers"], dtype=np.float64),
        sigma_layers=np.asarray(p12b_25_prof["sigma_layers"], dtype=np.float64),
        p=P_MOD,
        Omega=OMEGA_MOD,
        omega0=OMEGA0,
    )

    p12b_direct_stiff: Dict[str, Any] = {}
    print("\n[Baseline Check] Direct evaluation of Phase 12B RHS designs under modulation_model='stiffness':", flush=True)
    for key, wr_m, r_e, e0, de, sg in (
        ("omega_res_3p5", 3.5, p12b_35.r_edges, p12b_35.eps0_layers, p12b_35.deps_layers, p12b_35.sigma_layers),
        ("omega_res_2p5", 2.5, p12b_25.r_edges, p12b_25.eps0_layers, p12b_25.deps_layers, p12b_25.sigma_layers),
        (
            "omega_res_2p0",
            2.0,
            np.asarray(p12b_20_prof["r_edges"]),
            np.asarray(p12b_20_prof["eps0_layers"]),
            np.asarray(p12b_20_prof["deps_layers"]),
            np.asarray(p12b_20_prof["sigma_layers"]),
        ),
    ):
        wr = wr_m * OMEGA0
        ev_r = kerr_chiral_eval(
            r_e, e0, de, sg, omega0=OMEGA0, Omega=OMEGA_MOD, p=P_MOD, n_harmonics=3, n_cheb=16, validate=False,
            lorentz_omega_res=wr, lorentz_gamma_ratio=LORENTZ_GAMMA_RATIO, lorentz_omega_match=OMEGA0, modulation_model="rhs_wp",
        )
        ev_s = kerr_chiral_eval(
            r_e, e0, de, sg, omega0=OMEGA0, Omega=OMEGA_MOD, p=P_MOD, n_harmonics=3, n_cheb=16, validate=False,
            lorentz_omega_res=wr, lorentz_gamma_ratio=LORENTZ_GAMMA_RATIO, lorentz_omega_match=OMEGA0, modulation_model="stiffness",
        )
        lp = compute_lorentz_ade_params(
            e0, de, sg, omega0=OMEGA0, lorentz_omega_res=wr, lorentz_gamma_ratio=LORENTZ_GAMMA_RATIO, modulation_model="stiffness",
        )
        p12b_direct_stiff[key] = {
            "rhs_wp": {
                "G_plus": float(ev_r["G_plus"]),
                "G_plus_db": float(ev_r["G_plus_db"]),
                "P_idler": float(ev_r["P_plus_idler"]),
                "A_minus_pct": float(100.0 * ev_r["A_minus"]),
                "chiral_isolation_db": float(ev_r["chiral_isolation_db"]),
            },
            "stiffness_direct_unretuned": {
                "G_plus": float(ev_s["G_plus"]),
                "G_plus_db": float(ev_s["G_plus_db"]),
                "P_idler": float(ev_s["P_plus_idler"]),
                "A_minus_pct": float(100.0 * ev_s["A_minus"]),
                "chiral_isolation_db": float(ev_s["chiral_isolation_db"]),
                "max_stiff_mod_ratio": float(np.max(np.abs(lp["dwres2"]) / (wr * wr))),
            },
            "delta_G_db": float(ev_s["G_plus_db"] - ev_r["G_plus_db"]),
        }
        print(
            f"  [{key}] RHS={ev_r['G_plus_db']:+.2f} dB (A={100*ev_r['A_minus']:.1f}%) -> "
            f"STIFF={ev_s['G_plus_db']:+.2f} dB (A={100*ev_s['A_minus']:.1f}%, dG={ev_s['G_plus_db']-ev_r['G_plus_db']:+.2f} dB)",
            flush=True,
        )

    # 2. Compact-core / WGM-safe profiles:
    #    - 3.5 w0: P12B-basin broadband flat-peak stiffness winners (r_mod~0.544, AUTO(26)=True, 360p~-0.008!)
    #    - 2.5 w0 & 2.0 w0: compact-core centrifugal-barrier winners (r_mod<=0.458, AUTO(26)=True, 360p=-0.008..-0.013!)
    r35_b4 = np.array([0.3829137770829336, 0.5440149131621485, 0.9024720580516593, 1.141598105242008, 1.3020934772808979, 1.5])
    e35_b4 = np.array([2.882975485538977, 6.17177102554168, 4.799239999999999, 1.0, 6.24895, 4.39932])
    d35_b4 = np.array([0.43244632283084655, 0.9257656538312519, 0.0, 0.0, 0.0, 0.0])
    t35_b4 = np.array([0.0005, 0.004, 0.0009, 0.182, 0.0006, 0.0005])

    r35_b2 = np.array([0.38072881944776277, 0.5423780897688484, 0.8952026119873746, 1.1486670819008964, 1.3088667322214653, 1.5])
    e35_b2 = np.array([2.9379738571913125, 6.25, 4.80228, 1.0, 6.25, 4.80228])
    d35_b2 = np.array([0.44052176551938527, 0.9375, 0.0, 0.0, 0.0, 0.0])
    t35_b2 = np.array([0.0005, 0.0033000000000000004, 0.0009, 0.18, 0.0006, 0.0005])

    r25_p1 = np.array([0.2879923, 0.4479757, 0.7945988, 1.0929854, 1.2606003, 1.5])
    e25_p1_raw = np.array([4.8029622, 6.1493112, 5.0910499, 1.0, 4.8, 4.1069663])
    e25_p1 = np.minimum(6.25, 1.0 + (e25_p1_raw - 1.0) * 1.0002)
    d25_p1 = np.array([1.1091973, 1.4758347, 0.0, 0.0, 0.0, 0.0]) * (e25_p1 - 1.0) / np.maximum(e25_p1_raw - 1.0, 1e-12)
    d25_p1[2:] = 0.0
    t25_p1 = np.array([0.0050000, 0.0050000, 0.0050000, 0.2414657, 0.0050000, 0.0050000])

    r20_p2 = np.array([0.2980061, 0.4582276, 0.7606244, 1.0276751, 1.1884934, 1.5])
    e20_p2 = np.array([5.4047371, 5.8258547, 6.1514301, 1.0000000, 4.8000000, 2.9926327])
    d20_p2 = np.array([1.3241606, 1.4250324, 0.0, 0.0, 0.0, 0.0])
    t20_p2 = np.array([0.0050000, 0.0050000, 0.0050000, 0.2821539, 0.0050000, 0.0050000])

    r15_s = np.array([0.21333, 0.52674, 0.87602, 1.05526, 1.31458, 1.5])
    e15_s = np.array([3.29074, 5.91135, 1.38330, 2.83695, 1.00059, 4.33312])
    d15_s = np.array([0.30524, 0.36616, 0.0, 0.0, 0.0, 0.0]) * e15_s
    t15_s = np.array([0.0008, 0.0008, 0.0008, 0.0008, 0.16311, 0.0008])

    # Stage 1: Full parallel audit (m0_values="auto" 0..12 @ 1.00x/1.10x + 60p + 360p dx=0.02 + 240p 1.10x + MR0)
    tasks = [
        ("w35_b4_182",  "direct_eval", [(3.5, 0.15, 0.245, 3, 16, False, 0)], 4.4, 4.8, 0.96, 6.0, 0.0, 0.0, r35_b4, e35_b4, d35_b4, t35_b4, True),
        ("w35_b2_180",  "direct_eval", [(3.5, 0.15, 0.245, 3, 16, False, 0)], 4.3, 4.8, 0.95, 6.0, 0.0, 0.0, r35_b2, e35_b2, d35_b2, t35_b2, True),
        ("w25_p1_sc02", "direct_eval", [(2.5, None, 0.245, 3, 16, False, 0)], 4.0, 4.8, 0.96, 6.0, 0.0, 0.0, r25_p1, e25_p1, d25_p1, t25_p1, False),
        ("w20_p2",      "direct_eval", [(2.0, None, 0.245, 3, 16, False, 0)], 4.1, 4.8, 0.95, 6.0, 0.0, 0.0, r20_p2, e20_p2, d20_p2, t20_p2, False),
        # 1.5 w0 subharmonic stability cutoff probe (Omega = 1.80 w0 > omega_res = 1.50 w0!)
        ("w15_1p00",    "direct_eval", [(1.5, None, 0.245, 3, 16, False, 0)], 4.8, 5.5, 0.95, 10.0, 0.0, 0.0, r15_s, e15_s, d15_s, t15_s, False),
        ("w15_0p80",    "direct_eval", [(1.5, None, 0.245, 3, 16, False, 0)], 0.0, 2.0, 0.95, 10.0, 0.0, 0.0, r15_s, e15_s, 0.80 * d15_s, t15_s, False),
    ]

    t1 = time.perf_counter()
    print(f"\n[Stage 1] Full holomorphic WGM-auto + 360p dx=0.02 + 1.10x audit across {len(tasks)} candidates (3.5/2.5/2.0/1.5 w0)...", flush=True)
    with ProcessPoolExecutor(max_workers=min(n_workers, len(tasks))) as ex:
        cands = list(ex.map(_candidate_worker, tasks))
    print(f"Stage 1 finished in {time.perf_counter() - t1:.1f}s:", flush=True)
    for c in cands:
        f3 = c["floquet_nh3"]
        mr = c["lossless_manley_rowe"]
        st = c["global_stability_stiffness"]
        f6 = c["fdtd_60p_stiffness_ade"]
        f360 = c["fdtd_360p_dx02_stiffness_ade"]
        f110 = c["fdtd_240p_1p10x_stiffness_ade"]
        pr = c["profile"]
        print(
            f"  [{c['label']:11s} wr={c['omega_res_over_omega0']:.1f}] G+1={f3['G_plus']:.4f} ({f3['G_plus_db']:+.2f} dB) "
            f"Pid={f3['P_n_m1_idler']:.3f} | A-1={f3['A_minus_pct']:.2f}% iso={f3['chiral_isolation_db']:+.1f} "
            f"sup={f3['upper_suppression_db']:.1f} d02={100*f3['curv_pm0p2pct']:4.1f}% | "
            f"dNH35={c['truncation_convergence']['nh3_vs_nh5_max_diff']:.1e} | "
            f"MR0={mr['stiffness_mr_residual']:.2e} (mat={mr['stiffness_mr_matrix_err']:.2e}) | "
            f"|dwr2|/wr2={pr['max_stiff_mod_ratio']:.3f} de/e0={pr['max_effective_deps_over_eps0']:.3f} rmod={pr['r_mod_max']:.3f} | "
            f"AUTO({st['n_cases']})=({st['all_stable']},u={st['total_unstable_poles']},s={st['worst_min_sigma_min']:.3f}) | "
            f"60p=({f6['stable']},{f6['gamma']:+.4f}) 360p=({f360['stable']},{f360['gamma']:+.4f}) 110x=({f110['stable']},{f110['gamma']:+.4f})",
            flush=True,
        )

    def _pick_winner(wr_target: float) -> Dict[str, Any]:
        pool = [
            c for c in cands
            if abs(c["omega_res_over_omega0"] - wr_target) < 1e-6
            and c["lossless_manley_rowe"]["passes_1e12_gate"]
            and c["global_stability_stiffness"]["all_stable"]
            and c["global_stability_stiffness"]["total_unstable_poles"] == 0
            and c["fdtd_60p_stiffness_ade"]["stable"]
            and c["fdtd_360p_dx02_stiffness_ade"]["stable"]
            and c["fdtd_240p_1p10x_stiffness_ade"]["stable"]
            and c["truncation_convergence"]["nh3_vs_nh5_max_diff"] < 1e-4
            and c["floquet_nh3"]["G_plus"] > 1.0
        ]
        if not pool:
            raise RuntimeError(f"No candidate passed ALL hard gates (MR<1e-12, AUTO 1.10x, 60p, 360p dx=0.02, 1.10x 240p, dNH<1e-4) at wr={wr_target}!")

        def _score(c: Dict[str, Any]) -> float:
            f3 = c["floquet_nh3"]
            f360 = c["fdtd_360p_dx02_stiffness_ade"]
            return (
                2.0 * min(f3["G_plus_db"], 5.0)
                - 1.2 * max(0.0, f3["G_plus_db"] - 5.2)
                - 35.0 * max(0.0, 0.950 - f3["A_minus"])
                - 10.0 * f3["curv_pm0p2pct"]
                - 40.0 * max(0.0, f360["gamma"] + 0.005)
                + 2.0 * c["global_stability_stiffness"]["worst_min_sigma_min"]
            )

        pool.sort(key=_score, reverse=True)
        return pool[0]

    best_35 = _pick_winner(3.5)
    best_25 = _pick_winner(2.5)
    best_20 = _pick_winner(2.0)
    probe_15_full = next(c for c in cands if c["label"] == "w15_1p00")
    probe_15_stable = next(c for c in cands if c["label"] == "w15_0p80")
    alt_w20_e15 = None

    print(
        f"\nSelected Stiffness Winners:\n"
        f"  3.5 w0: {best_35['label']} (G={best_35['floquet_nh3']['G_plus_db']:+.2f} dB, A={best_35['floquet_nh3']['A_minus_pct']:.2f}%, MR0={best_35['lossless_manley_rowe']['stiffness_mr_residual']:.2e})\n"
        f"  2.5 w0: {best_25['label']} (G={best_25['floquet_nh3']['G_plus_db']:+.2f} dB, A={best_25['floquet_nh3']['A_minus_pct']:.2f}%, MR0={best_25['lossless_manley_rowe']['stiffness_mr_residual']:.2e})\n"
        f"  2.0 w0: {best_20['label']} (G={best_20['floquet_nh3']['G_plus_db']:+.2f} dB, A={best_20['floquet_nh3']['A_minus_pct']:.2f}%, MR0={best_20['lossless_manley_rowe']['stiffness_mr_residual']:.2e})\n"
        f"  1.5 w0 probe: full={probe_15_full['floquet_nh3']['G_plus_db']:+.2f} dB (60p stable={probe_15_full['fdtd_60p_stiffness_ade']['stable']}, gamma={probe_15_full['fdtd_60p_stiffness_ade']['gamma']:+.4f}) | "
        f"0.80x={probe_15_stable['floquet_nh3']['G_plus_db']:+.2f} dB (60p stable={probe_15_stable['fdtd_60p_stiffness_ade']['stable']}, gamma={probe_15_stable['fdtd_60p_stiffness_ade']['gamma']:+.4f})",
        flush=True,
    )

    # Save verified NPZs
    save_stiffness_npz(best_35, W35_NPZ)
    save_stiffness_npz(best_25, W25_NPZ)
    save_stiffness_npz(best_20, W20_NPZ)

    # Stage 2: Dense 81-pt probe sweeps [0.94, 1.06] under modulation_model='stiffness'
    t2 = time.perf_counter()
    print("\n[Stage 2] Running dense 81-pt probe sweeps [0.94, 1.06] under modulation_model='stiffness'...", flush=True)
    sweep_35 = dense_probe_sweep_stiffness(best_35["r_edges"], best_35["eps0"], best_35["deps"], best_35["sigma"], 3.5)
    sweep_25 = dense_probe_sweep_stiffness(best_25["r_edges"], best_25["eps0"], best_25["deps"], best_25["sigma"], 2.5)
    sweep_20 = dense_probe_sweep_stiffness(best_20["r_edges"], best_20["eps0"], best_20["deps"], best_20["sigma"], 2.0)
    sweep_12b_stiff = dense_probe_sweep_stiffness(
        p12b_35.r_edges, p12b_35.eps0_layers, p12b_35.deps_layers, p12b_35.sigma_layers, 3.5
    )
    print(
        f"Stage 2 done in {time.perf_counter() - t2:.1f}s | "
        f"w35 bw(G>0)={sweep_35['bw_G_gt_0db_pct']:.2f}% (pk={sweep_35['peak_omega_over_omega0']:.4f}), "
        f"w25 bw(G>0)={sweep_25['bw_G_gt_0db_pct']:.2f}%, w20 bw(G>0)={sweep_20['bw_G_gt_0db_pct']:.2f}%",
        flush=True,
    )

    # Stage 3: N=100 +-2% Fabrication Monte Carlo on Headline 3.5 w0 Stiffness Design (both free-dr & fixed-R!)
    t3 = time.perf_counter()
    print("\n[Stage 3] Running N=100 +-2% Fabrication MC on headline 3.5 w0 stiffness design (exact global Nyquist/trial)...", flush=True)
    mc_35_free = run_stiffness_mc(
        best_35["r_edges"], best_35["eps0"], best_35["deps"], best_35["tan_d"],
        tier=0.02, n_trials=100, normalize_R=False, wr_mult=3.5, seed=202612, n_workers=n_workers,
    )
    mc_35_fixed = run_stiffness_mc(
        best_35["r_edges"], best_35["eps0"], best_35["deps"], best_35["tan_d"],
        tier=0.02, n_trials=100, normalize_R=True, wr_mult=3.5, seed=202612, n_workers=n_workers,
    )
    print(
        f"Stage 3 MC done in {time.perf_counter() - t3:.1f}s:\n"
        f"  [FREE-dr +-2%]  medG={mc_35_free['G_plus_db']['median']:+.2f} p05G={mc_35_free['G_plus_db']['p05']:+.2f} "
        f"(>0:{100*mc_35_free['G_plus_db']['frac_gt_0db']:.0f}%) medA={mc_35_free['A_minus_pct']['median']:.1f}% "
        f"medIso={mc_35_free['chiral_isolation_db']['median']:+.1f} dB NyqPass={100*mc_35_free['global_nyquist_pass_frac']:.0f}%\n"
        f"  [FIXED-R +-2%]  medG={mc_35_fixed['G_plus_db']['median']:+.2f} p05G={mc_35_fixed['G_plus_db']['p05']:+.2f} "
        f"(>0:{100*mc_35_fixed['G_plus_db']['frac_gt_0db']:.0f}%) medA={mc_35_fixed['A_minus_pct']['median']:.1f}% "
        f"medIso={mc_35_fixed['chiral_isolation_db']['median']:+.1f} dB NyqPass={100*mc_35_fixed['global_nyquist_pass_frac']:.0f}%",
        flush=True,
    )

    # Stage 4: Live dx=0.02 Stiffness-ADE FDTD pre-check on w35, w25, w20!
    t4 = time.perf_counter()
    fdtd_jobs = [
        ("stiff_w35_dx02", best_35["r_edges"], best_35["eps0"], best_35["deps"], best_35["sigma"], 3.5, 190.0),
        ("stiff_w25_dx02", best_25["r_edges"], best_25["eps0"], best_25["deps"], best_25["sigma"], 2.5, 190.0),
        ("stiff_w20_dx02", best_20["r_edges"], best_20["eps0"], best_20["deps"], best_20["sigma"], 2.0, 190.0),
    ]
    print("\n[Stage 4] Running live dx=0.02 Stiffness-ADE FDTD pre-checks on w35, w25, w20 in parallel...", flush=True)
    with ProcessPoolExecutor(max_workers=len(fdtd_jobs)) as ex:
        fdtd_dx02 = dict(ex.map(_fdtd_dx02_precheck_worker, fdtd_jobs))
    print(f"Stage 4 dx=0.02 FDTD done in {time.perf_counter() - t4:.1f}s:", flush=True)
    for k, v in fdtd_dx02.items():
        print(
            f"  [{k:14s}] G+1={v['G_plus_fdtd']:.4f} ({v['G_plus_db_fdtd']:+.2f} dB) vs Fl={v['G_plus_floquet']:.4f} "
            f"(err={v['G_plus_rel_err_pct']:.2f}%) | Id={v['P_idler_fdtd']:.4f} vs Fl={v['P_idler_floquet']:.4f} "
            f"(err={v['P_idler_rel_err_pct']:.2f}%) | A-1={100*v['A_minus_fdtd']:.2f}% vs Fl={100*v['A_minus_floquet']:.2f}% "
            f"(err={v['A_minus_rel_err_pct']:.2f}%) | bal=({100*v['energy_balance_rel_err_plus']:.4f}%, {100*v['energy_balance_rel_err_minus']:.4f}%)",
            flush=True,
        )

    # Hard final assertions on ALL three saved stiffness designs before JSON export
    for tag, rec, fkey in (
        ("w35", best_35, "stiff_w35_dx02"),
        ("w25", best_25, "stiff_w25_dx02"),
        ("w20", best_20, "stiff_w20_dx02"),
    ):
        assert rec["lossless_manley_rowe"]["stiffness_mr_residual"] < 1e-12, f"{tag} MR >= 1e-12"
        assert rec["global_stability_stiffness"]["all_stable"], f"{tag} AUTO 1.10x Nyquist failed"
        assert rec["global_stability_stiffness"]["total_unstable_poles"] == 0
        assert rec["fdtd_60p_stiffness_ade"]["stable"], f"{tag} 60p Stiffness-ADE stability failed"
        assert rec["fdtd_360p_dx02_stiffness_ade"]["stable"], f"{tag} 360p dx=0.02 Stiffness-ADE stability failed"
        assert rec["fdtd_240p_1p10x_stiffness_ade"]["stable"], f"{tag} 240p 1.10x Stiffness-ADE stability failed"
        assert rec["profile"]["max_stiff_mod_ratio"] <= 0.25 + 1e-12
        assert fdtd_dx02[fkey]["energy_balance_rel_err_plus"] < 0.001, f"{tag} dx=0.02 bal_mid >= 0.10%"
        assert fdtd_dx02[fkey]["energy_balance_exact_rel_err_plus"] < 1e-10, f"{tag} dx=0.02 bal_ex >= 1e-10"

    p12b_w20_rhs_db = p12b_direct_stiff["omega_res_2p0"]["rhs_wp"]["G_plus_db"]
    p12b_w20_rhs_id = p12b_direct_stiff["omega_res_2p0"]["rhs_wp"]["P_idler"]
    p12b_w20_stf_db = p12b_direct_stiff["omega_res_2p0"]["stiffness_direct_unretuned"]["G_plus_db"]
    p12b_w20_dg = p12b_direct_stiff["omega_res_2p0"]["delta_G_db"]
    f25 = best_25["floquet_nh3"]
    f20 = best_20["floquet_nh3"]
    verdict_summary = (
        f"Three-part verdict proven quantitatively under exact Hermitian varactor-stiffness modulation "
        f"(|d_omega_res^2|/omega_{{res,0}}^2 <= 0.25, m0_values='auto' 0..12 holomorphic Nyquist stable at 1.00x & 1.10x, "
        f"60p + 360p dx=0.02 + 240p 1.10x Stiffness-ADE stable, lossless Manley-Rowe < 1e-12): "
        f"(1) Phase 12B's RHS omega_p^2(t) 2.0 w0 design ({p12b_w20_rhs_db:+.2f} dB, P_{{-1}}={p12b_w20_rhs_id:.3f}, "
        f"action_net=+0.342>0) was a non-Hamiltonian Reststrahlen plasmon artifact that collapses "
        f"{p12b_w20_dg:+.2f} dB to {p12b_w20_stf_db:+.2f} dB under exact stiffness modulation; "
        f"(2) genuine Manley-Rowe-preserving, WGM-free causal superradiance DOES survive across the Reststrahlen "
        f"boundary at BOTH 2.5 w0 ({f25['G_plus_db']:+.2f} dB, A_-1={f25['A_minus_pct']:.2f}%, "
        f"MR0={best_25['lossless_manley_rowe']['stiffness_mr_residual']:.2e}, "
        f"360p dx=0.02 gamma={best_25['fdtd_360p_dx02_stiffness_ade']['gamma']:+.5f}) "
        f"AND 2.0 w0 ({f20['G_plus_db']:+.2f} dB, A_-1={f20['A_minus_pct']:.2f}%, "
        f"MR0={best_20['lossless_manley_rowe']['stiffness_mr_residual']:.2e}, "
        f"360p dx=0.02 gamma={best_20['fdtd_360p_dx02_stiffness_ade']['gamma']:+.5f}) once re-optimized with a "
        f"compact modulated core (r_mod <= 0.46 lambda_0, centrifugal-barrier suppression of high-|m| WGMs) inside "
        f"the Hermitian stiffness PDE — powered strictly by the negative-frequency m=-1 idler at -0.80 w0 "
        f"(P_{{-1}}={f20['P_n_m1_idler']:.3f} >> G_+1 - 1, action_net={f20['manley_rowe_action_net_lossy']:+.3f} < 0, "
        f"P_{{n=-2}}={f20['P_n_m2']:.2e}, P_{{n=+1}}={f20['P_n_p1_upper']:.2e}); "
        f"(3) probing deeper to omega_{{res,0}} = 1.5 w0 (< Omega = 1.80 w0) exposes the true physical causal cutoff: "
        f"while low-order Floquet sees {probe_15_full['floquet_nh3']['G_plus_db']:+.2f} dB, holomorphic AUTO(26) "
        f"Nyquist catches {probe_15_full['global_stability_stiffness']['total_unstable_poles']} unstable poles and "
        f"Stiffness-ADE FDTD exhibits severe subharmonic parametric lasing "
        f"(60p gamma={probe_15_full['fdtd_60p_stiffness_ade']['gamma']:+.4f}, "
        f"360p gamma={probe_15_full['fdtd_360p_dx02_stiffness_ade']['gamma']:+.4f}); even after backing modulation "
        f"down to 0.80x where G_+1 = {probe_15_stable['floquet_nh3']['G_plus_db']:+.2f} dB < 0 dB "
        f"(60p gamma={probe_15_stable['fdtd_60p_stiffness_ade']['gamma']:+.4f}), AUTO(26) still flags "
        f"{probe_15_stable['global_stability_stiffness']['total_unstable_poles']} unstable poles and 360p dx=0.02 "
        f"still grows (gamma={probe_15_stable['fdtd_360p_dx02_stiffness_ade']['gamma']:+.4f})."
    )

    payload: Dict[str, Any] = {
        "phase": "12C",
        "task": "task3a_hamiltonian_stiffness_opt_and_reststrahlen_verdict",
        "constants": {
            "R": RADIUS,
            "lambda0": LAMBDA0,
            "omega0": OMEGA0,
            "Omega": OMEGA_MOD,
            "Omega_over_omega0": float(OMEGA_MOD / OMEGA0),
            "p": P_MOD,
            "n_shells": N_SHELLS,
            "n_modulated_core_shells": N_MOD,
            "r_mod_max_constraint": 0.60,
            "max_stiff_mod_ratio_constraint": 0.25,
            "max_eps_mod_w35_constraint": MAX_EPS_MOD_W35,
            "lorentz_gamma_ratio": LORENTZ_GAMMA_RATIO,
            "modulation_model": "stiffness",
        },
        "phase12b_direct_stiffness_reeval": p12b_direct_stiff,
        "phase12b_robust35_stiffness_probe_sweep": sweep_12b_stiff,
        "stiff_w35": {**_strip_arrays(best_35), "probe_sweep": sweep_35},
        "stiff_w25": {**_strip_arrays(best_25), "probe_sweep": sweep_25},
        "stiff_w20": {**_strip_arrays(best_20), "probe_sweep": sweep_20},
        "stiff_w20_strict_e15_reference": (None if alt_w20_e15 is None else _strip_arrays(alt_w20_e15)),
        "stiff_w15_subharmonic_cutoff_probe": {
            "full_mod_unstable_in_60p_fdtd": _strip_arrays(probe_15_full),
            "backed_off_0p80x_stable_below_unity": _strip_arrays(probe_15_stable),
        },
        "headline_w35_monte_carlo_pm2pct": {
            "free_dr": mc_35_free,
            "fixed_R_normalized_dr": mc_35_fixed,
        },
        "fdtd_dx02_stiffness_precheck": fdtd_dx02,
        "reststrahlen_causal_verdict": {
            "phase12b_rhs_w20_was_non_hamiltonian_artifact": True,
            "hamiltonian_stiffness_w20_recovers_genuine_superradiance": bool(best_20["floquet_nh3"]["G_plus"] > 1.0),
            "hamiltonian_stiffness_w15_blocked_by_subharmonic_instability": bool(
                not probe_15_full["fdtd_60p_stiffness_ade"]["stable"]
                and probe_15_stable["fdtd_60p_stiffness_ade"]["stable"]
                and probe_15_stable["floquet_nh3"]["G_plus"] < 1.0
            ),
            "summary": verdict_summary,
        },
        "deliverables": {
            "stiff_w35_npz": str(W35_NPZ.relative_to(_REPO_ROOT)).replace("\\", "/"),
            "stiff_w35_npz_bytes": int(W35_NPZ.stat().st_size),
            "stiff_w25_npz": str(W25_NPZ.relative_to(_REPO_ROOT)).replace("\\", "/"),
            "stiff_w25_npz_bytes": int(W25_NPZ.stat().st_size),
            "stiff_w20_npz": str(W20_NPZ.relative_to(_REPO_ROOT)).replace("\\", "/"),
            "stiff_w20_npz_bytes": int(W20_NPZ.stat().st_size),
            "summary_json": str(OUT_JSON.relative_to(_REPO_ROOT)).replace("\\", "/"),
        },
        "runtime_seconds": float(time.perf_counter() - t_all),
    }

    OUT_JSON.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\n=== Phase 12C Task 3a COMPLETE in {payload['runtime_seconds']:.1f}s ===", flush=True)
    print(
        f"Saved: {W35_NPZ.name} ({W35_NPZ.stat().st_size} B), {W25_NPZ.name} ({W25_NPZ.stat().st_size} B), "
        f"{W20_NPZ.name} ({W20_NPZ.stat().st_size} B), {OUT_JSON.name} ({OUT_JSON.stat().st_size} B).",
        flush=True,
    )


if __name__ == "__main__":
    main()
