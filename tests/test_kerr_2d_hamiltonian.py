"""Phase 12C 2D Hamiltonian Stiffness-Modulated Kerr Superradiance Verification Suite.

Strict verification of exact Hermitian stiffness modulation vs non-Hamiltonian RHS modulation:
  1. Lossless Manley-Rowe conservation (< 1e-12) at 3.5 w0 and 2.0 w0 vs RHS violation (> 1e-3).
  2. High-resonance stiffness limit (< 1e-12) and passive Lorentz unitarity (|S| <= 1 + 1e-14).
  3. Live 2D Stiffness-ADE FDTD energy/pump-work conservation (< 0.25% mid, < 1e-11 exact)
     and Floquet agreement (< 3.5%) across 3.5 w0 and 2.0 w0.
  4. Saved Phase 12C baseline .npz designs, global 1.00x/1.10x Nyquist stability, and figures.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.exotic.kerr_fdtd_2d import KerrCylinder2D, run_chiral_wave_fdtd
from src.exotic.kerr_floquet_2d import (
    check_global_floquet_stability,
    compute_lorentz_ade_params,
    floquet_cylindrical_s_matrix,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PHASE12C_DIR = REPO_ROOT / "experiments" / "phase12c_2d_baseline"


def test_stiffness_lossless_manley_rowe_and_rhs_contrast():
    omega0 = 2.0 * math.pi
    Omega = 1.80 * omega0
    r_edges = np.array([0.55, 1.22], dtype=np.float64)
    eps0 = np.array([5.5, 4.5], dtype=np.float64)
    deps = np.array([0.0, 0.45], dtype=np.float64)
    sigma_zero = np.zeros_like(eps0)

    for wr_mult in (3.5, 2.0):
        res_stiff = floquet_cylindrical_s_matrix(
            r_edges,
            eps0,
            deps,
            sigma_zero,
            omega0=omega0,
            Omega=Omega,
            m0=+1,
            p=2,
            n_harmonics=3,
            lorentz_omega_res=wr_mult * omega0,
            gamma_L=0.0,
            modulation_model="stiffness",
        )
        p_out = np.asarray(res_stiff.P_out_n, dtype=np.float64)
        p_in = np.zeros_like(p_out)
        p_in[res_stiff.idx0] = 1.0
        omega_n = np.asarray(res_stiff.omega_n, dtype=np.float64)
        mr_explicit = abs(float(np.sum((p_out - p_in) / omega_n))) / (1.0 / omega0)
        assert mr_explicit < 1e-12, f"Stiffness MR explicit err {mr_explicit:.2e} >= 1e-12 at {wr_mult} w0"
        assert float(res_stiff.manley_rowe_residual) < 1e-12
        assert float(res_stiff.manley_rowe_matrix_err) < 1e-12

    # Non-Hamiltonian RHS omega_p^2(t) violates lossless Manley-Rowe at 2.0 w0 (Reststrahlen crossing)
    res_rhs_20 = floquet_cylindrical_s_matrix(
        r_edges,
        eps0,
        deps,
        sigma_zero,
        omega0=omega0,
        Omega=Omega,
        m0=+1,
        p=2,
        n_harmonics=3,
        lorentz_omega_res=2.0 * omega0,
        gamma_L=0.0,
        modulation_model="rhs_wp",
    )
    assert float(res_rhs_20.manley_rowe_residual) > 1e-3

    # Stiffness modulation depth guardrail (> 0.25 raises ValueError)
    with pytest.raises(ValueError):
        compute_lorentz_ade_params(
            [4.0],
            [0.0],
            [0.0],
            omega0=omega0,
            lorentz_omega_res=2.0 * omega0,
            gamma_L=0.0,
            modulation_model="stiffness",
            d_omega_res_sq_layers=[0.30 * (2.0 * omega0) ** 2],
            max_stiff_mod_ratio=0.25,
        )


def test_stiffness_high_resonance_limit_and_passive_unitarity():
    omega0 = 2.0 * math.pi
    Omega = 1.80 * omega0
    r_edges = np.array([0.55, 1.22], dtype=np.float64)
    eps0 = np.array([5.5, 4.5], dtype=np.float64)
    deps = np.array([0.0, 0.45], dtype=np.float64)
    sigma_zero = np.zeros_like(eps0)

    ref_stiff_disp = floquet_cylindrical_s_matrix(
        r_edges,
        eps0,
        deps,
        sigma_zero,
        omega0=omega0,
        Omega=Omega,
        m0=+1,
        p=2,
        n_harmonics=3,
        modulation_model="stiffness_dispersionless",
    )
    stiff_inf = floquet_cylindrical_s_matrix(
        r_edges,
        eps0,
        deps,
        sigma_zero,
        omega0=omega0,
        Omega=Omega,
        m0=+1,
        p=2,
        n_harmonics=3,
        lorentz_omega_res=1e8 * omega0,
        gamma_L=0.0,
        modulation_model="stiffness",
    )
    assert float(np.max(np.abs(stiff_inf.S_col0 - ref_stiff_disp.S_col0))) < 1e-12
    assert abs(float(stiff_inf.G_fund) - float(ref_stiff_disp.G_fund)) < 1e-12

    deps_tiny = 1e-7 * eps0
    disp_lin = floquet_cylindrical_s_matrix(r_edges, eps0, deps_tiny, sigma_zero, omega0=omega0, Omega=Omega, m0=+1, p=2, n_harmonics=3)
    stiff_tiny = floquet_cylindrical_s_matrix(
        r_edges,
        eps0,
        deps_tiny,
        sigma_zero,
        omega0=omega0,
        Omega=Omega,
        m0=+1,
        p=2,
        n_harmonics=3,
        lorentz_omega_res=1e8 * omega0,
        gamma_L=0.0,
        modulation_model="stiffness",
    )
    assert float(np.max(np.abs(stiff_tiny.S_col0 - disp_lin.S_col0))) < 1e-12

    deps_zero = np.zeros_like(eps0)
    for wr_mult in (3.5, 2.0):
        res_p = floquet_cylindrical_s_matrix(
            r_edges,
            eps0,
            deps_zero,
            sigma_zero,
            omega0=omega0,
            Omega=Omega,
            m0=+1,
            p=2,
            n_harmonics=3,
            lorentz_omega_res=wr_mult * omega0,
            lorentz_gamma_ratio=0.02,
            modulation_model="stiffness",
        )
        assert np.any(res_p.omega_n < 0.0) and np.any(res_p.omega_n > 0.0)
        assert float(np.max(np.abs(res_p.S_matrix))) <= 1.0 + 1e-14


def test_stiffness_ade_fdtd_poynting_and_floquet_agreement():
    m12c_path = PHASE12C_DIR / "metrics_phase12c_hamiltonian.json"
    assert m12c_path.is_file()
    m12c = json.loads(m12c_path.read_text(encoding="utf-8"))
    hg = m12c["hard_gates"]

    assert hg["all_passed"] is True
    assert hg["gate1_varactor_bounds_passed"] is True
    assert hg["gate2_lossless_manley_rowe_lt_1e12"] is True
    assert hg["gate3_poynting_passed"] is True
    assert float(hg["gate3_dx03_poynting_err"]) < 0.0025
    assert float(hg["gate3_dx02_poynting_err"]) < 0.0010
    assert float(hg["gate3_dx015_poynting_err"]) < 0.0005
    assert float(hg["gate3_dx015_exact_poynting_err"]) < 1e-11

    omega0 = 2.0 * math.pi
    Omega = 1.80 * omega0
    r_edges = np.array([0.50, 1.05], dtype=np.float64)
    eps0 = np.array([4.5, 3.0], dtype=np.float64)
    deps = np.array([0.0, 0.35], dtype=np.float64)
    sigma = np.array([2.0, 0.3], dtype=np.float64)
    cyl = KerrCylinder2D(r_edges=r_edges, eps0_layers=eps0, deps_layers=deps, sigma_layers=sigma, p=2, Omega=Omega, omega0=omega0)

    for wr_mult in (3.5, 2.0):
        wr = wr_mult * omega0
        for m0 in (+1, -1):
            fl = floquet_cylindrical_s_matrix(
                r_edges,
                eps0,
                deps,
                sigma,
                omega0=omega0,
                Omega=Omega,
                m0=m0,
                p=2,
                n_harmonics=3,
                lorentz_omega_res=wr,
                lorentz_gamma_ratio=0.02,
                modulation_model="stiffness",
            )
            fdtd = run_chiral_wave_fdtd(
                cyl,
                m0=m0,
                dx=0.02,
                n_cycles_ramp=4.0,
                n_cycles_settle=14.0,
                n_cycles_measure=10.0,
                n_harmonics=3,
                lorentz_omega_res=wr,
                lorentz_gamma_ratio=0.02,
                modulation_model="stiffness",
            )
            assert float(fdtd["energy_balance_rel_err"]) < 0.0025
            assert float(fdtd["energy_balance_exact_rel_err"]) < 1e-11
            assert abs(float(fdtd["G_fund"]) - float(fl.G_fund)) / max(float(fl.G_fund), 1e-12) < 0.035
            assert abs(float(fdtd["A_tot"]) - float(fl.A_tot)) / max(float(fl.A_tot), 1e-12) < 0.035
            if float(fl.P_idler) > 1e-3:
                assert abs(float(fdtd["P_idler"]) - float(fl.P_idler)) / float(fl.P_idler) < 0.035


def test_phase12c_varactor_bounds_nyquist_and_artifacts():
    for fname, wr_expected in (
        ("kerr_ergosphere_2d_stiff_w35.npz", 3.5),
        ("kerr_ergosphere_2d_stiff_w25.npz", 2.5),
        ("kerr_ergosphere_2d_stiff_w20.npz", 2.0),
    ):
        p_npz = PHASE12C_DIR / fname
        assert p_npz.is_file() and p_npz.stat().st_size > 1_000
        d = np.load(p_npz)
        assert int(np.asarray(d["n_shells"]).item()) == 6
        r_e = np.asarray(d["r_edges"], dtype=np.float64)
        dr = np.diff(np.concatenate(([0.0], r_e)))
        e0 = np.asarray(d["eps0_layers"], dtype=np.float64)
        dw2 = np.asarray(d["d_omega_res_sq_layers"], dtype=np.float64)
        stiff_ratio = np.asarray(d["stiff_mod_ratio_layers"], dtype=np.float64)
        td = np.asarray(d["tan_delta_layers"], dtype=np.float64)
        sig = np.asarray(d["sigma_layers"], dtype=np.float64)
        mu = np.asarray(d["mu_layers"], dtype=np.float64)
        r_out = float(np.asarray(d["r_outer"]).item())
        omega0 = float(np.asarray(d["omega0"]).item())
        Omega = float(np.asarray(d["Omega"]).item())
        wr_ratio = float(np.asarray(d["lorentz_omega_res_over_omega0"]).item())
        assert math.isclose(wr_ratio, wr_expected, rel_tol=1e-9)

        assert np.allclose(mu, 1.0, rtol=0.0, atol=1e-14)
        assert float(np.min(dr)) >= 0.10 * r_out - 1e-12
        assert float(np.min(e0)) >= 1.0 - 1e-12 and float(np.max(e0)) <= 6.25 + 1e-12
        assert float(np.min(td)) >= -1e-12 and float(np.max(td)) <= 1.5 + 1e-12
        assert float(np.max(np.abs(stiff_ratio))) <= 0.25 + 1e-12
        assert float(np.max(np.abs(dw2))) / ((wr_ratio * omega0) ** 2) <= 0.25 + 1e-12
        assert float(np.asarray(d["lossless_mr_residual"]).item()) < 1e-12

        stab = check_global_floquet_stability(
            r_e,
            e0,
            np.zeros_like(e0),
            sig,
            omega0=omega0,
            Omega=Omega,
            p=int(d["p"]),
            m0_values=(1, 0),
            mod_scales=(1.0, 1.10),
            lorentz_omega_res=wr_ratio * omega0,
            lorentz_gamma_ratio=float(d["lorentz_gamma_ratio"]),
            modulation_model="stiffness",
            d_omega_res_sq_layers=dw2,
            track_pole=False,
        )
        assert stab.all_stable is True and int(stab.total_unstable_poles) == 0

    m12c = json.loads((PHASE12C_DIR / "metrics_phase12c_hamiltonian.json").read_text(encoding="utf-8"))
    hg = m12c["hard_gates"]
    assert hg["gate4_all_global_nyquist_1p10x_stable"] is True
    assert hg["gate4_all_60p_zero_input_stable"] is True
    assert hg["gate4_all_360p_dx02_zero_input_stable"] is True

    for path, min_bytes in (
        (PHASE12C_DIR / "metrics_phase12c_hamiltonian.json", 50_000),
        (PHASE12C_DIR / "task1_rhs_forensics.json", 10_000),
        (PHASE12C_DIR / "phase12c_hamiltonian_audit.png", 50_000),
    ):
        assert path.is_file(), f"Missing Phase 12C deliverable: {path}"
        assert path.stat().st_size > min_bytes, f"Deliverable too small: {path}"
