"""Standalone Phase 15 3D Vector Kerr Superradiance & Open-Science Release Verification Suite.

Strict physics, numerical conservation, stability, figure, and metadata gates (0 skipped, 0 xfailed):
  1. Gate 1 — Exact 3D Vector VSH Floquet-Mie analytical gates:
     - Zero-modulation limit (dwres2 = 0) vs spherical Mie across TE & TM (l = 1..6): < 1e-14.
     - Full 24-case lossless 3D vector Manley-Rowe across 3.5/2.0 w0 x 3 polar profiles x
       m0 in {0, +1} x parity in {+1, -1}: |MR_net| < 1e-10, MR_mat < 1e-10, non-zero TE<->TM.
     - High-m analytical Riccati-Hankel Wronskian guard (m0 = 6, l_max = 8, zero RuntimeWarnings).
  2. Gate 2 — 3D Vector Hamiltonian Stiffness-ADE FDTD exact conservation & .npz integrity:
     - Live float64 closed-box Stiffness-ADE unit test: bal_exact < 1e-10.
     - Live float32 driven spinning-sphere closed-box test: bal_mid < 0.25%, bal_exact < 1e-4.
     - Exact KerrSphere3D .npz round-trip & physical bounds on opt, w35, and w20.
  3. Gate 3 — Live 3D FDTD stability (1.00x / 1.10x), causal speed-limit cliff, WGM Nyquist check
     & Wave 2A/2B audit telemetry integrity.
  4. Gate 4 — Standalone deliverables, publication figures, and open-science metadata sanity
     (CITATION.cff YAML/version/license string, pyproject.toml sync, no .zenodo.json, zero placeholders).
"""

from __future__ import annotations

import json
import math
import tomllib
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image

from src.exotic.black_hole_math import spherical_s_matrix_3d
from src.exotic.kerr_fdtd_3d import (
    KerrSphere3D,
    rasterize_kerr_sphere_3d,
    run_multipole_scattering_3d,
    run_zero_input_stability_3d,
)
from src.exotic.kerr_floquet_3d import floquet_spherical_s_matrix_3d, nyquist_stability_3d
from src.fdtd3d.grid import YeeGrid3D
from src.fdtd3d.solver import FDTD3DSolver
from src.fdtd3d.sources import GaussianPulse, PointDipole3D
from src.fdtd3d.stiffness_ade import StiffnessADE3D

REPO_ROOT = Path(__file__).resolve().parents[1]
P15_DIR = REPO_ROOT / "experiments" / "phase15_kerr_3d"
FIG_DIR = REPO_ROOT / "docs" / "figures"

OPT_NPZ = P15_DIR / "kerr_3d_ergosphere_opt.npz"
W35_NPZ = P15_DIR / "kerr_3d_ergosphere_w35.npz"
W20_NPZ = P15_DIR / "kerr_3d_ergosphere_w20.npz"
TASK1_JSON = P15_DIR / "task1_floquet_3d_gates.json"
TASK2_JSON = P15_DIR / "task2_3d_opt.json"
TASK3_JSON = P15_DIR / "task3_3d_fdtd_audit.json"
METRICS_P15_JSON = P15_DIR / "metrics_phase15_kerr_3d.json"
DASHBOARD_P15_PNG = P15_DIR / "phase15_kerr_3d_dashboard.png"
FIG_DASHBOARD_PNG = FIG_DIR / "phase15_kerr_3d_dashboard.png"
FIG_HERO_PNG = FIG_DIR / "kerr_3d_cycles_hero.png"

OMEGA0 = 2.0 * math.pi


def _assert_all_finite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{idx}]")


# ---------------------------------------------------------------------------
# Gate 1: Exact 3D Vector VSH Floquet-Mie, 24-Case Lossless MR & Wronskian Guard
# ---------------------------------------------------------------------------


def test_gate1_3d_vsh_floquet_mie_24case_manley_rowe_and_wronskian():
    # 1A. Zero-modulation limit (dwres2 = 0) vs spherical Mie across TE & TM (l = 1..6)
    r_edges = [0.35, 0.75, 1.15]
    eps0 = [5.5, 3.2, 2.1]
    sigma = [1.8, 0.6, 0.3]
    eps_complex = np.asarray(eps0, dtype=np.complex128) - 1j * np.asarray(sigma, dtype=np.float64) / OMEGA0
    mie_ref = spherical_s_matrix_3d(r_edges, eps_complex, k0=OMEGA0, l_max=6)

    max_te = 0.0
    max_tm = 0.0
    max_offdiag = 0.0
    for m0_t in (+1, 0):
        for par in (+1, -1):
            res = floquet_spherical_s_matrix_3d(
                r_edges,
                eps0,
                sigma,
                [0.0, 0.0, 0.0],
                omega0=OMEGA0,
                Omega_over_omega0=1.80,
                omega_res_over_omega0=3.5,
                lorentz_gamma_ratio=0.02,
                m0=m0_t,
                parity=par,
                n_harmonics=2,
                l_max=6,
            )
            S = res.S
            off = S - np.diag(np.diag(S))
            max_offdiag = max(max_offdiag, float(np.max(np.abs(off))))
            for ch in res.channels:
                if ch["n"] != 0:
                    continue
                k = ch["idx"]
                lv = ch["l"]
                s_ref = mie_ref.S_TE[lv - 1] if ch["pol"] == "TE" else mie_ref.S_TM[lv - 1]
                err = float(abs(S[k, k] - s_ref))
                if ch["pol"] == "TE":
                    max_te = max(max_te, err)
                else:
                    max_tm = max(max_tm, err)

    assert max_te < 1e-14, f"max|S_TE - Mie| = {max_te}"
    assert max_tm < 1e-14, f"max|S_TM - Mie| = {max_tm}"
    assert max_offdiag < 1e-14, f"max_offdiag = {max_offdiag}"

    # 1B. Full 24-case lossless 3D vector Manley-Rowe & TE <-> TM cross-polarization
    r_mr = [0.45, 0.90, 1.30]
    eps_mr = [3.5, 5.2, 2.0]
    sig_mr = [0.0, 0.0, 0.0]
    dw_mr = [0.18, 0.22, 0.0]
    n_cases = 0
    max_xpol = 0.0

    for wres_ratio in (3.5, 2.0):
        for prof in ("uniform", "sin2_theta", "equatorial_belt"):
            for m0_t in (0, +1):
                for par in (+1, -1):
                    res_mr = floquet_spherical_s_matrix_3d(
                        r_mr,
                        eps_mr,
                        sig_mr,
                        dw_mr,
                        omega0=OMEGA0,
                        Omega_over_omega0=1.80,
                        omega_res_over_omega0=wres_ratio,
                        lorentz_gamma_ratio=0.0,
                        m0=m0_t,
                        parity=par,
                        polar_profile=prof,
                        n_harmonics=2,
                        l_max=6,
                    )
                    assert abs(float(res_mr.manley_rowe_action_net)) < 1e-10
                    assert float(res_mr.manley_rowe_matrix_err) < 1e-10
                    max_xpol = max(max_xpol, float(res_mr.cross_pol_fraction))
                    n_cases += 1

    assert n_cases == 24
    assert max_xpol > 1e-2, f"Expected substantial 3D TE<->TM conversion, got max_xpol={max_xpol}"

    # 1C. High-m analytical Riccati-Hankel Wronskian guard (m0 = 6, l_max = 8, zero RuntimeWarnings)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        res_hi = floquet_spherical_s_matrix_3d(
            r_mr,
            eps_mr,
            sig_mr,
            dw_mr,
            omega0=OMEGA0,
            Omega_over_omega0=1.80,
            omega_res_over_omega0=2.0,
            lorentz_gamma_ratio=0.0,
            m0=6,
            parity=-1,
            polar_profile="sin2_theta",
            n_harmonics=2,
            l_max=8,
        )
    assert abs(float(res_hi.manley_rowe_action_net)) < 1e-10
    assert float(res_hi.manley_rowe_matrix_err) < 1e-10


# ---------------------------------------------------------------------------
# Gate 2: 3D Vector Hamiltonian Stiffness-ADE FDTD Conservation & .npz Integrity
# ---------------------------------------------------------------------------


def test_gate2_3d_stiffness_ade_fdtd_conservation_and_npz_integrity(tmp_path: Path):
    # 2A. Live float64 closed-box StiffnessADE3D unit test (ohmic + Lorentz + time-varying stiffness)
    sphere_unit = KerrSphere3D(
        r_edges=[0.22, 0.42],
        eps0_layers=[3.0, 2.4],
        sigma_layers=[0.4, 0.2],
        dwres2_over_wres02_layers=[0.18, 0.22],
        omega_res_over_omega0=2.8,
        lorentz_gamma_ratio=0.04,
        Omega_over_omega0=1.80,
        p=2,
        polar_profile="sin2_theta",
    )
    grid64 = YeeGrid3D(nx=26, ny=26, nz=26, dx=0.08, npml=6)
    center64 = (0.5 * grid64.nx * grid64.dx, 0.5 * grid64.ny * grid64.dy, 0.5 * grid64.nz * grid64.dz)
    rast = rasterize_kerr_sphere_3d(grid64, center64, sphere_unit, supersample=1, pad_cells=1)
    ade64 = StiffnessADE3D(
        rast["bbox"],
        rast["wp2_0_xyz"],
        rast["dwres2_cos_xyz"],
        rast["dwres2_sin_xyz"],
        omega_res_sq=sphere_unit.omega_res_sq,
        gamma_L=sphere_unit.gamma_L,
        Omega=sphere_unit.Omega,
        dtype=np.float64,
        pump_scale=1.0,
    )
    solver64 = FDTD3DSolver(
        grid64,
        eps=1.0,
        mu=1.0,
        sigma_e_xyz=rast["sigma_rem_xyz"],
        stiffness_ade=ade64,
        courant=0.80,
        dtype=np.float64,
    )
    ebox64 = ade64.attach_energy_box(solver64, (7, 19, 7, 19, 7, 19))
    dip = PointDipole3D(
        ix=13,
        iy=13,
        iz=13,
        component="Ez",
        waveform=GaussianPulse(omega0=OMEGA0, fwidth=0.45, t0=0.9),
    )
    solver64.run(55, sources=[dip])
    bal64 = ebox64.summary(solver64)
    assert bal64["E_src"] > 0.0
    assert bal64["E_diss"] > 0.0
    assert abs(bal64["E_pump"]) > 0.0
    assert bal64["energy_balance_exact_rel_err"] < 1e-10

    # 2B. Live float32 driven spinning-sphere closed-box energy test (< 0.25% mid, < 1e-4 exact)
    sphere_drv = KerrSphere3D(
        r_edges=[0.28, 0.52],
        eps0_layers=[2.8, 2.2],
        sigma_layers=[0.3, 0.1],
        dwres2_over_wres02_layers=[0.0, 0.22],
        omega_res_over_omega0=2.6,
        lorentz_gamma_ratio=0.03,
        Omega_over_omega0=1.80,
        p=2,
        polar_profile="sin2_theta",
    )
    res32 = run_multipole_scattering_3d(
        sphere_drv,
        l0=1,
        m0=+1,
        pol0="TE",
        dx=0.075,
        npml=8,
        courant=0.75,
        dtype=np.float32,
        supersample=1,
        n_cycles_ramp=2.0,
        n_cycles_settle=4.0,
        n_cycles_measure=2.0,
        n_harmonics=2,
        l_max=4,
        r_src_pad=0.80,
        r_mon_pad=0.18,
        attach_energy_box=True,
    )
    assert res32["energy_balance_rel_err"] < 0.0025
    assert res32["energy_balance_exact_rel_err"] < 1e-4

    # 2C. Exact .npz round-trip & physical bounds verification across all 3 saved winners
    for npz_path in (OPT_NPZ, W35_NPZ, W20_NPZ):
        assert npz_path.is_file(), f"Missing {npz_path}"
        sp = KerrSphere3D.from_npz(npz_path)
        raw = np.load(npz_path, allow_pickle=False)

        assert int(raw["incident_l"]) == 1
        assert str(raw["incident_pol"]) == "TE"
        assert int(raw["parity"]) == -1
        assert np.all(sp.eps0_layers >= 1.0) and np.all(sp.eps0_layers <= 6.25 + 1e-12)
        assert np.all(sp.sigma_layers >= 0.0)
        assert float(np.max(np.abs(sp.dwres2_over_wres02_layers))) <= 0.25 + 1e-12
        assert sp.lorentz_gamma_ratio >= 0.02 - 1e-12

        rt_path = tmp_path / f"rt_{npz_path.name}"
        sp.to_npz(rt_path)
        sp_rt = KerrSphere3D.from_npz(rt_path)
        assert np.allclose(sp.r_edges, sp_rt.r_edges, rtol=0.0, atol=1e-14)
        assert np.allclose(sp.eps0_layers, sp_rt.eps0_layers, rtol=0.0, atol=1e-14)
        assert np.allclose(sp.sigma_layers, sp_rt.sigma_layers, rtol=0.0, atol=1e-14)
        assert np.allclose(sp.dwres2_over_wres02_layers, sp_rt.dwres2_over_wres02_layers, rtol=0.0, atol=1e-14)
        assert sp.polar_profile == sp_rt.polar_profile
        assert abs(sp.omega_res_over_omega0 - sp_rt.omega_res_over_omega0) < 1e-14


# ---------------------------------------------------------------------------
# Gate 3: Live 3D FDTD Stability (1.00x/1.10x), Causal Cliff, Nyquist & Audits
# ---------------------------------------------------------------------------


def test_gate3_live_3d_fdtd_stability_causal_cliff_and_audit_telemetry():
    # 3A. Live 3D zero-input stability on kerr_3d_ergosphere_opt.npz (1.00x & 1.10x pump)
    opt = KerrSphere3D.from_npz(OPT_NPZ)
    for pscale in (1.00, 1.10):
        st = run_zero_input_stability_3d(
            opt,
            n_pump_periods=80.0,
            pump_scale=pscale,
            seed=42,
            dx=0.065,
        )
        assert st["stable"] is True, f"opt pump={pscale} unstable: {st}"
        assert float(st["gamma"]) < 0.0, f"opt pump={pscale} gamma={st['gamma']} >= 0"

    # 3B. Live 3D causal speed-limit cliff (omega_res = 1.25 w0 < Omega = 1.80 w0)
    cliff = KerrSphere3D(
        r_edges=opt.r_edges,
        eps0_layers=opt.eps0_layers,
        sigma_layers=opt.sigma_layers,
        dwres2_over_wres02_layers=opt.dwres2_over_wres02_layers,
        omega_res_over_omega0=1.25,
        lorentz_gamma_ratio=opt.lorentz_gamma_ratio,
        Omega_over_omega0=opt.Omega_over_omega0,
        p=opt.p,
        polar_profile=opt.polar_profile,
    )
    st_cliff = run_zero_input_stability_3d(
        cliff,
        n_pump_periods=100.0,
        pump_scale=1.00,
        seed=42,
        dx=0.065,
    )
    assert st_cliff["stable"] is False
    assert float(st_cliff["gamma"]) > 0.0

    # 3C. Live 3D Nyquist WGM stability sanity check (m0 = 5 equatorial WGM sector on damped opt sphere)
    nyq_opt = nyquist_stability_3d(
        opt.r_edges,
        opt.eps0_layers,
        opt.sigma_layers,
        opt.dwres2_over_wres02_layers,
        omega0=opt.omega0,
        Omega_over_omega0=opt.Omega_over_omega0,
        omega_res_over_omega0=opt.omega_res_over_omega0,
        lorentz_gamma_ratio=opt.lorentz_gamma_ratio,
        p=opt.p,
        polar_profile=opt.polar_profile,
        m0_values=(5,),
        parities=(-1,),
        pump_scales=(1.0,),
        n_harmonics=2,
        l_max=5,
        auto_l_max=True,
    )
    assert nyq_opt["all_stable"] is True
    assert int(nyq_opt["nyq_unstable"]) == 0

    # 3D. Task 2 JSON integrity: 13/13 gates, Full-m m0=0..6 Nyquist == 0, WGM case study
    t2 = json.loads(TASK2_JSON.read_text(encoding="utf-8"))
    _assert_all_finite(t2, "task2")
    assert t2["hard_gates"]["all_passed"] is True
    assert all(bool(v) for v in t2["hard_gates"].values())
    for camp_key, design_key in (
        ("campaign_3p5_w0", "w35_unif_TE"),
        ("campaign_3p5_w0", "w35_sin2_TE"),
        ("campaign_2p0_w0", "w20_unif_TE"),
    ):
        nyq = t2[camp_key][design_key]["nyquist_all_m_0_to_6"]
        assert nyq["all_stable"] is True
        assert int(nyq["nyq_unstable"]) == 0
        assert set(nyq["m0_values_checked"]) >= {0, 1, 2, 3, 4, 5, 6}
    assert "wgm_lasing_case_study" in t2 and t2["wgm_lasing_case_study"] is not None

    # 3E. Task 3 JSON integrity: 14/14 gates, 1.5x mesh < 8%, CW bal < 0.25%, 16/16 stability, vortex pulse, w20 UpSup
    t3 = json.loads(TASK3_JSON.read_text(encoding="utf-8"))
    _assert_all_finite(t3, "task3")
    assert t3["hard_gates"]["ALL_HARD_GATES_PASSED"] is True
    assert all(bool(v) for v in t3["hard_gates"].values())

    cw = t3["cw_3d_fdtd_audit"]
    assert float(cw["opt_convergence_ladder"]["nominal_vs_1p5x_G_fund_rel_diff_pct"]) < 8.0
    assert float(cw["opt_closed_box_energy_check"]["max_energy_balance_rel_err"]) < 0.0025
    assert float(cw["w20_unif_TE_reststrahlen_nominal"]["upper_suppression_db"]) > 40.0

    ws = t3["zero_input_stability_3d_100p"]["wgm_safe_winners"]
    n_checked = 0
    for design_runs in ws.values():
        for run_tag, rec in design_runs.items():
            assert rec["stable"] is True, f"Unstable WGM-safe run {run_tag}: {rec}"
            assert float(rec["gamma"]) < 0.0, f"Non-negative gamma in {run_tag}: {rec}"
            n_checked += 1
    assert n_checked >= 16

    vx = t3["vortex_pulse_3d_showdown"]
    assert float(vx["m_plus1"]["E_out_over_E_in"]) > 1.20
    assert float(vx["m_minus1"]["E_out_over_E_in"]) < 0.60
    assert float(vx["m_plus1"]["energy_balance_rel_err"]) < 0.0025
    assert float(vx["m_minus1"]["energy_balance_rel_err"]) < 0.0025


# ---------------------------------------------------------------------------
# Gate 4: Standalone Deliverables, Figures & Open-Science Metadata Integrity
# ---------------------------------------------------------------------------


def test_gate4_standalone_deliverables_figures_and_open_science_metadata():
    for path in (
        OPT_NPZ,
        W35_NPZ,
        W20_NPZ,
        TASK1_JSON,
        TASK2_JSON,
        TASK3_JSON,
        METRICS_P15_JSON,
        DASHBOARD_P15_PNG,
        FIG_DASHBOARD_PNG,
        FIG_HERO_PNG,
        REPO_ROOT / "LICENSE",
        REPO_ROOT / "CITATION.cff",
        REPO_ROOT / "README.md",
        REPO_ROOT / "REPRODUCE.md",
        REPO_ROOT / "pyproject.toml",
        REPO_ROOT / ".gitignore",
        REPO_ROOT / ".github" / "workflows" / "ci.yml",
    ):
        assert path.is_file(), f"Missing required standalone deliverable: {path}"

    # No .zenodo.json duplicate metadata (CITATION.cff is single source of truth)
    assert not (REPO_ROOT / ".zenodo.json").exists(), ".zenodo.json must not exist alongside CITATION.cff"

    assert DASHBOARD_P15_PNG.stat().st_size > 100_000
    assert FIG_DASHBOARD_PNG.stat().st_size > 100_000
    assert FIG_HERO_PNG.stat().st_size > 100_000
    with Image.open(FIG_HERO_PNG) as im:
        assert im.size == (1920, 1080)
        rgb = np.asarray(im.convert("RGB"), dtype=np.float64)
        luma = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
        assert float(np.mean(luma)) > 6.0 and float(np.std(luma)) > 10.0

    t1 = json.loads(TASK1_JSON.read_text(encoding="utf-8"))
    m15 = json.loads(METRICS_P15_JSON.read_text(encoding="utf-8"))
    _assert_all_finite(t1, "task1")
    _assert_all_finite(m15, "metrics_phase15")
    assert t1["hard_gates"]["all_passed"] is True
    assert m15["hard_gates"]["all_passed"] is True

    # Open-science metadata & CITATION.cff <-> pyproject.toml consistency
    pyproj = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    cff_text = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    cff = yaml.safe_load(cff_text)
    assert cff["cff-version"] == "1.2.0"
    assert isinstance(cff["license"], str) and cff["license"] == "MIT"
    assert str(cff["version"]) == str(pyproj["project"]["version"]) == "1.0.0"
    assert "ZacharySharp/kerr-superradiance-3d" in str(cff["repository-code"])

    # Zero placeholder strings in public-facing docs/metadata
    placeholder = "YOUR_GITHUB_" + "USERNAME"
    for doc_path in (
        REPO_ROOT / "README.md",
        REPO_ROOT / "REPRODUCE.md",
        REPO_ROOT / "CITATION.cff",
        REPO_ROOT / "pyproject.toml",
        REPO_ROOT / ".github" / "workflows" / "ci.yml",
    ):
        txt = doc_path.read_text(encoding="utf-8")
        assert placeholder not in txt, f"Placeholder found in {doc_path.name}"
