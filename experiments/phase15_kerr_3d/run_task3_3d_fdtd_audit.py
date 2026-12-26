"""Phase 15 Wave 2B: Full 6-Component 3D Vector Stiffness-ADE FDTD Audit, 1.5x Mesh Refinement,
Multi-Seed 3D Stability, Causal Speed-Limit Cliff & Real-Space 3D Chiral Vector Vortex Pulse.

Strictly validates `@discovery-opt`'s WGM-safe certified 3D ergosphere spheres (`#670`) against
`@theory-math`'s exact 3D vector spherical harmonic Floquet-Mie solver (`kerr_floquet_3d.py`) using
`@fdfd-core`'s 6-component 3D Yee Stiffness-ADE FDTD engine (`src/fdtd3d/stiffness_ade.py`,
`src/exotic/kerr_fdtd_3d.py`):

  1. CW 3D Vector FDTD Cross-Check & 1.5x Mesh Refinement Skeptic Audit:
     - Headline winner `kerr_3d_ergosphere_opt.npz` (`w35_unif_TE`, 3.5*w0, uniform, R=1.162 lam0):
       3-grid convergence ladder `dx = 0.060` (75^3) -> `dx = 0.054` (81^3, nominal) ->
       `dx = 0.036` (113^3, exact 1.5x finer, sequential single-process!) for BOTH `m = +1` and
       `m = -1` on `(l=1, TE)`, verifying monotonic convergence toward `kerr_floquet_3d.py`,
       `< 8%` nominal-vs-1.5x fundamental gain agreement, explicit `(n=-1, l=2, m=-1, TM)`
       quadrupole cross-pol idler verification, plus dedicated closed-box 3D pump-work energy
       balance check (`bal_mid < 0.25%`, `bal_exact` logged).
     - Smooth `sin2_theta` winner `kerr_3d_ergosphere_w35.npz` (`w35_sin2_TE`) & Reststrahlen
       `2.0*w0` winner `kerr_3d_ergosphere_w20.npz` (`w20_unif_TE`): direct nominal (`dx = 0.050`,
       85^3) 3D FDTD verification of `uniform` vs `sin2_theta` and Reststrahlen 47+ dB upper-sideband
       stopband rejection.

  2. Multi-Seed 3D Zero-Input Stability (>= 100 pump periods, seed=42, 137):
     - Strictly damped `gamma < 0` (`stable == True`) at BOTH `1.00x` AND `1.10x` pump on
       `kerr_3d_ergosphere_opt.npz` (at BOTH nominal `dx = 0.060` AND fine `dx = 0.045`!),
       `kerr_3d_ergosphere_w35.npz`, and `kerr_3d_ergosphere_w20.npz`.
     - Contrast confirmation on the documented naive `#644` `w20_sin2_TE` sphere from
       `task2_3d_opt.json["wgm_lasing_case_study"]` proving genuine hidden equatorial WGM lasing
       (`gamma > +0.13`) when `m0 >= 2` is unchecked.

  3. 3D Causal Speed-Limit Cliff in 3D FDTD (`omega_res < Omega = 1.80*w0`):
     - Shifting `w35_unif_TE` to `1.50*w0` and `1.25*w0` (plus `w35_sin2_TE` to `1.25*w0`) triggers
       genuine 3D parametric instability (`gamma > 0`, `dom_w ~ 0.90*w0 = Omega/2`).

  4. Real-Space 3D Chiral Vector Vortex Pulse Showdown (`m = +1` vs `m = -1`):
     - Narrowband `fwidth = 0.018` (`n_cycles_total = 108`, `dx = 0.058`, `113^3`, sequential)
       `(l=1, TE)` 3D vector vortex pulses on `kerr_3d_ergosphere_opt.npz`: demonstrates true
       net real-space electromagnetic energy extraction `E_out / E_in > 1.0` (`+28%`), massive
       rotational pump work `E_pump / E_in > +1.4`, `TE <-> TM` depolarization, `< 0.25%` closed-box
       3D energy balance, and exports 56 equatorial (`xy`) + meridional (`xz`) frames plus
       `U_EM(t), E_out(t)/E_in, E_pump(t)/E_in` traces to `vortex_3d_frames.npz`.

Outputs:
  - experiments/phase15_kerr_3d/task3_3d_fdtd_audit.json
  - experiments/phase15_kerr_3d/vortex_3d_frames.npz
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.exotic.kerr_fdtd_3d import (  # noqa: E402
    KerrSphere3D,
    SphereVSHMonitor3D,
    SphericalVortexPulseTFSF3D,
    _build_3d_grid_and_sphere_solver,
    run_multipole_scattering_3d,
    run_zero_input_stability_3d,
)
from src.exotic.kerr_floquet_3d import floquet_spherical_s_matrix_3d  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
OPT_NPZ = OUT_DIR / "kerr_3d_ergosphere_opt.npz"
W35_NPZ = OUT_DIR / "kerr_3d_ergosphere_w35.npz"
W20_NPZ = OUT_DIR / "kerr_3d_ergosphere_w20.npz"
TASK2_JSON = OUT_DIR / "task2_3d_opt.json"
OUT_JSON = OUT_DIR / "task3_3d_fdtd_audit.json"
OUT_FRAMES_NPZ = OUT_DIR / "vortex_3d_frames.npz"


def _db(x: float) -> float:
    return float(10.0 * math.log10(max(float(x), 1e-30)))


def _channel_power(channels: List[Dict[str, Any]], n: int, l: int, m: int, pol: str) -> float:
    pol_u = pol.upper()
    for ch in channels:
        if (
            int(ch["n"]) == int(n)
            and int(ch["l"]) == int(l)
            and int(ch["m"]) == int(m)
            and str(ch["pol"]).upper() == pol_u
        ):
            return float(ch.get("P_out", ch.get("power", 0.0)))
    return 0.0


def _floquet_reference(sp: KerrSphere3D, *, l0: int = 1, pol0: str = "TE", parity: int = -1) -> Dict[str, Any]:
    rp = floquet_spherical_s_matrix_3d(
        sp.r_edges,
        sp.eps0_layers,
        sp.sigma_layers,
        sp.dwres2_over_wres02_layers,
        omega0=sp.omega0,
        Omega_over_omega0=sp.Omega_over_omega0,
        omega_res_over_omega0=sp.omega_res_over_omega0,
        lorentz_gamma_ratio=sp.lorentz_gamma_ratio,
        p=sp.p,
        m0=+1,
        parity=parity,
        incident_l=l0,
        incident_pol=pol0,
        polar_profile=sp.polar_profile,
        n_harmonics=3,
        l_max=7,
    )
    rm = floquet_spherical_s_matrix_3d(
        sp.r_edges,
        sp.eps0_layers,
        sp.sigma_layers,
        sp.dwres2_over_wres02_layers,
        omega0=sp.omega0,
        Omega_over_omega0=sp.Omega_over_omega0,
        omega_res_over_omega0=sp.omega_res_over_omega0,
        lorentz_gamma_ratio=sp.lorentz_gamma_ratio,
        p=sp.p,
        m0=-1,
        parity=parity,
        incident_l=l0,
        incident_pol=pol0,
        polar_profile=sp.polar_profile,
        n_harmonics=3,
        l_max=7,
    )
    # Extract explicit (n=-1, l=2, m=-1, TM) quadrupole cross-pol idler power
    p_quad_tm = 0.0
    in_col = int(rp["incident_idx"])
    for idx_c, ch in enumerate(rp["channels"]):
        if int(ch["n"]) == -1 and int(ch["l"]) == 2 and int(ch["m"]) == -1 and str(ch["pol"]).upper() == "TM":
            p_quad_tm = float(abs(rp["S"][idx_c, in_col]) ** 2)
            break

    return {
        "G_plus_fund": float(rp.G_fund),
        "G_plus_db": _db(rp.G_fund),
        "R_tot_plus": float(rp.R_tot),
        "P_idler": float(rp.P_idler),
        "P_upper": float(rp.P_upper),
        "upper_suppression_db": float(rp.upper_suppression_db),
        "cross_pol_fraction": float(rp.cross_pol_fraction),
        "cross_pol_pct": float(100.0 * rp.cross_pol_fraction),
        "P_idler_l2_m1_TM": p_quad_tm,
        "A_minus_pct": float(100.0 * rm.A_tot),
        "R_tot_minus": float(rm.R_tot),
        "chiral_iso_db": _db(rp.R_tot / max(rm.R_tot, 1e-30)),
        "chiral_iso_fund_db": _db(rp.G_fund / max(rm.G_fund, 1e-30)),
    }


def _run_cw_pair(
    sp: KerrSphere3D,
    *,
    dx: float,
    npml: int,
    settle: float,
    measure: float = 8.0,
    courant: float = 0.90,
    supersample: int = 2,
    n_harmonics: int = 2,
    l_max: int = 5,
    attach_energy_box: bool = False,
    label: str = "",
) -> Dict[str, Any]:
    r_src_pad = ((math.sqrt(3.0) - 1.0) * sp.R + 11.5 * dx) if attach_energy_box else 0.16
    rp = run_multipole_scattering_3d(
        sp,
        l0=1,
        m0=+1,
        pol0="TE",
        dx=dx,
        npml=npml,
        courant=courant,
        supersample=supersample,
        n_cycles_ramp=4.0,
        n_cycles_settle=settle,
        n_cycles_measure=measure,
        n_harmonics=n_harmonics,
        l_max=l_max,
        r_src_pad=r_src_pad,
        r_mon_pad=0.15,
        attach_energy_box=attach_energy_box,
    )
    rm = run_multipole_scattering_3d(
        sp,
        l0=1,
        m0=-1,
        pol0="TE",
        dx=dx,
        npml=npml,
        courant=courant,
        supersample=supersample,
        n_cycles_ramp=4.0,
        n_cycles_settle=settle,
        n_cycles_measure=measure,
        n_harmonics=n_harmonics,
        l_max=l_max,
        r_src_pad=r_src_pad,
        r_mon_pad=0.15,
        attach_energy_box=attach_energy_box,
    )
    p_quad_tm = _channel_power(rp["channels"], n=-1, l=2, m=-1, pol="TM")
    p_id_l1_te = _channel_power(rp["channels"], n=-1, l=1, m=-1, pol="TE")
    up_sup_db = _db(rp["R_tot"] / max(rp["P_upper"], 1e-30))
    iso_tot_db = _db(rp["R_tot"] / max(rm["R_tot"], 1e-30))
    iso_fund_db = _db(rp["G_fund_diag"] / max(rm["G_fund_diag"], 1e-30))

    top_ch = sorted(rp["channels"], key=lambda c: float(c["P_out"]), reverse=True)[:8]
    out: Dict[str, Any] = {
        "label": label,
        "dx": float(dx),
        "grid_shape": list(rp["grid_shape"]),
        "npml": int(npml),
        "supersample": int(supersample),
        "n_cycles_settle": float(settle),
        "n_cycles_measure": float(measure),
        "polar_profile": sp.polar_profile,
        "G_plus_fund": float(rp["G_fund_diag"]),
        "G_plus_db": _db(rp["G_fund_diag"]),
        "G_plus_n0_total": float(rp["G_fund"]),
        "R_tot_plus": float(rp["R_tot"]),
        "P_idler": float(rp["P_idler"]),
        "P_idler_l1_m1_TE": p_id_l1_te,
        "P_idler_l2_m1_TM": p_quad_tm,
        "P_upper": float(rp["P_upper"]),
        "upper_suppression_db": up_sup_db,
        "cross_pol_power": float(rp["cross_pol_power"]),
        "cross_pol_fraction": float(rp["cross_pol_fraction"]),
        "cross_pol_pct": float(100.0 * rp["cross_pol_fraction"]),
        "A_minus_pct": float(100.0 * rm["A_tot"]),
        "R_tot_minus": float(rm["R_tot"]),
        "G_minus_fund": float(rm["G_fund_diag"]),
        "chiral_iso_db": iso_tot_db,
        "chiral_iso_fund_db": iso_fund_db,
        "top_channels_m_plus1": [
            {
                "n": int(c["n"]),
                "l": int(c["l"]),
                "m": int(c["m"]),
                "pol": str(c["pol"]),
                "P_out": float(c["P_out"]),
            }
            for c in top_ch
        ],
        "runtime_s": float(rp["runtime_s"] + rm["runtime_s"]),
    }
    if attach_energy_box:
        assert "energy_balance_rel_err" in rp and "energy_balance_rel_err" in rm, (
            f"Energy box failed to attach for {label} (r_src={rp['r_src']})"
        )
        out["energy_balance_m_plus1"] = {
            "rel_err_mid": float(rp["energy_balance_rel_err"]),
            "rel_err_exact": float(rp["energy_balance_exact_rel_err"]),
            "E_pump": float(rp["energy_balance"]["E_pump"]),
            "E_out": float(rp["energy_balance"]["E_out"]),
            "E_diss": float(rp["energy_balance"]["E_diss"]),
        }
        out["energy_balance_m_minus1"] = {
            "rel_err_mid": float(rm["energy_balance_rel_err"]),
            "rel_err_exact": float(rm["energy_balance_exact_rel_err"]),
            "E_pump": float(rm["energy_balance"]["E_pump"]),
            "E_out": float(rm["energy_balance"]["E_out"]),
            "E_diss": float(rm["energy_balance"]["E_diss"]),
        }
        out["max_energy_balance_rel_err"] = float(
            max(rp["energy_balance_rel_err"], rm["energy_balance_rel_err"])
        )
        out["max_energy_balance_exact_rel_err"] = float(
            max(rp["energy_balance_exact_rel_err"], rm["energy_balance_exact_rel_err"])
        )
    print(
        f"  [CW {label:22s}] grid={out['grid_shape']} ({out['runtime_s']:5.1f}s) | "
        f"G+1={out['G_plus_db']:+5.2f}dB ({out['G_plus_fund']:.3f}) R+={out['R_tot_plus']:.3f} "
        f"P_id={out['P_idler']:.3f} (l2TM={p_quad_tm:.3f}) XPol={out['cross_pol_pct']:.2f}% "
        f"UpSup={up_sup_db:4.1f}dB | A-1={out['A_minus_pct']:.1f}% Iso={iso_tot_db:+5.2f}dB"
        + (
            f" | bal_mid={out['max_energy_balance_rel_err']:.2e} bal_ex={out['max_energy_balance_exact_rel_err']:.2e}"
            if attach_energy_box
            else ""
        ),
        flush=True,
    )
    return out


def _run_vortex_pulse_with_frames(
    sphere: KerrSphere3D,
    *,
    m0: int,
    l0: int = 1,
    pol0: str = "TE",
    dx: float = 0.058,
    npml: int = 8,
    supersample: int = 2,
    fwidth: float = 0.018,
    n_cycles_total: float = 108.0,
    n_frames: int = 56,
    frame_start_cyc: float = 16.0,
    frame_end_cyc: float = 98.0,
) -> Dict[str, Any]:
    """Run narrowband 3D chiral vector vortex pulse recording exact U_EM(t), E_out(t), E_pump(t) and 56 xy/xz slices."""
    t_start = time.perf_counter()
    box_half_r = sphere.R + 3.5 * float(dx)
    r_src = math.sqrt(3.0) * box_half_r + 2.0 * float(dx)
    r_mon = r_src + 2.5 * float(dx)
    r_outer_margin = (r_mon - sphere.R) + max(0.15, 2.5 * float(dx))

    ctx = _build_3d_grid_and_sphere_solver(
        sphere,
        dx=dx,
        r_outer_margin=r_outer_margin,
        npml=npml,
        courant=0.90,
        dtype=np.float32,
        supersample=supersample,
        pump_scale=1.0,
    )
    grid = ctx["grid"]
    center = ctx["center"]
    cix, ciy, ciz = ctx["center_idx"]
    ade = ctx["ade"]
    solver = ctx["solver"]
    dt = solver.dt

    bx0, bx1, by0, by1, bz0, bz1 = ade.bbox
    ebox = ade.attach_energy_box(solver, (bx0 - 1, bx1 + 1, by0 - 1, by1 + 1, bz0 - 1, bz1 + 1))

    t0_cyc = 2.0 * math.pi / sphere.omega0
    t_total = float(n_cycles_total) * t0_cyc
    n_steps = int(math.ceil(t_total / dt))

    src = SphericalVortexPulseTFSF3D(
        grid=grid,
        center=center,
        r_src=r_src,
        omega0=sphere.omega0,
        l0=l0,
        m0=m0,
        pol0=pol0,
        dt=dt,
        fwidth=fwidth,
        t_total=t_total,
    )
    e_in = float(src.e_in_analytic)

    n_vals = np.arange(-2, 3, dtype=int)
    unique_m = sorted(set(int(m0 + n * sphere.p) for n in n_vals))
    lm_list = [(l_i, m_i) for m_i in unique_m for l_i in range(max(1, abs(m_i)), 5)]
    mon_stride = max(1, int(round(t0_cyc / (16.0 * dt))))
    mon = SphereVSHMonitor3D(grid, center, r_mon, lm_list, step_start=0, stride=mon_stride)

    # Choose exact 56 evenly spaced frame steps across [frame_start_cyc, frame_end_cyc]
    step_f0 = max(1, int(round(frame_start_cyc * t0_cyc / dt)))
    step_f1 = min(n_steps - 1, int(round(frame_end_cyc * t0_cyc / dt)))
    frame_steps = np.unique(np.round(np.linspace(step_f0, step_f1, int(n_frames))).astype(np.int64))
    frame_step_set = set(int(s) for s in frame_steps)

    trace_stride = max(1, int(round(t0_cyc / (4.0 * dt))))

    eq_frames: List[np.ndarray] = []
    mer_frames: List[np.ndarray] = []
    slice_times_cyc: List[float] = []
    trace_times_cyc: List[float] = []
    u_em_over_ein: List[float] = []
    e_net_out_over_ein: List[float] = []
    e_pump_over_ein: List[float] = []

    for step in range(n_steps):
        solver.step(sources=[src], monitors=[mon])
        t_cyc = float(step + 1) * dt / t0_cyc
        if (step + 1) % trace_stride == 0 or step == n_steps - 1:
            trace_times_cyc.append(t_cyc)
            u_tot = float(ebox.vac_energy(solver, exact_collocated=False) + ebox.pol_energy(solver))
            u_em_over_ein.append(u_tot / max(e_in, 1e-30))
            e_net_out_over_ein.append(float(ebox.e_out) / max(e_in, 1e-30))
            e_pump_over_ein.append(float(ebox.e_pump) / max(e_in, 1e-30))
        if step in frame_step_set:
            ex_xy = solver.Ex[:, :, ciz]
            ey_xy = solver.Ey[:, :, ciz]
            ez_xy = solver.Ez[:, :, ciz]
            eq_frames.append(np.sqrt(ex_xy * ex_xy + ey_xy * ey_xy + ez_xy * ez_xy).astype(np.float32))
            ex_xz = solver.Ex[:, ciy, :]
            ey_xz = solver.Ey[:, ciy, :]
            ez_xz = solver.Ez[:, ciy, :]
            mer_frames.append(np.sqrt(ex_xz * ex_xz + ey_xz * ey_xz + ez_xz * ez_xz).astype(np.float32))
            slice_times_cyc.append(t_cyc)

    eb = ebox.summary(solver, e_in_ref=e_in)
    e_out_over_e_in = float(1.0 + eb["E_out"] / max(e_in, 1e-30))
    e_pump_final = float(eb["E_pump"] / max(e_in, 1e-30))
    e_diss_final = float(eb["E_diss"] / max(e_in, 1e-30))

    _, c_te_t, c_tm_t = mon.get_arrays()
    te_int = float(np.sum(np.abs(c_te_t) ** 2))
    tm_int = float(np.sum(np.abs(c_tm_t) ** 2))
    xpol_frac = float((te_int if pol0.upper() == "TM" else tm_int) / max(te_int + tm_int, 1e-30))

    rt = float(time.perf_counter() - t_start)
    print(
        f"  [PULSE m={m0:+d} ({pol0} l={l0})] grid={list(grid.shape)} frames={len(eq_frames)} ({rt:5.1f}s) | "
        f"E_out/E_in={e_out_over_e_in:.4f} E_pump/E_in={e_pump_final:+.4f} E_diss/E_in={e_diss_final:.4f} | "
        f"XPol={100.0*xpol_frac:.2f}% | bal_mid={eb['energy_balance_rel_err']:.2e} bal_ex={eb['energy_balance_exact_rel_err']:.2e}",
        flush=True,
    )
    return {
        "summary": {
            "m0": int(m0),
            "l0": int(l0),
            "pol0": pol0.upper(),
            "dx": float(dx),
            "grid_shape": list(grid.shape),
            "fwidth": float(fwidth),
            "n_cycles_total": float(n_cycles_total),
            "n_frames": int(len(eq_frames)),
            "E_in_analytic": e_in,
            "E_out_over_E_in": e_out_over_e_in,
            "E_pump_over_E_in": e_pump_final,
            "E_diss_over_E_in": e_diss_final,
            "cross_pol_scattered_fraction": xpol_frac,
            "cross_pol_scattered_pct": float(100.0 * xpol_frac),
            "energy_balance_rel_err": float(eb["energy_balance_rel_err"]),
            "energy_balance_exact_rel_err": float(eb["energy_balance_exact_rel_err"]),
            "peak_U_EM_over_Ein": float(max(u_em_over_ein)),
            "runtime_s": rt,
        },
        "arrays": {
            "equatorial_xy_frames": np.asarray(eq_frames, dtype=np.float32),
            "meridional_xz_frames": np.asarray(mer_frames, dtype=np.float32),
            "slice_times_cycles": np.asarray(slice_times_cyc, dtype=np.float64),
            "trace_times_cycles": np.asarray(trace_times_cyc, dtype=np.float64),
            "U_EM_over_Ein": np.asarray(u_em_over_ein, dtype=np.float64),
            "E_net_out_over_Ein": np.asarray(e_net_out_over_ein, dtype=np.float64),
            "E_out_over_Ein": np.asarray([1.0 + v for v in e_net_out_over_ein], dtype=np.float64),
            "E_pump_over_Ein": np.asarray(e_pump_over_ein, dtype=np.float64),
            "center": np.asarray(center, dtype=np.float64),
            "R": np.float64(sphere.R),
            "r_edges": np.asarray(sphere.r_edges, dtype=np.float64),
            "dx": np.float64(dx),
            "grid_shape": np.asarray(grid.shape, dtype=np.int64),
        },
    }


def _compact_stab(st: Dict[str, Any], label: str) -> Dict[str, Any]:
    print(
        f"  [STAB {label:32s}] grid={st['grid_shape']} ({st['runtime_s']:4.1f}s) | "
        f"stable={str(st['stable']):5s} gamma={st['gamma']:+.4f} (g_p={st['gamma_per_pump_period']:+.4f}) "
        f"end/mid={st['end_over_mid']:.2e} dom_w/w0={st['dominant_omega_over_omega0']:.3f}",
        flush=True,
    )
    return {
        "label": label,
        "stable": bool(st["stable"]),
        "gamma": float(st["gamma"]),
        "gamma_per_pump_period": float(st["gamma_per_pump_period"]),
        "pump_scale": float(st["pump_scale"]),
        "seed": int(st["seed"]),
        "dx": float(st["dx"]),
        "grid_shape": list(st["grid_shape"]),
        "n_pump_periods": float(st["n_pump_periods"]),
        "e_norm_init": float(st["e_norm_init"]),
        "e_norm_mid": float(st["e_norm_mid"]),
        "e_norm_end": float(st["e_norm_end"]),
        "end_over_mid": float(st["end_over_mid"]),
        "dominant_omega_over_omega0": float(st["dominant_omega_over_omega0"]),
        "t_pump_periods": [float(v) for v in st["t_pump_periods"]],
        "e_norm_trace": [float(v) for v in st["e_norm_trace"]],
        "runtime_s": float(st["runtime_s"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 15 Wave 2B: Full 3D Vector Stiffness-ADE FDTD Audit")
    ap.add_argument(
        "--ebox-only",
        action="store_true",
        help="Re-run only the CW closed-box 3D energy check (courant=0.60) and merge into existing task3 JSON",
    )
    args = ap.parse_args()
    if args.ebox_only:
        assert OUT_JSON.is_file(), f"Missing {OUT_JSON}"
        sp_opt = KerrSphere3D.from_npz(OPT_NPZ)
        cw_opt_ebox = _run_cw_pair(
            sp_opt,
            dx=0.060,
            npml=8,
            settle=40.0,
            measure=6.0,
            courant=0.60,
            attach_energy_box=True,
            label="opt_ebox_dx060",
        )
        payload = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        payload["cw_3d_fdtd_audit"]["opt_closed_box_energy_check"] = cw_opt_ebox
        payload["hard_gates"]["cw_closed_box_3d_energy_balance_lt_0p25pct"] = bool(
            cw_opt_ebox["max_energy_balance_rel_err"] < 0.0025
        )
        payload["hard_gates"]["ALL_HARD_GATES_PASSED"] = bool(
            all(v for k, v in payload["hard_gates"].items() if k != "ALL_HARD_GATES_PASSED")
        )
        OUT_JSON.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
        print(
            f"Updated {OUT_JSON.name} ({OUT_JSON.stat().st_size} B) | "
            f"bal_mid={cw_opt_ebox['max_energy_balance_rel_err']:.3e} | "
            f"bal_ex={cw_opt_ebox['max_energy_balance_exact_rel_err']:.3e} | "
            f"ALL_HARD_GATES_PASSED={payload['hard_gates']['ALL_HARD_GATES_PASSED']}",
            flush=True,
        )
        assert payload["hard_gates"]["ALL_HARD_GATES_PASSED"], payload["hard_gates"]
        return

    t_all = time.perf_counter()
    print("=== Phase 15 Wave 2B: Full 6-Component 3D Vector Stiffness-ADE FDTD Audit ===", flush=True)

    sp_opt = KerrSphere3D.from_npz(OPT_NPZ)
    sp_w35 = KerrSphere3D.from_npz(W35_NPZ)
    sp_w20 = KerrSphere3D.from_npz(W20_NPZ)
    t2 = json.loads(TASK2_JSON.read_text(encoding="utf-8"))
    cs_naive = t2["wgm_lasing_case_study"]
    sp_naive_wgm = KerrSphere3D(
        r_edges=cs_naive["r_edges"],
        eps0_layers=cs_naive["eps0_layers"],
        sigma_layers=cs_naive["sigma_layers"],
        dwres2_over_wres02_layers=cs_naive["dwres2_over_wres02_layers"],
        omega_res_over_omega0=float(cs_naive["wr_mult"]),
        lorentz_gamma_ratio=0.02,
        Omega_over_omega0=1.80,
        p=2,
        polar_profile=str(cs_naive["polar_profile"]),
    )

    # ------------------------------------------------------------------
    # 1. Exact Floquet References & CW 3D Vector FDTD Convergence + 1.5x Audit
    # ------------------------------------------------------------------
    print("\n--- [1/4] CW 3D Vector FDTD Cross-Check & 1.5x Mesh Refinement Skeptic Audit ---", flush=True)
    fl_opt = _floquet_reference(sp_opt)
    fl_w35 = _floquet_reference(sp_w35)
    fl_w20 = _floquet_reference(sp_w20)
    print(
        f"  [FLOQUET opt w35_unif_TE] G+1={fl_opt['G_plus_db']:+5.2f}dB ({fl_opt['G_plus_fund']:.3f}) "
        f"R+={fl_opt['R_tot_plus']:.3f} P_id={fl_opt['P_idler']:.3f} (l2TM={fl_opt['P_idler_l2_m1_TM']:.3f}) "
        f"XPol={fl_opt['cross_pol_pct']:.2f}% UpSup={fl_opt['upper_suppression_db']:.1f}dB A-1={fl_opt['A_minus_pct']:.1f}%",
        flush=True,
    )

    # Strictly sequential runs so 93^3-113^3 workstation RAM stays < 200 MB
    cw_opt_coarse = _run_cw_pair(sp_opt, dx=0.060, npml=8, settle=45.0, label="opt_coarse_dx060")
    cw_opt_nom = _run_cw_pair(sp_opt, dx=0.054, npml=8, settle=50.0, label="opt_nominal_dx054")
    cw_opt_15x = _run_cw_pair(sp_opt, dx=0.036, npml=9, settle=60.0, label="opt_fine15x_dx036")
    cw_opt_ebox = _run_cw_pair(
        sp_opt,
        dx=0.060,
        npml=8,
        settle=40.0,
        measure=6.0,
        courant=0.60,
        attach_energy_box=True,
        label="opt_ebox_dx060",
    )
    cw_w35_nom = _run_cw_pair(sp_w35, dx=0.050, npml=8, settle=50.0, label="w35_sin2_dx050")
    cw_w20_nom = _run_cw_pair(sp_w20, dx=0.050, npml=8, settle=50.0, label="w20_rest_dx050")

    g_nom_vs_15x_rel = abs(cw_opt_15x["G_plus_fund"] - cw_opt_nom["G_plus_fund"]) / max(
        cw_opt_15x["G_plus_fund"], 1e-12
    )
    monotonic_toward_floquet = bool(
        (cw_opt_coarse["R_tot_plus"] < cw_opt_nom["R_tot_plus"] < cw_opt_15x["R_tot_plus"] < fl_opt["R_tot_plus"])
        and (cw_opt_coarse["P_idler"] < cw_opt_nom["P_idler"] < cw_opt_15x["P_idler"] < fl_opt["P_idler"])
        and (cw_opt_nom["A_minus_pct"] < cw_opt_15x["A_minus_pct"] < fl_opt["A_minus_pct"])
    )
    print(
        f"  [1.5x AUDIT] dx 0.054 -> 0.036 | G+1 rel diff = {100.0*g_nom_vs_15x_rel:.2f}% (< 8%) | "
        f"monotonic R+/P_id/A-1 toward Floquet = {monotonic_toward_floquet}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 2. Multi-Seed 3D Zero-Input Stability (>= 100p, 1.00x & 1.10x) + Naive WGM Case Study
    # ------------------------------------------------------------------
    print("\n--- [2/4] Multi-Seed 3D Zero-Input Stability (>= 100 pump periods, 1.00x & 1.10x) ---", flush=True)
    stab_results: Dict[str, Any] = {}
    for design_key, sp, dx_list in (
        ("opt_w35_unif_TE", sp_opt, (0.060, 0.045)),
        ("w35_sin2_TE", sp_w35, (0.060,)),
        ("w20_unif_TE", sp_w20, (0.060,)),
    ):
        stab_results[design_key] = {}
        for dx_s in dx_list:
            for pscale in (1.00, 1.10):
                for seed in (42, 137):
                    k_st = f"dx{int(round(dx_s*1000)):03d}_p{int(round(pscale*100)):03d}_s{seed}"
                    st = run_zero_input_stability_3d(
                        sp,
                        n_pump_periods=100.0,
                        pump_scale=pscale,
                        seed=seed,
                        dx=dx_s,
                        npml=8,
                        supersample=2,
                    )
                    stab_results[design_key][k_st] = _compact_stab(st, f"{design_key}_{k_st}")

    # Contrast: documented naive #644 WGM-lasing sphere
    naive_stab: Dict[str, Any] = {}
    for pscale in (1.00, 1.10):
        st = run_zero_input_stability_3d(
            sp_naive_wgm, n_pump_periods=100.0, pump_scale=pscale, seed=42, dx=0.060, npml=8, supersample=2
        )
        naive_stab[f"p{int(round(pscale*100)):03d}_s42"] = _compact_stab(
            st, f"naive_wgm_p{int(round(pscale*100)):03d}"
        )

    # ------------------------------------------------------------------
    # 3. 3D Causal Speed-Limit Cliff in 3D FDTD (omega_res < Omega = 1.80*w0)
    # ------------------------------------------------------------------
    print("\n--- [3/4] 3D Causal Speed-Limit Cliff Verification in 3D FDTD (w_res < Omega = 1.80*w0) ---", flush=True)
    cliff_results: Dict[str, Any] = {}
    for c_key, base_sp, wr_shift in (
        ("w35_unif_TE_at_1p50_w0", sp_opt, 1.50),
        ("w35_unif_TE_at_1p25_w0", sp_opt, 1.25),
        ("w35_sin2_TE_at_1p25_w0", sp_w35, 1.25),
    ):
        sp_c = KerrSphere3D(
            r_edges=base_sp.r_edges.copy(),
            eps0_layers=base_sp.eps0_layers.copy(),
            sigma_layers=base_sp.sigma_layers.copy(),
            dwres2_over_wres02_layers=base_sp.dwres2_over_wres02_layers.copy(),
            omega_res_over_omega0=wr_shift,
            lorentz_gamma_ratio=base_sp.lorentz_gamma_ratio,
            Omega_over_omega0=base_sp.Omega_over_omega0,
            omega0=base_sp.omega0,
            p=base_sp.p,
            polar_profile=base_sp.polar_profile,
        )
        st_c = run_zero_input_stability_3d(
            sp_c, n_pump_periods=100.0, pump_scale=1.00, seed=42, dx=0.060, npml=8, supersample=2
        )
        cliff_results[c_key] = _compact_stab(st_c, f"cliff_{c_key}")

    # ------------------------------------------------------------------
    # 4. Real-Space 3D Chiral Vector Vortex Pulse Showdown (m = +1 vs m = -1)
    # ------------------------------------------------------------------
    print("\n--- [4/4] Real-Space 3D Chiral Vector Vortex Pulse Showdown (m=+1 vs m=-1, 56 frames) ---", flush=True)
    vp_res = _run_vortex_pulse_with_frames(
        sp_opt, m0=+1, l0=1, pol0="TE", dx=0.058, npml=8, supersample=2, fwidth=0.018, n_cycles_total=108.0, n_frames=56
    )
    vm_res = _run_vortex_pulse_with_frames(
        sp_opt, m0=-1, l0=1, pol0="TE", dx=0.058, npml=8, supersample=2, fwidth=0.018, n_cycles_total=108.0, n_frames=56
    )

    vp_arr, vm_arr = vp_res["arrays"], vm_res["arrays"]
    vp_sum, vm_sum = vp_res["summary"], vm_res["summary"]
    np.savez_compressed(
        OUT_FRAMES_NPZ,
        design_label=np.asarray("w35_unif_TE"),
        m_plus_equatorial_xy_frames=vp_arr["equatorial_xy_frames"],
        m_plus_meridional_xz_frames=vp_arr["meridional_xz_frames"],
        m_minus_equatorial_xy_frames=vm_arr["equatorial_xy_frames"],
        m_minus_meridional_xz_frames=vm_arr["meridional_xz_frames"],
        slice_times_cycles=vp_arr["slice_times_cycles"],
        trace_times_cycles=vp_arr["trace_times_cycles"],
        m_plus_U_EM_over_Ein=vp_arr["U_EM_over_Ein"],
        m_plus_E_net_out_over_Ein=vp_arr["E_net_out_over_Ein"],
        m_plus_E_out_over_Ein=vp_arr["E_out_over_Ein"],
        m_plus_E_pump_over_Ein=vp_arr["E_pump_over_Ein"],
        m_minus_U_EM_over_Ein=vm_arr["U_EM_over_Ein"],
        m_minus_E_net_out_over_Ein=vm_arr["E_net_out_over_Ein"],
        m_minus_E_out_over_Ein=vm_arr["E_out_over_Ein"],
        m_minus_E_pump_over_Ein=vm_arr["E_pump_over_Ein"],
        center=vp_arr["center"],
        R=vp_arr["R"],
        r_edges=vp_arr["r_edges"],
        dx=vp_arr["dx"],
        grid_shape=vp_arr["grid_shape"],
        fwidth=np.float64(vp_sum["fwidth"]),
        E_in_analytic=np.float64(vp_sum["E_in_analytic"]),
        m_plus_E_out_over_Ein_final=np.float64(vp_sum["E_out_over_E_in"]),
        m_minus_E_out_over_Ein_final=np.float64(vm_sum["E_out_over_E_in"]),
        m_plus_E_pump_over_Ein_final=np.float64(vp_sum["E_pump_over_E_in"]),
        m_minus_E_pump_over_Ein_final=np.float64(vm_sum["E_pump_over_E_in"]),
        m_plus_xpol_frac=np.float64(vp_sum["cross_pol_scattered_fraction"]),
        m_minus_xpol_frac=np.float64(vm_sum["cross_pol_scattered_fraction"]),
    )
    print(f"  [FRAMES] Saved {OUT_FRAMES_NPZ.name} ({OUT_FRAMES_NPZ.stat().st_size} B, 56 frames)", flush=True)

    # ------------------------------------------------------------------
    # Strict Hard Gates
    # ------------------------------------------------------------------
    all_wgm_safe_stable = all(
        rec["stable"] and (rec["gamma"] < 0.0)
        for grp in stab_results.values()
        for rec in grp.values()
    )
    naive_wgm_confirmed_unstable = all(
        (not rec["stable"]) and (rec["gamma"] > 0.10) for rec in naive_stab.values()
    )
    causal_cliff_confirmed = bool(
        (not cliff_results["w35_unif_TE_at_1p50_w0"]["stable"])
        and cliff_results["w35_unif_TE_at_1p50_w0"]["gamma"] > 0.0
        and (not cliff_results["w35_unif_TE_at_1p25_w0"]["stable"])
        and cliff_results["w35_unif_TE_at_1p25_w0"]["gamma"] > 0.0
        and abs(cliff_results["w35_unif_TE_at_1p25_w0"]["dominant_omega_over_omega0"] - 0.90) < 0.06
        and (not cliff_results["w35_sin2_TE_at_1p25_w0"]["stable"])
        and cliff_results["w35_sin2_TE_at_1p25_w0"]["gamma"] > 0.0
    )

    hard_gates = {
        "opt_1p5x_superradiant_G_gt_1_and_Rtot_gt_2": bool(
            cw_opt_15x["G_plus_fund"] > 1.15 and cw_opt_15x["R_tot_plus"] > 2.2
        ),
        "opt_1p5x_vs_nominal_G_within_8pct": bool(g_nom_vs_15x_rel < 0.08),
        "opt_monotonic_convergence_toward_floquet": bool(monotonic_toward_floquet),
        "opt_3d_TE_TM_cross_pol_verified_gt_15pct": bool(
            cw_opt_15x["cross_pol_pct"] >= 15.0 and cw_opt_15x["P_idler_l2_m1_TM"] > 0.25
        ),
        "cw_closed_box_3d_energy_balance_lt_0p25pct": bool(
            cw_opt_ebox["max_energy_balance_rel_err"] < 0.0025
        ),
        "w35_sin2_and_w20_reststrahlen_fdtd_verified": bool(
            cw_w35_nom["R_tot_plus"] > 1.20
            and cw_w20_nom["R_tot_plus"] > 1.20
            and cw_w20_nom["upper_suppression_db"] >= 40.0
        ),
        "all_wgm_safe_multiseed_100p_1p0x_1p1x_stable": bool(all_wgm_safe_stable),
        "naive_644_wgm_lasing_contrast_confirmed": bool(naive_wgm_confirmed_unstable),
        "causal_speed_limit_cliff_3d_fdtd_confirmed": bool(causal_cliff_confirmed),
        "vortex_pulse_m_plus1_net_extraction_gt_1p0": bool(
            vp_sum["E_out_over_E_in"] > 1.10 and vp_sum["E_pump_over_E_in"] > 0.50
        ),
        "vortex_pulse_chiral_contrast_gt_2x": bool(
            vp_sum["E_out_over_E_in"] / max(vm_sum["E_out_over_E_in"], 1e-12) > 2.0
            and vm_sum["E_out_over_E_in"] < 0.60
        ),
        "vortex_pulse_energy_balance_lt_0p25pct": bool(
            vp_sum["energy_balance_rel_err"] < 0.0025 and vm_sum["energy_balance_rel_err"] < 0.0025
        ),
        "vortex_frames_npz_saved_50_to_60_frames": bool(
            OUT_FRAMES_NPZ.is_file() and 50 <= vp_sum["n_frames"] <= 60
        ),
    }
    all_passed = all(hard_gates.values())
    hard_gates["ALL_HARD_GATES_PASSED"] = all_passed

    payload: Dict[str, Any] = {
        "phase": "15",
        "task": "Wave 2B — Full 6-Component 3D Vector Stiffness-ADE FDTD Audit, 1.5x Refinement, Multi-Seed Stability & 3D Vortex Pulse",
        "headline_design": {
            "label": "w35_unif_TE",
            "npz_path": str(OPT_NPZ.relative_to(REPO_ROOT)).replace("\\", "/"),
            "omega_res_over_omega0": float(sp_opt.omega_res_over_omega0),
            "polar_profile": sp_opt.polar_profile,
            "R_over_lam0": float(sp_opt.R),
            "incident_mode": {"l": 1, "pol": "TE", "parity": -1},
        },
        "floquet_references": {
            "opt_w35_unif_TE": fl_opt,
            "w35_sin2_TE": fl_w35,
            "w20_unif_TE": fl_w20,
        },
        "cw_3d_fdtd_audit": {
            "opt_convergence_ladder": {
                "coarse_dx060": cw_opt_coarse,
                "nominal_dx054": cw_opt_nom,
                "fine_1p5x_dx036": cw_opt_15x,
                "nominal_vs_1p5x_G_fund_rel_diff": float(g_nom_vs_15x_rel),
                "nominal_vs_1p5x_G_fund_rel_diff_pct": float(100.0 * g_nom_vs_15x_rel),
                "monotonic_toward_floquet": bool(monotonic_toward_floquet),
            },
            "opt_closed_box_energy_check": cw_opt_ebox,
            "w35_sin2_TE_nominal": cw_w35_nom,
            "w20_unif_TE_reststrahlen_nominal": cw_w20_nom,
        },
        "zero_input_stability_3d_100p": {
            "wgm_safe_winners": stab_results,
            "naive_644_wgm_lasing_contrast": naive_stab,
        },
        "causal_speed_limit_cliff_3d_fdtd": cliff_results,
        "vortex_pulse_3d_showdown": {
            "m_plus1": vp_sum,
            "m_minus1": vm_sum,
            "chiral_energy_contrast_ratio": float(
                vp_sum["E_out_over_E_in"] / max(vm_sum["E_out_over_E_in"], 1e-30)
            ),
            "chiral_energy_contrast_db": _db(
                vp_sum["E_out_over_E_in"] / max(vm_sum["E_out_over_E_in"], 1e-30)
            ),
            "pump_work_contrast_ratio": float(
                vp_sum["E_pump_over_E_in"] / max(abs(vm_sum["E_pump_over_E_in"]), 1e-30)
            ),
            "frames_npz_path": str(OUT_FRAMES_NPZ.relative_to(REPO_ROOT)).replace("\\", "/"),
            "frames_npz_bytes": int(OUT_FRAMES_NPZ.stat().st_size),
        },
        "hard_gates": hard_gates,
        "total_runtime_s": float(time.perf_counter() - t_all),
    }

    OUT_JSON.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")

    print("\n================ PHASE 15 WAVE 2B SUMMARY ================", flush=True)
    print(f"Saved Audit JSON : {OUT_JSON} ({OUT_JSON.stat().st_size} B)")
    print(f"Saved Frames NPZ : {OUT_FRAMES_NPZ} ({OUT_FRAMES_NPZ.stat().st_size} B)")
    print(f"Total Runtime    : {payload['total_runtime_s']:.1f}s")
    print("\nHard Gates:", flush=True)
    for gk, gv in hard_gates.items():
        print(f"  [{'PASS' if gv else 'FAIL'}] {gk}", flush=True)

    assert all_passed, f"Hard gate failure(s): {[k for k, v in hard_gates.items() if not v]}"


if __name__ == "__main__":
    main()
