"""Phase 15 Wave 1A — Exact 3D Vector Spherical Harmonic Floquet-Mie Verification Gates.

Runs all mandatory analytical gates on :mod:`src.exotic.kerr_floquet_3d`:
1. **Gate 1 — Zero-Modulation Exact Mie Limit (``dwres2 = 0``):**
   Multi-shell lossy dielectric sphere across BOTH TE and TM (``l = 1..6``) vs Phase 11
   :func:`src.exotic.black_hole_math.spherical_s_matrix_3d` (assert ``< 1e-12``; also
   checks direct Suzuki-4 ODE mode ``force_ode=True``).
2. **Gate 2 — Lossless 3D Vector Manley-Rowe Conservation (``gamma_L = 0, sigma = 0``):**
   Verifies scalar action residual AND full ``N_t x N_t`` matrix pseudo-unitarity
   ``max|S^H diag(w0/w_k) S - diag(w0/w_k)| < 1e-10`` across ``3.5 w0`` & ``2.0 w0``
   (Reststrahlen), ALL polar profiles (``uniform``, ``sin2_theta``, ``equatorial_belt``),
   and BOTH parities / ``m0 in {0, +1}``, plus explicit non-zero ``TE <-> TM``
   cross-polarization conversion.
3. **Gate 3 — Truncation Convergence (``N_H = 2 vs 3``, ``L_max = 5 vs 7``) & 3D Nyquist Stability:**
   Verifies ``kappa``-invariance of the holomorphic global determinant ratio, ``N_H`` &
   ``L_max`` convergence, ``nyq_unstable == 0`` on damped ``3.5 w0`` and ``2.0 w0`` spheres
   across BOTH parities ``(+1, -1)`` and ``m0 in {0, +1}`` at ``1.00x`` & ``1.10x`` pump,
   and ``nyq_unstable > 0`` with converged ``Im(omega_pole) < 0`` on the ``1.5 w0 < Omega``
   subharmonic cliff.

Writes ``experiments/phase15_kerr_3d/task1_floquet_3d_gates.json`` (strict ``allow_nan=False``).
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from src.exotic.black_hole_math import spherical_s_matrix_3d
from src.exotic.kerr_floquet_3d import (
    _build_shell_r_grid,
    _build_vsh_basis,
    _exterior_vacuum_match,
    _prepare_3d_sphere_inputs,
    _propagate_sphere_interior,
    _slogdet_complex,
    floquet_spherical_s_matrix_3d,
    nyquist_stability_3d,
    polar_profile_fn,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "experiments" / "phase15_kerr_3d"
OUT_JSON = OUT_DIR / "task1_floquet_3d_gates.json"
OMEGA0 = 2.0 * math.pi


def run_gate1_zero_modulation_mie() -> Dict[str, Any]:
    """Gate 1: Zero-modulation (dwres2 = 0) exact match vs Phase 11 spherical_s_matrix_3d (l = 1..6)."""
    r_edges = [0.35, 0.75, 1.15]
    eps0 = [5.5, 3.2, 2.1]
    sigma = [1.8, 0.6, 0.3]
    eps_complex = np.asarray(eps0, dtype=np.complex128) - 1j * np.asarray(sigma, dtype=np.float64) / OMEGA0
    mie_ref = spherical_s_matrix_3d(r_edges, eps_complex, k0=OMEGA0, l_max=6)

    modes: Dict[str, Any] = {}
    for mode_name, force_ode in (("analytical_unmodulated", False), ("suzuki4_ode_forced", True)):
        max_te = 0.0
        max_tm = 0.0
        max_offdiag = 0.0
        per_l_te: Dict[str, float] = {}
        per_l_tm: Dict[str, float] = {}
        runtimes_ms: List[float] = []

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
                    force_ode=force_ode,
                )
                runtimes_ms.append(res.runtime_s * 1e3)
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
                        per_l_te[str(lv)] = max(per_l_te.get(str(lv), 0.0), err)
                    else:
                        max_tm = max(max_tm, err)
                        per_l_tm[str(lv)] = max(per_l_tm.get(str(lv), 0.0), err)

        modes[mode_name] = {
            "max_S_TE_err": max_te,
            "max_S_TM_err": max_tm,
            "max_offdiag_err": max_offdiag,
            "per_l_TE_err": per_l_te,
            "per_l_TM_err": per_l_tm,
            "mean_runtime_ms": float(np.mean(runtimes_ms)),
        }

    an = modes["analytical_unmodulated"]
    od = modes["suzuki4_ode_forced"]
    passed = (
        an["max_S_TE_err"] < 1e-12
        and an["max_S_TM_err"] < 1e-12
        and an["max_offdiag_err"] < 1e-12
        and od["max_S_TE_err"] < 1e-4
        and od["max_S_TM_err"] < 1e-4
    )
    return {
        "passed": bool(passed),
        "r_edges": r_edges,
        "eps0_layers": eps0,
        "sigma_layers": sigma,
        "modes": modes,
    }


def run_gate2_lossless_manley_rowe() -> Dict[str, Any]:
    """Gate 2: Lossless 3D vector Manley-Rowe conservation & TE <-> TM conversion across all profiles."""
    r_edges = [0.45, 0.90, 1.30]
    eps0 = [3.5, 5.2, 2.0]
    sigma = [0.0, 0.0, 0.0]
    dw_frac = [0.18, 0.22, 0.0]

    cases: List[Dict[str, Any]] = []
    max_mr_net = 0.0
    max_mr_mat = 0.0
    max_xpol_frac = 0.0
    min_xpol_uniform = float("inf")
    min_xpol_sin2 = float("inf")

    for wr_mul in (3.5, 2.0):
        for prof in ("uniform", "sin2_theta", "equatorial_belt"):
            for m0_t in (+1, 0):
                for par in (+1, -1):
                    res = floquet_spherical_s_matrix_3d(
                        r_edges,
                        eps0,
                        sigma,
                        dw_frac,
                        omega0=OMEGA0,
                        Omega_over_omega0=1.80,
                        omega_res_over_omega0=wr_mul,
                        gamma_L=0.0,
                        m0=m0_t,
                        parity=par,
                        polar_profile=prof,
                        n_harmonics=2,
                        l_max=6,
                    )
                    mr_net = abs(float(res.manley_rowe_action_net))
                    mr_mat = float(res.manley_rowe_matrix_err)
                    max_mr_net = max(max_mr_net, mr_net)
                    max_mr_mat = max(max_mr_mat, mr_mat)
                    max_xpol_frac = max(max_xpol_frac, float(res.cross_pol_fraction))
                    if prof == "uniform":
                        min_xpol_uniform = min(min_xpol_uniform, float(res.P_cross_pol))
                    elif prof == "sin2_theta":
                        min_xpol_sin2 = min(min_xpol_sin2, float(res.P_cross_pol))

                    cases.append(
                        {
                            "omega_res_over_omega0": float(wr_mul),
                            "polar_profile": prof,
                            "m0": int(m0_t),
                            "parity": int(par),
                            "incident_pol": str(res.incident_pol),
                            "incident_l": int(res.incident_l),
                            "n_channels": int(res.n_channels),
                            "G_fund": float(res.G_fund),
                            "G_fund_db": float(res.G_fund_db),
                            "P_idler": float(res.P_idler),
                            "P_upper": float(res.P_upper),
                            "P_cross_pol": float(res.P_cross_pol),
                            "cross_pol_fraction": float(res.cross_pol_fraction),
                            "manley_rowe_action_net_abs": mr_net,
                            "manley_rowe_matrix_err": mr_mat,
                            "runtime_ms": float(res.runtime_s * 1e3),
                        }
                    )

    passed = (
        max_mr_net < 1e-10
        and max_mr_mat < 1e-10
        and min_xpol_uniform > 1e-5
        and min_xpol_sin2 > 1e-5
        and max_xpol_frac > 0.05
    )
    return {
        "passed": bool(passed),
        "n_cases": len(cases),
        "max_manley_rowe_action_net_abs": max_mr_net,
        "max_manley_rowe_matrix_err": max_mr_mat,
        "max_cross_pol_fraction": max_xpol_frac,
        "min_P_cross_pol_uniform": min_xpol_uniform,
        "min_P_cross_pol_sin2": min_xpol_sin2,
        "cases": cases,
    }


def _nyquist_worker(
    args: Tuple[str, List[float], List[float], List[float], List[float], float, str, int, int, float, bool]
) -> Dict[str, Any]:
    tag, r_e, eps0, sig, dw, wr_mul, prof, m0_v, par_v, sc, track_p = args
    st = nyquist_stability_3d(
        r_e,
        eps0,
        sig,
        dw,
        omega0=OMEGA0,
        Omega_over_omega0=1.80,
        omega_res_over_omega0=wr_mul,
        lorentz_gamma_ratio=0.02,
        polar_profile=prof,
        m0_values=(m0_v,),
        parities=(par_v,),
        pump_scales=(sc,),
        n_harmonics=2,
        l_max=5,
        n_sub_per_shell=10,
        track_pole=track_p,
    )
    k_only = next(iter(st.cases.keys()))
    c = st.cases[k_only]
    return {
        "tag": tag,
        "key": k_only,
        "m0": int(m0_v),
        "parity": int(par_v),
        "pump_scale": float(sc),
        "n_unstable_poles": int(c.n_unstable_poles),
        "nyquist_winding_raw": float(c.nyquist_winding_raw),
        "min_sigma_min": float(c.min_sigma_min),
        "min_inv_S_norm": float(c.min_inv_S_norm),
        "pole_re_over_w0": (float(c.nearest_pole.real / OMEGA0) if c.nearest_pole is not None else None),
        "pole_im_over_w0": (float(c.nearest_pole.imag / OMEGA0) if c.nearest_pole is not None else None),
        "pole_converged": bool(c.pole_converged),
        "stable": bool(c.stable),
        "runtime_s": float(c.runtime_s),
    }


def run_gate3_convergence_and_nyquist() -> Dict[str, Any]:
    """Gate 3: Truncation convergence (NH=2 vs 3, Lmax=5 vs 7), kappa-invariance, and 3D Nyquist stability."""
    r_damped = [0.35, 0.85, 1.25]
    eps_damped = [4.0, 5.2, 2.2]
    sig_damped = [1.5, 0.25, 0.15]
    dw_damped = [0.0, 0.22, 0.0]

    # 3A. Exact kappa-invariance of holomorphic global determinant ratio F(w) = Delta_mod / Delta_0
    r_arr, e0_arr, _, ade1 = _prepare_3d_sphere_inputs(
        r_damped, eps_damped, sig_damped, dw_damped, None,
        omega0=OMEGA0, omega_res=2.0 * OMEGA0, lorentz_gamma_ratio=0.02, gamma_L=None,
        max_stiff_mod_ratio=None, validate=True,
    )
    _, _, _, ade0 = _prepare_3d_sphere_inputs(
        r_damped, eps_damped, sig_damped, [0.0, 0.0, 0.0], None,
        omega0=OMEGA0, omega_res=2.0 * OMEGA0, lorentz_gamma_ratio=0.02, gamma_L=None,
        max_stiff_mod_ratio=None, validate=True,
    )
    basis_k = _build_vsh_basis(1, 2, 2, 5, +1, 20)
    g_k = polar_profile_fn("sin2_theta", basis_k["sin_q"])
    rg_fix = [None, _build_shell_r_grid(0.35, 0.85, 6.0 * OMEGA0, 2.5, 5, 10, False), None]
    w_c = complex(0.92 * OMEGA0, -0.07 * OMEGA0)
    wn = w_c + basis_k["n_vals"].astype(np.complex128) * (1.80 * OMEGA0)
    wt = wn[basis_k["t_h_idx"]]
    vals_k = []
    for kap in (OMEGA0, 2.3 * OMEGA0):
        R1, ld1 = _propagate_sphere_interior(
            r_arr, e0_arr, ade1, basis_k, wn, g_k, kap, r_grids_fixed=rg_fix, track_logdet=True, zero_mod=False, use_expm=True
        )
        _, M1, _ = _exterior_vacuum_match(R1, basis_k, wt, float(r_arr[-1]), kap, need_S=False)
        R0, ld0 = _propagate_sphere_interior(
            r_arr, e0_arr, ade0, basis_k, wn, g_k, kap, r_grids_fixed=rg_fix, track_logdet=True, zero_mod=True, use_expm=True
        )
        _, M0, _ = _exterior_vacuum_match(R0, basis_k, wt, float(r_arr[-1]), kap, need_S=False)
        vals_k.append((ld1 + _slogdet_complex(M1)) - (ld0 + _slogdet_complex(M0)))
    dk = vals_k[0] - vals_k[1]
    kappa_re_err = abs(float(dk.real))
    kappa_im_err = abs(float((dk.imag + math.pi) % (2.0 * math.pi) - math.pi))

    # 3B. Truncation convergence: N_H = 2 vs 3 and L_max = 5 vs 7 vs 9 for BOTH uniform & sin2_theta
    conv_table: Dict[str, List[Dict[str, Any]]] = {}
    max_nh_diff = 0.0
    lmax_diffs: Dict[str, Dict[str, float]] = {}
    for prof in ("uniform", "sin2_theta"):
        rows: List[Dict[str, Any]] = []
        by_key: Dict[Tuple[int, int], Dict[str, Any]] = {}
        for nh_t, lm_t in ((2, 5), (3, 5), (2, 7), (3, 7), (3, 9)):
            res = floquet_spherical_s_matrix_3d(
                r_damped,
                eps_damped,
                sig_damped,
                dw_damped,
                omega0=OMEGA0,
                Omega_over_omega0=1.80,
                omega_res_over_omega0=2.0,
                lorentz_gamma_ratio=0.02,
                m0=+1,
                parity=+1,
                polar_profile=prof,
                n_harmonics=nh_t,
                l_max=lm_t,
            )
            row = {
                "n_harmonics": int(nh_t),
                "l_max": int(lm_t),
                "n_channels": int(res.n_channels),
                "G_fund": float(res.G_fund),
                "G_fund_db": float(res.G_fund_db),
                "P_idler": float(res.P_idler),
                "P_upper": float(res.P_upper),
                "P_cross_pol": float(res.P_cross_pol),
                "runtime_ms": float(res.runtime_s * 1e3),
            }
            rows.append(row)
            by_key[(nh_t, lm_t)] = row
        conv_table[prof] = rows
        max_nh_diff = max(
            max_nh_diff,
            abs(by_key[(2, 5)]["G_fund"] - by_key[(3, 5)]["G_fund"]),
            abs(by_key[(2, 7)]["G_fund"] - by_key[(3, 7)]["G_fund"]),
        )
        lmax_diffs[prof] = {
            "dG_5_vs_7": float(abs(by_key[(3, 5)]["G_fund"] - by_key[(3, 7)]["G_fund"])),
            "dG_7_vs_9": float(abs(by_key[(3, 7)]["G_fund"] - by_key[(3, 9)]["G_fund"])),
        }

    # 3C. Parallel 3D Nyquist stability checks:
    #   - Damped 3.5w0 sphere (8 sectors: m0 in {0,+1}, par in {+1,-1}, scale in {1.00, 1.10}) -> nyq_unstable == 0
    #   - Damped 2.0w0 sphere (8 sectors: m0 in {0,+1}, par in {+1,-1}, scale in {1.00, 1.10}) -> nyq_unstable == 0
    #   - 1.5w0 < Omega=1.80w0 subharmonic cliff sphere (4 sectors at 1.00x) -> nyq_unstable > 0!
    r_cliff = [0.25, 1.05, 1.35]
    eps_cliff = [1.5, 6.5, 5.0]
    sig_cliff = [0.05, 0.0, 0.0]
    dw_cliff = [0.0, 0.25, 0.0]

    jobs: List[Tuple[str, List[float], List[float], List[float], List[float], float, str, int, int, float, bool]] = []
    for sc in (1.0, 1.10):
        for m0_v in (0, +1):
            for par_v in (+1, -1):
                jobs.append(("damped_3p5w0", r_damped, eps_damped, sig_damped, dw_damped, 3.5, "sin2_theta", m0_v, par_v, sc, False))
                jobs.append(("damped_2p0w0", r_damped, eps_damped, sig_damped, dw_damped, 2.0, "sin2_theta", m0_v, par_v, sc, False))
    for m0_v in (0, +1):
        for par_v in (+1, -1):
            jobs.append(("cliff_1p5w0", r_cliff, eps_cliff, sig_cliff, dw_cliff, 1.5, "uniform", m0_v, par_v, 1.0, True))

    t_nyq = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        nyq_results = list(ex.map(_nyquist_worker, jobs))
    nyq_wall_s = float(time.perf_counter() - t_nyq)

    def _summarize_group(tag: str) -> Dict[str, Any]:
        grp = [x for x in nyq_results if x["tag"] == tag]
        tot_u = int(sum(x["n_unstable_poles"] for x in grp))
        all_st = all(x["stable"] for x in grp)
        max_w_err = float(max(abs(x["nyquist_winding_raw"] - round(x["nyquist_winding_raw"])) for x in grp))
        poles_lhp = [
            x for x in grp if x["pole_converged"] and x["pole_im_over_w0"] is not None and x["pole_im_over_w0"] < 0.0
        ]
        return {
            "n_sectors": len(grp),
            "nyq_unstable": tot_u,
            "all_stable": bool(all_st),
            "max_integer_winding_deviation": max_w_err,
            "n_converged_unstable_poles": len(poles_lhp),
            "sectors": grp,
        }

    s_35 = _summarize_group("damped_3p5w0")
    s_20 = _summarize_group("damped_2p0w0")
    s_15 = _summarize_group("cliff_1p5w0")

    passed = (
        kappa_re_err < 1e-11
        and kappa_im_err < 1e-11
        and max_nh_diff < 1e-4
        and lmax_diffs["sin2_theta"]["dG_5_vs_7"] < 1e-4
        and lmax_diffs["sin2_theta"]["dG_7_vs_9"] < lmax_diffs["sin2_theta"]["dG_5_vs_7"]
        and lmax_diffs["uniform"]["dG_5_vs_7"] < 2e-3
        and lmax_diffs["uniform"]["dG_7_vs_9"] < 5e-4
        and lmax_diffs["uniform"]["dG_7_vs_9"] < lmax_diffs["uniform"]["dG_5_vs_7"]
        and s_35["nyq_unstable"] == 0
        and s_35["all_stable"]
        and s_20["nyq_unstable"] == 0
        and s_20["all_stable"]
        and s_15["nyq_unstable"] > 0
        and (not s_15["all_stable"])
        and s_15["n_converged_unstable_poles"] >= 1
    )
    return {
        "passed": bool(passed),
        "kappa_invariance_logdet_re_err": kappa_re_err,
        "kappa_invariance_logdet_im_err": kappa_im_err,
        "max_NH_2_vs_3_G_diff": max_nh_diff,
        "lmax_convergence_diffs": lmax_diffs,
        "truncation_convergence": conv_table,
        "nyquist_wall_s": nyq_wall_s,
        "nyquist_damped_3p5w0": s_35,
        "nyquist_damped_2p0w0": s_20,
        "nyquist_cliff_1p5w0": s_15,
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Phase 15 Wave 1A: Exact 3D VSH Floquet-Mie Analytical Gates ===", flush=True)

    g1 = run_gate1_zero_modulation_mie()
    an = g1["modes"]["analytical_unmodulated"]
    od = g1["modes"]["suzuki4_ode_forced"]
    print(
        f"[Gate 1 Zero-Mod Mie] passed={g1['passed']} | "
        f"analytical: TE={an['max_S_TE_err']:.2e}, TM={an['max_S_TM_err']:.2e}, offdiag={an['max_offdiag_err']:.2e} ({an['mean_runtime_ms']:.2f}ms) | "
        f"forced ODE: TE={od['max_S_TE_err']:.2e}, TM={od['max_S_TM_err']:.2e}",
        flush=True,
    )

    g2 = run_gate2_lossless_manley_rowe()
    print(
        f"[Gate 2 Lossless MR ] passed={g2['passed']} | {g2['n_cases']} cases (3.5/2.0 w0 x uniform/sin2/belt x m0=0,+1 x par=+-1) | "
        f"max MR_net={g2['max_manley_rowe_action_net_abs']:.2e}, max MR_mat={g2['max_manley_rowe_matrix_err']:.2e} | "
        f"max TE<->TM frac={g2['max_cross_pol_fraction']*100:.2f}% (min uniform={g2['min_P_cross_pol_uniform']:.2e}, sin2={g2['min_P_cross_pol_sin2']:.2e})",
        flush=True,
    )

    g3 = run_gate3_convergence_and_nyquist()
    ld_s = g3["lmax_convergence_diffs"]["sin2_theta"]
    ld_u = g3["lmax_convergence_diffs"]["uniform"]
    print(
        f"[Gate 3 Conv + Nyq  ] passed={g3['passed']} | "
        f"kappa_err=({g3['kappa_invariance_logdet_re_err']:.2e}, {g3['kappa_invariance_logdet_im_err']:.2e}) | "
        f"dG(NH 2v3)={g3['max_NH_2_vs_3_G_diff']:.2e}, "
        f"dG_sin2(5v7/7v9)={ld_s['dG_5_vs_7']:.2e}/{ld_s['dG_7_vs_9']:.2e}, "
        f"dG_unif(5v7/7v9)={ld_u['dG_5_vs_7']:.2e}/{ld_u['dG_7_vs_9']:.2e} | "
        f"Nyq ({g3['nyquist_wall_s']:.1f}s): 3.5w0={g3['nyquist_damped_3p5w0']['nyq_unstable']}/8, "
        f"2.0w0={g3['nyquist_damped_2p0w0']['nyq_unstable']}/8, "
        f"1.5w0_cliff={g3['nyquist_cliff_1p5w0']['nyq_unstable']} unstable ({g3['nyquist_cliff_1p5w0']['n_converged_unstable_poles']} converged LHP poles)",
        flush=True,
    )

    payload: Dict[str, Any] = {
        "phase": "15",
        "task": "Wave 1A — Exact 3D Vector Spherical Harmonic Floquet-Mie Solver Verification Gates",
        "gate1_zero_modulation_mie": g1,
        "gate2_lossless_3d_manley_rowe": g2,
        "gate3_convergence_and_nyquist": g3,
        "hard_gates": {
            "gate1_zero_mod_mie": g1["passed"],
            "gate2_lossless_manley_rowe_and_xpol": g2["passed"],
            "gate3_convergence_and_nyquist": g3["passed"],
            "all_passed": bool(g1["passed"] and g2["passed"] and g3["passed"]),
        },
        "total_runtime_s": float(time.perf_counter() - t0),
    }
    assert payload["hard_gates"]["all_passed"], f"Phase 15 Wave 1A gates failed: {payload['hard_gates']}"

    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, allow_nan=False)
    print(f"\nSaved {OUT_JSON} ({OUT_JSON.stat().st_size} B) in {payload['total_runtime_s']:.2f}s. ALL GATES PASSED!", flush=True)


if __name__ == "__main__":
    main()
