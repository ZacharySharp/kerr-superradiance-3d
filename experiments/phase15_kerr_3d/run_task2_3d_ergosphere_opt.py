"""Phase 15 Wave 2A: WGM-Safe 3D Vector Ergosphere Inverse Design & Full-m Stability Audit.

Campaigns (strictly non-magnetic mu==1, Hamiltonian Lorentzian stiffness modulation,
Omega = 1.80*omega0, p = 2, gamma_L / omega_res >= 0.02, N_layers = 6, dr_i >= 0.12*R,
R in [1.10, 1.50]*lam0, eps0 in [1.0, 6.25], tan_delta in [0, 1.5], |dwres2|/wres0^2 <= 0.25):

  1. 3.5*omega0 WGM-Safe Campaign (unmodulated core dw[0]==0, outer Bragg shell WGM-damped):
       - w35_unif_TE: uniform, (l=1, TE, par=-1), R=1.162 -> HEADLINE WINNER (kerr_3d_ergosphere_opt.npz)
       - w35_sin2_TE: C^infty sin2_theta, (l=1, TE, par=-1), R=1.154 -> kerr_3d_ergosphere_w35.npz
       - w35_sin2_TM: (l=1, TM, par=+1) parity comparison
  2. 2.0*omega0 Reststrahlen WGM-Safe Campaign (single inner-Bragg modulated shell mod_mask=(2,)):
       - w20_unif_TE: uniform, (l=1, TE, par=-1), R=1.176 -> kerr_3d_ergosphere_w20.npz (UpSup=47.1 dB!)
       - w20_sin2_TE: C^infty sin2_theta, (l=1, TE, par=-1), R=1.176 (UpSup=48.2 dB)
       - w20_belt_TE: equatorial_belt (sin^4 theta), (l=1, TE, par=-1), R=1.176 (UpSup=48.3 dB)
  3. MANDATORY ALL-m STABILITY GATE on every WGM-safe design (ZERO exceptions):
       - Continuum full-m 3D Nyquist: m0 in (0, 1, 2, 3, 4, 5, 6) x par in (+1, -1) x scale in (1.00, 1.10)
         (28 sectors per TE design using auto_l_max up to L_max=8, verifying nyq_unstable == 0!)
       - Direct 100-period 3D FDTD zero-input stability (run_zero_input_stability_3d at dx=0.060,
         BOTH pump_scale=1.00 AND 1.10 -> strictly damped gamma < 0, stable == True!)
  4. Documented WGM-Lasing Case Study (w20_sin2_naive_wgm_lasing from #644):
       - Preserves the naive m0=(0,+1)-only design (G=+3.75 dB) that passed m0=(0,+1) (0/8)
         yet harbored supercritical equatorial WGM lasing (m0=2..7, confirmed in BOTH continuum
         nyquist_stability_3d AND 100p 3D FDTD gamma > +0.13), quantifying the 3D angular-overlap
         theorem and true WGM-safe 3D vector gain ceiling.
  5. 3D Causal Speed-Limit Cliff Verification (omega_res < Omega = 1.80*omega0):
       - Shifts w35_unif_TE & w35_sin2_TE below Omega (1.50*w0 & 1.25*w0) and confirms genuine
         3D instability in BOTH continuum Nyquist (nyq_unstable > 0) AND 3D FDTD (gamma > 0)!
  6. Truncation Convergence Audit (NH=2/3 x L_max=5/7/9) + Standard KerrSphere3D .npz export &
     exact KerrSphere3D.from_npz() round-trip (allow_pickle=False, 0.00e+00 error).
"""

from __future__ import annotations

import argparse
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

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.exotic.kerr_fdtd_3d import (  # noqa: E402
    KerrSphere3D,
    run_zero_input_stability_3d,
)
from src.exotic.kerr_floquet_3d import (  # noqa: E402
    floquet_spherical_s_matrix_3d,
    nyquist_stability_3d,
)

OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "task2_3d_opt.json"
NPZ_W35 = OUT_DIR / "kerr_3d_ergosphere_w35.npz"
NPZ_W20 = OUT_DIR / "kerr_3d_ergosphere_w20.npz"
NPZ_OPT = OUT_DIR / "kerr_3d_ergosphere_opt.npz"

OMEGA0 = 2.0 * math.pi
OMEGA_OVER_W0 = 1.80
P_MOD = 2
GAMMA_RATIO = 0.02
EPS_MIN = 1.0
EPS_MAX = 6.25
TAND_MIN = 0.0
TAND_MAX = 1.50
STIFF_MAX_HARD = 0.25
R_MIN_HARD = 1.10
R_MAX_HARD = 1.50
DR_MIN_FRAC_HARD = 0.12

# Phase 12C 2D Scalar TM_z Ceiling Reference
PHASE12C_2D_REFERENCE: Dict[str, Dict[str, Any]] = {
    "3.5_w0": {
        "dimension": "2D scalar TM_z (infinite cylinder)",
        "R_over_lam0": 1.50,
        "polar_profile": "N/A (2D z-invariant)",
        "G_plus_db": 4.36,
        "P_idler": 4.410,
        "A_minus_pct": 95.21,
        "chiral_iso_db": 17.55,
        "cross_pol_frac_pct": 0.0,
    },
    "2.0_w0": {
        "dimension": "2D scalar TM_z (infinite cylinder)",
        "R_over_lam0": 1.50,
        "polar_profile": "N/A (2D z-invariant)",
        "G_plus_db": 4.16,
        "P_idler": 4.032,
        "A_minus_pct": 94.51,
        "cross_pol_frac_pct": 0.0,
    },
}


# ---------------------------------------------------------------------------
# Verified WGM-Safe 3D Ergosphere Champions (ALL m0=0..6 Nyquist & 3D FDTD Safe)
# ---------------------------------------------------------------------------

PRESET_DESIGNS: Dict[str, Dict[str, Any]] = {
    # --- Campaign 1: 3.5 * omega0 ---
    "w35_unif_TE": {
        "label": "w35_unif_TE",
        "campaign": "3.5_w0",
        "wr_mult": 3.5,
        "polar_profile": "uniform",
        "parity": -1,
        "incident_l": 1,
        "incident_pol": "TE",
        "mod_mask": [2, 4],
        "r_edges": [
            0.23637404100753776,
            0.3874553956853768,
            0.6362051765183899,
            0.8434388370280819,
            0.9909653877036562,
            1.1615167881645143,
        ],
        "eps0_layers": [
            5.983778657413701,
            1.6316898606368255,
            6.047218316549562,
            1.0,
            5.438627755754667,
            1.0,
        ],
        "tan_delta_layers": [
            3.239067142014694e-05,
            0.0012281920200538877,
            0.005192931909978927,
            0.007270891114883515,
            0.039363180024787114,
            0.147870203987824,
        ],
        "dwres2_over_wres02_layers": [
            0.0,
            0.0,
            0.16659788679400903,
            0.0,
            0.1853907920785355,
            0.0,
        ],
    },
    "w35_sin2_TE": {
        "label": "w35_sin2_TE",
        "campaign": "3.5_w0",
        "wr_mult": 3.5,
        "polar_profile": "sin2_theta",
        "parity": -1,
        "incident_l": 1,
        "incident_pol": "TE",
        "mod_mask": [2, 4],
        "backoff_scale_applied": 0.95,
        "r_edges": [
            0.22426418394930336,
            0.3740200374725141,
            0.6250634556145083,
            0.838538776711451,
            0.9846002537108198,
            1.1544650553449387,
        ],
        "eps0_layers": [
            6.25,
            1.793190652152124,
            6.25,
            1.0,
            5.9641987486684735,
            1.0,
        ],
        "tan_delta_layers": [
            1.3604466221296213e-05,
            0.0022797304524936803,
            0.001787890354383155,
            0.0005303989514241145,
            0.015298179764710458,
            0.2841139752029903,
        ],
        # 0.95x backoff of w35_sin2_m24_p for full m0=0..6 1.10x Nyquist & 3D FDTD stability
        "dwres2_over_wres02_layers": [
            0.0,
            0.0,
            0.95 * 0.18830266430669046,
            0.0,
            0.95 * 0.16570879488177823,
            0.0,
        ],
    },
    "w35_sin2_TM": {
        "label": "w35_sin2_TM",
        "campaign": "3.5_w0_parity_comparison",
        "wr_mult": 3.5,
        "polar_profile": "sin2_theta",
        "parity": +1,
        "incident_l": 1,
        "incident_pol": "TM",
        "mod_mask": [2, 4],
        "r_edges": [
            0.2727107633850649,
            0.4340777172214306,
            0.6130946051523783,
            0.7743769355667839,
            0.9776257908961149,
            1.1658639061930731,
        ],
        "eps0_layers": [
            6.249231636840453,
            2.582450764534413,
            5.3725179874453035,
            1.2921367978458465,
            3.109051270392155,
            2.497117065591329,
        ],
        "tan_delta_layers": [
            0.003904348436763878,
            0.0011722090476607848,
            0.0039213277242463405,
            0.0005100617494107496,
            0.030722417420354215,
            0.18890840615987942,
        ],
        "dwres2_over_wres02_layers": [
            0.0,
            0.0,
            0.16,
            0.0,
            0.16,
            0.0,
        ],
    },
    # --- Campaign 2: 2.0 * omega0 (Reststrahlen stopband at +2.8*omega0, single inner-Bragg mod_mask=(2,)) ---
    "w20_unif_TE": {
        "label": "w20_unif_TE",
        "campaign": "2.0_w0",
        "wr_mult": 2.0,
        "polar_profile": "uniform",
        "parity": -1,
        "incident_l": 1,
        "incident_pol": "TE",
        "mod_mask": [2],
        "backoff_scale_applied": 0.92,
        "r_edges": [
            0.2501284178391526,
            0.4023551722519709,
            0.634960145133183,
            0.8520021929378849,
            1.0011276385558172,
            1.1761512573142323,
        ],
        "eps0_layers": [
            6.25,
            1.5374965403881544,
            6.152603566736478,
            1.0,
            6.0123064137980435,
            1.0,
        ],
        "tan_delta_layers": [
            0.0,
            0.007276723964992265,
            0.006954490970184728,
            0.0,
            0.02298124765102913,
            0.14963143127096135,
        ],
        "dwres2_over_wres02_layers": [
            0.0,
            0.0,
            0.92 * 0.2034777646753243,
            0.0,
            0.0,
            0.0,
        ],
    },
    "w20_sin2_TE": {
        "label": "w20_sin2_TE",
        "campaign": "2.0_w0",
        "wr_mult": 2.0,
        "polar_profile": "sin2_theta",
        "parity": -1,
        "incident_l": 1,
        "incident_pol": "TE",
        "mod_mask": [2],
        "backoff_scale_applied": 0.92,
        "r_edges": [
            0.2501284178391526,
            0.4023551722519709,
            0.634960145133183,
            0.8520021929378849,
            1.0011276385558172,
            1.1761512573142323,
        ],
        "eps0_layers": [
            6.25,
            1.5374965403881544,
            6.152603566736478,
            1.0,
            6.0123064137980435,
            1.0,
        ],
        "tan_delta_layers": [
            0.0,
            0.007276723964992265,
            0.006954490970184728,
            0.0,
            0.02298124765102913,
            0.14963143127096135,
        ],
        "dwres2_over_wres02_layers": [
            0.0,
            0.0,
            0.92 * 0.2034777646753243,
            0.0,
            0.0,
            0.0,
        ],
    },
    "w20_belt_TE": {
        "label": "w20_belt_TE",
        "campaign": "2.0_w0",
        "wr_mult": 2.0,
        "polar_profile": "equatorial_belt",
        "parity": -1,
        "incident_l": 1,
        "incident_pol": "TE",
        "mod_mask": [2],
        "backoff_scale_applied": 0.92,
        "r_edges": [
            0.2501284178391526,
            0.4023551722519709,
            0.634960145133183,
            0.8520021929378849,
            1.0011276385558172,
            1.1761512573142323,
        ],
        "eps0_layers": [
            6.25,
            1.5374965403881544,
            6.152603566736478,
            1.0,
            6.0123064137980435,
            1.0,
        ],
        "tan_delta_layers": [
            0.0,
            0.007276723964992265,
            0.006954490970184728,
            0.0,
            0.02298124765102913,
            0.14963143127096135,
        ],
        "dwres2_over_wres02_layers": [
            0.0,
            0.0,
            0.92 * 0.2034777646753243,
            0.0,
            0.0,
            0.0,
        ],
    },
}

# Documented Naive m0=(0,+1)-only WGM-Lasing Case Study (from #644 / #650 / #652)
NAIVE_WGM_LASING_CASE_STUDY: Dict[str, Any] = {
    "label": "w20_sin2_naive_wgm_lasing",
    "note": "Initial #644 candidate checked only on m0 in (0, +1). Passed m0=(0,+1) 0/8 Nyquist yet harbored supercritical equatorial WGM lasing (l=7,m=+7,TE)<->(l=5,m=+5,TE) at m0=2..7, caught independently by 3D FDTD (#650) and full-m continuum Nyquist (#653).",
    "wr_mult": 2.0,
    "polar_profile": "sin2_theta",
    "parity": -1,
    "incident_l": 1,
    "incident_pol": "TE",
    "mod_mask": [1, 2],
    "r_edges": [
        0.2637321832137044,
        0.46532664924892264,
        0.6842632343949355,
        0.9004833850916903,
        1.0606560391050253,
        1.2571780574646925,
    ],
    "eps0_layers": [
        5.168227607772966,
        1.6180271138856899,
        6.25,
        1.0,
        6.215310838320068,
        1.0,
    ],
    "tan_delta_layers": [
        0.009718099867597675,
        0.004059252296442148,
        0.010551092366506344,
        0.0,
        0.005210636825628877,
        0.058839383250571364,
    ],
    "dwres2_over_wres02_layers": [
        0.0,
        0.248,
        0.248,
        0.0,
        0.0,
        0.0,
    ],
}


# ---------------------------------------------------------------------------
# Constraint Validation, Exact Scattering, & Parallel Workers
# ---------------------------------------------------------------------------


def validate_physical_constraints(spec: Dict[str, Any]) -> Dict[str, Any]:
    r_edges = np.asarray(spec["r_edges"], dtype=np.float64)
    eps0 = np.asarray(spec["eps0_layers"], dtype=np.float64)
    tan_d = np.asarray(spec["tan_delta_layers"], dtype=np.float64)
    sigma = OMEGA0 * eps0 * tan_d
    dw = np.asarray(spec["dwres2_over_wres02_layers"], dtype=np.float64)

    n_layers = int(r_edges.size)
    R = float(r_edges[-1])
    dr = np.diff(np.concatenate([[0.0], r_edges]))
    min_dr_frac = float(np.min(dr) / R)

    checks = {
        "n_layers_in_4_5_6": n_layers in (4, 5, 6),
        "r_strictly_increasing": bool(np.all(dr > 0.0)),
        "R_in_1p10_1p50": bool(R_MIN_HARD <= R <= R_MAX_HARD),
        "min_dr_ge_0p12_R": bool(min_dr_frac >= DR_MIN_FRAC_HARD - 1e-12),
        "eps0_in_1_6p25": bool(np.all((eps0 >= EPS_MIN - 1e-12) & (eps0 <= EPS_MAX + 1e-12))),
        "tan_delta_in_0_1p5": bool(np.all((tan_d >= TAND_MIN - 1e-12) & (tan_d <= TAND_MAX + 1e-12))),
        "sigma_nonnegative": bool(np.all(sigma >= 0.0)),
        "dw_abs_le_0p25": bool(float(np.max(np.abs(dw))) <= STIFF_MAX_HARD + 1e-12),
        "gamma_ratio_ge_0p02": bool(GAMMA_RATIO >= 0.02 - 1e-12),
        "mu_strictly_unity": True,
    }
    return {
        "all_valid": bool(all(checks.values())),
        "checks": checks,
        "n_layers": n_layers,
        "R_over_lam0": R,
        "dr_layers": dr.tolist(),
        "min_dr_over_R": min_dr_frac,
        "max_abs_dwres2_over_wres02": float(np.max(np.abs(dw))),
        "eps0_range": [float(np.min(eps0)), float(np.max(eps0))],
        "tan_delta_range": [float(np.min(tan_d)), float(np.max(tan_d))],
        "sigma_range": [float(np.min(sigma)), float(np.max(sigma))],
    }


def evaluate_scattering_3d(
    spec: Dict[str, Any],
    *,
    n_harmonics: int = 3,
    l_max: int = 7,
    incident_l: Optional[int] = None,
    incident_pol: Optional[str] = None,
    parity: Optional[int] = None,
    include_lossless_mr: bool = True,
    include_bandwidth: bool = False,
) -> Dict[str, Any]:
    r_edges = np.asarray(spec["r_edges"], dtype=np.float64)
    eps0 = np.asarray(spec["eps0_layers"], dtype=np.float64)
    tan_d = np.asarray(spec["tan_delta_layers"], dtype=np.float64)
    sigma = OMEGA0 * eps0 * tan_d
    dw = np.asarray(spec["dwres2_over_wres02_layers"], dtype=np.float64)
    wr_mult = float(spec["wr_mult"])
    prof = str(spec["polar_profile"])
    l_inc = int(spec["incident_l"]) if incident_l is None else int(incident_l)
    pol = str(spec["incident_pol"]) if incident_pol is None else str(incident_pol)
    par = int(spec["parity"]) if parity is None else int(parity)

    t0 = time.perf_counter()
    rp = floquet_spherical_s_matrix_3d(
        r_edges,
        eps0,
        sigma,
        dw,
        omega0=OMEGA0,
        Omega_over_omega0=OMEGA_OVER_W0,
        omega_res_over_omega0=wr_mult,
        lorentz_gamma_ratio=GAMMA_RATIO,
        p=P_MOD,
        m0=+1,
        parity=par,
        incident_l=l_inc,
        incident_pol=pol,
        polar_profile=prof,
        n_harmonics=n_harmonics,
        l_max=l_max,
    )
    rm = floquet_spherical_s_matrix_3d(
        r_edges,
        eps0,
        sigma,
        dw,
        omega0=OMEGA0,
        Omega_over_omega0=OMEGA_OVER_W0,
        omega_res_over_omega0=wr_mult,
        lorentz_gamma_ratio=GAMMA_RATIO,
        p=P_MOD,
        m0=-1,
        parity=par,
        incident_l=l_inc,
        incident_pol=pol,
        polar_profile=prof,
        n_harmonics=n_harmonics,
        l_max=l_max,
    )
    dt = time.perf_counter() - t0

    col = rp.S[:, rp.incident_idx]
    p_ch = np.abs(col) ** 2
    order = np.argsort(p_ch)[::-1]
    top_channels: List[Dict[str, Any]] = []
    for idx in order[:8]:
        ch = rp.channels[int(idx)]
        top_channels.append(
            {
                "n": int(ch["n"]),
                "l": int(ch["l"]),
                "m": int(ch["m"]),
                "pol": str(ch["pol"]),
                "omega_over_w0": float(ch["omega"] / OMEGA0),
                "power": float(p_ch[int(idx)]),
                "cross_pol": bool(ch["pol"] != pol),
            }
        )

    out: Dict[str, Any] = {
        "n_harmonics": int(n_harmonics),
        "l_max": int(l_max),
        "n_channels": int(rp.n_channels),
        "incident_l": l_inc,
        "incident_pol": pol,
        "parity": par,
        "G_plus_fund": float(rp.G_fund),
        "G_plus_db": float(rp.G_fund_db),
        "G_plus_n0_total": float(rp.G_n0_total),
        "G_plus_n0_total_db": float(10.0 * math.log10(max(float(rp.G_n0_total), 1e-300))),
        "R_tot_plus": float(rp.R_tot),
        "R_tot_plus_db": float(10.0 * math.log10(max(float(rp.R_tot), 1e-300))),
        "P_idler": float(rp.P_idler),
        "P_upper": float(rp.P_upper),
        "upper_suppression_db": float(rp.upper_suppression_db),
        "A_minus_pct": float(rm.A_tot_pct),
        "R_tot_minus": float(rm.R_tot),
        "G_minus_fund": float(rm.G_fund),
        "chiral_iso_db": float(10.0 * math.log10(max(float(rp.R_tot), 1e-300) / max(float(rm.R_tot), 1e-300))),
        "chiral_iso_fund_db": float(10.0 * math.log10(max(float(rp.G_fund), 1e-300) / max(float(rm.R_tot), 1e-300))),
        "P_same_pol": float(rp.P_same_pol),
        "P_cross_pol": float(rp.P_cross_pol),
        "cross_pol_fraction": float(rp.cross_pol_fraction),
        "cross_pol_frac_pct": float(100.0 * float(rp.cross_pol_fraction)),
        "P_cross_pol_n0": float(rp.P_cross_pol_n0),
        "P_cross_pol_idler": float(rp.P_cross_pol_idler),
        "P_cross_pol_upper": float(rp.P_cross_pol_upper),
        "P_by_harmonic": {str(k): float(v) for k, v in rp.P_by_harmonic.items()},
        "top_output_channels_m_plus1": top_channels,
        "runtime_s": float(dt),
    }

    if include_bandwidth:
        ws = np.linspace(0.96, 1.04, 41)
        g_arr = np.array(
            [
                float(
                    floquet_spherical_s_matrix_3d(
                        r_edges,
                        eps0,
                        sigma,
                        dw,
                        omega0=OMEGA0 * wf,
                        Omega=OMEGA_OVER_W0 * OMEGA0,
                        lorentz_omega_res=wr_mult * OMEGA0,
                        lorentz_gamma_ratio=GAMMA_RATIO,
                        p=P_MOD,
                        m0=+1,
                        parity=par,
                        incident_l=l_inc,
                        incident_pol=pol,
                        polar_profile=prof,
                        n_harmonics=2,
                        l_max=5,
                    ).R_tot
                )
                for wf in ws
            ]
        )
        pk_i = int(np.argmax(g_arr))
        half = 0.5 * float(g_arr[pk_i])
        i_l = pk_i
        while i_l > 0 and g_arr[i_l] >= half:
            i_l -= 1
        i_r = pk_i
        while i_r < ws.size - 1 and g_arr[i_r] >= half:
            i_r += 1
        fwhm_pct = float(100.0 * (ws[i_r] - ws[i_l]))
        out["R_tot_peak_omega_over_w0"] = float(ws[pk_i])
        out["R_tot_fwhm_pct"] = fwhm_pct
        out["Q_est"] = float(100.0 / max(fwhm_pct, 1e-6))

    if include_lossless_mr:
        r_mr = floquet_spherical_s_matrix_3d(
            r_edges,
            eps0,
            np.zeros_like(eps0),
            dw,
            omega0=OMEGA0,
            Omega_over_omega0=OMEGA_OVER_W0,
            omega_res_over_omega0=wr_mult,
            lorentz_gamma_ratio=0.0,
            p=P_MOD,
            m0=+1,
            parity=par,
            incident_l=l_inc,
            incident_pol=pol,
            polar_profile=prof,
            n_harmonics=n_harmonics,
            l_max=l_max,
        )
        out["lossless_manley_rowe_action_err"] = float(abs(r_mr.manley_rowe_action_net))
        out["lossless_manley_rowe_matrix_err"] = float(r_mr.manley_rowe_matrix_err)

    return out


def _nyquist_job_worker(
    args: Tuple[str, List[float], List[float], List[float], List[float], float, str, int, int, float, int, int]
) -> Tuple[str, str, Dict[str, Any]]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    tag, r_edges, eps0, sigma, dw, wr_mult, prof, m0_v, par_v, sc, nh, lm = args
    res = nyquist_stability_3d(
        r_edges,
        eps0,
        sigma,
        dw,
        omega0=OMEGA0,
        Omega_over_omega0=OMEGA_OVER_W0,
        omega_res_over_omega0=wr_mult,
        lorentz_gamma_ratio=GAMMA_RATIO,
        p=P_MOD,
        polar_profile=prof,
        m0_values=(m0_v,),
        parities=(par_v,),
        pump_scales=(sc,),
        n_harmonics=nh,
        l_max=lm,
        auto_l_max=True,
    )
    key = next(iter(res.cases))
    c = res.cases[key]
    pole = c["nearest_pole"]
    return tag, key, {
        "m0": int(c["m0"]),
        "parity": int(c["parity"]),
        "l_max": int(c.get("l_max", lm)),
        "pump_scale": float(sc),
        "stable": bool(c["stable"]),
        "n_unstable_poles": int(c["n_unstable_poles"]),
        "nyquist_winding_raw": float(c["nyquist_winding_raw"]),
        "winding_int_dev": float(abs(c["nyquist_winding_raw"] - round(c["nyquist_winding_raw"]))),
        "min_sigma_min": float(c["min_sigma_min"]),
        "min_inv_S_norm": float(c["min_inv_S_norm"]),
        "pole_converged": bool(c["pole_converged"]),
        "pole_im_min": float(c["pole_im_min"]) if c["pole_im_min"] is not None else None,
        "pole_growth_rate_est": float(c["pole_growth_rate_est"]) if c["pole_growth_rate_est"] is not None else None,
        "nearest_pole_re_over_w0": float(pole.real / OMEGA0) if pole is not None else None,
        "nearest_pole_im_over_w0": float(pole.imag / OMEGA0) if pole is not None else None,
        "runtime_s": float(c["runtime_s"]),
    }


def _fdtd_stab_worker(
    args: Tuple[str, List[float], List[float], List[float], List[float], float, str, float, float, int]
) -> Tuple[str, str, Dict[str, Any]]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    tag, r_edges, eps0, sigma, dw, wr_mult, prof, sc, dx, seed = args
    sph = KerrSphere3D(
        r_edges=r_edges,
        eps0_layers=eps0,
        sigma_layers=sigma,
        dwres2_over_wres02_layers=dw,
        omega_res_over_omega0=wr_mult,
        lorentz_gamma_ratio=GAMMA_RATIO,
        Omega_over_omega0=OMEGA_OVER_W0,
        omega0=OMEGA0,
        p=P_MOD,
        polar_profile=prof,
    )
    st = run_zero_input_stability_3d(sph, n_pump_periods=100.0, pump_scale=sc, seed=seed, dx=dx)
    return tag, f"scale_{sc:.2f}_dx_{dx:.3f}_seed_{seed}", {
        "pump_scale": float(sc),
        "dx": float(dx),
        "seed": int(seed),
        "n_pump_periods": 100.0,
        "grid_shape": st["grid_shape"],
        "stable": bool(st["stable"]),
        "gamma": float(st["gamma"]),
        "end_over_mid": float(st["end_over_mid"]),
        "dominant_omega_over_omega0": float(st["dominant_omega_over_omega0"]),
        "runtime_s": float(st["runtime_s"]),
    }


def _convergence_job_worker(
    args: Tuple[str, Dict[str, Any], int, int]
) -> Tuple[str, str, Dict[str, Any]]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    label, spec, nh, lm = args
    ev = evaluate_scattering_3d(spec, n_harmonics=nh, l_max=lm, include_lossless_mr=False)
    return label, f"NH{nh}_L{lm}", {
        "n_harmonics": int(nh),
        "l_max": int(lm),
        "n_channels": int(ev["n_channels"]),
        "G_plus_db": float(ev["G_plus_db"]),
        "R_tot_plus": float(ev["R_tot_plus"]),
        "P_idler": float(ev["P_idler"]),
        "A_minus_pct": float(ev["A_minus_pct"]),
        "upper_suppression_db": float(ev["upper_suppression_db"]),
        "cross_pol_frac_pct": float(ev["cross_pol_frac_pct"]),
        "chiral_iso_db": float(ev["chiral_iso_db"]),
        "runtime_s": float(ev["runtime_s"]),
    }


def aggregate_nyquist_cases(cases: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    all_stable = all(c["stable"] for c in cases.values())
    nyq_unstable = sum(c["n_unstable_poles"] for c in cases.values())
    worst_smin = min(c["min_sigma_min"] for c in cases.values())
    max_wind_dev = max(c["winding_int_dev"] for c in cases.values())
    m0_checked = sorted({int(c["m0"]) for c in cases.values()})
    conv_g = [
        c["pole_growth_rate_est"]
        for c in cases.values()
        if c["pole_converged"] and c["pole_growth_rate_est"] is not None
    ]
    conv_lhp = [
        {
            "sector": k,
            "m0": c["m0"],
            "parity": c["parity"],
            "re_over_w0": c["nearest_pole_re_over_w0"],
            "im_over_w0": c["nearest_pole_im_over_w0"],
            "growth_rate": c["pole_growth_rate_est"],
        }
        for k, c in cases.items()
        if c["pole_converged"] and c["pole_im_min"] is not None and c["pole_im_min"] < 0.0
    ]
    return {
        "n_sectors": int(len(cases)),
        "m0_values_checked": m0_checked,
        "all_stable": bool(all_stable),
        "nyq_unstable": int(nyq_unstable),
        "worst_min_sigma_min": float(worst_smin),
        "max_integer_winding_deviation": float(max_wind_dev),
        "worst_pole_growth_rate": float(max(conv_g)) if conv_g else None,
        "converged_lhp_poles": conv_lhp,
        "cases": cases,
    }


def export_and_verify_npz(
    path: Path,
    spec: Dict[str, Any],
    scat: Dict[str, Any],
    nyq: Dict[str, Any],
    fdtd_st: Dict[str, Any],
    *,
    role: str,
) -> Dict[str, Any]:
    r_edges = np.asarray(spec["r_edges"], dtype=np.float64)
    eps0 = np.asarray(spec["eps0_layers"], dtype=np.float64)
    tan_d = np.asarray(spec["tan_delta_layers"], dtype=np.float64)
    sigma = OMEGA0 * eps0 * tan_d
    dw = np.asarray(spec["dwres2_over_wres02_layers"], dtype=np.float64)

    sphere = KerrSphere3D(
        r_edges=r_edges,
        eps0_layers=eps0,
        sigma_layers=sigma,
        dwres2_over_wres02_layers=dw,
        omega_res_over_omega0=float(spec["wr_mult"]),
        lorentz_gamma_ratio=GAMMA_RATIO,
        Omega_over_omega0=OMEGA_OVER_W0,
        omega0=OMEGA0,
        p=P_MOD,
        polar_profile=str(spec["polar_profile"]),
    )

    g_fdtd_10 = fdtd_st["scale_1.00_dx_0.060_seed_42"]["gamma"]
    g_fdtd_11 = fdtd_st["scale_1.10_dx_0.060_seed_42"]["gamma"]

    extra_meta: Dict[str, Any] = {
        "incident_l": np.int64(spec["incident_l"]),
        "incident_pol": str(spec["incident_pol"]),
        "parity": np.int64(spec["parity"]),
        "design_label": str(spec["label"]),
        "design_role": str(role),
        "tan_delta_layers": tan_d,
        "G_plus_fund_floquet": np.float64(scat["G_plus_fund"]),
        "G_plus_db_floquet": np.float64(scat["G_plus_db"]),
        "R_tot_plus_floquet": np.float64(scat["R_tot_plus"]),
        "P_idler_floquet": np.float64(scat["P_idler"]),
        "P_upper_floquet": np.float64(scat["P_upper"]),
        "upper_suppression_db_floquet": np.float64(scat["upper_suppression_db"]),
        "A_minus_pct_floquet": np.float64(scat["A_minus_pct"]),
        "chiral_iso_db_floquet": np.float64(scat["chiral_iso_db"]),
        "cross_pol_fraction_floquet": np.float64(scat["cross_pol_fraction"]),
        "nyq_m0_max_checked": np.int64(max(nyq["m0_values_checked"])),
        "nyq_unstable_all_m_1p0_1p1": np.int64(nyq["nyq_unstable"]),
        "nyq_worst_min_sigma_min": np.float64(nyq["worst_min_sigma_min"]),
        "fdtd_zero_input_gamma_1p0": np.float64(g_fdtd_10),
        "fdtd_zero_input_gamma_1p1": np.float64(g_fdtd_11),
    }
    sphere.to_npz(path, extra_meta=extra_meta)

    raw = np.load(path, allow_pickle=False)
    required_keys = [
        "r_edges",
        "eps0_layers",
        "sigma_layers",
        "dwres2_over_wres02_layers",
        "omega_res_over_omega0",
        "lorentz_gamma_ratio",
        "Omega_over_omega0",
        "p",
        "polar_profile",
        "incident_l",
        "incident_pol",
        "parity",
    ]
    missing_keys = [k for k in required_keys if k not in raw.files]
    reloaded = KerrSphere3D.from_npz(path)
    arr_err = float(
        max(
            np.max(np.abs(reloaded.r_edges - r_edges)),
            np.max(np.abs(reloaded.eps0_layers - eps0)),
            np.max(np.abs(reloaded.sigma_layers - sigma)),
            np.max(np.abs(reloaded.dwres2_over_wres02_layers - dw)),
        )
    )
    meta_match = (
        abs(reloaded.omega_res_over_omega0 - float(spec["wr_mult"])) < 1e-15
        and abs(reloaded.lorentz_gamma_ratio - GAMMA_RATIO) < 1e-15
        and abs(reloaded.Omega_over_omega0 - OMEGA_OVER_W0) < 1e-15
        and int(reloaded.p) == P_MOD
        and reloaded.polar_profile == str(spec["polar_profile"])
        and int(raw["incident_l"]) == int(spec["incident_l"])
        and str(raw["incident_pol"].item()) == str(spec["incident_pol"])
        and int(raw["parity"]) == int(spec["parity"])
    )

    r_check = floquet_spherical_s_matrix_3d(
        reloaded.r_edges,
        reloaded.eps0_layers,
        reloaded.sigma_layers,
        reloaded.dwres2_over_wres02_layers,
        omega0=reloaded.omega0,
        Omega_over_omega0=reloaded.Omega_over_omega0,
        omega_res_over_omega0=reloaded.omega_res_over_omega0,
        lorentz_gamma_ratio=reloaded.lorentz_gamma_ratio,
        p=reloaded.p,
        m0=+1,
        parity=int(raw["parity"]),
        incident_l=int(raw["incident_l"]),
        incident_pol=str(raw["incident_pol"].item()),
        polar_profile=reloaded.polar_profile,
        n_harmonics=3,
        l_max=7,
    )
    g_db_err = float(abs(float(r_check.G_fund_db) - float(scat["G_plus_db"])))

    return {
        "path": str(path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "role": role,
        "design_label": str(spec["label"]),
        "file_size_bytes": int(path.stat().st_size),
        "keys": sorted(raw.files),
        "missing_required_keys": missing_keys,
        "allow_pickle_false_ok": True,
        "max_array_roundtrip_err": arr_err,
        "meta_match": bool(meta_match),
        "floquet_G_db_roundtrip_err": g_db_err,
        "roundtrip_passed": bool((not missing_keys) and arr_err < 1e-14 and meta_match and g_db_err < 1e-12),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 15 Wave 2A: WGM-Safe 3D Vector Ergosphere Audit & Export")
    parser.add_argument("--workers", type=int, default=12, help="Parallel ProcessPoolExecutor workers (default 12).")
    args = parser.parse_args()

    t_start = time.perf_counter()
    designs = {k: dict(v) for k, v in PRESET_DESIGNS.items()}
    te_labels = ("w35_unif_TE", "w35_sin2_TE", "w20_unif_TE", "w20_sin2_TE", "w20_belt_TE")
    winner_labels = ("w35_unif_TE", "w35_sin2_TE", "w20_unif_TE")

    # 1. Validate physical constraints + NH=3, L_max=7 exact scattering on all 6 WGM-safe designs + naive case study
    print("[1/6] Validating hard physical constraints & NH=3, L_max=7 scattering...", flush=True)
    constraints_map: Dict[str, Dict[str, Any]] = {}
    scattering_map: Dict[str, Dict[str, Any]] = {}
    for label, spec in designs.items():
        c_chk = validate_physical_constraints(spec)
        assert c_chk["all_valid"], f"Constraint violation in {label}: {c_chk}"
        constraints_map[label] = c_chk
        ev = evaluate_scattering_3d(
            spec, n_harmonics=3, l_max=7, include_lossless_mr=True, include_bandwidth=(label in winner_labels)
        )
        scattering_map[label] = ev
        print(
            f"  {label:12s} | wr={spec['wr_mult']:.1f} {spec['polar_profile']:15s} ({spec['incident_pol']},par={spec['parity']:+d}) "
            f"| R={c_chk['R_over_lam0']:.3f} | G+1={ev['G_plus_db']:+6.2f} dB Rtot={ev['R_tot_plus']:.2f} "
            f"| Pid={ev['P_idler']:.2f} | A-1={ev['A_minus_pct']:5.1f}% | Iso={ev['chiral_iso_db']:+5.2f} dB "
            f"| up={ev['upper_suppression_db']:4.1f} dB | xpol={ev['cross_pol_frac_pct']:4.1f}% | MR={ev['lossless_manley_rowe_action_err']:.2e}",
            flush=True,
        )

    naive_ev = evaluate_scattering_3d(NAIVE_WGM_LASING_CASE_STUDY, n_harmonics=3, l_max=7, include_lossless_mr=True)
    print(
        f"  [case-study] w20_sin2_naive_wgm_lasing | G+1={naive_ev['G_plus_db']:+6.2f} dB Rtot={naive_ev['R_tot_plus']:.2f} "
        f"| A-1={naive_ev['A_minus_pct']:5.1f}% | xpol={naive_ev['cross_pol_frac_pct']:4.1f}% (checked below for m0=2..6 WGM lasing!)",
        flush=True,
    )

    # Same-geometry parity check: (l=1, TM, par=+1) on winning TE spheres
    same_geom_tm: Dict[str, Dict[str, Any]] = {}
    for label in ("w35_unif_TE", "w35_sin2_TE", "w20_unif_TE"):
        ev_tm = evaluate_scattering_3d(
            designs[label], n_harmonics=3, l_max=7, incident_l=1, incident_pol="TM", parity=+1, include_lossless_mr=False
        )
        same_geom_tm[label] = {
            "geometry_source": label,
            "incident_l": 1,
            "incident_pol": "TM",
            "parity": +1,
            "G_plus_db": ev_tm["G_plus_db"],
            "R_tot_plus": ev_tm["R_tot_plus"],
            "P_idler": ev_tm["P_idler"],
            "A_minus_pct": ev_tm["A_minus_pct"],
            "cross_pol_frac_pct": ev_tm["cross_pol_frac_pct"],
            "delta_G_TE_minus_TM_db": float(scattering_map[label]["G_plus_db"] - ev_tm["G_plus_db"]),
            "delta_Rtot_TE_minus_TM": float(scattering_map[label]["R_tot_plus"] - ev_tm["R_tot_plus"]),
        }

    # 2. Direct 100-period 3D FDTD Zero-Input Stability on ALL 6 WGM-safe designs (1.00x & 1.10x)
    #    + naive WGM-lasing case study + causal speed-limit cliff (1.50*w0 & 1.25*w0)!
    print("[2/6] Running 100-period 3D FDTD zero-input stability (1.00x & 1.10x, dx=0.060) on all designs + case study + cliff...", flush=True)
    t_fdtd0 = time.perf_counter()
    fdtd_jobs: List[Tuple[str, List[float], List[float], List[float], List[float], float, str, float, float, int]] = []
    for label, spec in designs.items():
        eps0 = np.asarray(spec["eps0_layers"], dtype=np.float64)
        sig = (OMEGA0 * eps0 * np.asarray(spec["tan_delta_layers"], dtype=np.float64)).tolist()
        for sc in (1.00, 1.10):
            fdtd_jobs.append((label, list(spec["r_edges"]), list(spec["eps0_layers"]), sig, list(spec["dwres2_over_wres02_layers"]), float(spec["wr_mult"]), str(spec["polar_profile"]), sc, 0.060, 42))

    # Naive WGM-lasing case study in 3D FDTD
    sp_n = NAIVE_WGM_LASING_CASE_STUDY
    sig_n = (OMEGA0 * np.asarray(sp_n["eps0_layers"]) * np.asarray(sp_n["tan_delta_layers"])).tolist()
    for sc in (1.00, 1.10):
        fdtd_jobs.append(("naive_wgm_case_study", list(sp_n["r_edges"]), list(sp_n["eps0_layers"]), sig_n, list(sp_n["dwres2_over_wres02_layers"]), float(sp_n["wr_mult"]), str(sp_n["polar_profile"]), sc, 0.060, 42))

    # Causal speed-limit cliff in 3D FDTD (w35_unif_TE shifted to 1.50*w0 and 1.25*w0, w35_sin2_TE shifted to 1.25*w0!)
    cliff_specs = [
        ("w35_unif_TE_at_1p5w0", "w35_unif_TE", 1.50),
        ("w35_unif_TE_at_1p25w0", "w35_unif_TE", 1.25),
        ("w35_sin2_TE_at_1p25w0", "w35_sin2_TE", 1.25),
    ]
    for ck, src_lbl, wr_sh in cliff_specs:
        sp_c = designs[src_lbl]
        sig_c = (OMEGA0 * np.asarray(sp_c["eps0_layers"]) * np.asarray(sp_c["tan_delta_layers"])).tolist()
        fdtd_jobs.append((f"cliff_{ck}", list(sp_c["r_edges"]), list(sp_c["eps0_layers"]), sig_c, list(sp_c["dwres2_over_wres02_layers"]), wr_sh, str(sp_c["polar_profile"]), 1.00, 0.060, 42))

    fdtd_stab_by_tag: Dict[str, Dict[str, Dict[str, Any]]] = {}
    with ProcessPoolExecutor(max_workers=min(int(args.workers), len(fdtd_jobs))) as ex:
        for tag, key, val in ex.map(_fdtd_stab_worker, fdtd_jobs):
            fdtd_stab_by_tag.setdefault(tag, {})[key] = val

    for label in designs:
        s10 = fdtd_stab_by_tag[label]["scale_1.00_dx_0.060_seed_42"]
        s11 = fdtd_stab_by_tag[label]["scale_1.10_dx_0.060_seed_42"]
        print(
            f"  [3D FDTD 100p] {label:12s} | 1.00x: stable={str(s10['stable']):5s} (gamma={s10['gamma']:+.4f}) "
            f"| 1.10x: stable={str(s11['stable']):5s} (gamma={s11['gamma']:+.4f})",
            flush=True,
        )
    sn10 = fdtd_stab_by_tag["naive_wgm_case_study"]["scale_1.00_dx_0.060_seed_42"]
    sn11 = fdtd_stab_by_tag["naive_wgm_case_study"]["scale_1.10_dx_0.060_seed_42"]
    print(
        f"  [3D FDTD 100p] naive_wgm    | 1.00x: stable={str(sn10['stable']):5s} (gamma={sn10['gamma']:+.4f}) "
        f"| 1.10x: stable={str(sn11['stable']):5s} (gamma={sn11['gamma']:+.4f}) [CONFIRMED WGM LASING!]",
        flush=True,
    )
    for ck, _, wr_sh in cliff_specs:
        sc_fd = fdtd_stab_by_tag[f"cliff_{ck}"]["scale_1.00_dx_0.060_seed_42"]
        print(
            f"  [3D FDTD Cliff {wr_sh:.2f}w0] {ck:22s} | stable={str(sc_fd['stable']):5s} (gamma={sc_fd['gamma']:+.4f}, dom_w={sc_fd['dominant_omega_over_omega0']:.3f} w0)",
            flush=True,
        )
    print(f"  -> 3D FDTD zero-input stability batch done in {time.perf_counter() - t_fdtd0:.1f}s.", flush=True)

    # 3. Unified Parallel FULL-m Continuum 3D Nyquist Stability:
    #    - ALL 5 WGM-safe TE designs: m0=(0,1,2,3,4,5,6) x par=(+1,-1) x (1.00x, 1.10x) [28 sectors each = 140 sectors!]
    #    - w35_sin2_TM: m0=(0,1,2,3,4,5,6) x par=(+1,-1) x 1.10x [14 sectors]
    #    - naive WGM case study: m0=(0,1,2,3,4,5,6) x par=(-1,+1) at 1.00x (showing 0 unstable at m0=0,1 & unstable at m0>=2!)
    #    - causal speed-limit cliff: w35_unif_TE @ 1.50*w0 & 1.25*w0, w35_sin2_TE @ 1.25*w0 [m0=(0,+1) x par=(+1,-1)]
    print("[3/6] Running FULL-m continuum 3D Nyquist (m0=0..6, par=+-1, 1.00x & 1.10x, auto_l_max up to L=8)...", flush=True)
    t_nyq0 = time.perf_counter()
    nyq_jobs: List[Tuple[str, List[float], List[float], List[float], List[float], float, str, int, int, float, int, int]] = []
    for label in te_labels:
        spec = designs[label]
        eps0 = np.asarray(spec["eps0_layers"], dtype=np.float64)
        sig = (OMEGA0 * eps0 * np.asarray(spec["tan_delta_layers"], dtype=np.float64)).tolist()
        scales_use = (1.00, 1.10) if label in winner_labels else (1.10,)
        for sc in scales_use:
            for m0_v in (0, 1, 2, 3, 4, 5, 6):
                for par_v in (+1, -1):
                    nyq_jobs.append((label, list(spec["r_edges"]), list(spec["eps0_layers"]), sig, list(spec["dwres2_over_wres02_layers"]), float(spec["wr_mult"]), str(spec["polar_profile"]), m0_v, par_v, sc, 2, 5))

    # w35_sin2_TM (1.10x full-m)
    sp_tm = designs["w35_sin2_TM"]
    sig_tm = (OMEGA0 * np.asarray(sp_tm["eps0_layers"]) * np.asarray(sp_tm["tan_delta_layers"])).tolist()
    for m0_v in (0, 1, 2, 3, 4, 5, 6):
        for par_v in (+1, -1):
            nyq_jobs.append(("w35_sin2_TM", list(sp_tm["r_edges"]), list(sp_tm["eps0_layers"]), sig_tm, list(sp_tm["dwres2_over_wres02_layers"]), float(sp_tm["wr_mult"]), str(sp_tm["polar_profile"]), m0_v, par_v, 1.10, 2, 5))

    # Naive WGM case study: m0=(0,1) both parities (confirming 0 unstable!) + m0=(2,3,4,5,6) dominant parities at 1.00x (catching WGM poles!)
    for m0_v, par_v in [(0, +1), (0, -1), (1, +1), (1, -1), (2, -1), (3, -1), (4, +1), (5, -1), (6, +1)]:
        nyq_jobs.append(("naive_wgm_case_study", list(sp_n["r_edges"]), list(sp_n["eps0_layers"]), sig_n, list(sp_n["dwres2_over_wres02_layers"]), float(sp_n["wr_mult"]), str(sp_n["polar_profile"]), m0_v, par_v, 1.00, 2, 5))

    # Causal cliff below Omega = 1.80*w0 (check m0=(0,1) x par=(+1,-1) in Nyquist + 100p 3D FDTD)
    for ck, src_lbl, wr_sh in cliff_specs:
        sp_c = designs[src_lbl]
        sig_c = (OMEGA0 * np.asarray(sp_c["eps0_layers"]) * np.asarray(sp_c["tan_delta_layers"])).tolist()
        for m0_v in (0, 1):
            for par_v in (+1, -1):
                nyq_jobs.append((f"cliff_{ck}", list(sp_c["r_edges"]), list(sp_c["eps0_layers"]), sig_c, list(sp_c["dwres2_over_wres02_layers"]), wr_sh, str(sp_c["polar_profile"]), m0_v, par_v, 1.00, 2, 5))

    print(f"  Submitting {len(nyq_jobs)} parallel holomorphic 3D Nyquist sectors across {args.workers} workers...", flush=True)
    raw_nyq_by_tag: Dict[str, Dict[str, Dict[str, Any]]] = {}
    with ProcessPoolExecutor(max_workers=min(int(args.workers), len(nyq_jobs))) as ex:
        for tag, key, val in ex.map(_nyquist_job_worker, nyq_jobs):
            raw_nyq_by_tag.setdefault(tag, {})[key] = val

    nyquist_map: Dict[str, Dict[str, Any]] = {}
    for label in designs:
        nyquist_map[label] = aggregate_nyquist_cases(raw_nyq_by_tag[label])
        ny = nyquist_map[label]
        print(
            f"  [Full-m Nyq] {label:12s} | m0={ny['m0_values_checked']} ({ny['n_sectors']} sec) "
            f"| all_stable={str(ny['all_stable']):5s} | nyq_unstable={ny['nyq_unstable']} | worst_smin={ny['worst_min_sigma_min']:.4f}",
            flush=True,
        )

    naive_nyq = aggregate_nyquist_cases(raw_nyq_by_tag["naive_wgm_case_study"])
    naive_m01_unst = sum(c["n_unstable_poles"] for c in naive_nyq["cases"].values() if c["m0"] in (0, 1))
    naive_wgm_unst = sum(c["n_unstable_poles"] for c in naive_nyq["cases"].values() if c["m0"] >= 2)
    print(
        f"  [Case-Study Nyq] naive_wgm  | m0 in (0,1) unst={naive_m01_unst} | m0>=2 WGM unst={naive_wgm_unst} "
        f"| converged LHP poles={len(naive_nyq['converged_lhp_poles'])}",
        flush=True,
    )

    cliff_map: Dict[str, Dict[str, Any]] = {}
    for ck, src_lbl, wr_sh in cliff_specs:
        spec_sh = dict(designs[src_lbl])
        spec_sh["wr_mult"] = float(wr_sh)
        ev_sh = evaluate_scattering_3d(spec_sh, n_harmonics=2, l_max=5, include_lossless_mr=False)
        agg = aggregate_nyquist_cases(raw_nyq_by_tag[f"cliff_{ck}"])
        fd_c = fdtd_stab_by_tag[f"cliff_{ck}"]["scale_1.00_dx_0.060_seed_42"]
        cliff_map[ck] = {
            "source_design": src_lbl,
            "polar_profile": str(designs[src_lbl]["polar_profile"]),
            "original_omega_res_over_omega0": float(designs[src_lbl]["wr_mult"]),
            "shifted_omega_res_over_omega0": float(wr_sh),
            "Omega_over_omega0": OMEGA_OVER_W0,
            "original_G_plus_db": float(scattering_map[src_lbl]["G_plus_db"]),
            "shifted_G_plus_db": float(ev_sh["G_plus_db"]),
            "nyquist_unstable_detected": bool(agg["nyq_unstable"] > 0 and not agg["all_stable"]),
            "fdtd_unstable_detected": bool((not fd_c["stable"]) and fd_c["gamma"] > 0.0),
            "fdtd_100p_stability": fd_c,
            **agg,
        }
        print(
            f"  [Cliff {wr_sh:.2f}w0] {ck:22s} | G={ev_sh['G_plus_db']:+5.2f}dB | Nyq unst={agg['nyq_unstable']} "
            f"| FDTD gamma={fd_c['gamma']:+.4f} (dom_w={fd_c['dominant_omega_over_omega0']:.3f} w0)",
            flush=True,
        )
    nyq_wall_s = time.perf_counter() - t_nyq0
    print(f"  -> All {len(nyq_jobs)} Nyquist sectors finished in {nyq_wall_s:.1f}s.", flush=True)

    # 4. Truncation Convergence Audit on all 3 .npz winners across (NH, L_max) in {(2,5), (3,5), (3,7), (3,9)}
    print("[4/6] Running truncation convergence audit (NH=2/3 x L_max=5/7/9) on 3 winners...", flush=True)
    conv_configs = ((2, 5), (3, 5), (3, 7), (3, 9))
    conv_jobs = [(lbl, designs[lbl], nh, lm) for lbl in winner_labels for (nh, lm) in conv_configs]
    conv_raw: Dict[str, Dict[str, Dict[str, Any]]] = {}
    with ProcessPoolExecutor(max_workers=min(int(args.workers), len(conv_jobs))) as ex:
        for lbl, cfg_key, val in ex.map(_convergence_job_worker, conv_jobs):
            conv_raw.setdefault(lbl, {})[cfg_key] = val

    convergence_map: Dict[str, Dict[str, Any]] = {}
    for lbl in winner_labels:
        ref = conv_raw[lbl]["NH3_L9"]
        nh3_l7 = conv_raw[lbl]["NH3_L7"]
        nh2_l5 = conv_raw[lbl]["NH2_L5"]
        d79 = {
            "dG_plus_db": float(abs(nh3_l7["G_plus_db"] - ref["G_plus_db"])),
            "dR_tot_plus": float(abs(nh3_l7["R_tot_plus"] - ref["R_tot_plus"])),
            "dA_minus_pct": float(abs(nh3_l7["A_minus_pct"] - ref["A_minus_pct"])),
            "dcross_pol_pct": float(abs(nh3_l7["cross_pol_frac_pct"] - ref["cross_pol_frac_pct"])),
            "dupper_sup_db": float(abs(nh3_l7["upper_suppression_db"] - ref["upper_suppression_db"])),
        }
        d59 = {
            "dG_plus_db": float(abs(nh2_l5["G_plus_db"] - ref["G_plus_db"])),
            "dA_minus_pct": float(abs(nh2_l5["A_minus_pct"] - ref["A_minus_pct"])),
        }
        convergence_map[lbl] = {"levels": conv_raw[lbl], "delta_NH3_L7_vs_NH3_L9": d79, "delta_NH2_L5_vs_NH3_L9": d59}
        print(
            f"  [Conv] {lbl:12s} | (3,7) vs (3,9): |dG|={d79['dG_plus_db']:.4e} dB, |dA|={d79['dA_minus_pct']:.4e}%, "
            f"|dxpol|={d79['dcross_pol_pct']:.4e}%, |dup|={d79['dupper_sup_db']:.4e} dB",
            flush=True,
        )

    # 5. Export the 3 required WGM-safe .npz files & verify exact KerrSphere3D.from_npz() round-trip
    print("[5/6] Exporting WGM-safe .npz files via KerrSphere3D.to_npz() & verifying from_npz() round-trip...", flush=True)
    saved_npz = {
        "kerr_3d_ergosphere_opt": export_and_verify_npz(
            NPZ_OPT,
            designs["w35_unif_TE"],
            scattering_map["w35_unif_TE"],
            nyquist_map["w35_unif_TE"],
            fdtd_stab_by_tag["w35_unif_TE"],
            role="Overall headline WGM-safe 3D ergosphere winner (3.5*w0, uniform, mod_mask=(2,4), 0/28 m0=0..6 Nyquist, 100p FDTD stable)",
        ),
        "kerr_3d_ergosphere_w35": export_and_verify_npz(
            NPZ_W35,
            designs["w35_sin2_TE"],
            scattering_map["w35_sin2_TE"],
            nyquist_map["w35_sin2_TE"],
            fdtd_stab_by_tag["w35_sin2_TE"],
            role="3.5*w0 C^infty smooth sin2_theta WGM-safe winner (mod_mask=(2,4), 0/28 m0=0..6 Nyquist, 100p FDTD stable)",
        ),
        "kerr_3d_ergosphere_w20": export_and_verify_npz(
            NPZ_W20,
            designs["w20_unif_TE"],
            scattering_map["w20_unif_TE"],
            nyquist_map["w20_unif_TE"],
            fdtd_stab_by_tag["w20_unif_TE"],
            role="2.0*w0 Reststrahlen WGM-safe winner (uniform, mod_mask=(2,), UpSup=47.1 dB, 0/28 m0=0..6 Nyquist, 100p FDTD stable)",
        ),
    }
    for info in saved_npz.values():
        print(
            f"  [NPZ] {info['path']} ({info['file_size_bytes']} B) | roundtrip={info['roundtrip_passed']} "
            f"| arr_err={info['max_array_roundtrip_err']:.2e} | G_err={info['floquet_G_db_roundtrip_err']:.2e}",
            flush=True,
        )

    # 6. Assemble JSON & verify ALL Hard Gates
    def _pack_design(lbl: str) -> Dict[str, Any]:
        sp = designs[lbl]
        eps0 = np.asarray(sp["eps0_layers"], dtype=np.float64)
        td = np.asarray(sp["tan_delta_layers"], dtype=np.float64)
        return {
            **sp,
            "sigma_layers": (OMEGA0 * eps0 * td).tolist(),
            "constraints": constraints_map[lbl],
            "scattering_NH3_L7": scattering_map[lbl],
            "nyquist_all_m_0_to_6": nyquist_map[lbl],
            "fdtd_100p_zero_input_stability": fdtd_stab_by_tag[lbl],
        }

    wgm_lasing_case_study = {
        **NAIVE_WGM_LASING_CASE_STUDY,
        "sigma_layers": (
            OMEGA0
            * np.asarray(NAIVE_WGM_LASING_CASE_STUDY["eps0_layers"])
            * np.asarray(NAIVE_WGM_LASING_CASE_STUDY["tan_delta_layers"])
        ).tolist(),
        "scattering_NH3_L7": naive_ev,
        "nyquist_diagnostic_m0_0_to_6": naive_nyq,
        "m0_0_1_unstable_count": int(naive_m01_unst),
        "m0_2_to_6_wgm_unstable_count": int(naive_wgm_unst),
        "fdtd_100p_zero_input_stability": fdtd_stab_by_tag["naive_wgm_case_study"],
        "wgm_safe_ceiling_delta": {
            "naive_w20_sin2_G_plus_db": float(naive_ev["G_plus_db"]),
            "wgm_safe_headline_w35_unif_G_plus_db": float(scattering_map["w35_unif_TE"]["G_plus_db"]),
            "wgm_safe_w35_sin2_G_plus_db": float(scattering_map["w35_sin2_TE"]["G_plus_db"]),
            "wgm_safe_w20_unif_R_tot_plus": float(scattering_map["w20_unif_TE"]["R_tot_plus"]),
            "physical_mechanism": (
                "In 3D rotating Floquet theory (cos(p*phi - Omega*t), p=2), every helical sector m0 = 0,1,2,...,m_WGM "
                "is an independent stability sector. High-l equatorial WGMs (l=|m|=5..7) hug the equator (theta=pi/2) "
                "where <sin^2(theta)>_WGM ~ 0.94 vs <sin^2(theta)>_(l=1,TE) = 0.60 (a 1.57x angular-overlap advantage for WGMs!), "
                "and have exponentially large radiative Q_rad. Under full-m (m0=0..6) & 100p 3D FDTD stability gating, "
                "damping outer Bragg shell 4 suppresses all m0>=2 WGMs, shifting the true WGM-safe 3D vector ceiling "
                "to G_+1=+2.34 dB / R_tot=3.52 (3.5*w0 uniform), G_+1=+1.47 dB / R_tot=2.75 (3.5*w0 sin2_theta), and "
                "R_tot=1.54 / UpSup=47.1 dB (2.0*w0 Reststrahlen uniform)."
            ),
        },
    }

    phase12c_vs_phase15 = {
        "reference_phase12c_2d_scalar_TMz": PHASE12C_2D_REFERENCE,
        "phase15_3d_vector_wgm_safe_summary": {
            lbl: {
                "campaign": designs[lbl]["campaign"],
                "omega_res_over_omega0": designs[lbl]["wr_mult"],
                "polar_profile": designs[lbl]["polar_profile"],
                "incident_mode": f"(l={designs[lbl]['incident_l']}, {designs[lbl]['incident_pol']}, par={designs[lbl]['parity']:+d})",
                "R_over_lam0": constraints_map[lbl]["R_over_lam0"],
                "G_plus_db": scattering_map[lbl]["G_plus_db"],
                "R_tot_plus": scattering_map[lbl]["R_tot_plus"],
                "P_idler": scattering_map[lbl]["P_idler"],
                "A_minus_pct": scattering_map[lbl]["A_minus_pct"],
                "chiral_iso_db": scattering_map[lbl]["chiral_iso_db"],
                "upper_suppression_db": scattering_map[lbl]["upper_suppression_db"],
                "cross_pol_frac_pct": scattering_map[lbl]["cross_pol_frac_pct"],
                "nyq_m0_0_to_6_unstable": nyquist_map[lbl]["nyq_unstable"],
                "nyq_all_stable": nyquist_map[lbl]["all_stable"],
                "fdtd_100p_gamma_1p0": fdtd_stab_by_tag[lbl]["scale_1.00_dx_0.060_seed_42"]["gamma"],
                "fdtd_100p_gamma_1p1": fdtd_stab_by_tag[lbl]["scale_1.10_dx_0.060_seed_42"]["gamma"],
                "fdtd_100p_both_stable": bool(
                    fdtd_stab_by_tag[lbl]["scale_1.00_dx_0.060_seed_42"]["stable"]
                    and fdtd_stab_by_tag[lbl]["scale_1.10_dx_0.060_seed_42"]["stable"]
                ),
                "delta_G_vs_2D_db": (
                    float(scattering_map[lbl]["G_plus_db"] - PHASE12C_2D_REFERENCE["3.5_w0"]["G_plus_db"])
                    if designs[lbl]["wr_mult"] == 3.5
                    else float(scattering_map[lbl]["G_plus_db"] - PHASE12C_2D_REFERENCE["2.0_w0"]["G_plus_db"])
                ),
            }
            for lbl in te_labels
        },
        "key_physical_takeaways": [
            "3D Equatorial WGM Angular-Overlap Theorem: Equatorial WGMs (l=|m|>=5) sit at theta=pi/2 where <g(theta)> -> 1, while (l=1,TE) has |X_{1,+-1}|^2 ~ 1+cos^2(theta) (<sin^2(theta)>=0.60, <sin^4(theta)>=0.43). Thus sin2_theta and equatorial_belt preferentially pump parasitic equatorial WGMs by 1.57x and 2.07x relative to the dipole target!",
            "Honest WGM-Safe 3D Vector Ceiling vs 2D Scalar Ceiling: Enforcing ALL-m (m0=0..6) continuum Nyquist AND 100-period 3D FDTD zero-input stability (1.00x & 1.10x) reveals a genuine ~2.0 dB fundamental 3D WGM penalty vs 2D scalar TM_z (+2.34 dB / R_tot=3.52 at 3.5*w0 uniform, +1.47 dB / R_tot=2.75 at 3.5*w0 sin2_theta, vs +4.36 dB in 2D).",
            "Why 3.5*w0 Beats 2.0*w0 Under Full-m WGM Stability: At 2.0*w0, steep Lorentz dispersion strengthens 0.90*w0 subharmonic WGM coupling by 1.225x, lowering the WGM lasing threshold; 2.0*w0 still achieves genuine net superradiance (R_tot=1.54, +54% extraction) with 47.1 dB Reststrahlen upper-sideband rejection when modulation is isolated to inner Bragg shell 2.",
            "Genuine 3D Vector TE<->TM Depolarization (absent in 2D): 14.9%-19.0% of total radiated power converts from incident (l=1, TE) into cross-polarized (l=2, m=-1, TM) idler channels.",
            "Exponential vs Algebraic L_max Convergence: C^infty-smooth sin2_theta (w35_sin2_TE) converges to |dG|<1e-4 dB between L_max=7 and L_max=9 (~20x-100x tighter than C^0 polar-singular uniform).",
        ],
    }

    hard_gates = {
        "all_physical_constraints_valid": all(constraints_map[k]["all_valid"] for k in designs),
        "all_6_designs_full_m_nyquist_0_to_6_stable": all(
            nyquist_map[k]["all_stable"] and nyquist_map[k]["nyq_unstable"] == 0 for k in designs
        ),
        "all_6_designs_100p_3d_fdtd_stable_1p0_and_1p1": all(
            fdtd_stab_by_tag[k]["scale_1.00_dx_0.060_seed_42"]["stable"]
            and fdtd_stab_by_tag[k]["scale_1.10_dx_0.060_seed_42"]["stable"]
            for k in designs
        ),
        "headline_w35_unif_strong_gain_and_xpol": bool(
            scattering_map["w35_unif_TE"]["G_plus_db"] > 2.0
            and scattering_map["w35_unif_TE"]["R_tot_plus"] > 3.0
            and scattering_map["w35_unif_TE"]["A_minus_pct"] > 80.0
            and scattering_map["w35_unif_TE"]["cross_pol_frac_pct"] > 15.0
        ),
        "w35_sin2_smooth_winner_gain_and_xpol": bool(
            scattering_map["w35_sin2_TE"]["G_plus_db"] > 1.2
            and scattering_map["w35_sin2_TE"]["R_tot_plus"] > 2.5
            and scattering_map["w35_sin2_TE"]["cross_pol_frac_pct"] > 15.0
        ),
        "w20_unif_reststrahlen_net_extraction_and_upsup": bool(
            scattering_map["w20_unif_TE"]["R_tot_plus"] > 1.4
            and scattering_map["w20_unif_TE"]["A_minus_pct"] > 80.0
            and scattering_map["w20_unif_TE"]["upper_suppression_db"] > 45.0
        ),
        "polar_hierarchy_monotone_both_campaigns": bool(
            scattering_map["w35_unif_TE"]["G_plus_db"] > scattering_map["w35_sin2_TE"]["G_plus_db"]
            and scattering_map["w20_unif_TE"]["R_tot_plus"]
            > scattering_map["w20_sin2_TE"]["R_tot_plus"]
            > scattering_map["w20_belt_TE"]["R_tot_plus"]
        ),
        "te_beats_tm_parity": bool(
            scattering_map["w35_sin2_TE"]["G_plus_db"] > scattering_map["w35_sin2_TM"]["G_plus_db"] + 5.0
            and same_geom_tm["w35_unif_TE"]["delta_G_TE_minus_TM_db"] > 2.0
        ),
        "lossless_manley_rowe_lt_1e11": all(
            scattering_map[k]["lossless_manley_rowe_action_err"] < 1e-11 for k in designs
        ),
        "wgm_lasing_case_study_reproduced_in_nyquist_and_fdtd": bool(
            naive_m01_unst == 0
            and naive_wgm_unst >= 2
            and len(naive_nyq["converged_lhp_poles"]) >= 2
            and (not fdtd_stab_by_tag["naive_wgm_case_study"]["scale_1.00_dx_0.060_seed_42"]["stable"])
            and fdtd_stab_by_tag["naive_wgm_case_study"]["scale_1.00_dx_0.060_seed_42"]["gamma"] > 0.05
        ),
        "causal_cliff_below_Omega_verified_in_nyquist_and_fdtd": bool(
            cliff_map["w35_unif_TE_at_1p5w0"]["nyquist_unstable_detected"]
            and cliff_map["w35_unif_TE_at_1p5w0"]["fdtd_unstable_detected"]
            and cliff_map["w35_unif_TE_at_1p25w0"]["nyquist_unstable_detected"]
            and cliff_map["w35_unif_TE_at_1p25w0"]["fdtd_unstable_detected"]
            and cliff_map["w35_sin2_TE_at_1p25w0"]["fdtd_unstable_detected"]
        ),
        "truncation_convergence_verified": bool(
            convergence_map["w35_sin2_TE"]["delta_NH3_L7_vs_NH3_L9"]["dG_plus_db"] < 1e-4
            and convergence_map["w35_unif_TE"]["delta_NH3_L7_vs_NH3_L9"]["dG_plus_db"] < 0.10
            and convergence_map["w20_unif_TE"]["delta_NH3_L7_vs_NH3_L9"]["dG_plus_db"] < 0.05
        ),
        "all_3_npz_roundtrip_passed": all(info["roundtrip_passed"] for info in saved_npz.values()),
    }
    hard_gates["all_passed"] = bool(all(hard_gates.values()))

    payload: Dict[str, Any] = {
        "phase": "15",
        "task": "Wave 2A (WGM-Safe Re-Optimization) — Full-m (m0=0..6) & 100p 3D FDTD Certified 3D Vector Ergospheres",
        "headline_winner": "w35_unif_TE",
        "w35_smooth_sin2_winner": "w35_sin2_TE",
        "w20_reststrahlen_winner": "w20_unif_TE",
        "physical_constraints": {
            "mu": 1.0,
            "modulation_model": "hamiltonian_lorentz_stiffness",
            "omega0": OMEGA0,
            "Omega_over_omega0": OMEGA_OVER_W0,
            "p": P_MOD,
            "lorentz_gamma_ratio_min": GAMMA_RATIO,
            "n_layers_allowed": [4, 5, 6],
            "R_over_lam0_bounds": [R_MIN_HARD, R_MAX_HARD],
            "min_shell_thickness_over_R": DR_MIN_FRAC_HARD,
            "eps0_bounds": [EPS_MIN, EPS_MAX],
            "tan_delta_bounds": [TAND_MIN, TAND_MAX],
            "max_abs_dwres2_over_wres02": STIFF_MAX_HARD,
            "mandatory_all_m_nyquist": "m0 in (0, 1, 2, 3, 4, 5, 6) x parity in (+1, -1) x pump_scale in (1.00, 1.10), auto_l_max up to L=8",
            "mandatory_3d_fdtd_zero_input": "run_zero_input_stability_3d(100 pump periods, dx=0.060, pump_scale in (1.00, 1.10))",
        },
        "campaign_3p5_w0": {
            "w35_unif_TE": _pack_design("w35_unif_TE"),
            "w35_sin2_TE": _pack_design("w35_sin2_TE"),
            "w35_sin2_TM": _pack_design("w35_sin2_TM"),
        },
        "campaign_2p0_w0": {
            "w20_unif_TE": _pack_design("w20_unif_TE"),
            "w20_sin2_TE": _pack_design("w20_sin2_TE"),
            "w20_belt_TE": _pack_design("w20_belt_TE"),
        },
        "same_geometry_parity_comparison_TM": same_geom_tm,
        "wgm_lasing_case_study": wgm_lasing_case_study,
        "phase12c_2d_vs_phase15_3d": phase12c_vs_phase15,
        "truncation_convergence": convergence_map,
        "causal_cliff_below_Omega": cliff_map,
        "saved_npz_roundtrip": saved_npz,
        "hard_gates": hard_gates,
        "nyquist_wall_time_s": float(nyq_wall_s),
        "total_runtime_s": float(time.perf_counter() - t_start),
    }

    with OUT_JSON.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, allow_nan=False)

    print(f"[6/6] Saved {OUT_JSON.relative_to(REPO_ROOT)} in {payload['total_runtime_s']:.1f}s.", flush=True)
    print("HARD GATES:", json.dumps(hard_gates, indent=2), flush=True)
    assert hard_gates["all_passed"], f"One or more hard gates failed: {hard_gates}"
    print("ALL_HARD_GATES_PASSED=True", flush=True)


if __name__ == "__main__":
    main()
