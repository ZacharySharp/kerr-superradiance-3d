"""Analytical 2D cylindrical & 3D vector spherical Mie verification anchors.

Validates exact multi-layer transfer-matrix scattering in ``src.exotic.black_hole_math``:
  1. Exact 2D & 3D Optical Theorem (< 1e-12) and passive unitarity (|S| <= 1) up to order 40.
  2. Exact Kerker / Plebanski zero-backscatter theorem (S_TE == S_TM < 1e-12, sigma_back < 1e-22)
     and total channel capture (A > 0.99).
  3. Classical Bohren-Huffman homogeneous sphere Rayleigh limit & exact dielectric Mie checks.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import spherical_jn, spherical_yn

from src.exotic.black_hole_math import (
    build_logarithmic_horizon_layers,
    build_plebanski_horizon_layers,
    compute_effective_potentials,
    cylindrical_s_matrix_2d,
    spherical_s_matrix_3d,
)


def test_exact_2d_3d_optical_theorem_and_unitarity():
    k0 = 2.0 * math.pi
    r_edges = np.array([0.25, 0.55, 0.90, 1.25, 1.60, 2.00], dtype=np.float64)
    eps_lossy = np.array(
        [10.0 - 4.5j, 7.2 - 2.1j, 4.8 - 0.9j, 3.1 - 0.35j, 2.0 - 0.12j, 1.3 - 0.04j],
        dtype=np.complex128,
    )
    mu_lossy = np.array(
        [3.5 - 1.2j, 2.6 - 0.8j, 2.0 - 0.3j, 1.6 - 0.15j, 1.25 - 0.05j, 1.05 - 0.01j],
        dtype=np.complex128,
    )
    eps_lossless = np.real(eps_lossy).astype(np.complex128)
    mu_lossless = np.real(mu_lossy).astype(np.complex128)

    for pol in ("TM", "TE"):
        res_l = cylindrical_s_matrix_2d(r_edges, eps_lossy, mu_lossy, k0=k0, m_max=40, polarization=pol)
        assert np.all(np.isfinite(res_l.S_m))
        assert float(np.max(np.abs(res_l.S_m))) <= 1.0 + 1e-13
        assert float(np.min(res_l.A_m)) >= -1e-13
        assert res_l.optical_theorem_residual < 1e-12
        ot_explicit = abs((res_l.sigma_abs + res_l.sigma_scat) - res_l.sigma_ext) / res_l.sigma_ext
        assert ot_explicit < 1e-12
        assert res_l.sigma_abs > 0.0 and res_l.sigma_scat > 0.0

        res_0 = cylindrical_s_matrix_2d(r_edges, eps_lossless, mu_lossless, k0=k0, m_max=32, polarization=pol)
        assert float(np.max(np.abs(1.0 - np.abs(res_0.S_m)))) < 1e-12
        assert abs(res_0.sigma_abs) < 1e-13
        assert res_0.optical_theorem_residual < 1e-12

    res3_l = spherical_s_matrix_3d(r_edges, eps_lossy, mu_lossy, k0=k0, l_max=40)
    assert np.all(np.isfinite(res3_l.S_TE)) and np.all(np.isfinite(res3_l.S_TM))
    assert float(np.max(np.abs(res3_l.S_TE))) <= 1.0 + 1e-13
    assert float(np.max(np.abs(res3_l.S_TM))) <= 1.0 + 1e-13
    assert res3_l.optical_theorem_residual < 1e-12
    ot3_explicit = abs((res3_l.sigma_abs + res3_l.sigma_scat) - res3_l.sigma_ext) / res3_l.sigma_ext
    assert ot3_explicit < 1e-12
    assert res3_l.sigma_abs > 0.0 and res3_l.sigma_scat > 0.0

    res3_0 = spherical_s_matrix_3d(r_edges, eps_lossless, mu_lossless, k0=k0, l_max=32)
    assert float(np.max(np.abs(1.0 - np.abs(res3_0.S_TE)))) < 1e-12
    assert float(np.max(np.abs(1.0 - np.abs(res3_0.S_TM)))) < 1e-12
    assert abs(res3_0.sigma_abs) < 1e-13
    assert res3_0.optical_theorem_residual < 1e-12


def test_kerker_plebanski_zero_backscatter_and_total_capture():
    k0 = 2.0 * math.pi

    r_arb = np.array([0.3, 0.65, 1.0, 1.4], dtype=np.float64)
    n_arb = np.array([4.2 - 1.8j, 2.9 - 0.7j, 1.9 - 0.2j, 1.25 - 0.05j], dtype=np.complex128)
    mie_dual = spherical_s_matrix_3d(r_arb, n_arb, n_arb, k0=k0, l_max=30)
    assert float(np.max(np.abs(mie_dual.S_TE - mie_dual.S_TM))) < 1e-12
    assert mie_dual.te_tm_max_diff < 1e-12
    assert mie_dual.sigma_back < 1e-22
    assert mie_dual.optical_theorem_residual < 1e-12

    R = 2.0
    pleb = build_plebanski_horizon_layers(R=R, k0=k0, n_layers=48)
    assert np.allclose(pleb.eps_layers, pleb.mu_layers, rtol=1e-14, atol=1e-14)

    res2_tm = cylindrical_s_matrix_2d(pleb.r_edges, pleb.eps_layers, pleb.mu_layers, k0=k0, polarization="TM")
    res2_te = cylindrical_s_matrix_2d(pleb.r_edges, pleb.eps_layers, pleb.mu_layers, k0=k0, polarization="TE")
    assert float(np.max(np.abs(res2_tm.S_m - res2_te.S_m))) < 1e-12
    m_cap = int(math.floor(0.85 * k0 * R))
    assert float(np.min(res2_tm.A_m[: m_cap + 1])) > 0.99

    res3_pleb = spherical_s_matrix_3d(pleb.r_edges, pleb.eps_layers, pleb.mu_layers, k0=k0)
    assert res3_pleb.te_tm_max_diff < 1e-12
    assert res3_pleb.sigma_back < 1e-22
    l_mask = res3_pleb.l_vals <= m_cap
    assert float(np.min(res3_pleb.A_TE[l_mask])) > 0.99
    assert float(np.min(res3_pleb.A_TM[l_mask])) > 0.99

    log_h = build_logarithmic_horizon_layers(R=R, k0=k0, n_layers=48)
    res3_log = spherical_s_matrix_3d(log_h.r_edges, log_h.eps_layers, log_h.mu_layers, k0=k0)
    assert res3_log.te_tm_max_diff < 1e-12
    assert res3_log.sigma_back < 1e-22
    assert float(res3_log.A_TE[0]) > 0.99

    r_grid = np.linspace(0.5, 2.0, 400)
    pot_pleb = compute_effective_potentials(r_grid, eps=lambda r: R / r, mu=lambda r: R / r, k0=k0, order=0, dim=2)
    pot_nk = compute_effective_potentials(r_grid, eps=lambda r: (R / r) ** 2, mu=1.0, k0=k0, order=0, dim=2)
    assert pot_pleb.max_abs_V_imp < 1e-12
    assert pot_nk.max_abs_V_imp > 1e-3


def test_bohren_huffman_rayleigh_and_homogeneous_sphere_mie():
    # 1. Classical Rayleigh limit (x = k0 * a = 0.01 << 1) for a homogeneous dielectric sphere
    k0 = 2.0 * math.pi
    a = 1e-2 / k0
    eps = 2.25 + 0.0j
    mie = spherical_s_matrix_3d([a], [eps], [1.0 + 0.0j], k0=k0, l_max=6)

    x = k0 * a
    q_rayleigh = (8.0 / 3.0) * (x**4) * abs((eps - 1.0) / (eps + 2.0)) ** 2
    q_mie = float(mie.sigma_scat) / (math.pi * a * a)
    assert abs(q_mie - q_rayleigh) / q_rayleigh < 1e-3, f"Rayleigh Q mismatch: {q_mie} vs {q_rayleigh}"
    assert float(np.max(np.abs(1.0 - np.abs(mie.S_TE)))) < 1e-13
    assert float(np.max(np.abs(1.0 - np.abs(mie.S_TM)))) < 1e-13

    # Lossy Rayleigh absorption cross-section under e^{+iwt} (Im(eps) < 0)
    eps_loss = 2.25 - 0.15j
    mie_loss = spherical_s_matrix_3d([a], [eps_loss], [1.0 + 0.0j], k0=k0, l_max=6)
    q_abs_rayleigh = 4.0 * x * float((-((eps_loss - 1.0) / (eps_loss + 2.0))).imag)
    q_abs_mie = float(mie_loss.sigma_abs) / (math.pi * a * a)
    assert abs(q_abs_mie - q_abs_rayleigh) / q_abs_rayleigh < 2e-3
    assert mie_loss.optical_theorem_residual < 1e-6

    # 2. Exact Bohren-Huffman homogeneous sphere Mie coefficients a_l, b_l at x = 2.0 (m = 1.5 - 0.1j)
    a_bh = 2.0 / k0
    m_bh = 1.5 - 0.1j
    eps_bh = m_bh * m_bh
    mie_bh = spherical_s_matrix_3d([a_bh], [eps_bh], [1.0 + 0.0j], k0=k0, l_max=8)
    assert mie_bh.optical_theorem_residual < 1e-12

    x_bh = k0 * a_bh
    mx_bh = m_bh * x_bh
    for idx, lv in enumerate(range(1, 9)):
        # Under e^{+iwt}, outgoing spherical Hankel is h_l^(2)(z) = j_l(z) - i*y_l(z)
        psi_x = x_bh * spherical_jn(lv, x_bh)
        dpsi_x = spherical_jn(lv, x_bh) + x_bh * spherical_jn(lv, x_bh, derivative=True)
        psi_mx = mx_bh * spherical_jn(lv, mx_bh)
        dpsi_mx = spherical_jn(lv, mx_bh) + mx_bh * spherical_jn(lv, mx_bh, derivative=True)
        xi_x = x_bh * (spherical_jn(lv, x_bh) - 1j * spherical_yn(lv, x_bh))
        dxi_x = (spherical_jn(lv, x_bh) - 1j * spherical_yn(lv, x_bh)) + x_bh * (
            spherical_jn(lv, x_bh, derivative=True) - 1j * spherical_yn(lv, x_bh, derivative=True)
        )
        # Bohren-Huffman Eqs. (4.53)-(4.54) (non-magnetic, mu = 1):
        a_ref = (m_bh * psi_mx * dpsi_x - psi_x * dpsi_mx) / (m_bh * psi_mx * dxi_x - xi_x * dpsi_mx)
        b_ref = (psi_mx * dpsi_x - m_bh * psi_x * dpsi_mx) / (psi_mx * dxi_x - m_bh * xi_x * dpsi_mx)
        assert abs(mie_bh.a_mie[idx] - a_ref) < 1e-13, f"l={lv} a_mie mismatch"
        assert abs(mie_bh.b_mie[idx] - b_ref) < 1e-13, f"l={lv} b_mie mismatch"
