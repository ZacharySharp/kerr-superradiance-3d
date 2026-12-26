"""Exact 3D Vector Spherical Harmonic (VSH) Floquet-Mie solver for spinning Kerr spheres.

Units & Conventions (matching ``AGENTS.md`` & ``src/exotic/kerr_floquet_2d.py``)
------------------------------------------------------------------------------
* Normalized Maxwell units: ``c = eps0 = mu0 = 1``, ``omega0 = k0 = 2*pi / lam0``
  (default ``lam0 = 1.0``), strictly non-magnetic (``mu == 1.0`` everywhere).
* Time-harmonic convention: ``e^{+i omega t}`` (``d/dt -> +i omega``).
* Strictly Hamiltonian Lorentzian stiffness modulation in concentric spherical shells
  ``r_edges = [r_1, ..., r_N = R]``:

      d^2 P / dt^2 + gamma_L dP/dt + omega_res^2(r, theta, phi, t) P = omega_{p0}^2(r) E
      omega_res^2(r, theta, phi, t) = omega_{res,0}^2 - dwres2(r) g(theta) cos(p phi - Omega t)

  with ``g(theta) in {1, sin^2(theta), sin^4(theta)}`` and exact parameter matching via
  :func:`src.exotic.kerr_floquet_2d.compute_lorentz_ade_params`.

Mathematical Formulation (Zero Scalar Shortcuts)
------------------------------------------------
* Floquet-azimuthal expansion ``exp(+i (omega_n t - m_n phi))`` with
  ``omega_n = omega0 + n*Omega``, ``m_n = m0 + n*p``, ``n in [-N_H .. +N_H]``.
* Orthonormal VSH basis ``(X_{lm}, Z_{lm} = r_hat x X_{lm}, Y_{lm} = psi_{lm} r_hat)``
  split into exact equatorial-reflection (``z -> -z``) parity blocks:
    - ``parity = +1``: TM with ``(l + m)`` even + TE with ``(l + m)`` odd (+ radial ``E_r``
      with ``(l + m)`` even, including ``l = 0`` when ``m = 0``!).
    - ``parity = -1``: TE with ``(l + m)`` even + TM with ``(l + m)`` odd (+ radial ``E_r``
      with ``(l + m)`` odd).
* Angular coupling matrices ``E_tt(r)`` and ``E_rr(r)`` assembled via exact Gauss-Legendre
  quadrature on ``cos(theta) in [-1, 1]`` (``N_theta_quad >= 2*L_max + 8``, exact to 16 digits
  for polynomials up to degree ``2*L_max + 4`` and strictly Hermitian when lossless).
* Exact canonical symplectic first-order radial ODE in ``(u, w_tilde = Omega_t^{-1} w)``:

      du/dr       = i [ Omega_t^2 - (1/r^2) L_r^T E_rr(r)^{-1} L_r ] w_tilde  = i P(r) w_tilde
      dw_tilde/dr = i [ E_tt(r)   - (1/r^2) Omega_t^{-2} Lambda_TE ] u        = i Q(r) u

  with Hermitian ``P(r), Q(r)`` in the lossless limit, marched overflow-free via:
    - Exact analytical Riccati-Bessel Redheffer star-product on unmodulated shells,
    - 4th-order Suzuki-composed symplectic implicit midpoint (Cayley-Redheffer reflection
      update ``R(r)``, ``||R(r)||_2 == 1`` everywhere when lossless!) on modulated shells,
    - Exact quasi-static Hermitian regular power-law initialization at ``r_min`` if the core
      shell itself is modulated.
* Exterior vacuum matching at ``r = R`` with exact negative-frequency outgoing Riccati-Hankel
  flip (``omega_n > 0``: in ``xi^(1)``, out ``xi^(2)``; ``omega_n < 0``: in ``xi^(2)``,
  out ``xi^(1)``), unit-power normalized so ``|S_{out, in}|^2 = P_out / P_in``.
* Holomorphic global BVP determinant ``Delta_global(omega; mod) / Delta_global(omega; 0)``
  tracking exact Schur-complement log-determinants across every slice for ``kappa``-invariant
  Nyquist unstable-pole counting in ``Im(omega) < 0``.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import linalg as sla
from scipy import special as sps

from src.exotic.kerr_floquet_2d import (
    _h1_rho_log,
    _h2_rho_log,
    _j_rho_log,
    compute_lorentz_ade_params,
)

ArrayLike = Union[float, Sequence[float], np.ndarray]

__all__ = [
    "Floquet3DResult",
    "polar_profile_fn",
    "recommended_wgm_m0_values_3d",
    "floquet_spherical_s_matrix_3d",
    "nyquist_stability_3d",
]

# 4th-order Suzuki symmetric composition weights for exact symplectic implicit midpoint
_SUZ_S1 = 1.0 / (4.0 - 4.0 ** (1.0 / 3.0))
_SUZ_S0 = 1.0 - 4.0 * _SUZ_S1
_SUZ_WEIGHTS = (_SUZ_S1, _SUZ_S1, _SUZ_S0, _SUZ_S1, _SUZ_S1)


class Floquet3DResult(dict):
    """Dictionary with attribute access (``res.G_fund`` == ``res['G_fund']``)."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:  # pragma: no cover
            raise AttributeError(name) from exc


# ---------------------------------------------------------------------------
# Polar profile g(theta) & exact Gauss-Legendre VSH basis cache
# ---------------------------------------------------------------------------


def polar_profile_fn(polar_profile: str, sin_theta: np.ndarray) -> np.ndarray:
    """Evaluate smooth equatorial modulation envelope ``g(theta)`` on ``sin(theta)``."""
    key = str(polar_profile).strip().lower()
    if key == "uniform":
        return np.ones_like(sin_theta, dtype=np.float64)
    if key == "sin2_theta":
        return sin_theta * sin_theta
    if key == "equatorial_belt":
        s2 = sin_theta * sin_theta
        return s2 * s2
    raise ValueError(
        f"Unknown polar_profile {polar_profile!r}; expected 'uniform', 'sin2_theta', or 'equatorial_belt'"
    )


def _normalized_legendre_and_dtheta(
    l_max: int, m_abs: int, x: np.ndarray, sin_theta: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute orthonormal ``y_{l, |m|}(cos theta)`` and ``d/dtheta y_{l, |m|}`` for ``l = |m|..l_max``.

    Satisfies ``int_{-1}^1 y_{l,|m|}(x) y_{l',|m|}(x) dx = delta_{l, l'}`` to machine precision
    using overflow-free three-term recurrence (zero factorial overflow up to large ``l_max``).
    """
    n_q = x.size
    mu = int(m_abs)
    if mu > l_max:
        return np.empty((0, n_q), dtype=np.float64), np.empty((0, n_q), dtype=np.float64)

    n_l = l_max - mu + 1
    y = np.zeros((n_l, n_q), dtype=np.float64)
    dy = np.zeros((n_l, n_q), dtype=np.float64)

    # Seed l = mu: y_{mu, mu} = sqrt((2*mu+1)/2 * (2*mu)! / (2^{2*mu} (mu!)^2)) * sin^mu(theta)
    log_norm = 0.5 * (
        math.log(0.5 * (2 * mu + 1))
        + float(sps.gammaln(2 * mu + 1))
        - 2.0 * mu * math.log(2.0)
        - 2.0 * float(sps.gammaln(mu + 1))
    )
    y[0] = math.exp(log_norm) * (sin_theta ** mu)
    # d/dtheta y_{mu, mu} = (mu * cos(theta) / sin(theta)) * y_{mu, mu}
    if mu > 0:
        dy[0] = (float(mu) * x / sin_theta) * y[0]
    else:
        dy[0] = 0.0

    if n_l >= 2:
        c_prev = 0.0
        c_curr = math.sqrt(((mu + 1) ** 2 - mu * mu) / float(4 * (mu + 1) ** 2 - 1))
        y[1] = math.sqrt(float(2 * mu + 3)) * x * y[0]
        dy[1] = ((float(mu + 1) * x) * y[1] - float(2 * (mu + 1) + 1) * c_curr * y[0]) / sin_theta
        c_prev = c_curr
        for idx in range(2, n_l):
            lv = mu + idx
            c_curr = math.sqrt((lv * lv - mu * mu) / float(4 * lv * lv - 1))
            y[idx] = (x * y[idx - 1] - c_prev * y[idx - 2]) / c_curr
            dy[idx] = (float(lv) * x * y[idx] - float(2 * lv + 1) * c_curr * y[idx - 1]) / sin_theta
            c_prev = c_curr

    return y, dy


_VSH_BASIS_CACHE: Dict[Tuple[int, int, int, int, int, int], Dict[str, Any]] = {}


def _build_vsh_basis(
    m0: int, p: int, n_harmonics: int, l_max: int, parity: int, n_theta_quad: int
) -> Dict[str, Any]:
    """Build cached Gauss-Legendre VSH basis & channel tables for a fixed ``(m0, parity)`` block."""
    key = (int(m0), int(p), int(n_harmonics), int(l_max), int(parity), int(n_theta_quad))
    cached = _VSH_BASIS_CACHE.get(key)
    if cached is not None:
        return cached

    if parity not in (+1, -1):
        raise ValueError(f"parity must be +1 or -1, got {parity}")

    n_vals = np.arange(-int(n_harmonics), int(n_harmonics) + 1, dtype=int)
    m_vals = int(m0) + n_vals * int(p)
    nh = int(n_vals.size)

    x_q, w_q = np.polynomial.legendre.leggauss(int(n_theta_quad))
    sin_q = np.sqrt(np.maximum(1.0 - x_q * x_q, 1e-300))

    # Precompute Legendre tables for each distinct |m|
    leg_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for mv in m_vals:
        ma = abs(int(mv))
        if ma not in leg_cache:
            leg_cache[ma] = _normalized_legendre_and_dtheta(l_max, ma, x_q, sin_q)

    # Assemble tangential channels (TE & TM) and radial E_r channels (including l=0 if m=0 & parity=+1)
    t_channels: List[Dict[str, Any]] = []
    t_theta_vecs: List[np.ndarray] = []
    t_phi_vecs: List[np.ndarray] = []
    r_channels: List[Dict[str, Any]] = []
    r_y_vecs: List[np.ndarray] = []

    for h_idx, (nv, mv) in enumerate(zip(n_vals, m_vals)):
        nv_i, mv_i = int(nv), int(mv)
        ma = abs(mv_i)
        if ma > l_max:
            continue
        y_arr, dy_arr = leg_cache[ma]

        # Radial E_r basis: Y_{lm} has P_z = +(-1)^{l+m}, so parity=+1 -> (l+m) even; parity=-1 -> (l+m) odd
        for lv in range(ma, l_max + 1):
            is_even = ((lv + mv_i) % 2) == 0
            if (parity == +1 and is_even) or (parity == -1 and not is_even):
                r_channels.append({"n": nv_i, "h_idx": h_idx, "l": lv, "m": mv_i})
                r_y_vecs.append(y_arr[lv - ma])

        # Tangential basis: l >= max(1, |m|)
        # parity=+1: TM (Z_{lm}) with (l+m) even, TE (X_{lm}) with (l+m) odd
        # parity=-1: TE (X_{lm}) with (l+m) even, TM (Z_{lm}) with (l+m) odd
        for lv in range(max(1, ma), l_max + 1):
            is_even = ((lv + mv_i) % 2) == 0
            pol = "TM" if ((parity == +1 and is_even) or (parity == -1 and not is_even)) else "TE"
            lam = math.sqrt(float(lv * (lv + 1)))
            yl = y_arr[lv - ma]
            dyl = dy_arr[lv - ma]
            if pol == "TM":
                # Z_{lm} = (1/lam) * [ (d_theta y) theta_hat - (i*m/sin theta) y phi_hat ]
                v_th = (dyl / lam).astype(np.complex128)
                v_ph = (-1j * float(mv_i) * yl / (lam * sin_q)).astype(np.complex128)
            else:
                # X_{lm} = Z_{lm} x r_hat = (1/lam) * [ -(i*m/sin theta) y theta_hat - (d_theta y) phi_hat ]
                v_th = (-1j * float(mv_i) * yl / (lam * sin_q)).astype(np.complex128)
                v_ph = (-dyl / lam).astype(np.complex128)

            t_channels.append(
                {
                    "idx": len(t_channels),
                    "n": nv_i,
                    "h_idx": h_idx,
                    "l": lv,
                    "m": mv_i,
                    "pol": pol,
                    "lam": lam,
                }
            )
            t_theta_vecs.append(v_th)
            t_phi_vecs.append(v_ph)

    n_t = len(t_channels)
    n_r = len(r_channels)
    if n_t == 0:
        raise ValueError(
            f"Empty tangential VSH block for m0={m0}, p={p}, n_harmonics={n_harmonics}, l_max={l_max}, parity={parity}"
        )

    B_th = np.asarray(t_theta_vecs, dtype=np.complex128)  # (N_t, N_q)
    B_ph = np.asarray(t_phi_vecs, dtype=np.complex128)    # (N_t, N_q)
    Y_r = np.asarray(r_y_vecs, dtype=np.float64) if n_r > 0 else np.empty((0, x_q.size), dtype=np.float64)

    t_h_idx = np.array([c["h_idx"] for c in t_channels], dtype=np.int64)
    t_n = np.array([c["n"] for c in t_channels], dtype=np.int64)
    t_l = np.array([c["l"] for c in t_channels], dtype=np.int64)
    t_m = np.array([c["m"] for c in t_channels], dtype=np.int64)
    t_is_te = np.array([c["pol"] == "TE" for c in t_channels], dtype=bool)
    t_lam_te_sq = np.where(t_is_te, t_l * (t_l + 1), 0.0).astype(np.float64)

    r_h_idx = np.array([c["h_idx"] for c in r_channels], dtype=np.int64) if n_r > 0 else np.empty(0, dtype=np.int64)

    # Exact radial-to-TM incidence matrix L_r (N_r x N_t): places lambda_l on matching (h_idx, l) TM channel
    r_lookup = {(c["h_idx"], c["l"]): idx for idx, c in enumerate(r_channels)}
    L_r = np.zeros((n_r, n_t), dtype=np.float64)
    for col, c in enumerate(t_channels):
        if c["pol"] == "TM":
            row = r_lookup[(c["h_idx"], c["l"])]
            L_r[row, col] = c["lam"]

    # Index slices per Floquet harmonic h_idx (for ultra-fast block assembly of E_tt and E_rr!)
    t_groups = [np.nonzero(t_h_idx == h)[0] for h in range(nh)]
    r_groups = [np.nonzero(r_h_idx == h)[0] for h in range(nh)]

    data = {
        "n_vals": n_vals,
        "m_vals": m_vals,
        "nh": nh,
        "x_q": x_q,
        "w_q": w_q,
        "sin_q": sin_q,
        "t_channels": t_channels,
        "r_channels": r_channels,
        "n_t": n_t,
        "n_r": n_r,
        "B_th": B_th,
        "B_ph": B_ph,
        "Y_r": Y_r,
        "t_h_idx": t_h_idx,
        "t_n": t_n,
        "t_l": t_l,
        "t_m": t_m,
        "t_is_te": t_is_te,
        "t_lam_te_sq": t_lam_te_sq,
        "r_h_idx": r_h_idx,
        "L_r": L_r,
        "t_groups": t_groups,
        "r_groups": r_groups,
    }
    _VSH_BASIS_CACHE[key] = data
    return data


# ---------------------------------------------------------------------------
# Vectorized Stiffness-Lorentz Local Permittivity & Angular Matrices (E_tt, E_rr)
# ---------------------------------------------------------------------------


def _eval_shell_angular_matrices(
    basis: Dict[str, Any],
    omega_n: np.ndarray,
    *,
    chi0_j: float,
    eta_j: float,
    sigma_rem_j: float,
    omega_match: float,
    omega_res: float,
    gamma_L: float,
    g_theta: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Compute exact Gauss-Legendre angular matrices ``(E_tt, E_rr_inv_Lr, eps_diag_n, is_modulated)``.

    Evaluates the batched tridiagonal stiffness-Lorentz inverse ``M_osc(theta_q)^{-1}`` across
    all Gauss-Legendre nodes ``q = 0..N_q-1`` in ONE vectorized ``np.linalg.solve`` call!
    """
    nh = int(basis["nh"])
    n_t = int(basis["n_t"])
    n_r = int(basis["n_r"])
    w_q = basis["w_q"]
    n_q = int(w_q.size)

    inv_wr2 = 1.0 / (omega_res * omega_res)
    u0 = (omega_match * omega_match) * inv_wr2
    un = (omega_n * omega_n) * inv_wr2
    g0 = (gamma_L * omega_match) * inv_wr2
    gn = (gamma_L * omega_n) * inv_wr2
    one_m_u0 = 1.0 - u0
    wp2_tilde = chi0_j * (one_m_u0 + (g0 * g0) / one_m_u0)
    diag_m = (1.0 - un) + 1j * gn
    ohmic_n = -1j * sigma_rem_j / omega_n

    is_mod = (chi0_j > 0.0) and (abs(eta_j) > 0.0) and (nh > 1) and bool(np.any(np.abs(g_theta) > 0.0))
    if not is_mod:
        eps_n = 1.0 + (wp2_tilde / diag_m if chi0_j > 0.0 else 0.0) + ohmic_n
        E_tt = np.diag(eps_n[basis["t_h_idx"]]).astype(np.complex128)
        if n_r > 0:
            inv_eps_r = 1.0 / eps_n[basis["r_h_idx"]]
            Lr_inv_Err_Lr = basis["L_r"].T @ (inv_eps_r[:, None] * basis["L_r"])
        else:
            Lr_inv_Err_Lr = np.zeros((n_t, n_t), dtype=np.complex128)
        return E_tt, Lr_inv_Err_Lr, eps_n.astype(np.complex128), False

    # Batched (N_q, nh, nh) inversion of M_tilde(theta_q)
    M_q = np.zeros((n_q, nh, nh), dtype=np.complex128)
    idx_h = np.arange(nh)
    M_q[:, idx_h, idx_h] = diag_m[None, :]
    off_q = (-0.5 * eta_j * one_m_u0) * g_theta  # (N_q,)
    idx_o = np.arange(nh - 1)
    M_q[:, idx_o, idx_o + 1] = off_q[:, None]
    M_q[:, idx_o + 1, idx_o] = off_q[:, None]

    eye_q = np.broadcast_to(np.eye(nh, dtype=np.complex128), (n_q, nh, nh))
    eps_q = eye_q + wp2_tilde * np.linalg.solve(M_q, eye_q)
    eps_q[:, idx_h, idx_h] += ohmic_n[None, :]
    # Weight by Gauss-Legendre quadrature weights w_q
    eps_qw = eps_q * w_q[:, None, None]  # (N_q, nh, nh)

    # Assemble E_tt (N_t x N_t) and E_rr (N_r x N_r) via fast harmonic-block contractions
    B_th = basis["B_th"]
    B_ph = basis["B_ph"]
    Y_r = basis["Y_r"]
    t_groups = basis["t_groups"]
    r_groups = basis["r_groups"]

    E_tt = np.zeros((n_t, n_t), dtype=np.complex128)
    for ha in range(nh):
        ga = t_groups[ha]
        if ga.size == 0:
            continue
        bth_a_c = np.conj(B_th[ga])  # (na, N_q)
        bph_a_c = np.conj(B_ph[ga])
        for hb in range(nh):
            gb = t_groups[hb]
            if gb.size == 0:
                continue
            ew = eps_qw[:, ha, hb]  # (N_q,)
            if not np.any(ew != 0.0):
                continue
            blk = (bth_a_c * ew[None, :]) @ B_th[gb].T + (bph_a_c * ew[None, :]) @ B_ph[gb].T
            E_tt[np.ix_(ga, gb)] = blk

    if n_r > 0:
        E_rr = np.zeros((n_r, n_r), dtype=np.complex128)
        for ha in range(nh):
            ga = r_groups[ha]
            if ga.size == 0:
                continue
            ya = Y_r[ga]  # real (na, N_q)
            for hb in range(nh):
                gb = r_groups[hb]
                if gb.size == 0:
                    continue
                ew = eps_qw[:, ha, hb]
                if not np.any(ew != 0.0):
                    continue
                E_rr[np.ix_(ga, gb)] = (ya * ew[None, :]) @ Y_r[gb].T
        Lr = basis["L_r"]
        Lr_inv_Err_Lr = Lr.T @ np.linalg.solve(E_rr, Lr)
    else:
        Lr_inv_Err_Lr = np.zeros((n_t, n_t), dtype=np.complex128)

    eps_diag_mean = np.mean(eps_q[:, idx_h, idx_h], axis=0)
    return E_tt, Lr_inv_Err_Lr, eps_diag_mean, True


# ---------------------------------------------------------------------------
# Overflow-Free Riccati-Bessel/Hankel Kernels & Exact Redheffer Propagators
# ---------------------------------------------------------------------------


def _riccati_j_rho_log(l_arr: np.ndarray, z_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Overflow-free ``(psi_l'(z)/psi_l(z), log psi_l(z))`` where ``psi_l(z) = sqrt(pi*z/2) J_{l+1/2}(z)``."""
    nu = l_arr.astype(np.float64) + 0.5
    rho_j, log_j = _j_rho_log(nu, z_arr)
    rho_psi = rho_j + 0.5 / z_arr
    log_psi = log_j + 0.5 * np.log(0.5 * math.pi * z_arr)
    return rho_psi, log_psi


def _riccati_h1_rho_log(l_arr: np.ndarray, z_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Overflow-free ``(xi1_l'(z)/xi1_l(z), log xi1_l(z))`` where ``xi1_l(z) = sqrt(pi*z/2) H^{(1)}_{l+1/2}(z)``."""
    nu = l_arr.astype(np.float64) + 0.5
    rho_h, log_h = _h1_rho_log(nu, z_arr)
    rho_xi = rho_h + 0.5 / z_arr
    log_xi = log_h + 0.5 * np.log(0.5 * math.pi * z_arr)
    return rho_xi, log_xi


def _riccati_h2_rho_log(l_arr: np.ndarray, z_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Overflow-free ``(xi2_l'(z)/xi2_l(z), log xi2_l(z))`` where ``xi2_l(z) = sqrt(pi*z/2) H^{(2)}_{l+1/2}(z)``."""
    nu = l_arr.astype(np.float64) + 0.5
    rho_h, log_h = _h2_rho_log(nu, z_arr)
    rho_xi = rho_h + 0.5 / z_arr
    log_xi = log_h + 0.5 * np.log(0.5 * math.pi * z_arr)
    return rho_xi, log_xi


def _complex_wavenumber_decay_branch(omega_n: np.ndarray, eps_n: np.ndarray) -> np.ndarray:
    """Choose ``k_n = sqrt(omega_n^2 * eps_n)`` with ``Im(k_n) <= 0`` (and ``Re >= 0`` if real)."""
    k2 = (omega_n * omega_n) * eps_n
    k = np.sqrt(k2 + 0j)
    # Put Im(k) <= 0 so H^{(2)}(k r) ~ exp(-i k r) decays outward as r increases!
    flip = (k.imag > 0.0) | ((k.imag == 0.0) & (k.real < 0.0))
    return np.where(flip, -k, k)


def _slogdet_complex(mat: np.ndarray) -> complex:
    """Return complex ``log(det(mat))`` as ``log|det| + i*arg(det)``."""
    sign, logabs = np.linalg.slogdet(mat)
    return complex(float(logabs), math.atan2(float(sign.imag), float(sign.real)))


def _init_unmodulated_core_R(
    basis: Dict[str, Any],
    omega_t: np.ndarray,
    eps_n: np.ndarray,
    r_init: float,
    kappa: float,
) -> np.ndarray:
    """Exact analytical Riccati-Bessel reflection matrix ``R(r_init)`` for an unmodulated core."""
    t_h = basis["t_h_idx"]
    t_l = basis["t_l"]
    is_te = basis["t_is_te"]
    eps_t = eps_n[t_h]
    k_t = _complex_wavenumber_decay_branch(omega_t, eps_t)
    z = k_t * float(r_init)
    rho, _ = _riccati_j_rho_log(t_l, z)

    # For TE: u = 1, kappa*w_tilde = (kappa * k / (i * w^2)) * rho
    # For TM: kappa*w_tilde = kappa, u = (k / (i * eps)) * rho
    u_vec = np.where(is_te, 1.0 + 0j, (k_t / (1j * eps_t)) * rho)
    kw_vec = np.where(is_te, (kappa * k_t / (1j * omega_t * omega_t)) * rho, kappa + 0j)
    r_diag = (u_vec - kw_vec) / (u_vec + kw_vec)
    return np.diag(r_diag)


def _init_modulated_core_R(
    basis: Dict[str, Any],
    omega_t: np.ndarray,
    E_tt: np.ndarray,
    Lr_inv_Err_Lr: np.ndarray,
    r_min: float,
    kappa: float,
) -> np.ndarray:
    """Exact quasi-static regular power-law reflection matrix ``R(r_min)`` for a modulated core.

    Preserves exact Hermitian impedance ``u = -i Z_0 w_tilde`` (zero action flux to ``1e-16``)
    when lossless by solving the exact TM quasi-static exponent eigenproblem
    ``E_tt_TM @ (L_r^T E_rr^{-1} L_r)_TM @ v = alpha*(alpha + 1) * v``.
    """
    n_t = int(basis["n_t"])
    is_te = basis["t_is_te"]
    t_l = basis["t_l"]
    te_idx = np.nonzero(is_te)[0]
    tm_idx = np.nonzero(~is_te)[0]

    U0 = np.zeros((n_t, n_t), dtype=np.complex128)
    KW0 = np.zeros((n_t, n_t), dtype=np.complex128)

    # TE modes at r -> 0: u_TE ~ r^{l+1}, w_tilde_TE = (l+1) / (i * w^2 * r) * u_TE
    if te_idx.size > 0:
        for pos in te_idx:
            U0[pos, pos] = 1.0 + 0j
            KW0[pos, pos] = kappa * float(t_l[pos] + 1) / (1j * (omega_t[pos] ** 2) * r_min)

    # TM modes at r -> 0: exact coupled quasi-static regular power-law branch
    if tm_idx.size > 0:
        Ett_tm = E_tt[np.ix_(tm_idx, tm_idx)]
        C_tm = Lr_inv_Err_Lr[np.ix_(tm_idx, tm_idx)]
        M_tm = Ett_tm @ C_tm
        evals, evecs = np.linalg.eig(M_tm)
        # Regular root alpha = (-1 + sqrt(1 + 4*mu)) / 2 with Re(alpha) > 0
        sr = np.sqrt(1.0 + 4.0 * evals + 0j)
        sr = np.where(sr.real < 0.0, -sr, sr)
        alpha_p1 = 0.5 * (1.0 + sr)  # alpha + 1
        # u_TM(r_min) = (1 / (i * r_min)) * E_tt_TM^{-1} @ V @ diag(alpha+1) @ V^{-1} @ w_tilde_TM(r_min)
        A_mat = evecs @ (alpha_p1[:, None] * np.linalg.solve(evecs, np.eye(tm_idx.size, dtype=np.complex128)))
        Z_tm = np.linalg.solve(Ett_tm, A_mat) / (1j * r_min * kappa)
        U0[np.ix_(tm_idx, tm_idx)] = Z_tm
        KW0[np.ix_(tm_idx, tm_idx)] = np.eye(tm_idx.size, dtype=np.complex128)

    F0 = U0 - KW0
    G0 = U0 + KW0
    return np.linalg.solve(G0.T, F0.T).T


def _propagate_unmodulated_shell_redheffer(
    R_in: np.ndarray,
    basis: Dict[str, Any],
    omega_t: np.ndarray,
    eps_n: np.ndarray,
    r_a: float,
    r_b: float,
    kappa: float,
    track_logdet: bool = False,
) -> Tuple[np.ndarray, complex]:
    """Exact overflow-free analytical Riccati-Bessel Redheffer star-product across ``[r_a, r_b]``."""
    t_h = basis["t_h_idx"]
    t_l = basis["t_l"]
    is_te = basis["t_is_te"]
    eps_t = eps_n[t_h]
    k_t = _complex_wavenumber_decay_branch(omega_t, eps_t)

    za = k_t * float(r_a)
    zb = k_t * float(r_b)
    rfa, lfa = _riccati_j_rho_log(t_l, za)
    rfb, lfb = _riccati_j_rho_log(t_l, zb)
    rga, lga = _riccati_h2_rho_log(t_l, za)
    rgb, lgb = _riccati_h2_rho_log(t_l, zb)

    # Bounded O(1) amplitude ratios: psi_hat(a) = psi(a)/psi(b), xi_hat(b) = xi2(b)/xi2(a)
    # Clamp real exponent defensively to avoid exp overflow in extreme complex-omega corners
    d_f = lfa - lfb
    d_g = lgb - lga
    psi_a = np.exp(np.clip(d_f.real, -700.0, 700.0) + 1j * d_f.imag)
    xi_b = np.exp(np.clip(d_g.real, -700.0, 700.0) + 1j * d_g.imag)

    # Mode 1 (psi_hat: 1 at r_b, psi_a at r_a); Mode 2 (xi_hat: 1 at r_a, xi_b at r_b)
    fac_te = kappa * k_t / (1j * omega_t * omega_t)
    fac_tm = k_t / (1j * eps_t)

    def _fg_mode(amp: np.ndarray, rho: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        u = np.where(is_te, amp, fac_tm * rho * amp)
        kw = np.where(is_te, fac_te * rho * amp, kappa * amp)
        return u - kw, u + kw

    fa1, ga1 = _fg_mode(psi_a, rfa)
    fb1, gb1 = _fg_mode(np.ones_like(psi_a), rfb)
    fa2, ga2 = _fg_mode(np.ones_like(xi_b), rga)
    fb2, gb2 = _fg_mode(xi_b, rgb)

    # Solve 2x2 diagonal Redheffer mapping: [g_a; f_b] = D [f_a; g_b]
    # N_in = [[fa1, fa2], [gb1, gb2]] is anti-diagonal O(1) well-conditioned!
    det_n = fa1 * gb2 - fa2 * gb1
    D11 = (ga1 * gb2 - ga2 * gb1) / det_n
    D12 = (fa1 * ga2 - fa2 * ga1) / det_n
    D21 = (fb1 * gb2 - fb2 * gb1) / det_n
    D22 = (fa1 * fb2 - fa2 * fb1) / det_n

    # Redheffer star-product: R_out = D22 + D21 * R_in * (I - D11 * R_in)^{-1} * D12
    n_t = R_in.shape[0]
    M_star = np.eye(n_t, dtype=np.complex128) - D11[:, None] * R_in
    # Solve M_star @ X = diag(D12)
    X = np.linalg.solve(M_star, np.diag(D12))
    R_out = np.diag(D22) + (D21[:, None] * (R_in @ X))

    ld = _slogdet_complex(M_star) if track_logdet else 0.0j
    return R_out, ld


def _midpoint_cayley_step(
    R_in: np.ndarray,
    P_mid: np.ndarray,
    Q_mid: np.ndarray,
    h: float,
    kappa: float,
    track_logdet: bool = False,
) -> Tuple[np.ndarray, complex]:
    """Single exact symplectic implicit-midpoint Cayley-Redheffer step ``R(r_a) -> R(r_b)``.

    Conserves 3D vector Manley-Rowe wave action identically (``||R_out||_2 == 1`` when lossless)
    for ANY step size ``h``, using only two ``N_t x N_t`` linear solves!
    """
    n_t = R_in.shape[0]
    eye = np.eye(n_t, dtype=np.complex128)
    P_hat = (0.5 * h / kappa) * P_mid
    Q_hat = (0.5 * h * kappa) * Q_mid

    U_a = 0.5 * (eye + R_in)
    W_a = 0.5 * (eye - R_in)

    PQ = P_hat @ Q_hat
    M_k = eye + PQ
    rhs_u = (eye - PQ) @ U_a + (2j * P_hat) @ W_a
    U_b = np.linalg.solve(M_k, rhs_u)
    W_b = W_a + (1j * Q_hat) @ (U_b + U_a)

    F_b = U_b - W_b
    G_b = U_b + W_b
    # R_out = F_b @ G_b^{-1}
    R_out = np.linalg.solve(G_b.T, F_b.T).T

    if track_logdet:
        ld = _slogdet_complex(M_k) + _slogdet_complex(G_b)
    else:
        ld = 0.0j
    return R_out, ld


def _expm_cayley_step(
    R_in: np.ndarray,
    P_mid: np.ndarray,
    Q_mid: np.ndarray,
    h: float,
    kappa: float,
    track_logdet: bool = False,
) -> Tuple[np.ndarray, complex]:
    """Exact symplectic matrix-exponential Cayley step ``R(r_a) -> R(r_b)`` with ``det(exp(h G)) == 1``.

    Because ``tr(G) == 0`` identically, ``exp(h G)`` has determinant ``1`` everywhere in the complex
    ``omega``-plane — eliminating ALL spurious Cayley midpoint zeros ``I + (h^2/4) P Q = 0`` even deep
    inside the Reststrahlen band (``eps < 0``) for exact holomorphic Nyquist stability counting.
    """
    n_t = R_in.shape[0]
    G = np.zeros((2 * n_t, 2 * n_t), dtype=np.complex128)
    G[:n_t, n_t:] = (1j * h / kappa) * P_mid
    G[n_t:, :n_t] = (1j * h * kappa) * Q_mid
    g_norm = float(np.max(np.sum(np.abs(G), axis=1)))
    n_rep = max(1, int(math.ceil(g_norm / 6.0)))
    E = sla.expm(G / float(n_rep))
    E11 = E[:n_t, :n_t]
    E12 = E[:n_t, n_t:]
    E21 = E[n_t:, :n_t]
    E22 = E[n_t:, n_t:]

    eye = np.eye(n_t, dtype=np.complex128)
    R = R_in
    ld = 0.0j
    for _ in range(n_rep):
        U_a = 0.5 * (eye + R)
        W_a = 0.5 * (eye - R)
        U_b = E11 @ U_a + E12 @ W_a
        W_b = E21 @ U_a + E22 @ W_a
        F_b = U_b - W_b
        G_b = U_b + W_b
        R = np.linalg.solve(G_b.T, F_b.T).T
        if track_logdet:
            ld += _slogdet_complex(G_b)
    return R, ld


def _propagate_modulated_shell_expm(
    R_in: np.ndarray,
    omega_t: np.ndarray,
    lam_te_sq: np.ndarray,
    E_tt: np.ndarray,
    Lr_inv_Err_Lr: np.ndarray,
    r_grid: np.ndarray,
    kappa: float,
    track_logdet: bool = False,
) -> Tuple[np.ndarray, complex]:
    """Exact pole-free symplectic exponential-midpoint propagator across ``r_grid`` (for Nyquist)."""
    omega_t_sq_diag = np.diag(omega_t * omega_t)
    inv_omega_t_sq_lam = np.diag(lam_te_sq / (omega_t * omega_t))
    R = R_in
    ld_tot = 0.0j
    for s in range(r_grid.size - 1):
        ra = float(r_grid[s])
        rb = float(r_grid[s + 1])
        h = rb - ra
        r_mid = 0.5 * (ra + rb)
        inv_r2 = 1.0 / (r_mid * r_mid)
        P_mid = omega_t_sq_diag - inv_r2 * Lr_inv_Err_Lr
        Q_mid = E_tt - inv_r2 * inv_omega_t_sq_lam
        R, ld_s = _expm_cayley_step(R, P_mid, Q_mid, h, kappa, track_logdet=track_logdet)
        ld_tot += ld_s
    return R, ld_tot


def _propagate_diagonal_shell_expm(
    R_in: np.ndarray,
    omega_t: np.ndarray,
    lam_te_sq: np.ndarray,
    e_tt_diag: np.ndarray,
    c_rr_diag: np.ndarray,
    r_grid: np.ndarray,
    kappa: float,
    track_logdet: bool = False,
) -> Tuple[np.ndarray, complex]:
    """Vectorized scalar fast-path of ``_propagate_modulated_shell_expm`` for ``zero_mod=True``."""
    r_vec = np.diag(R_in).copy()
    w2 = omega_t * omega_t
    inv_w2_lam = lam_te_sq / w2
    ld_tot = 0.0j

    for s in range(r_grid.size - 1):
        ra = float(r_grid[s])
        rb = float(r_grid[s + 1])
        h = rb - ra
        r_mid = 0.5 * (ra + rb)
        inv_r2 = 1.0 / (r_mid * r_mid)
        a_v = (1j * h / kappa) * (w2 - inv_r2 * c_rr_diag)
        b_v = (1j * h * kappa) * (e_tt_diag - inv_r2 * inv_w2_lam)
        g_norm = float(max(np.max(np.abs(a_v)), np.max(np.abs(b_v))))
        n_rep = max(1, int(math.ceil(g_norm / 6.0)))
        a_s = a_v / float(n_rep)
        b_s = b_v / float(n_rep)
        # Exact 2x2 exp([[0, a_s], [b_s, 0]]) = [[cosh(mu), a_s*sinhc(mu)], [b_s*sinhc(mu), cosh(mu)]]
        mu = np.sqrt(a_s * b_s + 0j)
        ch = np.cosh(mu)
        sinhc = np.where(np.abs(mu) > 1e-6, np.sinh(mu) / np.where(np.abs(mu) > 1e-6, mu, 1.0), 1.0 + (mu * mu) / 6.0)
        e12 = a_s * sinhc
        e21 = b_s * sinhc
        for _ in range(n_rep):
            u_a = 0.5 * (1.0 + r_vec)
            w_a = 0.5 * (1.0 - r_vec)
            u_b = ch * u_a + e12 * w_a
            w_b = e21 * u_a + ch * w_a
            f_b = u_b - w_b
            g_b = u_b + w_b
            r_vec = f_b / g_b
            if track_logdet:
                ld_tot += complex(float(np.sum(np.log(np.abs(g_b)))), float(np.sum(np.angle(g_b))))
    return np.diag(r_vec), ld_tot


def _propagate_diagonal_shell_suzuki4(
    R_in: np.ndarray,
    omega_t: np.ndarray,
    lam_te_sq: np.ndarray,
    e_tt_diag: np.ndarray,
    c_rr_diag: np.ndarray,
    r_grid: np.ndarray,
    kappa: float,
    track_logdet: bool = False,
) -> Tuple[np.ndarray, complex]:
    """Exact vectorized diagonal fast-path of Suzuki-4 midpoint (for ``zero_mod=True`` reference)."""
    r_vec = np.diag(R_in).copy()
    w2 = omega_t * omega_t
    inv_w2_lam = lam_te_sq / w2
    ld_tot = 0.0j

    for s in range(r_grid.size - 1):
        ra = float(r_grid[s])
        rb = float(r_grid[s + 1])
        h_mac = rb - ra
        r_cur = ra
        for w_suz in _SUZ_WEIGHTS:
            h_sub = w_suz * h_mac
            r_mid = r_cur + 0.5 * h_sub
            inv_r2 = 1.0 / (r_mid * r_mid)
            p_hat = (0.5 * h_sub / kappa) * (w2 - inv_r2 * c_rr_diag)
            q_hat = (0.5 * h_sub * kappa) * (e_tt_diag - inv_r2 * inv_w2_lam)
            u_a = 0.5 * (1.0 + r_vec)
            w_a = 0.5 * (1.0 - r_vec)
            pq = p_hat * q_hat
            m_k = 1.0 + pq
            u_b = ((1.0 - pq) * u_a + (2j * p_hat) * w_a) / m_k
            w_b = w_a + (1j * q_hat) * (u_b + u_a)
            f_b = u_b - w_b
            g_b = u_b + w_b
            r_vec = f_b / g_b
            if track_logdet:
                prod_mg = m_k * g_b
                ld_tot += complex(float(np.sum(np.log(np.abs(prod_mg)))), float(np.sum(np.angle(prod_mg))))
            r_cur += h_sub
    return np.diag(r_vec), ld_tot


def _propagate_modulated_shell_suzuki4(
    R_in: np.ndarray,
    omega_t: np.ndarray,
    lam_te_sq: np.ndarray,
    E_tt: np.ndarray,
    Lr_inv_Err_Lr: np.ndarray,
    r_grid: np.ndarray,
    kappa: float,
    track_logdet: bool = False,
) -> Tuple[np.ndarray, complex]:
    """4th-order Suzuki symplectic midpoint propagator across radial nodes ``r_grid``."""
    omega_t_sq_diag = np.diag(omega_t * omega_t)
    inv_omega_t_sq_lam = np.diag(lam_te_sq / (omega_t * omega_t))
    R = R_in
    ld_tot = 0.0j

    for s in range(r_grid.size - 1):
        ra = float(r_grid[s])
        rb = float(r_grid[s + 1])
        h_mac = rb - ra
        r_cur = ra
        for w_suz in _SUZ_WEIGHTS:
            h_sub = w_suz * h_mac
            r_mid = r_cur + 0.5 * h_sub
            inv_r2 = 1.0 / (r_mid * r_mid)
            P_mid = omega_t_sq_diag - inv_r2 * Lr_inv_Err_Lr
            Q_mid = E_tt - inv_r2 * inv_omega_t_sq_lam
            R, ld_step = _midpoint_cayley_step(R, P_mid, Q_mid, h_sub, kappa, track_logdet=track_logdet)
            ld_tot += ld_step
            r_cur += h_sub
    return R, ld_tot


def _build_shell_r_grid(
    r_a: float,
    r_b: float,
    omega_band_max: float,
    n_idx_est: float,
    l_max: int,
    n_sub_override: Optional[int] = None,
    is_core: bool = False,
) -> np.ndarray:
    """Choose smooth (logarithmic near core, uniform in outer shells) radial macro-grid."""
    if is_core:
        # Geometric radial nodes from r_min to r_b so h/r stays small against 1/r^2 centrifugal term!
        r_min = min(0.005 * r_b, 0.015 / max(omega_band_max * n_idx_est, 1.0))
        r_min = max(r_min, 1e-4 * r_b)
        max_hr = min(0.12, 0.55 / max(float(l_max), 3.0))
        n_geo = max(24, int(math.ceil(math.log(r_b / r_min) / max_hr)))
        n_phase = int(math.ceil(omega_band_max * n_idx_est * r_b / 0.20))
        n_steps = max(n_geo, n_phase)
        if n_sub_override is not None:
            n_steps = max(n_steps, int(n_sub_override))
        return np.geomspace(r_min, r_b, n_steps + 1)

    if n_sub_override is not None:
        n_sub = max(2, int(n_sub_override))
    else:
        dr = r_b - r_a
        phase_steps = int(math.ceil(omega_band_max * n_idx_est * dr / 0.18))
        geo_steps = int(math.ceil(math.log(r_b / r_a) * max(2.5, 0.6 * float(l_max))))
        n_sub = max(6, min(96, max(phase_steps, geo_steps)))
    return np.linspace(r_a, r_b, n_sub + 1)


# ---------------------------------------------------------------------------
# Exterior Vacuum Matching & Global Propagation Engine
# ---------------------------------------------------------------------------


def _exterior_vacuum_match(
    R_ext: np.ndarray,
    basis: Dict[str, Any],
    omega_t: np.ndarray,
    radius: float,
    kappa: float,
    *,
    need_S: bool = True,
) -> Tuple[Optional[np.ndarray], np.ndarray, np.ndarray]:
    """Match interior Cayley reflection ``R_ext`` to unit-power exterior Riccati-Hankel waves.

    Handles both real ``omega_n`` (S-matrix) and complex ``omega_n`` (Nyquist in ``Im(omega) <= 0``)
    with exact negative-frequency outgoing flip:
      * ``Re(omega_n) >= 0``: ``k_n = +omega_n``, in = ``xi^(1)``, out = ``xi^(2)``
      * ``Re(omega_n) <  0``: ``k_n = -omega_n``, in = ``xi^(2)``, out = ``xi^(1)``
    """
    n_t = R_ext.shape[0]
    t_l = basis["t_l"]
    is_te = basis["t_is_te"]

    pos_mask = omega_t.real >= 0.0
    k_t = np.where(pos_mask, omega_t, -omega_t)  # Re(k_t) >= 0
    z = k_t * float(radius)

    rho1, log1 = _riccati_h1_rho_log(t_l, z)
    rho2, log2 = _riccati_h2_rho_log(t_l, z)

    rho_in = np.where(pos_mask, rho1, rho2)
    rho_out = np.where(pos_mask, rho2, rho1)
    log_in = np.where(pos_mask, log1, log2)
    log_out = np.where(pos_mask, log2, log1)

    # Scaled exterior basis (dividing out phi_out(k*R) -> zero overflow!)
    d_u_out = np.where(is_te, 1.0 + 0j, -1j * rho_out)
    d_w_out = np.where(is_te, (k_t / (1j * omega_t * omega_t)) * rho_out, 1.0 / k_t)

    d_u_in = np.where(is_te, 1.0 + 0j, -1j * rho_in)
    d_w_in = np.where(is_te, (k_t / (1j * omega_t * omega_t)) * rho_in, 1.0 / k_t)

    eye = np.eye(n_t, dtype=np.complex128)
    U_R = 0.5 * (eye + R_ext)
    W_R = (0.5 / kappa) * (eye - R_ext)

    M_out = d_w_out[:, None] * U_R - d_u_out[:, None] * W_R
    M_in = d_w_in[:, None] * U_R - d_u_in[:, None] * W_R

    if not need_S:
        return None, M_out, M_in

    # Exact analytical Riccati-Hankel Wronskian elimination (zero cancellation/underflow
    # for high l >= 8 and small |k*R| -> 0). Using W[xi^(1), xi^(2)] = -2i identically:
    #   M_in - M_out = -diag(pref * exp(-(log_in + log_out))) @ B_sc,
    # where pref = -2/omega_t (TE) or +2/omega_t (TM), and B_sc has rows U_R (TE) or k_t*W_R (TM).
    # Substituting M_in = M_out + (M_in - M_out) cancels BOTH d_wronsk and log_in identically:
    #   S = -diag(exp(log_in - log_out)) + diag(exp(-log_out)) @ B_sc @ M_out^{-1} @ diag(pref * exp(-log_out)).
    pref = np.where(is_te, -2.0 / omega_t, 2.0 / omega_t)
    B_sc = np.where(is_te[:, None], U_R, k_t[:, None] * W_R)
    neg_log_out = -log_out
    e_neg_out = np.exp(np.minimum(neg_log_out.real, 700.0) + 1j * neg_log_out.imag)
    rhs = np.diag(pref * e_neg_out)
    row_scale = np.linalg.norm(M_out, axis=1, keepdims=True)
    row_scale = np.where(row_scale > 0.0, row_scale, 1.0)
    X_sol = np.linalg.solve(M_out / row_scale, rhs / row_scale)
    diff_diag = log_in - log_out
    S_bg = -np.exp(np.clip(diff_diag.real, -700.0, 700.0) + 1j * diff_diag.imag)
    S = np.diag(S_bg) + e_neg_out[:, None] * (B_sc @ X_sol)
    return S, M_out, M_in


def _prepare_3d_sphere_inputs(
    r_edges: ArrayLike,
    eps0_layers: ArrayLike,
    sigma_layers: Optional[ArrayLike],
    dwres2_over_wres02_layers: Optional[ArrayLike],
    deps_layers: Optional[ArrayLike],
    *,
    omega0: float,
    omega_res: float,
    lorentz_gamma_ratio: float,
    gamma_L: Optional[float],
    max_stiff_mod_ratio: Optional[float],
    validate: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Validate and convert layered 3D sphere specs into exact Lorentz stiffness ADE parameters."""
    r = np.atleast_1d(np.asarray(r_edges, dtype=np.float64)).ravel()
    eps0 = np.atleast_1d(np.asarray(eps0_layers, dtype=np.float64)).ravel()
    if eps0.size == 1 and r.size > 1:
        eps0 = np.full(r.size, eps0[0], dtype=np.float64)
    if sigma_layers is None:
        sigma = np.zeros(r.size, dtype=np.float64)
    else:
        sigma = np.atleast_1d(np.asarray(sigma_layers, dtype=np.float64)).ravel()
        if sigma.size == 1 and r.size > 1:
            sigma = np.full(r.size, sigma[0], dtype=np.float64)

    if r.size == 0 or np.any(r <= 0.0) or np.any(np.diff(r) <= 0.0):
        raise ValueError("r_edges must be strictly increasing and positive")
    if not (r.size == eps0.size == sigma.size):
        raise ValueError(f"Layer lengths must match: r={r.size}, eps0={eps0.size}, sigma={sigma.size}")
    if validate:
        if np.any(eps0 < 1.0 - 1e-12):
            raise ValueError(f"eps0_layers must be >= 1.0, got min={float(np.min(eps0)):.6g}")
        if np.any(sigma < -1e-12):
            raise ValueError(f"sigma_layers must be >= 0 (passive), got min={float(np.min(sigma)):.6g}")

    if dwres2_over_wres02_layers is not None:
        frac = np.atleast_1d(np.asarray(dwres2_over_wres02_layers, dtype=np.float64)).ravel()
        if frac.size == 1 and r.size > 1:
            frac = np.full(r.size, frac[0], dtype=np.float64)
        if frac.size != r.size:
            raise ValueError(f"dwres2_over_wres02_layers length ({frac.size}) must match r_edges ({r.size})")
        dwres2 = frac * (omega_res * omega_res)
        deps_dummy = np.zeros(r.size, dtype=np.float64)
    elif deps_layers is not None:
        deps_dummy = np.atleast_1d(np.asarray(deps_layers, dtype=np.float64)).ravel()
        if deps_dummy.size == 1 and r.size > 1:
            deps_dummy = np.full(r.size, deps_dummy[0], dtype=np.float64)
        dwres2 = None
    else:
        deps_dummy = np.zeros(r.size, dtype=np.float64)
        dwres2 = np.zeros(r.size, dtype=np.float64)

    ade = compute_lorentz_ade_params(
        eps0,
        deps_dummy,
        sigma,
        omega0=omega0,
        lorentz_omega_res=omega_res,
        lorentz_gamma_ratio=lorentz_gamma_ratio,
        gamma_L=gamma_L,
        modulation_model="stiffness",
        d_omega_res_sq_layers=dwres2,
        max_stiff_mod_ratio=max_stiff_mod_ratio if validate else None,
    )
    return r, eps0, sigma, ade


def _propagate_sphere_interior(
    r_edges: np.ndarray,
    eps0: np.ndarray,
    ade: Dict[str, Any],
    basis: Dict[str, Any],
    omega_n: np.ndarray,
    g_theta: np.ndarray,
    kappa: float,
    *,
    force_ode: bool = False,
    n_sub_override: Optional[int] = None,
    r_grids_fixed: Optional[List[Optional[np.ndarray]]] = None,
    track_logdet: bool = False,
    zero_mod: bool = False,
    use_expm: bool = False,
) -> Tuple[np.ndarray, complex]:
    """Propagate interior Cayley reflection ``R(r)`` from ``r = 0`` to ``r = R`` across all shells."""
    t_h = basis["t_h_idx"]
    omega_t = omega_n[t_h]
    lam_te_sq = basis["t_lam_te_sq"]
    omega_band_max = float(np.max(np.abs(omega_n)))
    l_max = int(np.max(basis["t_l"]))

    chi0_arr = ade["chi0"]
    eta_arr = np.zeros_like(ade["eta_stiff"]) if zero_mod else ade["eta_stiff"]
    sig_rem_arr = ade["sigma_rem"]
    w_match = float(ade["omega_match"])
    w_res = float(ade["omega_res"])
    g_L = float(ade["gamma_L"])

    n_lay = r_edges.size
    ld_tot = 0.0j
    R_cur: Optional[np.ndarray] = None

    for j in range(n_lay):
        r_a = 0.0 if j == 0 else float(r_edges[j - 1])
        r_b = float(r_edges[j])

        E_tt, Lr_inv_Err_Lr, eps_n, is_mod_j = _eval_shell_angular_matrices(
            basis,
            omega_n,
            chi0_j=float(chi0_arr[j]),
            eta_j=float(eta_arr[j]),
            sigma_rem_j=float(sig_rem_arr[j]),
            omega_match=w_match,
            omega_res=w_res,
            gamma_L=g_L,
            g_theta=g_theta,
        )
        use_ode = bool(is_mod_j or force_ode or (r_grids_fixed is not None and r_grids_fixed[j] is not None))

        if j == 0:
            if not use_ode:
                R_cur = _init_unmodulated_core_R(basis, omega_t, eps_n, r_b, kappa)
            else:
                if r_grids_fixed is not None and r_grids_fixed[0] is not None:
                    rg = r_grids_fixed[0]
                else:
                    n_est = math.sqrt(max(float(eps0[0]) * 1.25, 1.0))
                    rg = _build_shell_r_grid(0.0, r_b, omega_band_max, n_est, l_max, n_sub_override, is_core=True)
                r_min = float(rg[0])
                if is_mod_j:
                    R_cur = _init_modulated_core_R(basis, omega_t, E_tt, Lr_inv_Err_Lr, r_min, kappa)
                    prop_fn = _propagate_modulated_shell_expm if use_expm else _propagate_modulated_shell_suzuki4
                    R_cur, ld_j = prop_fn(
                        R_cur, omega_t, lam_te_sq, E_tt, Lr_inv_Err_Lr, rg, kappa, track_logdet=track_logdet
                    )
                else:
                    R_cur = _init_unmodulated_core_R(basis, omega_t, eps_n, r_min, kappa)
                    diag_fn = _propagate_diagonal_shell_expm if use_expm else _propagate_diagonal_shell_suzuki4
                    R_cur, ld_j = diag_fn(
                        R_cur, omega_t, lam_te_sq, np.diag(E_tt), np.diag(Lr_inv_Err_Lr), rg, kappa, track_logdet=track_logdet
                    )
                ld_tot += ld_j
        else:
            assert R_cur is not None
            if not use_ode:
                R_cur, ld_j = _propagate_unmodulated_shell_redheffer(
                    R_cur, basis, omega_t, eps_n, r_a, r_b, kappa, track_logdet=track_logdet
                )
                ld_tot += ld_j
            else:
                if r_grids_fixed is not None and r_grids_fixed[j] is not None:
                    rg = r_grids_fixed[j]
                else:
                    n_est = math.sqrt(max(float(eps0[j]) * 1.25, 1.0))
                    rg = _build_shell_r_grid(r_a, r_b, omega_band_max, n_est, l_max, n_sub_override, is_core=False)
                if (not is_mod_j) and zero_mod:
                    diag_fn = _propagate_diagonal_shell_expm if use_expm else _propagate_diagonal_shell_suzuki4
                    R_cur, ld_j = diag_fn(
                        R_cur, omega_t, lam_te_sq, np.diag(E_tt), np.diag(Lr_inv_Err_Lr), rg, kappa, track_logdet=track_logdet
                    )
                else:
                    prop_fn = _propagate_modulated_shell_expm if use_expm else _propagate_modulated_shell_suzuki4
                    R_cur, ld_j = prop_fn(
                        R_cur, omega_t, lam_te_sq, E_tt, Lr_inv_Err_Lr, rg, kappa, track_logdet=track_logdet
                    )
                ld_tot += ld_j

    assert R_cur is not None
    return R_cur, ld_tot


# ---------------------------------------------------------------------------
# Public API 1: Exact 3D VSH Floquet-Mie S-Matrix Solver
# ---------------------------------------------------------------------------


def floquet_spherical_s_matrix_3d(
    r_edges: ArrayLike,
    eps0_layers: ArrayLike,
    sigma_layers: Optional[ArrayLike] = None,
    dwres2_over_wres02_layers: Optional[ArrayLike] = None,
    *,
    deps_layers: Optional[ArrayLike] = None,
    omega0: float = 2.0 * math.pi,
    Omega_over_omega0: float = 1.80,
    Omega: Optional[float] = None,
    omega_res_over_omega0: float = 3.5,
    lorentz_omega_res: Optional[float] = None,
    lorentz_gamma_ratio: float = 0.02,
    gamma_L: Optional[float] = None,
    p: int = 2,
    m0: int = +1,
    parity: Optional[int] = None,
    incident_l: Optional[int] = None,
    incident_pol: Optional[str] = None,
    polar_profile: str = "uniform",
    n_harmonics: int = 3,
    l_max: int = 6,
    n_theta_quad: Optional[int] = None,
    n_sub_per_shell: Optional[int] = None,
    force_ode: bool = False,
    max_stiff_mod_ratio: Optional[float] = None,
    validate: bool = True,
) -> Floquet3DResult:
    """Compute the exact 3D VSH Floquet-Mie scattering matrix ``S`` for a spinning Kerr sphere.

    Parameters
    ----------
    r_edges : array_like
        Strictly increasing outer radii ``[r_1, ..., r_N = R]`` of concentric shells.
    eps0_layers : array_like
        Nominal relative permittivities ``>= 1.0`` at ``omega0`` per shell.
    sigma_layers : array_like, optional
        Static ohmic conductivities ``>= 0.0`` per shell (default zeros).
    dwres2_over_wres02_layers : array_like, optional
        Dimensionless Hamiltonian stiffness modulation depth ``dwres2 / omega_{res,0}^2``
        per shell (typically ``<= 0.25``). If omitted, falls back to ``deps_layers`` or zero.
    deps_layers : array_like, optional
        Alternative nominal ``deps`` specification (ignored if ``dwres2_over_wres02_layers`` is set).
    omega0 : float
        Base probe angular frequency (default ``2*pi`` for ``lam0 = 1.0``).
    Omega_over_omega0 : float
        Pump frequency ratio ``Omega / omega0`` (default ``1.80``; overridden if ``Omega`` is set).
    omega_res_over_omega0 : float
        Lorentz oscillator resonance ratio ``omega_{res,0} / omega0`` (default ``3.5``).
    lorentz_gamma_ratio : float
        Damping ratio ``gamma_L / omega_{res,0}`` (default ``0.02``; overridden if ``gamma_L`` is set).
    p : int
        Azimuthal pump winding number (default ``2``).
    m0 : int
        Base azimuthal angular momentum of the probe wave (default ``+1``).
    parity : {+1, -1}, optional
        Exact equatorial-reflection (``z -> -z``) parity block:
          * ``+1``: TM with ``(l + m)`` even + TE with ``(l + m)`` odd
          * ``-1``: TE with ``(l + m)`` even + TM with ``(l + m)`` odd
        If ``None``, inferred automatically from ``(incident_l, m0, incident_pol)``.
    incident_l : int, optional
        Incident multipole degree ``l`` (default ``max(1, abs(m0))``).
    incident_pol : {'TM', 'TE'}, optional
        Incident polarization (default consistent with ``parity`` and ``incident_l``).
    polar_profile : {'uniform', 'sin2_theta', 'equatorial_belt'}
        Polar envelope ``g(theta)`` of stiffness modulation (``1``, ``sin^2``, ``sin^4``).
    n_harmonics : int
        Floquet truncation order ``N_H`` (harmonics ``-N_H .. +N_H``, default ``3``).
    l_max : int
        Maximum multipole degree ``L_max`` (default ``6``).
    n_theta_quad : int, optional
        Gauss-Legendre polar quadrature order (default ``max(2 * l_max + 8, 20)``).
    n_sub_per_shell : int, optional
        Override number of Suzuki-4th-order radial macro-slices per modulated shell.
    force_ode : bool
        If ``True``, propagate even unmodulated shells with the Suzuki-4 ODE integrator
        (useful for direct ODE convergence verification against analytical Mie theory).
    """
    t0 = time.perf_counter()
    w0 = float(omega0)
    if w0 <= 0.0:
        raise ValueError(f"omega0 must be > 0, got {w0}")
    Om = float(Omega) if Omega is not None else float(Omega_over_omega0) * w0
    w_res = float(lorentz_omega_res) if lorentz_omega_res is not None else float(omega_res_over_omega0) * w0

    l_inc = max(1, abs(int(m0))) if incident_l is None else int(incident_l)
    if l_inc < max(1, abs(int(m0))) or l_inc > int(l_max):
        raise ValueError(f"incident_l={l_inc} must lie in [max(1, |m0|)={max(1, abs(int(m0)))}, l_max={l_max}]")

    is_even_inc = ((l_inc + int(m0)) % 2) == 0
    if parity is None:
        pol_inc = "TM" if incident_pol is None else str(incident_pol).strip().upper().replace("Z", "")
        if pol_inc not in ("TM", "TE"):
            raise ValueError(f"incident_pol must be 'TM' or 'TE', got {incident_pol!r}")
        parity_use = +1 if (is_even_inc == (pol_inc == "TM")) else -1
    else:
        parity_use = int(parity)
        if parity_use not in (+1, -1):
            raise ValueError(f"parity must be +1 or -1, got {parity}")
        expected_pol = "TM" if ((parity_use == +1) == is_even_inc) else "TE"
        if incident_pol is None:
            pol_inc = expected_pol
        else:
            pol_inc = str(incident_pol).strip().upper().replace("Z", "")
            if pol_inc != expected_pol:
                raise ValueError(
                    f"Inconsistent parity={parity_use} and incident (l={l_inc}, m0={m0}, pol={pol_inc}); "
                    f"expected pol={expected_pol!r} for parity={parity_use}"
                )

    r, eps0, sigma, ade = _prepare_3d_sphere_inputs(
        r_edges,
        eps0_layers,
        sigma_layers,
        dwres2_over_wres02_layers,
        deps_layers,
        omega0=w0,
        omega_res=w_res,
        lorentz_gamma_ratio=lorentz_gamma_ratio,
        gamma_L=gamma_L,
        max_stiff_mod_ratio=max_stiff_mod_ratio,
        validate=validate,
    )

    n_q = max(2 * int(l_max) + 8, 20) if n_theta_quad is None else int(n_theta_quad)
    basis = _build_vsh_basis(int(m0), int(p), int(n_harmonics), int(l_max), parity_use, n_q)
    g_theta = polar_profile_fn(polar_profile, basis["sin_q"])

    n_vals = basis["n_vals"]
    omega_n = (w0 + n_vals.astype(np.float64) * Om).astype(np.complex128)
    if np.any(np.abs(omega_n) < 1e-12 * w0):
        raise ValueError("Floquet ladder hits omega_n == 0; choose non-resonant Omega / omega0")

    kappa = w0
    R_ext, _ = _propagate_sphere_interior(
        r, eps0, ade, basis, omega_n, g_theta, kappa, force_ode=force_ode, n_sub_override=n_sub_per_shell
    )
    omega_t = omega_n[basis["t_h_idx"]]
    S, _, _ = _exterior_vacuum_match(R_ext, basis, omega_t, float(r[-1]), kappa, need_S=True)
    assert S is not None

    # Channel descriptors & incident index lookup
    channels: List[Dict[str, Any]] = []
    inc_idx: Optional[int] = None
    for ch in basis["t_channels"]:
        wn_val = float(omega_n[ch["h_idx"]].real)
        d = {
            "idx": int(ch["idx"]),
            "n": int(ch["n"]),
            "l": int(ch["l"]),
            "m": int(ch["m"]),
            "pol": str(ch["pol"]),
            "omega": wn_val,
        }
        channels.append(d)
        if d["n"] == 0 and d["l"] == l_inc and d["pol"] == pol_inc:
            inc_idx = d["idx"]
    assert inc_idx is not None

    col = S[:, inc_idx]
    p_ch = np.abs(col) ** 2
    ch_n = basis["t_n"]
    ch_pol = np.array([c["pol"] for c in channels])
    ch_omega = np.array([c["omega"] for c in channels], dtype=np.float64)

    g_fund = float(p_ch[inc_idx])
    r_tot = float(np.sum(p_ch))
    a_tot = float(1.0 - r_tot)

    mask_n0 = ch_n == 0
    mask_id = ch_n == -1
    mask_up = ch_n == +1
    mask_same_pol = ch_pol == pol_inc
    mask_cross_pol = ~mask_same_pol

    p_idler = float(np.sum(p_ch[mask_id])) if np.any(mask_id) else 0.0
    p_upper = float(np.sum(p_ch[mask_up])) if np.any(mask_up) else 0.0
    p_same_pol = float(np.sum(p_ch[mask_same_pol]))
    p_cross_pol = float(np.sum(p_ch[mask_cross_pol]))
    cross_pol_frac = float(p_cross_pol / max(r_tot, 1e-300))

    p_by_harm = {int(nv): float(np.sum(p_ch[ch_n == int(nv)])) for nv in n_vals}

    # Exact dimensionless Manley-Rowe wave-action conservation (0 identically when lossless!)
    w_action = w0 / ch_omega
    action_in = float(w_action[inc_idx])  # == 1.0
    action_out = float(np.sum(p_ch * w_action))
    mr_action_net = float(action_out - action_in)

    # Full N_t x N_t matrix Manley-Rowe pseudo-unitarity error: S^H diag(w0/w_k) S - diag(w0/w_k)
    mr_mat = S.conj().T @ (w_action[:, None] * S) - np.diag(w_action)
    mr_mat_err = float(np.max(np.abs(mr_mat)))

    return Floquet3DResult(
        S=S,
        channels=channels,
        channel_n=ch_n.copy(),
        channel_l=basis["t_l"].copy(),
        channel_m=basis["t_m"].copy(),
        channel_pol=ch_pol,
        channel_omega=ch_omega,
        incident_idx=inc_idx,
        incident_l=l_inc,
        incident_pol=pol_inc,
        parity=parity_use,
        polar_profile=str(polar_profile),
        m0=int(m0),
        p=int(p),
        omega0=w0,
        Omega=Om,
        n_harmonics=int(n_harmonics),
        l_max=int(l_max),
        n_channels=int(S.shape[0]),
        G_fund=g_fund,
        G_fund_db=float(10.0 * math.log10(max(g_fund, 1e-300))),
        G_n0_total=float(np.sum(p_ch[mask_n0])),
        G_n0_same_pol=float(np.sum(p_ch[mask_n0 & mask_same_pol])),
        G_n0_cross_pol=float(np.sum(p_ch[mask_n0 & mask_cross_pol])),
        R_tot=r_tot,
        A_tot=a_tot,
        A_tot_pct=float(100.0 * a_tot),
        P_idler=p_idler,
        P_upper=p_upper,
        upper_suppression_db=float(10.0 * math.log10(max(p_idler, 1e-300) / max(p_upper, 1e-300))),
        P_same_pol=p_same_pol,
        P_cross_pol=p_cross_pol,
        cross_pol_fraction=cross_pol_frac,
        P_cross_pol_n0=float(np.sum(p_ch[mask_n0 & mask_cross_pol])),
        P_cross_pol_idler=float(np.sum(p_ch[mask_id & mask_cross_pol])) if np.any(mask_id) else 0.0,
        P_cross_pol_upper=float(np.sum(p_ch[mask_up & mask_cross_pol])) if np.any(mask_up) else 0.0,
        P_by_harmonic=p_by_harm,
        manley_rowe_action_net=mr_action_net,
        manley_rowe_matrix_err=mr_mat_err,
        lorentz_params=ade,
        runtime_s=float(time.perf_counter() - t0),
    )


# ---------------------------------------------------------------------------
# Public API 2: Exact Holomorphic Global Nyquist Stability Counter (3D Vector)
# ---------------------------------------------------------------------------


def _check_single_sector_nyquist_3d(
    r: np.ndarray,
    eps0: np.ndarray,
    ade_mod: Dict[str, Any],
    ade_static: Dict[str, Any],
    *,
    omega0: float,
    Omega: float,
    p: int,
    m0: int,
    parity: int,
    polar_profile: str,
    n_harmonics: int,
    l_max: int,
    n_theta_quad: int,
    omega_range: Tuple[float, float],
    nyquist_gamma_max: float,
    nyquist_pts_per_edge: int,
    adaptive_nyquist: bool,
    n_omega_scan: int,
    track_pole: bool,
    n_sub_per_shell: Optional[int],
    kappa_override: Optional[float] = None,
) -> Floquet3DResult:
    """Adaptive argument-principle Nyquist unstable-pole counter in ``Im(omega) < 0`` for one ``(m0, parity)``."""
    t0 = time.perf_counter()
    basis = _build_vsh_basis(int(m0), int(p), int(n_harmonics), int(l_max), int(parity), int(n_theta_quad))
    g_theta = polar_profile_fn(polar_profile, basis["sin_q"])
    n_vals = basis["n_vals"]
    t_h = basis["t_h_idx"]
    radius = float(r[-1])
    kappa = float(omega0) if kappa_override is None else float(kappa_override)

    eta_mod = ade_mod["eta_stiff"]
    chi0 = ade_mod["chi0"]
    has_modulation = bool(np.any((chi0 > 0.0) & (np.abs(eta_mod) > 0.0)))

    # Fix identical radial macro-grids for BOTH modulated & static reference evaluations so
    # Delta_global(omega; mod) / Delta_global(omega; 0) cancels discretization constants identically!
    w_band_max = float(omega_range[1]) * omega0 + float(n_harmonics) * Omega + float(nyquist_gamma_max) * omega0
    r_grids_fixed: List[Optional[np.ndarray]] = []
    for j in range(r.size):
        is_mod_j = (chi0[j] > 0.0) and (abs(eta_mod[j]) > 0.0)
        if not is_mod_j:
            r_grids_fixed.append(None)
        else:
            r_a = 0.0 if j == 0 else float(r[j - 1])
            r_b = float(r[j])
            n_est = math.sqrt(max(float(eps0[j]) * 1.25, 1.0))
            r_grids_fixed.append(
                _build_shell_r_grid(r_a, r_b, w_band_max, n_est, int(l_max), n_sub_per_shell, is_core=(j == 0))
            )

    def _eval_log_det_ratio(w_c: complex) -> Tuple[float, float]:
        """Exact ``kappa``-invariant holomorphic ``(log|F(w)|, arg F(w))`` for ``Delta(mod) / Delta(0)``."""
        wn = w_c + n_vals.astype(np.complex128) * Omega
        wt = wn[t_h]
        R1, ld1 = _propagate_sphere_interior(
            r, eps0, ade_mod, basis, wn, g_theta, kappa,
            r_grids_fixed=r_grids_fixed, track_logdet=True, zero_mod=False, use_expm=True,
        )
        _, M_out1, _ = _exterior_vacuum_match(R1, basis, wt, radius, kappa, need_S=False)

        R0, ld0 = _propagate_sphere_interior(
            r, eps0, ade_static, basis, wn, g_theta, kappa,
            r_grids_fixed=r_grids_fixed, track_logdet=True, zero_mod=True, use_expm=True,
        )
        _, M_out0, _ = _exterior_vacuum_match(R0, basis, wt, radius, kappa, need_S=False)

        tot1 = ld1 + _slogdet_complex(M_out1)
        tot0 = ld0 + _slogdet_complex(M_out0)
        diff = tot1 - tot0
        ph = (diff.imag + math.pi) % (2.0 * math.pi) - math.pi
        return float(diff.real), float(ph)

    def _eval_inv_s_norm_and_smin(w_c: complex) -> Tuple[float, float]:
        wn = w_c + n_vals.astype(np.complex128) * Omega
        wt = wn[t_h]
        R1, _ = _propagate_sphere_interior(
            r, eps0, ade_mod, basis, wn, g_theta, kappa,
            r_grids_fixed=r_grids_fixed, track_logdet=False, zero_mod=False, use_expm=True,
        )
        try:
            S_mat, M_out1, _ = _exterior_vacuum_match(R1, basis, wt, radius, kappa, need_S=True)
        except np.linalg.LinAlgError:
            _, M_out1, _ = _exterior_vacuum_match(R1, basis, wt, radius, kappa, need_S=False)
            S_mat = None
        row_n = np.linalg.norm(M_out1, axis=1, keepdims=True)
        row_n = np.where(row_n > 0.0, row_n, 1.0)
        smin = float(np.linalg.svd(M_out1 / row_n, compute_uv=False)[-1])
        if S_mat is None or not np.all(np.isfinite(S_mat)):
            inv_sn = 0.0
        else:
            try:
                inv_sn = 1.0 / max(float(np.linalg.norm(S_mat, 2)), 1e-300)
            except np.linalg.LinAlgError:
                inv_sn = 0.0
        return inv_sn, smin

    # 1. Real-frequency scan across [omega_range[0], omega_range[1]] * omega0
    w_grid = np.linspace(float(omega_range[0]) * omega0, float(omega_range[1]) * omega0, max(int(n_omega_scan), 11))
    valid_w = [float(w) for w in w_grid if np.all(np.abs(w + n_vals * Omega) > 1e-3 * omega0)]
    w_scan = np.asarray(valid_w, dtype=np.float64)
    inv_sn_arr = np.empty(w_scan.size, dtype=np.float64)
    smin_arr = np.empty(w_scan.size, dtype=np.float64)
    for idx_w, wv in enumerate(w_scan):
        inv_sn_arr[idx_w], smin_arr[idx_w] = _eval_inv_s_norm_and_smin(complex(wv, 0.0))

    min_smin = float(np.min(smin_arr))
    min_inv_sn = float(np.min(inv_sn_arr))
    cand_ws: List[float] = [float(w_scan[int(np.argmin(inv_sn_arr))])]
    for arr in (inv_sn_arr, smin_arr):
        dips = [i for i in range(1, arr.size - 1) if arr[i] < arr[i - 1] and arr[i] <= arr[i + 1]]
        dips.sort(key=lambda idx: float(arr[idx]))
        for idx in dips:
            wi = float(w_scan[idx])
            if all(abs(wi - cw) > 0.015 * omega0 for cw in cand_ws):
                cand_ws.append(wi)
    cand_ws = cand_ws[:6]

    # 2. Exact Nyquist argument-principle contour integral in Im(omega) in [-Gamma_max * omega0, 0)
    nyq_unstable = 0
    nyq_winding_raw = 0.0
    nyq_dip_ws: List[Tuple[float, float]] = []
    if has_modulation:
        w_lo = float(omega_range[0]) * omega0
        w_hi = float(omega_range[1]) * omega0
        # Exclude branch points where any harmonic omega_n = 0
        bps = sorted(float(-nv * Omega) for nv in n_vals if w_lo + 1e-4 * omega0 < -nv * Omega < w_hi - 1e-4 * omega0)
        eps_bp = 0.015 * omega0
        edges = [w_lo]
        for bp in bps:
            edges.append(bp - eps_bp)
            edges.append(bp + eps_bp)
        edges.append(w_hi)
        sub_intervals = [
            (edges[2 * k], edges[2 * k + 1])
            for k in range(len(edges) // 2)
            if edges[2 * k + 1] - edges[2 * k] > 2.0 * eps_bp
        ]

        # Precompute Lorentz & Floquet-Mathieu resonance locations for dense top-edge stencils
        wr_val = float(ade_mod["omega_res"])
        gl_val = float(ade_mod["gamma_L"])
        lor_gamma_w = max(gl_val, 0.02 * omega0)
        lorentz_res_ws: List[float] = []
        for nv in n_vals:
            for sgn_r in (+1.0, -1.0):
                wh = sgn_r * wr_val - float(nv) * Omega
                if w_lo - 4.0 * lor_gamma_w <= wh <= w_hi + 4.0 * lor_gamma_w:
                    lorentz_res_ws.append(wh)

        # Floquet-Mathieu companion eigenvalues for modulated layers (peaks of g_theta)
        g_max = float(np.max(g_theta))
        nh = int(n_vals.size)
        b_comp = np.diag(2.0 * n_vals.astype(np.complex128) * Omega - 1j * gl_val)
        c_diag = (n_vals.astype(np.complex128) * Omega) ** 2 - 1j * gl_val * n_vals * Omega - wr_val ** 2
        seen_ratios: List[float] = []
        for ratio_v in ade_mod["stiff_mod_ratio"]:
            rv = abs(float(ratio_v)) * g_max
            if rv < 1e-12 or any(abs(rv - sr) < 1e-3 for sr in seen_ratios):
                continue
            seen_ratios.append(rv)
            c_comp = np.diag(c_diag).astype(np.complex128)
            if nh > 1:
                off_c = 0.5 * rv * (wr_val ** 2)
                idx_c = np.arange(nh - 1)
                c_comp[idx_c, idx_c + 1] = off_c
                c_comp[idx_c + 1, idx_c] = off_c
            comp = np.zeros((2 * nh, 2 * nh), dtype=np.complex128)
            comp[:nh, nh:] = np.eye(nh, dtype=np.complex128)
            comp[nh:, :nh] = -c_comp
            comp[nh:, nh:] = -b_comp
            for ev in np.linalg.eigvals(comp):
                if ev.imag < 0.15 * omega0 and w_lo - 4.0 * lor_gamma_w <= ev.real <= w_hi + 4.0 * lor_gamma_w:
                    if all(abs(float(ev.real) - lw) > 0.15 * lor_gamma_w for lw in lorentz_res_ws):
                        lorentz_res_ws.append(float(ev.real))

        im_top = -1e-4 * omega0
        im_bot = -float(nyquist_gamma_max) * omega0
        n_e = max(int(nyquist_pts_per_edge), 10)
        n_top = max(n_e, 20) if adaptive_nyquist else n_e
        t_vert = np.linspace(0.0, 1.0, n_e + 1) ** 2.4
        im_down_to_up = im_top - (im_top - im_bot) * t_vert[::-1]
        im_up_to_down = im_top - (im_top - im_bot) * t_vert

        def _wrap_diff(p1: float, p0: float) -> float:
            d = p1 - p0
            return (d + math.pi) % (2.0 * math.pi) - math.pi

        def _near_lorentz(z_pt: complex) -> bool:
            if not lorentz_res_ws:
                return False
            if abs(z_pt.imag) > 2.5 * lor_gamma_w:
                return False
            xr = float(z_pt.real)
            return any(abs(xr - lw) < 2.2 * lor_gamma_w for lw in lorentz_res_ws)

        def _integrate_seg(
            za: complex, fa: Tuple[float, float], zb: complex, fb: Tuple[float, float], depth: int, is_top: bool
        ) -> float:
            dphi = _wrap_diff(fb[1], fa[1])
            dlm = abs(fb[0] - fa[0])
            seg_len = abs(zb - za)
            near_res = _near_lorentz(0.5 * (za + zb))
            # Refine whenever phase changes rapidly, magnitude jumps strongly, or near a multi-channel
            # Lorentz resonance where a steep phase sweep could hide a 2*pi wrap on a coarse step!
            need_ref = adaptive_nyquist and depth < 10 and (
                abs(dphi) > 0.35
                or (dlm > 1.0 and abs(dphi) > 0.10)
                or (depth < 4 and dlm > 1.6)
                or (near_res and depth < 3 and seg_len > 0.0006 * omega0)
            )
            if need_ref:
                zm = 0.5 * (za + zb)
                if np.any(np.abs(zm + n_vals * Omega) < 1e-4 * omega0):
                    return dphi
                fm = _eval_log_det_ratio(zm)
                dphi1 = _wrap_diff(fm[1], fa[1])
                dphi2 = _wrap_diff(fb[1], fm[1])
                # Stop early if midpoint confirms smooth unwrapped linearity (< 0.25 rad per half & zero 2*pi discrepancy)
                if (
                    abs(dphi) <= 0.35
                    and abs(dphi1) <= 0.25
                    and abs(dphi2) <= 0.25
                    and abs((dphi1 + dphi2) - dphi) < 0.12
                    and dlm <= 1.0
                ):
                    return dphi1 + dphi2
                if is_top and max(abs(dphi1), abs(dphi2)) > 0.35:
                    nyq_dip_ws.append((-max(abs(dphi1), abs(dphi2)), float(zm.real)))
                return _integrate_seg(za, fa, zm, fm, depth + 1, is_top) + _integrate_seg(
                    zm, fm, zb, fb, depth + 1, is_top
                )
            return dphi

        total_wind = 0.0
        for a, b in sub_intervals:
            n_top_seg = max(n_top, int(math.ceil((b - a) / (0.06 * omega0)))) if adaptive_nyquist else n_top
            top_re = np.linspace(b, a, n_top_seg + 1)
            extra: List[float] = [cw for cw in cand_ws if a + 1e-4 * omega0 < cw < b - 1e-4 * omega0]
            if adaptive_nyquist and lorentz_res_ws:
                stencil = np.concatenate([
                    np.linspace(-2.2, -1.0, 5),
                    np.linspace(-0.9, 0.9, 31),
                    np.linspace(1.0, 2.2, 5),
                ]) * lor_gamma_w
                for wh in lorentz_res_ws:
                    for off_w in stencil:
                        wp = wh + float(off_w)
                        if a + 1e-4 * omega0 < wp < b - 1e-4 * omega0:
                            extra.append(wp)
            if extra:
                top_re = np.sort(np.unique(np.concatenate([top_re, np.asarray(extra, dtype=np.float64)])))[::-1]

            seg_edges = [
                (np.linspace(a, b, n_e + 1) + 1j * im_bot, False),
                (b + 1j * im_down_to_up, False),
                (top_re + 1j * im_top, True),
                (a + 1j * im_up_to_down, False),
            ]
            dphi_sum = 0.0
            for pts, is_top in seg_edges:
                vals = [_eval_log_det_ratio(complex(z)) for z in pts]
                for i_s in range(pts.size - 1):
                    dphi_sum += _integrate_seg(complex(pts[i_s]), vals[i_s], complex(pts[i_s + 1]), vals[i_s + 1], 0, is_top)
            total_wind += float(dphi_sum / (2.0 * math.pi))

        nyq_winding_raw = float(total_wind)
        nyq_unstable = int(round(total_wind))

    # 3. Optional complex-frequency secant pole search on exact holomorphic F(w)
    nearest_pole: Optional[complex] = None
    pole_im_min: Optional[float] = None
    pole_converged = False
    if track_pole and has_modulation:
        nyq_dip_ws.sort(key=lambda item: item[0])
        seeds = list(cand_ws)
        for _, dw_pt in nyq_dip_ws:
            if all(abs(dw_pt - cw) > 0.008 * omega0 for cw in seeds):
                seeds.append(dw_pt)

        lm_ref, _ = _eval_log_det_ratio(complex(float(w_scan[w_scan.size // 2]), 0.0))

        def _f_scaled(w_c: complex) -> complex:
            lm_z, ph_z = _eval_log_det_ratio(w_c)
            return complex(math.exp(max(-500.0, min(500.0, lm_z - lm_ref))) * complex(math.cos(ph_z), math.sin(ph_z)))

        im_seeds = (-0.004 * omega0, -0.025 * omega0, -0.08 * omega0) if nyq_unstable > 0 else (+0.008 * omega0, +0.03 * omega0)
        best_p: Optional[complex] = None
        best_res = float("inf")
        for cw in seeds[:4]:
            for im_s in im_seeds:
                z0 = complex(cw, im_s)
                z1 = complex(cw + 0.001 * omega0, im_s + 0.001 * omega0)
                try:
                    f0 = _f_scaled(z0)
                    f1 = _f_scaled(z1)
                    for _ in range(18):
                        den = f1 - f0
                        if abs(den) < 1e-30:
                            break
                        step = f1 * (z1 - z0) / den
                        if abs(step) > 0.12 * omega0:
                            step = step * (0.12 * omega0 / abs(step))
                        z2 = z1 - step
                        if np.any(np.abs(z2 + n_vals * Omega) < 1e-3 * omega0):
                            break
                        f2 = _f_scaled(z2)
                        z0, f0, z1, f1 = z1, f1, z2, f2
                        if abs(f1) < 1e-9 or abs(step) < 1e-9 * omega0:
                            break
                    res_v = abs(f1)
                    if res_v < 1e-4 and float(omega_range[0]) * omega0 - 0.1 * omega0 <= z1.real <= float(omega_range[1]) * omega0 + 0.1 * omega0:
                        inv_sn_p, _ = _eval_inv_s_norm_and_smin(z1)
                        if inv_sn_p < 1e-2 and (best_p is None or z1.imag < best_p.imag):
                            best_p = z1
                            best_res = res_v
                except (np.linalg.LinAlgError, ValueError):
                    continue
            if nyq_unstable == 1 and best_p is not None and best_p.imag < 0.0 and best_res < 1e-6:
                break
        if best_p is not None:
            nearest_pole = best_p
            pole_im_min = float(best_p.imag)
            pole_converged = best_res < 1e-5

    stable = bool((nyq_unstable == 0) and (not (pole_converged and pole_im_min is not None and pole_im_min < 0.0)) and (min_smin > 1e-4))
    return Floquet3DResult(
        m0=int(m0),
        parity=int(parity),
        l_max=int(l_max),
        n_unstable_poles=int(nyq_unstable),
        nyquist_winding_raw=float(nyq_winding_raw),
        min_sigma_min=min_smin,
        min_inv_S_norm=min_inv_sn,
        nearest_pole=nearest_pole,
        pole_im_min=pole_im_min,
        pole_growth_rate_est=(-pole_im_min if pole_im_min is not None else None),
        pole_converged=pole_converged,
        stable=stable,
        runtime_s=float(time.perf_counter() - t0),
    )


def recommended_wgm_m0_values_3d(
    r_edges: ArrayLike,
    eps0_layers: ArrayLike,
    dwres2_over_wres02_layers: Optional[ArrayLike] = None,
    *,
    deps_layers: Optional[ArrayLike] = None,
    omega0: float = 2.0 * math.pi,
    Omega_over_omega0: float = 1.80,
    Omega: Optional[float] = None,
    m_min: int = 3,
    m_max_cap: int = 8,
) -> Tuple[int, ...]:
    """Return azimuthal ladders ``(0, 1, ..., m_trap)`` covering trapped 3D equatorial WGMs.

    Estimates the highest trapped equatorial whispering-gallery angular momentum overlapping
    modulated dielectric shells at the subharmonic frequency ``omega ~ Omega / 2``.
    """
    r = np.atleast_1d(np.asarray(r_edges, dtype=np.float64)).ravel()
    eps0 = np.atleast_1d(np.asarray(eps0_layers, dtype=np.float64)).ravel()
    if eps0.size == 1 and r.size > 1:
        eps0 = np.full(r.size, eps0[0], dtype=np.float64)
    Om = float(Omega) if Omega is not None else float(Omega_over_omega0) * float(omega0)

    mod_arr = None
    if dwres2_over_wres02_layers is not None:
        mod_arr = np.atleast_1d(np.asarray(dwres2_over_wres02_layers, dtype=np.float64)).ravel()
    elif deps_layers is not None:
        mod_arr = np.atleast_1d(np.asarray(deps_layers, dtype=np.float64)).ravel()
    if mod_arr is not None and mod_arr.size == 1 and r.size > 1:
        mod_arr = np.full(r.size, mod_arr[0], dtype=np.float64)

    if mod_arr is not None and mod_arr.size == r.size and np.any(np.abs(mod_arr) > 1e-12):
        active = np.abs(mod_arr) > 1e-12
        r_mod = float(np.max(r[active]))
        n_eff = math.sqrt(max(float(np.max(eps0)), 1.0))
    else:
        r_mod = float(r[-1])
        n_eff = math.sqrt(max(float(np.max(eps0)), 1.0))

    # Trapped equatorial WGM cutoff near subharmonic omega ~ Omega/2 plus safety margin
    m_est = int(math.ceil(0.65 * Om * n_eff * r_mod)) + 1
    m_hi = max(int(m_min), min(int(m_max_cap), m_est))
    return tuple(range(0, m_hi + 1))


def nyquist_stability_3d(
    r_edges: ArrayLike,
    eps0_layers: ArrayLike,
    sigma_layers: Optional[ArrayLike] = None,
    dwres2_over_wres02_layers: Optional[ArrayLike] = None,
    *,
    deps_layers: Optional[ArrayLike] = None,
    omega0: float = 2.0 * math.pi,
    Omega_over_omega0: float = 1.80,
    Omega: Optional[float] = None,
    omega_res_over_omega0: float = 3.5,
    lorentz_omega_res: Optional[float] = None,
    lorentz_gamma_ratio: float = 0.02,
    gamma_L: Optional[float] = None,
    p: int = 2,
    polar_profile: str = "uniform",
    m0_values: Union[str, Sequence[int]] = (0, +1),
    parities: Sequence[int] = (+1, -1),
    pump_scale: Optional[float] = None,
    pump_scales: Optional[Sequence[float]] = None,
    n_harmonics: int = 2,
    l_max: int = 5,
    auto_l_max: bool = True,
    n_theta_quad: Optional[int] = None,
    omega_range: Tuple[float, float] = (0.25, 1.75),
    nyquist_gamma_max: float = 0.45,
    nyquist_pts_per_edge: int = 12,
    adaptive_nyquist: bool = True,
    n_omega_scan: int = 25,
    track_pole: bool = True,
    n_sub_per_shell: Optional[int] = None,
    validate: bool = True,
) -> Floquet3DResult:
    """Global 3D vector Nyquist unstable-pole counter in ``Im(omega) < 0`` across parities & ``m0`` sectors.

    Evaluates the exact ``kappa``-invariant holomorphic global BVP determinant ratio
    ``Delta_global(omega; scale*dwres2) / Delta_global(omega; 0)`` on a counter-clockwise
    contour enclosing ``[omega_range[0], omega_range[1]]*omega0 x [-nyquist_gamma_max*omega0, 0)``.

    Pass either a single ``pump_scale=1.0`` or a sequence ``pump_scales=(1.0, 1.10)``.
    Pass ``m0_values="auto"`` to automatically scan trapped 3D equatorial WGM ladders via
    :func:`recommended_wgm_m0_values_3d`. When ``auto_l_max=True`` (default), each sector
    uses ``max(l_max, abs(m0) + max(p, 2))`` so high-``m0`` ladders never silently truncate.
    """
    t0 = time.perf_counter()
    w0 = float(omega0)
    Om = float(Omega) if Omega is not None else float(Omega_over_omega0) * w0
    w_res = float(lorentz_omega_res) if lorentz_omega_res is not None else float(omega_res_over_omega0) * w0

    if isinstance(m0_values, str):
        if m0_values.strip().lower() != "auto":
            raise ValueError(f"m0_values string must be 'auto', got {m0_values!r}")
        m0_seq = recommended_wgm_m0_values_3d(
            r_edges,
            eps0_layers,
            dwres2_over_wres02_layers,
            deps_layers=deps_layers,
            omega0=w0,
            Omega=Om,
        )
    else:
        m0_seq = tuple(int(v) for v in m0_values)

    if pump_scales is not None:
        scales_use = tuple(float(s) for s in pump_scales)
    elif pump_scale is not None:
        scales_use = (float(pump_scale),)
    else:
        scales_use = (1.0, 1.10)

    r, eps0, sigma, ade_base = _prepare_3d_sphere_inputs(
        r_edges,
        eps0_layers,
        sigma_layers,
        dwres2_over_wres02_layers,
        deps_layers,
        omega0=w0,
        omega_res=w_res,
        lorentz_gamma_ratio=lorentz_gamma_ratio,
        gamma_L=gamma_L,
        max_stiff_mod_ratio=None,
        validate=validate,
    )
    ade_static = compute_lorentz_ade_params(
        eps0,
        np.zeros_like(eps0),
        sigma,
        omega0=w0,
        lorentz_omega_res=w_res,
        lorentz_gamma_ratio=lorentz_gamma_ratio,
        gamma_L=gamma_L,
        modulation_model="stiffness",
        d_omega_res_sq_layers=np.zeros_like(eps0),
    )

    cases: Dict[str, Floquet3DResult] = {}
    all_stable = True
    nyq_unstable_total = 0
    worst_smin = float("inf")
    worst_gamma: Optional[float] = None

    for sc in scales_use:
        dw_sc = ade_base["dwres2"] * float(sc)
        ade_sc = compute_lorentz_ade_params(
            eps0,
            np.zeros_like(eps0),
            sigma,
            omega0=w0,
            lorentz_omega_res=w_res,
            lorentz_gamma_ratio=lorentz_gamma_ratio,
            gamma_L=gamma_L,
            modulation_model="stiffness",
            d_omega_res_sq_layers=dw_sc,
        )
        for m0_v in m0_seq:
            l_max_sector = (
                max(int(l_max), abs(int(m0_v)) + max(int(p), 2))
                if auto_l_max
                else int(l_max)
            )
            if n_theta_quad is None:
                n_q_sector = max(2 * l_max_sector + 8, 20)
            elif l_max_sector > int(l_max):
                n_q_sector = max(int(n_theta_quad), 2 * l_max_sector + 4)
            else:
                n_q_sector = int(n_theta_quad)
            for par_v in parities:
                key = f"m0_{int(m0_v):+d}_par_{int(par_v):+d}_scale_{sc:.2f}"
                st = _check_single_sector_nyquist_3d(
                    r,
                    eps0,
                    ade_sc,
                    ade_static,
                    omega0=w0,
                    Omega=Om,
                    p=int(p),
                    m0=int(m0_v),
                    parity=int(par_v),
                    polar_profile=polar_profile,
                    n_harmonics=int(n_harmonics),
                    l_max=l_max_sector,
                    n_theta_quad=n_q_sector,
                    omega_range=omega_range,
                    nyquist_gamma_max=nyquist_gamma_max,
                    nyquist_pts_per_edge=nyquist_pts_per_edge,
                    adaptive_nyquist=adaptive_nyquist,
                    n_omega_scan=n_omega_scan,
                    track_pole=track_pole,
                    n_sub_per_shell=n_sub_per_shell,
                )
                cases[key] = st
                all_stable = all_stable and bool(st["stable"])
                nyq_unstable_total += int(st["n_unstable_poles"])
                worst_smin = min(worst_smin, float(st["min_sigma_min"]))
                g_est = st["pole_growth_rate_est"]
                if st["pole_converged"] and g_est is not None:
                    worst_gamma = float(g_est) if worst_gamma is None else max(worst_gamma, float(g_est))

    return Floquet3DResult(
        all_stable=all_stable,
        nyq_unstable=int(nyq_unstable_total),
        worst_min_sigma_min=worst_smin,
        worst_pole_growth_rate=worst_gamma,
        cases=cases,
        m0_values=[int(v) for v in m0_seq],
        parities=[int(v) for v in parities],
        pump_scales=list(scales_use),
        polar_profile=str(polar_profile),
        omega_res_over_omega0=float(w_res / w0),
        runtime_s=float(time.perf_counter() - t0),
    )
