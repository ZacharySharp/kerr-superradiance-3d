"""Exact 2D cylindrical Floquet S-matrix solver for spinning Kerr black-hole analogues.

Units: ``c = eps0 = mu0 = 1``, time-harmonic convention ``e^{+i omega t}``, 2D TM
polarization (``E_z, H_x, H_y``), strictly non-magnetic (``mu == 1``).

Physical model
--------------
Concentric layered cylinder with outer radii ``r_edges = [r_1, ..., r_N = R]`` and
spatiotemporally modulated permittivity + static passive conductivity:

    eps(r, theta, t) = eps_0(r) + d_eps(r) cos(p theta - Omega t),   sigma_e(r) >= 0.

Expanding ``E_z(r, theta, t) = sum_{n=-N_H}^{N_H} E_n(r) exp(+i (omega_n t - m_n theta))``
with ``omega_n = omega_0 + n Omega`` and ``m_n = m_0 + n p`` gives the coupled radial ODE
in each shell (matching conservative D-field FDTD ``d_t D_z = curl(H) - sigma_e E_z``):

    (d^2/dr^2 + (1/r) d/dr - m_n^2 / r^2) E_n
      + omega_n^2 [eps_0 E_n + (d_eps / 2)(E_{n-1} + E_{n+1})]
      - i omega_n sigma_e E_n = 0.

Exterior radiation condition & unit-flux normalization (``e^{+i omega t}``)
---------------------------------------------------------------------------
Outside ``r = R`` (vacuum), the outward radial Poynting power of harmonic ``n`` is
``P_n = -(pi r / omega_n) Im(E_n^* E_n')``, so:

* ``omega_n > 0``: incoming ``sqrt(|omega_n|) H_{|m_n|}^{(1)}(|omega_n| r)``,
                   outgoing ``sqrt(|omega_n|) H_{|m_n|}^{(2)}(|omega_n| r)``.
* ``omega_n < 0``: incoming ``sqrt(|omega_n|) H_{|m_n|}^{(2)}(|omega_n| r)``,
                   outgoing ``sqrt(|omega_n|) H_{|m_n|}^{(1)}(|omega_n| r)``.

With ``b = S a``, every harmonic carries identical unit power (``|S_{n,0}|^2 =
P_out(omega_n, m_n) / P_in(omega_0, m_0) >= 0``), and lossless systems (``sigma_e == 0``)
obey exact Manley-Rowe wave-action conservation:

    S^H diag(1 / omega_n) S = diag(1 / omega_n)
    ==> sum_n (|S_{n,0}|^2 - delta_{n,0}) / omega_n = 0.

Overflow-free numerical formulation
-----------------------------------
Each shell ``[r_a, r_b]`` is discretized with Chebyshev Gauss-Lobatto collocation
(``n_cheb`` polynomial degree) and marched outward using the projective Robin boundary
pair ``(P_j, Q_j) = (V_j, I - i kappa V_j)`` obtained from solving the shell BVP with
``E'(r_b) + i kappa E(r_b) = I_M`` (``kappa > 0``).  By the Hermitian Manley-Rowe flux
identity, this boundary operator is provably nonsingular at every radius for any
lossless Floquet cylinder (zero Dirichlet/Neumann pole blowups), and exterior matching
uses overflow-free log-scaled Hankel ratios.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import linalg as sla
from scipy import special as sps

ArrayLike = Union[float, Sequence[float], np.ndarray]

__all__ = [
    "FloquetResult",
    "validate_passive_positivity",
    "compute_lorentz_ade_params",
    "floquet_cylindrical_s_matrix",
    "kerr_chiral_eval",
    "recommended_wgm_m0_values",
    "check_floquet_stability_margin",
    "check_global_floquet_stability",
]


class FloquetResult(dict):
    """Dictionary with attribute access (``res.G_fund`` == ``res['G_fund']``)."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:  # pragma: no cover - attribute protocol
            raise AttributeError(name) from exc


# ---------------------------------------------------------------------------
# Cached Chebyshev Gauss-Lobatto nodes & differentiation matrices on [-1, 1]
# ---------------------------------------------------------------------------

_CHEB_CACHE: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _cheb_gl(n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(x, D1, D2)`` on ``[-1, 1]`` with increasing nodes ``x[0]=-1, x[n]=+1``."""
    n = int(n)
    if n < 4:
        raise ValueError(f"n_cheb must be >= 4, got {n}")
    cached = _CHEB_CACHE.get(n)
    if cached is not None:
        return cached

    # Standard decreasing Trefethen nodes x_dec[k] = cos(pi k / n), then reverse to increasing
    k = np.arange(n + 1, dtype=np.float64)
    x_dec = np.cos(math.pi * k / n)
    c = np.ones(n + 1, dtype=np.float64)
    c[0] = 2.0
    c[-1] = 2.0
    c *= (-1.0) ** k

    dx = x_dec[:, None] - x_dec[None, :]
    d_dec = np.outer(c, 1.0 / c) / (dx + np.eye(n + 1))
    d_dec -= np.diag(np.sum(d_dec, axis=1))

    # Reverse node ordering so x[0] = -1 (inner edge r_a), x[n] = +1 (outer edge r_b)
    x = x_dec[::-1].copy()
    d1 = d_dec[::-1, ::-1].copy()
    d2 = d1 @ d1
    _CHEB_CACHE[n] = (x, d1, d2)
    return x, d1, d2


# ---------------------------------------------------------------------------
# Overflow-free Bessel / Hankel log-derivative kernels (complex-z safe)
# ---------------------------------------------------------------------------

_TINY = 1e-280
_HUGE = 1e280


def _j_rho_log(nu: np.ndarray, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Overflow-free ``(J_nu'(z) / J_nu(z), log J_nu(z))`` for arbitrary complex ``z``."""
    nu_b, z_b = np.broadcast_arrays(np.asarray(nu, dtype=float), np.asarray(z, dtype=complex))
    j0 = sps.jve(nu_b, z_b)
    jm1 = sps.jve(nu_b - 1.0, z_b)
    with np.errstate(all="ignore"):
        rho = jm1 / j0 - nu_b / z_b
        logf = np.log(j0 + 0j) + np.abs(z_b.imag)
    bad = ~(np.isfinite(rho) & np.isfinite(logf)) | (np.abs(j0) < _TINY)
    if np.any(bad):
        zb = z_b[bad]
        nb = nu_b[bad]
        rho[bad] = nb / zb - zb / (2.0 * (nb + 1.0))
        logf[bad] = nb * np.log(zb / 2.0) - sps.gammaln(nb + 1.0)
    return rho, logf


def _j_rho(nu: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Overflow-free ``J_nu'(z) / J_nu(z)`` for arbitrary complex ``z``."""
    return _j_rho_log(nu, z)[0]


def _h2_rho_log(nu: np.ndarray, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Overflow-free ``(H_nu^{(2)'}(z) / H_nu^{(2)}(z), log H_nu^{(2)}(z))``."""
    nu_b, z_b = np.broadcast_arrays(np.asarray(nu, dtype=float), np.asarray(z, dtype=complex))
    h0 = sps.hankel2e(nu_b, z_b)
    hm1 = sps.hankel2e(nu_b - 1.0, z_b)
    with np.errstate(all="ignore"):
        rho = hm1 / h0 - nu_b / z_b
        logh = np.log(h0 + 0j) - 1j * z_b
    bad = ~(np.isfinite(rho) & np.isfinite(logh)) | (np.abs(h0) > _HUGE)
    if np.any(bad):
        zb = z_b[bad]
        nb = np.maximum(nu_b[bad], 1e-300)
        corr = np.where(nb > 1.0, zb / (2.0 * np.maximum(nb - 1.0, 1e-300)), 0.0)
        rho[bad] = -nb / zb + corr
        logh[bad] = sps.gammaln(nb) - math.log(math.pi) + 0.5j * math.pi + nb * np.log(2.0 / zb)
    return rho, logh


def _h1_rho_log(nu: np.ndarray, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Overflow-free ``(H_nu^{(1)'}(z) / H_nu^{(1)}(z), log H_nu^{(1)}(z))``."""
    nu_b, z_b = np.broadcast_arrays(np.asarray(nu, dtype=float), np.asarray(z, dtype=complex))
    h0 = sps.hankel1e(nu_b, z_b)
    hm1 = sps.hankel1e(nu_b - 1.0, z_b)
    with np.errstate(all="ignore"):
        rho = hm1 / h0 - nu_b / z_b
        logh = np.log(h0 + 0j) + 1j * z_b
    bad = ~(np.isfinite(rho) & np.isfinite(logh)) | (np.abs(h0) > _HUGE)
    if np.any(bad):
        zb = z_b[bad]
        nb = np.maximum(nu_b[bad], 1e-300)
        corr = np.where(nb > 1.0, zb / (2.0 * np.maximum(nb - 1.0, 1e-300)), 0.0)
        rho[bad] = -nb / zb + corr
        logh[bad] = sps.gammaln(nb) - math.log(math.pi) - 0.5j * math.pi + nb * np.log(2.0 / zb)
    return rho, logh


# ---------------------------------------------------------------------------
# Hard Gate 1: Passive & Instantaneous Positivity Validation
# ---------------------------------------------------------------------------


def validate_passive_positivity(
    eps0_layers: ArrayLike,
    deps_layers: ArrayLike,
    sigma_layers: ArrayLike,
    max_mod_ratio: Optional[float] = 0.15,
    *,
    max_eps0: Optional[float] = None,
    max_tan_delta: Optional[float] = None,
    omega0: float = 2.0 * math.pi,
) -> Dict[str, Any]:
    """Validate Hard Gate 1: static passivity and instantaneous positivity ``eps(r,theta,t) >= 1``.

    Raises ``ValueError`` if any constraint is violated; otherwise returns a summary dict.
    """
    eps0 = np.atleast_1d(np.asarray(eps0_layers, dtype=np.float64)).ravel()
    deps = np.atleast_1d(np.asarray(deps_layers, dtype=np.float64)).ravel()
    sigma = np.atleast_1d(np.asarray(sigma_layers, dtype=np.float64)).ravel()
    if not (eps0.size == deps.size == sigma.size) or eps0.size == 0:
        raise ValueError(
            f"Layer arrays must be non-empty with matching lengths, got "
            f"eps0={eps0.size}, deps={deps.size}, sigma={sigma.size}"
        )
    if not (np.all(np.isfinite(eps0)) and np.all(np.isfinite(deps)) and np.all(np.isfinite(sigma))):
        raise ValueError("Non-finite layer parameters detected")

    tol = 1e-12
    if np.any(eps0 < 1.0 - tol):
        raise ValueError(f"Static permittivity eps_0 must be >= 1.0, got min={float(np.min(eps0)):.6g}")
    if np.any(sigma < -tol):
        raise ValueError(f"Static conductivity sigma_e must be >= 0 (passive), got min={float(np.min(sigma)):.6g}")

    eps_min_inst = eps0 - np.abs(deps)
    if np.any(eps_min_inst < 1.0 - tol):
        raise ValueError(
            f"Instantaneous permittivity eps_0 - |d_eps| must be >= 1.0 everywhere, "
            f"got min={float(np.min(eps_min_inst)):.6g}"
        )

    mod_ratio = np.abs(deps) / eps0
    if max_mod_ratio is not None and np.any(mod_ratio > float(max_mod_ratio) + tol):
        raise ValueError(
            f"Modulation depth |d_eps|/eps_0 exceeds max_mod_ratio={max_mod_ratio}: "
            f"got max={float(np.max(mod_ratio)):.6g}"
        )

    if max_eps0 is not None and np.any(eps0 > float(max_eps0) + tol):
        raise ValueError(f"Static eps_0 exceeds max_eps0={max_eps0}: got max={float(np.max(eps0)):.6g}")

    tan_delta = sigma / (float(omega0) * eps0)
    if max_tan_delta is not None and np.any(tan_delta > float(max_tan_delta) + tol):
        raise ValueError(
            f"Loss tangent exceeds max_tan_delta={max_tan_delta}: got max={float(np.max(tan_delta)):.6g}"
        )

    return {
        "valid": True,
        "min_eps0": float(np.min(eps0)),
        "max_eps0": float(np.max(eps0)),
        "min_eps_inst": float(np.min(eps_min_inst)),
        "max_mod_ratio": float(np.max(mod_ratio)),
        "min_sigma": float(np.min(sigma)),
        "max_tan_delta": float(np.max(tan_delta)),
    }


def _prepare_floquet_layers(
    r_edges: ArrayLike,
    eps0_layers: ArrayLike,
    deps_layers: Optional[ArrayLike],
    sigma_layers: Optional[ArrayLike],
    *,
    validate: bool = True,
    max_mod_ratio: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r = np.atleast_1d(np.asarray(r_edges, dtype=np.float64)).ravel()
    eps0 = np.atleast_1d(np.asarray(eps0_layers, dtype=np.float64)).ravel()
    if eps0.size == 1 and r.size > 1:
        eps0 = np.full(r.size, eps0[0], dtype=np.float64)
    if deps_layers is None:
        deps = np.zeros(r.size, dtype=np.float64)
    else:
        deps = np.atleast_1d(np.asarray(deps_layers, dtype=np.float64)).ravel()
        if deps.size == 1 and r.size > 1:
            deps = np.full(r.size, deps[0], dtype=np.float64)
    if sigma_layers is None:
        sigma = np.zeros(r.size, dtype=np.float64)
    else:
        sigma = np.atleast_1d(np.asarray(sigma_layers, dtype=np.float64)).ravel()
        if sigma.size == 1 and r.size > 1:
            sigma = np.full(r.size, sigma[0], dtype=np.float64)

    if r.size == 0 or np.any(r <= 0.0) or np.any(np.diff(r) <= 0.0):
        raise ValueError("r_edges must be strictly increasing and positive")
    if not (r.size == eps0.size == deps.size == sigma.size):
        raise ValueError(
            f"Layer lengths must match: r={r.size}, eps0={eps0.size}, deps={deps.size}, sigma={sigma.size}"
        )
    if validate:
        validate_passive_positivity(eps0, deps, sigma, max_mod_ratio=max_mod_ratio)
    return r, eps0, deps, sigma


def _normalize_modulation_model(modulation_model: str) -> str:
    m = str(modulation_model).strip().lower()
    if m in ("rhs_wp", "rhs", "wp", "omega_p"):
        return "rhs_wp"
    if m in ("stiffness", "varactor", "omega_res", "hamiltonian"):
        return "stiffness"
    if m in ("stiffness_dispersionless", "stiffness_inf"):
        return "stiffness_dispersionless"
    raise ValueError(
        f"Unknown modulation_model {modulation_model!r}; expected 'rhs_wp' or 'stiffness'"
    )


def compute_lorentz_ade_params(
    eps0_layers: ArrayLike,
    deps_layers: ArrayLike,
    sigma_layers: ArrayLike,
    *,
    omega0: float = 2.0 * math.pi,
    lorentz_omega_res: float,
    lorentz_gamma_ratio: float = 0.02,
    gamma_L: Optional[float] = None,
    modulation_model: str = "rhs_wp",
    d_omega_res_sq_layers: Optional[ArrayLike] = None,
    max_stiff_mod_ratio: Optional[float] = None,
) -> Dict[str, Any]:
    """Map nominal ``(eps_0, d_eps, sigma_e)`` at ``omega0`` to exact Causal Lorentz ADE parameters.

    Supports BOTH:

    * ``modulation_model="rhs_wp"`` (default, Phase 12B):
      ``d^2 P_z/dt^2 + gamma_L dP_z/dt + omega_res^2 P_z = (omega_{p0}^2 + d_omega_p^2 cos(p theta - Omega t)) E_z``.
    * ``modulation_model="stiffness"`` (Phase 12C, exact Hermitian varactor stiffness):
      ``d^2 P_z/dt^2 + gamma_L dP_z/dt + (omega_{res,0}^2 - d_omega_res^2 cos(p theta - Omega t)) P_z = omega_{p0}^2 E_z``.

    Matches ``src/exotic/kerr_fdtd_2d.py`` bit-for-bit in both modes.
    """
    mod_model = _normalize_modulation_model(modulation_model)
    if mod_model == "stiffness_dispersionless":
        raise ValueError("compute_lorentz_ade_params requires finite lorentz_omega_res ('rhs_wp' or 'stiffness')")

    eps0 = np.atleast_1d(np.asarray(eps0_layers, dtype=np.float64)).ravel()
    deps = np.atleast_1d(np.asarray(deps_layers, dtype=np.float64)).ravel()
    sigma = np.atleast_1d(np.asarray(sigma_layers, dtype=np.float64)).ravel()
    if deps.size == 1 and eps0.size > 1:
        deps = np.full(eps0.size, deps[0], dtype=np.float64)
    if sigma.size == 1 and eps0.size > 1:
        sigma = np.full(eps0.size, sigma[0], dtype=np.float64)
    if not (eps0.size == deps.size == sigma.size) or eps0.size == 0:
        raise ValueError(
            f"Layer lengths must match: eps0={eps0.size}, deps={deps.size}, sigma={sigma.size}"
        )

    w0 = float(omega0)
    wr = float(lorentz_omega_res)
    if w0 <= 0.0:
        raise ValueError(f"omega0 must be > 0, got {w0}")
    if wr <= 1.05 * w0:
        raise ValueError(f"lorentz_omega_res ({wr}) must exceed 1.05 * omega0 ({1.05 * w0})")
    gl = float(lorentz_gamma_ratio) * wr if gamma_L is None else float(gamma_L)
    if gl < 0.0:
        raise ValueError(f"Lorentz damping gamma_L must be >= 0 (passive), got {gl}")

    wr2 = wr * wr
    wr2_m_w02 = wr2 - w0 * w0
    k_match = (wr2_m_w02 ** 2 + (gl * w0) ** 2) / wr2_m_w02
    chi0 = np.maximum(eps0 - 1.0, 0.0)
    wp2_0 = k_match * chi0
    sigma_lor_0 = chi0 * (gl * w0 * w0 / wr2_m_w02)
    sigma_rem = np.maximum(0.0, sigma - sigma_lor_0)

    if mod_model == "rhs_wp":
        dwp2 = k_match * deps
        dwres2 = np.zeros_like(deps)
        stiff_mod_ratio = np.zeros_like(deps)
        eta_stiff = np.zeros_like(deps)
    else:
        dwp2 = np.zeros_like(deps)
        if d_omega_res_sq_layers is not None:
            dwres2 = np.atleast_1d(np.asarray(d_omega_res_sq_layers, dtype=np.float64)).ravel()
            if dwres2.size == 1 and eps0.size > 1:
                dwres2 = np.full(eps0.size, dwres2[0], dtype=np.float64)
            if dwres2.size != eps0.size:
                raise ValueError(
                    f"d_omega_res_sq_layers length ({dwres2.size}) must match eps0_layers ({eps0.size})"
                )
            if not np.all(np.isfinite(dwres2)):
                raise ValueError("Non-finite d_omega_res_sq_layers detected")
            eta_stiff = dwres2 / wr2_m_w02
        else:
            eta_stiff = np.where(np.abs(deps) > 0.0, deps / np.maximum(chi0, 1e-12), 0.0)
            dwres2 = eta_stiff * wr2_m_w02

        stiff_mod_ratio = np.abs(dwres2) / wr2
        tol = 1e-12
        if np.any(stiff_mod_ratio >= 1.0 - tol):
            raise ValueError(
                f"Stiffness modulation violates strictly positive restoring stiffness "
                f"|d_omega_res^2| < omega_res0^2: max |d_omega_res^2|/omega_res0^2 = "
                f"{float(np.max(stiff_mod_ratio)):.6g}"
            )
        if max_stiff_mod_ratio is not None and np.any(stiff_mod_ratio > float(max_stiff_mod_ratio) + tol):
            raise ValueError(
                f"Stiffness modulation |d_omega_res^2|/omega_res0^2 exceeds "
                f"max_stiff_mod_ratio={max_stiff_mod_ratio}: got max={float(np.max(stiff_mod_ratio)):.6g}"
            )

    return {
        "modulation_model": mod_model,
        "omega_res": wr,
        "omega_res_sq": wr2,
        "gamma_L": gl,
        "omega_match": w0,
        "k_match": float(k_match),
        "chi0": chi0,
        "deps": deps.copy(),
        "wp2_0": wp2_0,
        "dwp2": dwp2,
        "dwres2": dwres2,
        "eta_stiff": eta_stiff,
        "stiff_mod_ratio": stiff_mod_ratio,
        "max_stiff_mod_ratio": float(np.max(stiff_mod_ratio)),
        "sigma_lor_0": sigma_lor_0,
        "sigma_rem": sigma_rem,
    }


def _lorentz_susceptibility_ratio(
    omega_n: np.ndarray, omega_match: float, omega_res: float, gamma_L: float
) -> np.ndarray:
    """Cancellation-free ``k_match / D_n`` valid for all ``omega_res`` up to ``1e100 * omega0``."""
    inv_wr2 = 1.0 / (omega_res * omega_res)
    u0 = (omega_match * omega_match) * inv_wr2
    un = (omega_n * omega_n) * inv_wr2
    g0 = (gamma_L * omega_match) * inv_wr2
    gn = (gamma_L * omega_n) * inv_wr2
    num_delta = (omega_n * omega_n - omega_match * omega_match) * inv_wr2 + (g0 * g0) / (1.0 - u0) - 1j * gn
    den = (1.0 - un) + 1j * gn
    return 1.0 + num_delta / den


def _stiffness_eps_eff(
    omega_n: np.ndarray,
    chi0_j: float,
    eta_j: float,
    omega_match: float,
    omega_res: Optional[float],
    gamma_L: float,
) -> np.ndarray:
    """Exact Hermitian (when ``gamma_L == 0``) dense effective permittivity matrix ``I + wp2_0 M^{-1}``.

    Factoring out ``omega_res^2`` avoids any float64 cancellation even at ``omega_res = 1e100 * omega0``:
      ``M_tilde_{nn} = (1 - (omega_n/omega_res)^2) + i (gamma_L omega_n / omega_res^2)``
      ``M_tilde_{n, n+-1} = -0.5 * eta_j * (1 - (omega_match/omega_res)^2)``
      ``wp2_tilde = chi0_j * ((1 - u0) + g0^2 / (1 - u0))``.
    When ``omega_res is None`` (exact ``omega_res -> inf`` reciprocal-stiffness dispersionless limit),
    returns ``I + chi0_j * (I - eta_j C)^{-1}``.
    """
    m_cnt = omega_n.size
    eye_m = np.eye(m_cnt, dtype=np.complex128)
    if chi0_j <= 0.0:
        return eye_m
    if omega_res is None:
        m_tilde = eye_m.copy()
        if eta_j != 0.0 and m_cnt > 1:
            idx = np.arange(m_cnt - 1)
            m_tilde[idx, idx + 1] = -0.5 * eta_j
            m_tilde[idx + 1, idx] = -0.5 * eta_j
        return eye_m + chi0_j * np.linalg.solve(m_tilde, eye_m)

    inv_wr2 = 1.0 / (omega_res * omega_res)
    u0 = (omega_match * omega_match) * inv_wr2
    un = (omega_n * omega_n) * inv_wr2
    g0 = (gamma_L * omega_match) * inv_wr2
    gn = (gamma_L * omega_n) * inv_wr2
    one_m_u0 = 1.0 - u0
    wp2_tilde = chi0_j * (one_m_u0 + (g0 * g0) / one_m_u0)
    m_tilde = np.diag((1.0 - un) + 1j * gn).astype(np.complex128)
    if eta_j != 0.0 and m_cnt > 1:
        off = -0.5 * eta_j * one_m_u0
        idx = np.arange(m_cnt - 1)
        m_tilde[idx, idx + 1] = off
        m_tilde[idx + 1, idx] = off
    return eye_m + wp2_tilde * np.linalg.solve(m_tilde, eye_m)


# ---------------------------------------------------------------------------
# Core Chebyshev-Robin projective propagator (supports real/complex omega & Lorentz ADE)
# ---------------------------------------------------------------------------


def _build_coupling_matrix(
    omega_n: np.ndarray,
    eps0_j: float,
    deps_j: float,
    sigma_j: float,
    *,
    lorentz: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """Build the ``M x M`` shell coupling matrix ``A_j``."""
    m_cnt = omega_n.size
    if lorentz is None:
        a = np.diag((omega_n ** 2) * eps0_j - 1j * omega_n * sigma_j).astype(np.complex128)
        if deps_j != 0.0 and m_cnt > 1:
            off = 0.5 * deps_j * (omega_n ** 2)
            idx = np.arange(m_cnt - 1)
            a[idx, idx + 1] = off[:-1]
            a[idx + 1, idx] = off[1:]
        return a

    mode = lorentz["mode"]
    if mode == "rhs_wp":
        chi0_j = lorentz["chi0"]
        d_j = lorentz["deps"]
        sigma_rem_j = lorentz["sigma_rem"]
        ratio_n = lorentz["ratio_n"]
        diag_val = (omega_n ** 2) * (1.0 + chi0_j * ratio_n) - 1j * omega_n * sigma_rem_j
        a = np.diag(diag_val).astype(np.complex128)
        if d_j != 0.0 and m_cnt > 1:
            off = 0.5 * d_j * (omega_n ** 2) * ratio_n
            idx = np.arange(m_cnt - 1)
            a[idx, idx + 1] = off[:-1]
            a[idx + 1, idx] = off[1:]
        return a

    # mode in ("stiffness", "stiffness_dispersionless"): dense Hermitian (at gamma_L=0) eps_eff
    eps_eff = _stiffness_eps_eff(
        omega_n,
        lorentz["chi0"],
        lorentz["eta_stiff"],
        lorentz["omega_match"],
        lorentz["omega_res"],
        lorentz["gamma_L"],
    )
    a = ((omega_n ** 2)[:, None]) * eps_eff
    a[np.arange(m_cnt), np.arange(m_cnt)] -= 1j * omega_n * lorentz["sigma_rem"]
    return a


def _lu_solve_and_logdet(mat: np.ndarray, rhs: np.ndarray) -> Tuple[np.ndarray, complex]:
    """Solve ``mat @ X = rhs`` and return ``(X, log(det(mat)))`` from a single LU factorization."""
    lu, piv = sla.lu_factor(mat, check_finite=False)
    diag = np.diag(lu)
    if np.any(diag == 0.0):
        raise np.linalg.LinAlgError("Singular matrix in LU factorization")
    sol = sla.lu_solve((lu, piv), rhs, check_finite=False)
    n_swaps = int(np.sum(piv != np.arange(piv.size)))
    ld = complex(np.sum(np.log(diag)))
    if n_swaps & 1:
        ld += 1j * math.pi
    return sol, ld


def _step_unmodulated_shell(
    p_in: np.ndarray,
    q_in: np.ndarray,
    ra: float,
    rb: float,
    k2: np.ndarray,
    nu_abs: np.ndarray,
    kappa: float,
    *,
    need_logdet: bool = False,
) -> Tuple[np.ndarray, np.ndarray, complex]:
    """Exact overflow-free analytical Bessel/Hankel ``(P, Q)`` step across an unmodulated shell.

    When ``need_logdet=True``, also returns ``log(det(mat)) + sum(log(J(k rb)) + log(H2(k ra)))``
    so the accumulated global determinant is strictly holomorphic and ``kappa``-independent.
    """
    m_cnt = k2.size
    eye_m = np.eye(m_cnt, dtype=np.complex128)
    k = np.sqrt(k2)
    # Branch Im(k) <= 0 so f = J_nu grows outward and g = H_nu^{(2)} decays outward
    k = np.where(k.imag > 0.0, -k, k)
    za = k * ra
    zb = k * rb
    rfa, lfa = _j_rho_log(nu_abs, za)
    rfb, lfb = _j_rho_log(nu_abs, zb)
    rga, lga = _h2_rho_log(nu_abs, za)
    rgb, lgb = _h2_rho_log(nu_abs, zb)

    # Scaled basis: f_hat(r) = J(kr)/J(k rb), g_hat(r) = H2(kr)/H2(k ra) -> |ratios| <= ~1
    exp_fa = lfa - lfb
    exp_gb = lgb - lga
    fa = np.exp(np.clip(exp_fa.real, -700.0, 700.0) + 1j * exp_fa.imag)
    gb = np.exp(np.clip(exp_gb.real, -700.0, 700.0) + 1j * exp_gb.imag)
    fb = np.ones(m_cnt, dtype=np.complex128)
    ga = np.ones(m_cnt, dtype=np.complex128)

    fpa = k * rfa * fa
    fpb = k * rfb
    gpa = k * rga
    gpb = k * rgb * gb

    # 2M x 2M exact boundary matching:
    #   [ P_in F'_a - Q_in F_a  ,  P_in G'_a - Q_in G_a  ] [alpha] = [ 0 ]
    #   [ F'_b + i kappa F_b    ,  G'_b + i kappa G_b    ] [beta ]   [ I ]
    mat = np.zeros((2 * m_cnt, 2 * m_cnt), dtype=np.complex128)
    mat[:m_cnt, :m_cnt] = p_in * fpa[None, :] - q_in * fa[None, :]
    mat[:m_cnt, m_cnt:] = p_in * gpa[None, :] - q_in * ga[None, :]
    idx = np.arange(m_cnt)
    mat[m_cnt + idx, idx] = fpb + 1j * kappa * fb
    mat[m_cnt + idx, m_cnt + idx] = gpb + 1j * kappa * gb

    rhs = np.zeros((2 * m_cnt, m_cnt), dtype=np.complex128)
    rhs[m_cnt:, :] = eye_m
    if need_logdet:
        sol, ld_mat = _lu_solve_and_logdet(mat, rhs)
        ld_step = ld_mat + complex(np.sum(lfb + lga))
    else:
        sol = np.linalg.solve(mat, rhs)
        ld_step = 0.0j
    alpha = sol[:m_cnt, :]
    beta = sol[m_cnt:, :]
    v_mat = fb[:, None] * alpha + gb[:, None] * beta
    q_mat = eye_m - (1j * kappa) * v_mat
    return v_mat, q_mat, ld_step


def _step_modulated_shell_cheb(
    p_in: np.ndarray,
    q_in: np.ndarray,
    ra: float,
    rb: float,
    aj: np.ndarray,
    m2_diag: np.ndarray,
    x_gl: np.ndarray,
    d1_gl: np.ndarray,
    d2_gl: np.ndarray,
    kappa: float,
    *,
    need_logdet: bool = False,
) -> Tuple[np.ndarray, np.ndarray, complex]:
    """Single Chebyshev Gauss-Lobatto projective Robin step on modulated shell ``[ra, rb]``."""
    m_cnt = aj.shape[0]
    k_pts = x_gl.size
    eye_m = np.eye(m_cnt, dtype=np.complex128)

    h = rb - ra
    r_nodes = 0.5 * (ra + rb) + 0.5 * h * x_gl
    dr = (2.0 / h) * d1_gl
    drr = (4.0 / (h * h)) * d2_gl

    l_blk = np.zeros((k_pts, m_cnt, k_pts, m_cnt), dtype=np.complex128)
    r_int = r_nodes[1:-1]
    inv_r = 1.0 / r_int
    l_rad = drr[1:-1, :] + inv_r[:, None] * dr[1:-1, :]
    l_blk[1:-1, :, :, :] = l_rad[:, None, :, None] * eye_m[None, :, None, :]
    int_idx = np.arange(1, k_pts - 1)
    l_blk[int_idx, :, int_idx, :] += aj[None, :, :] - (inv_r[:, None, None] ** 2) * m2_diag[None, :, :]

    # Node k = 0 (r = ra): P_in E'(ra) - Q_in E(ra) = 0
    l_blk[0, :, :, :] = np.einsum("ij,k->ikj", p_in, dr[0, :])
    l_blk[0, :, 0, :] -= q_in

    # Node k = n_cheb (r = rb): E'(rb) + i kappa E(rb) = I_M
    l_blk[-1, :, :, :] = dr[-1, :][None, :, None] * eye_m[:, None, :]
    l_blk[-1, :, -1, :] += (1j * kappa) * eye_m

    mat_c = l_blk.reshape(k_pts * m_cnt, k_pts * m_cnt)
    rhs = np.zeros((k_pts * m_cnt, m_cnt), dtype=np.complex128)
    rhs[(k_pts - 1) * m_cnt :, :] = eye_m
    if need_logdet:
        sol, ld_step = _lu_solve_and_logdet(mat_c, rhs)
    else:
        sol = np.linalg.solve(mat_c, rhs)
        ld_step = 0.0j
    v_mat = sol[(k_pts - 1) * m_cnt :, :]
    q_mat = eye_m - (1j * kappa) * v_mat
    return v_mat, q_mat, ld_step


def _propagate_interior_boundary(
    r_edges: np.ndarray,
    eps0: np.ndarray,
    deps: np.ndarray,
    sigma: np.ndarray,
    omega_n: np.ndarray,
    m_n: np.ndarray,
    n_cheb: int,
    *,
    lorentz_params: Optional[Dict[str, Any]] = None,
    return_logdet: bool = False,
    n_sub_fixed: Optional[Sequence[int]] = None,
    kappa_override: Optional[float] = None,
) -> Any:
    """Propagate exact projective Robin pair ``(P, Q)`` from ``r = 0`` to ``r = R``.

    Unmodulated layers (``deps[j] == 0``) use exact overflow-free analytical Bessel/Hankel
    transfer; modulated layers use Chebyshev Gauss-Lobatto collocation with automatic
    optical-thickness subdivision so even high sidebands or Lorentz resonances stay
    machine-accurate.

    When ``return_logdet=True``, returns ``(P, Q, logdet_prop)`` where
    ``logdet_prop + log(det(M_out))`` equals the determinant of the single coupled global
    radial BVP operator ``G_global(omega)`` (provably ``kappa``-independent and free of
    all spurious intermediate Robin poles across the entire complex ``omega`` plane).
    """
    m_cnt = omega_n.size
    k_pts = n_cheb + 1
    x_gl, d1_gl, d2_gl = _cheb_gl(n_cheb)
    eye_m = np.eye(m_cnt, dtype=np.complex128)
    m2_diag = np.diag((m_n.astype(np.float64)) ** 2).astype(np.complex128)
    nu_abs = np.abs(m_n).astype(np.float64)

    # Scalar positive Robin constant kappa > 0 guarantees D*K = kappa*diag(omega_n^{-2}) > 0
    # (strictly positive definite for lossless real-axis solves -> zero real-axis Robin poles).
    kappa = float(kappa_override) if kappa_override is not None else max(float(np.max(np.abs(omega_n))), 1.0)
    # Phase budget per Chebyshev sub-shell ensuring < 1e-13 spectral error across all harmonics
    max_phase_per_sub = max(0.35 * float(n_cheb), 4.0)

    ratio_n: Optional[np.ndarray] = None
    if lorentz_params is not None and lorentz_params.get("omega_res") is not None:
        ratio_n = _lorentz_susceptibility_ratio(
            omega_n,
            float(lorentz_params["omega_match"]),
            float(lorentz_params["omega_res"]),
            float(lorentz_params["gamma_L"]),
        )

    def _is_layer_modulated(j: int) -> bool:
        if lorentz_params is None:
            return abs(float(deps[j])) > 0.0
        mode = lorentz_params["modulation_model"]
        if mode == "rhs_wp":
            return abs(float(lorentz_params["deps"][j])) > 0.0
        return abs(float(lorentz_params["eta_stiff"][j])) > 0.0 and float(lorentz_params["chi0"][j]) > 0.0

    def _layer_lorentz_spec(j: int) -> Optional[Dict[str, Any]]:
        if lorentz_params is None:
            return None
        mode = lorentz_params["modulation_model"]
        if mode == "rhs_wp":
            return {
                "mode": "rhs_wp",
                "chi0": float(lorentz_params["chi0"][j]),
                "deps": float(lorentz_params["deps"][j]),
                "sigma_rem": float(lorentz_params["sigma_rem"][j]),
                "ratio_n": ratio_n,
            }
        return {
            "mode": mode,
            "chi0": float(lorentz_params["chi0"][j]),
            "eta_stiff": float(lorentz_params["eta_stiff"][j]),
            "sigma_rem": float(lorentz_params["sigma_rem"][j]),
            "omega_match": float(lorentz_params["omega_match"]),
            "omega_res": lorentz_params["omega_res"],
            "gamma_L": float(lorentz_params["gamma_L"]),
        }

    def _unmod_k2(j: int) -> np.ndarray:
        if lorentz_params is None or ratio_n is None:
            return (omega_n ** 2) * eps0[j] - 1j * omega_n * sigma[j]
        return (omega_n ** 2) * (1.0 + float(lorentz_params["chi0"][j]) * ratio_n) - 1j * omega_n * float(
            lorentz_params["sigma_rem"][j]
        )

    def _max_k_shell(aj: np.ndarray) -> float:
        row_norm = np.sum(np.abs(aj), axis=1)
        return float(np.sqrt(np.max(row_norm)))

    logdet_acc = 0.0 + 0.0j

    # ---- Layer 0: Core [0, r_1] -------------------------------------------
    r1 = float(r_edges[0])
    if not _is_layer_modulated(0):
        # Exact analytical Bessel core: E_n(r) = c_n J_{|m_n|}(k_{n,0} r)
        k2_core = _unmod_k2(0)
        k_core = np.sqrt(k2_core)
        k_core = np.where(k_core.imag > 0.0, -k_core, k_core)
        z1 = k_core * r1
        nonzero = np.abs(z1) > 1e-14
        y0_diag = np.empty(m_cnt, dtype=np.complex128)
        lf1 = np.zeros(m_cnt, dtype=np.complex128)
        if np.any(nonzero):
            if return_logdet:
                rf1_nz, lf1_nz = _j_rho_log(nu_abs[nonzero], z1[nonzero])
                y0_diag[nonzero] = k_core[nonzero] * rf1_nz
                lf1[nonzero] = lf1_nz
            else:
                y0_diag[nonzero] = k_core[nonzero] * _j_rho(nu_abs[nonzero], z1[nonzero])
        if np.any(~nonzero):
            y0_diag[~nonzero] = nu_abs[~nonzero] / r1
        v_mat = np.diag(1.0 / (y0_diag + 1j * kappa))
        w_mat = eye_m - (1j * kappa) * v_mat
        if return_logdet:
            logdet_acc += complex(np.sum(np.log(y0_diag + 1j * kappa) + lf1))
    else:
        # Modulated core [0, r_1]: geometrically grade near r=0 (resolves r^|m| ln(r) Frobenius
        # coupling terms to machine precision) + subdivide optically thick outer portion
        a0 = _build_coupling_matrix(
            omega_n, float(eps0[0]), float(deps[0]), float(sigma[0]), lorentz=_layer_lorentz_spec(0)
        )
        if n_sub_fixed is not None:
            n_sub = int(n_sub_fixed[0])
        else:
            k_max_0 = _max_k_shell(a0)
            n_sub = max(1, min(24, int(math.ceil(k_max_0 * r1 / max_phase_per_sub))))
        r_lin = np.linspace(0.0, r1, n_sub + 1)
        r_first = float(r_lin[1])
        # Factor-of-4 geometric grading near r=0: Bernstein ellipse rate (1/3)^n_cheb < 1e-7
        # times (0.004 r_first)^3 Frobenius factor => < 1e-14 even for modulated cores!
        r_sub = np.concatenate(
            [[0.0, 0.004 * r_first, 0.016 * r_first, 0.064 * r_first, 0.25 * r_first], r_lin[1:]]
        )
        r_c = float(r_sub[1])
        r_nodes = 0.5 * r_c * (x_gl + 1.0)
        dr = (2.0 / r_c) * d1_gl
        drr = (4.0 / (r_c * r_c)) * d2_gl

        l_blk = np.zeros((k_pts, m_cnt, k_pts, m_cnt), dtype=np.complex128)
        r_int = r_nodes[1:-1]
        l_rad = (r_int[:, None] ** 2) * drr[1:-1, :] + r_int[:, None] * dr[1:-1, :]
        l_blk[1:-1, :, :, :] = l_rad[:, None, :, None] * eye_m[None, :, None, :]
        int_idx = np.arange(1, k_pts - 1)
        l_blk[int_idx, :, int_idx, :] += (r_int[:, None, None] ** 2) * a0[None, :, :] - m2_diag[None, :, :]

        for idx_n in range(m_cnt):
            if m_n[idx_n] == 0:
                l_blk[0, idx_n, :, idx_n] = dr[0, :]
            else:
                l_blk[0, idx_n, 0, idx_n] = 1.0

        l_blk[-1, :, :, :] = dr[-1, :][None, :, None] * eye_m[:, None, :]
        l_blk[-1, :, -1, :] += (1j * kappa) * eye_m

        mat_0 = l_blk.reshape(k_pts * m_cnt, k_pts * m_cnt)
        rhs = np.zeros((k_pts * m_cnt, m_cnt), dtype=np.complex128)
        rhs[(k_pts - 1) * m_cnt :, :] = eye_m
        if return_logdet:
            sol, ld_0 = _lu_solve_and_logdet(mat_0, rhs)
            logdet_acc += ld_0
        else:
            sol = np.linalg.solve(mat_0, rhs)
        v_mat = sol[(k_pts - 1) * m_cnt :, :]
        w_mat = eye_m - (1j * kappa) * v_mat

        for s_idx in range(1, r_sub.size - 1):
            v_mat, w_mat, ld_s = _step_modulated_shell_cheb(
                v_mat, w_mat, float(r_sub[s_idx]), float(r_sub[s_idx + 1]),
                a0, m2_diag, x_gl, d1_gl, d2_gl, kappa, need_logdet=return_logdet,
            )
            logdet_acc += ld_s

    p_cur, q_cur = v_mat, w_mat

    # ---- Outer Shells j = 1 .. N-1 on [r_a, r_b] --------------------------
    for j in range(1, r_edges.size):
        ra = float(r_edges[j - 1])
        rb = float(r_edges[j])
        if not _is_layer_modulated(j):
            p_cur, q_cur, ld_j = _step_unmodulated_shell(
                p_cur, q_cur, ra, rb, _unmod_k2(j), nu_abs, kappa, need_logdet=return_logdet
            )
            logdet_acc += ld_j
        else:
            aj = _build_coupling_matrix(
                omega_n, float(eps0[j]), float(deps[j]), float(sigma[j]), lorentz=_layer_lorentz_spec(j)
            )
            if n_sub_fixed is not None:
                n_sub = int(n_sub_fixed[j])
            else:
                k_max_j = _max_k_shell(aj)
                n_sub = max(1, min(24, int(math.ceil(k_max_j * (rb - ra) / max_phase_per_sub))))
            r_sub = np.linspace(ra, rb, n_sub + 1)
            for s_idx in range(n_sub):
                p_cur, q_cur, ld_s = _step_modulated_shell_cheb(
                    p_cur, q_cur, float(r_sub[s_idx]), float(r_sub[s_idx + 1]),
                    aj, m2_diag, x_gl, d1_gl, d2_gl, kappa, need_logdet=return_logdet,
                )
                logdet_acc += ld_s

    if return_logdet:
        return p_cur, q_cur, logdet_acc
    return p_cur, q_cur


def _exterior_match_matrices(
    p_mat: np.ndarray,
    q_mat: np.ndarray,
    omega_n: np.ndarray,
    m_n: np.ndarray,
    radius: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exterior matching matrices ``(M_out, M_in, log_u_out, log_u_in)``.

    Works for both real ``omega_n`` and complex ``omega_n`` (analytic continuation of
    the outgoing branch in the lower/upper half-plane for stability pole tracking).
    """
    m_cnt = omega_n.size
    nu_abs = np.abs(m_n).astype(np.float64)
    pos_mask = np.real(omega_n) >= 0.0

    rho_out = np.empty(m_cnt, dtype=np.complex128)
    rho_in = np.empty(m_cnt, dtype=np.complex128)
    log_u_out = np.empty(m_cnt, dtype=np.complex128)
    log_u_in = np.empty(m_cnt, dtype=np.complex128)

    if np.any(pos_mask):
        w_pos = omega_n[pos_mask]
        z_pos = w_pos * radius
        r2, l2 = _h2_rho_log(nu_abs[pos_mask], z_pos)
        r1, l1 = _h1_rho_log(nu_abs[pos_mask], z_pos)
        half_log_w = 0.5 * np.log(w_pos)
        rho_out[pos_mask] = w_pos * r2
        rho_in[pos_mask] = w_pos * r1
        log_u_out[pos_mask] = half_log_w + l2
        log_u_in[pos_mask] = half_log_w + l1

    neg_mask = ~pos_mask
    if np.any(neg_mask):
        w_neg = -omega_n[neg_mask]  # Re(w_neg) > 0; holomorphic in omega0!
        z_neg = w_neg * radius
        r1, l1 = _h1_rho_log(nu_abs[neg_mask], z_neg)
        r2, l2 = _h2_rho_log(nu_abs[neg_mask], z_neg)
        half_log_w = 0.5 * np.log(w_neg)
        # For Re(omega_n) < 0: outgoing is H^{(1)}(-omega_n r), incoming is H^{(2)}(-omega_n r)
        rho_out[neg_mask] = w_neg * r1
        rho_in[neg_mask] = w_neg * r2
        log_u_out[neg_mask] = half_log_w + l1
        log_u_in[neg_mask] = half_log_w + l2

    m_out = p_mat * rho_out[None, :] - q_mat
    m_in = p_mat * rho_in[None, :] - q_mat
    return m_out, m_in, log_u_out, log_u_in


def _normalized_match_singular_min(m_out: np.ndarray) -> Tuple[float, float]:
    """Row-normalized minimum singular value and condition number of ``M_out``."""
    row_norms = np.linalg.norm(m_out, axis=1, keepdims=True)
    row_norms = np.where(row_norms > 0.0, row_norms, 1.0)
    m_norm = m_out / row_norms
    svals = np.linalg.svd(m_norm, compute_uv=False)
    s_min = float(svals[-1])
    s_max = float(svals[0])
    cond = float(s_max / max(s_min, 1e-300))
    return s_min, cond


# ---------------------------------------------------------------------------
# Public API: Exact 2D Cylindrical Floquet S-Matrix
# ---------------------------------------------------------------------------


def _build_lorentz_params_for_call(
    eps0: np.ndarray,
    deps: np.ndarray,
    sigma: np.ndarray,
    *,
    omega_match: float,
    lorentz_omega_res: Optional[float],
    lorentz_gamma_ratio: float,
    gamma_L: Optional[float],
    modulation_model: str,
    d_omega_res_sq_layers: Optional[ArrayLike],
    max_stiff_mod_ratio: Optional[float],
) -> Optional[Dict[str, Any]]:
    mod_model = _normalize_modulation_model(modulation_model)
    if mod_model == "stiffness_dispersionless":
        chi0 = np.maximum(eps0 - 1.0, 0.0)
        eta_stiff = np.where(np.abs(deps) > 0.0, deps / np.maximum(chi0, 1e-12), 0.0)
        if np.any(np.abs(eta_stiff) >= 1.0 - 1e-12):
            raise ValueError("Reciprocal stiffness dispersionless limit requires |d_eps| / (eps_0 - 1) < 1")
        return {
            "modulation_model": "stiffness_dispersionless",
            "omega_res": None,
            "gamma_L": 0.0,
            "omega_match": float(omega_match),
            "chi0": chi0,
            "deps": deps.copy(),
            "eta_stiff": eta_stiff,
            "stiff_mod_ratio": np.abs(eta_stiff),
            "max_stiff_mod_ratio": float(np.max(np.abs(eta_stiff))),
            "sigma_rem": sigma.copy(),
        }
    if lorentz_omega_res is None:
        if mod_model == "stiffness":
            raise ValueError(
                "modulation_model='stiffness' requires lorentz_omega_res to be set "
                "(or use modulation_model='stiffness_dispersionless' for the omega_res -> inf limit)"
            )
        return None
    return compute_lorentz_ade_params(
        eps0, deps, sigma,
        omega0=omega_match,
        lorentz_omega_res=float(lorentz_omega_res),
        lorentz_gamma_ratio=float(lorentz_gamma_ratio),
        gamma_L=gamma_L,
        modulation_model=mod_model,
        d_omega_res_sq_layers=d_omega_res_sq_layers,
        max_stiff_mod_ratio=max_stiff_mod_ratio,
    )


def floquet_cylindrical_s_matrix(
    r_edges: ArrayLike,
    eps0_layers: ArrayLike,
    deps_layers: Optional[ArrayLike] = None,
    sigma_layers: Optional[ArrayLike] = None,
    *,
    omega0: float = 2.0 * math.pi,
    Omega: float = 1.8 * 2.0 * math.pi,
    m0: int = +1,
    p: int = 2,
    n_harmonics: int = 3,
    n_cheb: int = 16,
    validate: bool = True,
    max_mod_ratio: Optional[float] = None,
    lorentz_omega_res: Optional[float] = None,
    lorentz_gamma_ratio: float = 0.02,
    gamma_L: Optional[float] = None,
    lorentz_omega_match: Optional[float] = None,
    modulation_model: str = "rhs_wp",
    d_omega_res_sq_layers: Optional[ArrayLike] = None,
    max_stiff_mod_ratio: Optional[float] = None,
) -> FloquetResult:
    """Solve the exact 2D TM multi-layer cylindrical Floquet scattering matrix.

    Parameters
    ----------
    r_edges:
        Strictly increasing outer radii ``[r_1, ..., r_N = R]``.
    eps0_layers:
        Static real permittivity ``eps_0 >= 1.0`` per layer.
    deps_layers:
        Time-modulation amplitude ``d_eps`` in ``eps = eps_0 + d_eps cos(p theta - Omega t)``.
    sigma_layers:
        Static passive conductivity ``sigma_e >= 0`` per layer.
    omega0:
        Fundamental excitation angular frequency (``> 0``).
    Omega:
        Modulation angular frequency (``>= 0``).
    m0:
        Fundamental azimuthal order (``+1`` co-rotating, ``-1`` counter-rotating for ``Omega, p > 0``).
    p:
        Azimuthal modulation index (default ``2``).
    n_harmonics:
        Truncation order ``N_H`` (``2 N_H + 1`` harmonics ``n = -N_H .. +N_H``).
    n_cheb:
        Chebyshev Gauss-Lobatto polynomial degree per shell (default ``16``).
    lorentz_omega_res:
        Optional causal Lorentz oscillator resonance frequency ``omega_res > 1.05 * omega_match``.
        When ``None`` (default), solves the dispersionless conservative D-field model.
    lorentz_gamma_ratio:
        Dimensionless Lorentz damping ``gamma_L / omega_res`` (default ``0.02``).
    gamma_L:
        Optional explicit Lorentz damping rate overriding ``lorentz_gamma_ratio * lorentz_omega_res``.
    lorentz_omega_match:
        Optional reference design frequency at which ``(eps_0, d_eps, sigma_e)`` are matched to
        Lorentz ADE parameters; defaults to ``omega0`` (set to fixed ``2*pi`` during broadband
        probe-frequency sweeps so physical Lorentz parameters stay constant!).
    modulation_model:
        ``"rhs_wp"`` (default, Phase 12B RHS ``omega_p^2(t)`` modulation) or ``"stiffness"``
        (Phase 12C exact Hamiltonian varactor-stiffness ``omega_res^2(t)`` modulation, strictly
        Hermitian at ``gamma_L = 0`` so lossless Manley-Rowe holds identically across all frequencies),
        or ``"stiffness_dispersionless"`` for the exact ``omega_res -> inf`` reciprocal-stiffness limit.
    d_omega_res_sq_layers:
        Optional explicit stiffness modulation ``delta omega_res^2`` per layer (only used when
        ``modulation_model="stiffness"``; otherwise mapped from ``deps_layers``).
    max_stiff_mod_ratio:
        Optional upper bound on ``|delta omega_res^2| / omega_{res,0}^2`` (e.g. ``0.25``).
    """
    r, eps0, deps, sigma = _prepare_floquet_layers(
        r_edges, eps0_layers, deps_layers, sigma_layers,
        validate=validate, max_mod_ratio=max_mod_ratio,
    )
    omega0 = float(omega0)
    Omega = float(Omega)
    if omega0 <= 0.0:
        raise ValueError(f"omega0 must be > 0, got {omega0}")
    if Omega < 0.0:
        raise ValueError(f"Omega must be >= 0, got {Omega}")
    n_h = int(n_harmonics)
    if n_h < 0:
        raise ValueError(f"n_harmonics must be >= 0, got {n_h}")

    w_match = omega0 if lorentz_omega_match is None else float(lorentz_omega_match)
    lorentz_params = _build_lorentz_params_for_call(
        eps0, deps, sigma,
        omega_match=w_match,
        lorentz_omega_res=lorentz_omega_res,
        lorentz_gamma_ratio=lorentz_gamma_ratio,
        gamma_L=gamma_L,
        modulation_model=modulation_model,
        d_omega_res_sq_layers=d_omega_res_sq_layers,
        max_stiff_mod_ratio=max_stiff_mod_ratio,
    )

    n_vals = np.arange(-n_h, n_h + 1, dtype=int)
    omega_n = omega0 + n_vals.astype(np.float64) * Omega
    if np.any(np.abs(omega_n) < 1e-12 * omega0):
        raise ValueError(
            f"Exact zero-frequency harmonic encountered (omega_n={omega_n}); "
            "perturbing Omega slightly off integer sub-harmonic avoids static degeneracy"
        )
    m_n = int(m0) + n_vals * int(p)
    idx0 = n_h
    radius = float(r[-1])

    p_mat, q_mat = _propagate_interior_boundary(
        r, eps0, deps, sigma, omega_n.astype(np.complex128), m_n, n_cheb,
        lorentz_params=lorentz_params,
    )
    m_out, m_in, log_u_out, log_u_in = _exterior_match_matrices(
        p_mat, q_mat, omega_n.astype(np.complex128), m_n, radius
    )

    s_min, cond = _normalized_match_singular_min(m_out)
    # Solve M_out @ T = -M_in, then rescale S_{n, k} = exp(log_u_in[k] - log_u_out[n]) * T_{n, k}
    t_mat = -np.linalg.solve(m_out, m_in)
    log_scale = log_u_in[None, :] - log_u_out[:, None]
    # Clip real part softly only against extreme underflow/overflow (>700 never occurs physically)
    scale = np.exp(np.clip(log_scale.real, -700.0, 700.0) + 1j * log_scale.imag)
    s_mat = t_mat * scale

    s_col0 = s_mat[:, idx0].copy()
    p_out_n = (np.abs(s_col0) ** 2).astype(np.float64)
    g_fund = float(p_out_n[idx0])
    r_tot = float(np.sum(p_out_n))
    a_tot = float(1.0 - r_tot)
    p_idler = float(p_out_n[idx0 - 1]) if n_h >= 1 else 0.0
    p_neg_tot = float(np.sum(p_out_n[omega_n < 0.0]))
    p_upper_max = float(np.max(p_out_n[idx0 + 1 :])) if n_h >= 1 else 0.0

    # Exact Manley-Rowe wave-action residual
    delta0 = np.zeros_like(p_out_n)
    delta0[idx0] = 1.0
    action_net = float(np.sum((p_out_n - delta0) / omega_n))
    mr_resid = float(abs(action_net) / (1.0 / omega0))

    w_mr = np.diag(1.0 / omega_n)
    mr_mat_err = float(
        np.max(np.abs(s_mat.conj().T @ w_mr @ s_mat - w_mr)) / np.max(np.abs(1.0 / omega_n))
    )

    g_fund_db = float(10.0 * math.log10(max(g_fund, 1e-30)))
    r_tot_db = float(10.0 * math.log10(max(r_tot, 1e-30)))
    upper_supp_db = float(10.0 * math.log10(max(g_fund, 1e-30) / max(p_upper_max, 1e-30)))

    return FloquetResult(
        n_vals=n_vals,
        omega_n=omega_n,
        m_n=m_n,
        idx0=idx0,
        S_matrix=s_mat,
        S_col0=s_col0,
        P_out_n=p_out_n,
        G_fund=g_fund,
        G_fund_db=g_fund_db,
        R_tot=r_tot,
        R_tot_db=r_tot_db,
        A_tot=a_tot,
        P_idler=p_idler,
        P_neg_tot=p_neg_tot,
        P_upper_max=p_upper_max,
        upper_suppression_db=upper_supp_db,
        manley_rowe_action_net=action_net,
        manley_rowe_residual=mr_resid,
        manley_rowe_matrix_err=mr_mat_err,
        match_cond_min=s_min,
        match_cond=cond,
        omega0=omega0,
        Omega=Omega,
        m0=int(m0),
        p=int(p),
        n_harmonics=n_h,
        n_cheb=int(n_cheb),
        R=radius,
        modulation_model=(
            "dispersionless" if lorentz_params is None else str(lorentz_params["modulation_model"])
        ),
        lorentz_omega_res=(
            None
            if (lorentz_params is None or lorentz_params.get("omega_res") is None)
            else float(lorentz_params["omega_res"])
        ),
        lorentz_gamma_L=(0.0 if lorentz_params is None else float(lorentz_params["gamma_L"])),
        max_stiff_mod_ratio=(
            0.0 if lorentz_params is None else float(lorentz_params.get("max_stiff_mod_ratio", 0.0))
        ),
    )


def kerr_chiral_eval(
    r_edges: ArrayLike,
    eps0_layers: ArrayLike,
    deps_layers: Optional[ArrayLike] = None,
    sigma_layers: Optional[ArrayLike] = None,
    *,
    omega0: float = 2.0 * math.pi,
    Omega: float = 1.8 * 2.0 * math.pi,
    p: int = 2,
    n_harmonics: int = 3,
    n_cheb: int = 16,
    m_abs: int = 1,
    validate: bool = True,
    max_mod_ratio: Optional[float] = None,
    lorentz_omega_res: Optional[float] = None,
    lorentz_gamma_ratio: float = 0.02,
    gamma_L: Optional[float] = None,
    lorentz_omega_match: Optional[float] = None,
    modulation_model: str = "rhs_wp",
    d_omega_res_sq_layers: Optional[ArrayLike] = None,
    max_stiff_mod_ratio: Optional[float] = None,
) -> FloquetResult:
    """Evaluate both co-rotating (``m0 = +m_abs``) and counter-rotating (``m0 = -m_abs``) channels."""
    m_abs = abs(int(m_abs))
    corot = floquet_cylindrical_s_matrix(
        r_edges, eps0_layers, deps_layers, sigma_layers,
        omega0=omega0, Omega=Omega, m0=+m_abs, p=p,
        n_harmonics=n_harmonics, n_cheb=n_cheb,
        validate=validate, max_mod_ratio=max_mod_ratio,
        lorentz_omega_res=lorentz_omega_res,
        lorentz_gamma_ratio=lorentz_gamma_ratio,
        gamma_L=gamma_L,
        lorentz_omega_match=lorentz_omega_match,
        modulation_model=modulation_model,
        d_omega_res_sq_layers=d_omega_res_sq_layers,
        max_stiff_mod_ratio=max_stiff_mod_ratio,
    )
    counterrot = floquet_cylindrical_s_matrix(
        r_edges, eps0_layers, deps_layers, sigma_layers,
        omega0=omega0, Omega=Omega, m0=-m_abs, p=p,
        n_harmonics=n_harmonics, n_cheb=n_cheb,
        validate=False,
        lorentz_omega_res=lorentz_omega_res,
        lorentz_gamma_ratio=lorentz_gamma_ratio,
        gamma_L=gamma_L,
        lorentz_omega_match=lorentz_omega_match,
        modulation_model=modulation_model,
        d_omega_res_sq_layers=d_omega_res_sq_layers,
        max_stiff_mod_ratio=max_stiff_mod_ratio,
    )
    iso_db = float(10.0 * math.log10(max(corot["G_fund"], 1e-30) / max(counterrot["R_tot"], 1e-30)))
    iso_fund_db = float(10.0 * math.log10(max(corot["G_fund"], 1e-30) / max(counterrot["G_fund"], 1e-30)))
    return FloquetResult(
        corot=corot,
        counterrot=counterrot,
        m_abs=m_abs,
        G_plus=corot["G_fund"],
        G_plus_db=corot["G_fund_db"],
        R_plus_tot=corot["R_tot"],
        A_plus=corot["A_tot"],
        P_plus_idler=corot["P_idler"],
        P_plus_upper_max=corot["P_upper_max"],
        upper_suppression_db=corot["upper_suppression_db"],
        G_minus=counterrot["G_fund"],
        R_minus_tot=counterrot["R_tot"],
        R_minus_tot_db=counterrot["R_tot_db"],
        A_minus=counterrot["A_tot"],
        chiral_isolation_db=iso_db,
        chiral_fund_isolation_db=iso_fund_db,
        min_match_cond=float(min(corot["match_cond_min"], counterrot["match_cond_min"])),
        omega0=float(omega0),
        Omega=float(Omega),
        modulation_model=corot["modulation_model"],
        lorentz_omega_res=corot["lorentz_omega_res"],
        lorentz_gamma_L=corot["lorentz_gamma_L"],
        max_stiff_mod_ratio=corot["max_stiff_mod_ratio"],
    )


# ---------------------------------------------------------------------------
# Stability & Complex-Frequency Pole Diagnostic (e^{+i omega t}: Im(pole) > 0 => stable)
# ---------------------------------------------------------------------------


def recommended_wgm_m0_values(
    r_edges: ArrayLike,
    eps0_layers: ArrayLike,
    deps_layers: Optional[ArrayLike] = None,
    *,
    Omega: float = 1.8 * 2.0 * math.pi,
    d_omega_res_sq_layers: Optional[ArrayLike] = None,
    m_min_cap: int = 8,
    m_max_cap: int = 12,
) -> Tuple[int, ...]:
    """Return azimuthal ladders ``(0, 1, ..., m_trap)`` covering all WGM modes trapped in modulated shells.

    In a rotating ``cos(p theta - Omega t)`` medium, each integer ``m_0`` defines an
    independent Floquet ladder conserving ``m - p*(omega/Omega)``.  High-Q whispering-gallery
    modes with ``|m| <= ceil(0.6 * Omega * sqrt(eps_max_mod) * r_mod) + 2`` can cross the
    parametric lasing threshold even when ``m_0 in {0, 1}`` is completely stable.
    """
    r = np.atleast_1d(np.asarray(r_edges, dtype=np.float64)).ravel()
    eps0 = np.atleast_1d(np.asarray(eps0_layers, dtype=np.float64)).ravel()
    if deps_layers is not None:
        deps = np.atleast_1d(np.asarray(deps_layers, dtype=np.float64)).ravel()
    else:
        deps = np.zeros_like(eps0)
    mod_mask = np.abs(deps) > 0.0
    if d_omega_res_sq_layers is not None:
        dw = np.atleast_1d(np.asarray(d_omega_res_sq_layers, dtype=np.float64)).ravel()
        mod_mask = mod_mask | (np.abs(dw) > 0.0)
    if not np.any(mod_mask):
        return (0, 1)
    r_mod = float(np.max(r[mod_mask]))
    n_mod = math.sqrt(float(np.max(eps0[mod_mask] + np.abs(deps[mod_mask]))))
    # Paired superradiant modes satisfy omega_a <= Omega, typically omega_a ~ 0.55*Omega
    m_est = int(math.ceil(0.65 * float(Omega) * n_mod * r_mod)) + 2
    m_hi = max(int(m_min_cap), min(int(m_max_cap), m_est))
    return tuple(range(0, m_hi + 1))


def check_floquet_stability_margin(
    r_edges: ArrayLike,
    eps0_layers: ArrayLike,
    deps_layers: Optional[ArrayLike] = None,
    sigma_layers: Optional[ArrayLike] = None,
    *,
    omega0: float = 2.0 * math.pi,
    Omega: float = 1.8 * 2.0 * math.pi,
    m0: int = +1,
    p: int = 2,
    n_harmonics: int = 3,
    n_cheb: int = 16,
    omega_range: Tuple[float, float] = (0.5, 1.5),
    n_omega: int = 41,
    track_pole: bool = True,
    check_nyquist: bool = True,
    nyquist_gamma_max: float = 0.6,
    nyquist_pts_per_edge: int = 24,
    adaptive_nyquist: bool = True,
    mod_scale: float = 1.0,
    lorentz_omega_res: Optional[float] = None,
    lorentz_gamma_ratio: float = 0.02,
    gamma_L: Optional[float] = None,
    lorentz_omega_match: Optional[float] = None,
    modulation_model: str = "rhs_wp",
    d_omega_res_sq_layers: Optional[ArrayLike] = None,
    max_stiff_mod_ratio: Optional[float] = None,
) -> FloquetResult:
    """Diagnose stability margin via real-axis ``sigma_min(M_out)``, pole tracking & adaptive Nyquist.

    Under ``e^{+i omega t}``, a damped (stable) resonance pole has ``Im(omega_pole) > 0``
    (decay rate ``alpha = +Im(omega_pole) > 0``, growth rate ``gamma = -Im(omega_pole) < 0``),
    whereas an unstable self-oscillating (lasing) pole crosses into ``Im(omega_pole) < 0``.
    Pass ``mod_scale=1.10`` to verify a 10% modulation-depth safety margin.

    With ``adaptive_nyquist=True`` (default), the Nyquist contour recursively bisects any
    segment with large phase or log-magnitude variation so narrow high-Q WGM lasing poles
    (``|Im(omega)| ~ 1e-3 * omega0``) are never aliased.
    """
    r, eps0, deps_base, sigma = _prepare_floquet_layers(
        r_edges, eps0_layers, deps_layers, sigma_layers, validate=True
    )
    deps = float(mod_scale) * deps_base
    if abs(mod_scale - 1.0) > 1e-12:
        validate_passive_positivity(eps0, deps, sigma, max_mod_ratio=None)

    dwres_scaled: Optional[np.ndarray] = None
    if d_omega_res_sq_layers is not None:
        dwres_scaled = float(mod_scale) * np.atleast_1d(np.asarray(d_omega_res_sq_layers, dtype=np.float64)).ravel()

    omega0 = float(omega0)
    Omega = float(Omega)
    n_h = int(n_harmonics)
    n_vals = np.arange(-n_h, n_h + 1, dtype=int)
    m_n = int(m0) + n_vals * int(p)
    radius = float(r[-1])
    zeros_deps = np.zeros_like(deps)

    w_match = omega0 if lorentz_omega_match is None else float(lorentz_omega_match)
    lor_mod = _build_lorentz_params_for_call(
        eps0, deps, sigma,
        omega_match=w_match,
        lorentz_omega_res=lorentz_omega_res,
        lorentz_gamma_ratio=lorentz_gamma_ratio,
        gamma_L=gamma_L,
        modulation_model=modulation_model,
        d_omega_res_sq_layers=dwres_scaled,
        max_stiff_mod_ratio=max_stiff_mod_ratio,
    )
    lor_static = _build_lorentz_params_for_call(
        eps0, zeros_deps, sigma,
        omega_match=w_match,
        lorentz_omega_res=lorentz_omega_res,
        lorentz_gamma_ratio=lorentz_gamma_ratio,
        gamma_L=gamma_L,
        modulation_model=modulation_model,
        d_omega_res_sq_layers=(np.zeros_like(zeros_deps) if dwres_scaled is not None else None),
        max_stiff_mod_ratio=None,
    )
    has_modulation = bool(
        np.any(np.abs(deps) > 0.0)
        or (lor_mod is not None and np.any(np.abs(lor_mod.get("eta_stiff", zeros_deps)) > 0.0))
    )

    # Fix radial Chebyshev subdivision counts & Robin constant across the entire contour so the
    # global BVP determinant Delta_global(w) = det(M_out) * prod_s det(A_s) is strictly holomorphic
    # with ZERO discrete mesh jumps and ZERO spurious internal Robin poles!
    # Use non-resonant optical wavenumber k_est (avoids artificial sub-shell blowup when a sideband
    # grazes a sharp damped Lorentz pole while preserving < 1e-11 pole accuracy).
    w_lo_c = omega_range[0] * omega0
    w_hi_c = omega_range[1] * omega0
    im_bot_c = -float(nyquist_gamma_max) * omega0
    w_band_max = max(abs(w_lo_c), abs(w_hi_c)) + n_h * Omega
    kappa_ref = max(w_band_max + abs(im_bot_c), 1.0)
    max_phase_c = max(0.55 * float(n_cheb), 5.5)
    n_sub_fixed: list[int] = []
    for j in range(r.size):
        dr_j = float(r[0]) if j == 0 else float(r[j] - r[j - 1])
        is_mod_j = (
            (abs(float(deps[j])) > 0.0)
            if lor_mod is None
            else (
                abs(float(lor_mod["deps"][j])) > 0.0
                if lor_mod["modulation_model"] == "rhs_wp"
                else (abs(float(lor_mod["eta_stiff"][j])) > 0.0 and float(lor_mod["chi0"][j]) > 0.0)
            )
        )
        if not is_mod_j:
            n_sub_fixed.append(1)
            continue
        n_idx_est = math.sqrt(max(float(eps0[j]) + abs(float(deps[j])), 1.0))
        n_sub_fixed.append(max(2, min(16, int(math.ceil(w_band_max * n_idx_est * dr_j / max_phase_c)))))

    def _eval_m_out_in_ld(
        w_c: complex, use_deps: np.ndarray, use_lor: Optional[Dict[str, Any]], *, with_logdet: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, complex]:
        wn = w_c + n_vals.astype(np.complex128) * Omega
        if with_logdet:
            pm, qm, ld_prop = _propagate_interior_boundary(
                r, eps0, use_deps, sigma, wn, m_n, n_cheb,
                lorentz_params=use_lor, return_logdet=True, n_sub_fixed=n_sub_fixed, kappa_override=kappa_ref,
            )
        else:
            pm, qm = _propagate_interior_boundary(
                r, eps0, use_deps, sigma, wn, m_n, n_cheb,
                lorentz_params=use_lor, return_logdet=False, n_sub_fixed=n_sub_fixed, kappa_override=kappa_ref,
            )
            ld_prop = 0.0j
        m_out, m_in, _, _ = _exterior_match_matrices(pm, qm, wn, m_n, radius)
        return m_out, m_in, ld_prop

    def _inv_t_norm(w_c: complex) -> float:
        """Basis-invariant ``1 / ||M_out^{-1} M_in||_2`` (vanishes ONLY at true physical S-matrix poles)."""
        m_out, m_in, _ = _eval_m_out_in_ld(w_c, deps, lor_mod, with_logdet=False)
        try:
            t_mat = np.linalg.solve(m_out, m_in)
            norm2 = float(np.linalg.norm(t_mat, 2))
            return 1.0 / max(norm2, 1e-300)
        except np.linalg.LinAlgError:
            return 0.0

    def _det_ratio_log_phase(w_c: complex) -> Tuple[float, float]:
        """Return ``(log|F(w)|, arg(F(w)))`` for the exact holomorphic global determinant ratio.

        ``F(w) = Delta_global(w; deps) / Delta_global(w; 0)`` has ZERO spurious internal Robin
        poles anywhere in ``Im(w) <= 0`` (exact block Schur/Gaussian elimination identity).
        """
        m_out1, _, ld_p1 = _eval_m_out_in_ld(w_c, deps, lor_mod, with_logdet=True)
        m_out0, _, ld_p0 = _eval_m_out_in_ld(w_c, zeros_deps, lor_static, with_logdet=True)
        s1, ld1 = np.linalg.slogdet(m_out1)
        s0, ld0 = np.linalg.slogdet(m_out0)
        tot1 = ld_p1 + complex(ld1, math.atan2(s1.imag, s1.real))
        tot0 = ld_p0 + complex(ld0, math.atan2(s0.imag, s0.real))
        diff = tot1 - tot0
        ph = (diff.imag + math.pi) % (2.0 * math.pi) - math.pi
        return float(diff.real), float(ph)

    # 1. Real-frequency scan across [omega_range[0], omega_range[1]] * omega0
    w_grid = np.linspace(omega_range[0] * omega0, omega_range[1] * omega0, int(n_omega))
    valid_pts = []
    for w in w_grid:
        if np.all(np.abs(w + n_vals * Omega) > 1e-3 * omega0):
            valid_pts.append(float(w))
    w_scan = np.asarray(valid_pts, dtype=np.float64)
    smin_arr = np.empty(w_scan.size, dtype=np.float64)
    invt_arr = np.empty(w_scan.size, dtype=np.float64)
    for i, w in enumerate(w_scan):
        m_mod, m_in_mod, _ = _eval_m_out_in_ld(complex(w), deps, lor_mod, with_logdet=False)
        smin_arr[i], _ = _normalized_match_singular_min(m_mod)
        try:
            invt_arr[i] = 1.0 / max(float(np.linalg.norm(np.linalg.solve(m_mod, m_in_mod), 2)), 1e-300)
        except np.linalg.LinAlgError:
            invt_arr[i] = 0.0

    idx_min = int(np.argmin(smin_arr))
    min_smin = float(smin_arr[idx_min])
    w_at_min = float(w_scan[idx_min])

    # Collect candidate resonance frequencies (sharpest dips of basis-invariant 1/||S||_2 and sigma_min)
    cand_ws: list[float] = [float(w_scan[int(np.argmin(invt_arr))])]
    if abs(w_at_min - cand_ws[0]) > 1e-3 * omega0:
        cand_ws.append(w_at_min)
    for arr in (invt_arr, smin_arr):
        order_dips = [
            i for i in range(1, arr.size - 1) if arr[i] < arr[i - 1] and arr[i] <= arr[i + 1]
        ]
        order_dips.sort(key=lambda idx: float(arr[idx]))
        for i in order_dips:
            wi = float(w_scan[i])
            if all(abs(wi - cw) > 0.015 * omega0 for cw in cand_ws):
                cand_ws.append(wi)
    cand_ws = cand_ws[:6]

    # 2. Argument-principle (Nyquist) unstable-pole count in Im(omega) in [-Gamma_max, 0)
    n_unstable_poles: Optional[int] = None
    nyquist_winding_raw: Optional[float] = None
    nyquist_dip_ws: list[Tuple[float, float]] = []
    if check_nyquist and has_modulation:
        w_lo = omega_range[0] * omega0
        w_hi = omega_range[1] * omega0
        bps = sorted(
            float(-n * Omega) for n in n_vals if w_lo + 1e-4 * omega0 < -n * Omega < w_hi - 1e-4 * omega0
        )
        eps_bp = 0.015 * omega0
        edges = [w_lo]
        for bp in bps:
            edges.append(bp - eps_bp)
            edges.append(bp + eps_bp)
        edges.append(w_hi)
        sub_intervals = [
            (edges[2 * k], edges[2 * k + 1])
            for k in range(len(edges) // 2)
            if edges[2 * k + 1] - edges[2 * k] > 2 * eps_bp
        ]

        im_top = -1e-5 * omega0
        im_bot = -float(nyquist_gamma_max) * omega0
        total_wind = 0.0
        n_e = max(int(nyquist_pts_per_edge), 12)
        n_top = max(n_e, 40) if adaptive_nyquist else n_e

        # Geometrically cluster vertical edges near Im(omega) = 0 so sharp poles / nearby
        # Lorentz resonances (Im = +gamma_L/2) are never aliased on vertical segments.
        t_vert = np.linspace(0.0, 1.0, n_e + 1) ** 2.2
        im_down_to_up = im_top - (im_top - im_bot) * t_vert[::-1]  # im_bot -> im_top
        im_up_to_down = im_top - (im_top - im_bot) * t_vert        # im_top -> im_bot

        # Precompute real frequencies where any Floquet harmonic crosses +/- omega_res
        # (including exact Floquet-shifted H_stiff polariton poles for modulation_model='stiffness')
        lorentz_res_ws: list[float] = []
        lor_gamma_w = 0.0
        if lor_mod is not None and lor_mod.get("omega_res") is not None:
            wr_val = float(lor_mod["omega_res"])
            lor_gamma_w = max(float(lor_mod["gamma_L"]), 0.02 * omega0)
            for nv_i in n_vals:
                for sgn_r in (+1.0, -1.0):
                    w_hit = sgn_r * wr_val - float(nv_i) * Omega
                    if w_lo - 4.0 * lor_gamma_w <= w_hit <= w_hi + 4.0 * lor_gamma_w:
                        lorentz_res_ws.append(w_hit)
            if lor_mod["modulation_model"] == "stiffness":
                # Exact 2M x 2M Floquet-Mathieu companion eigenvalues for modulated stiffness layers
                eta_arr = lor_mod["eta_stiff"]
                m_cnt_h = n_vals.size
                b_comp = np.diag(2.0 * n_vals.astype(np.complex128) * Omega - 1j * float(lor_mod["gamma_L"]))
                c_diag = (n_vals.astype(np.complex128) * Omega) ** 2 - 1j * float(lor_mod["gamma_L"]) * n_vals * Omega - wr_val ** 2
                seen_etas: list[float] = []
                for eta_v in eta_arr:
                    ea = abs(float(eta_v))
                    if ea < 1e-12 or any(abs(ea - se) < 1e-3 for se in seen_etas):
                        continue
                    seen_etas.append(ea)
                    c_comp = np.diag(c_diag).astype(np.complex128)
                    if m_cnt_h > 1:
                        off_c = 0.5 * ea * (wr_val ** 2)
                        idx_c = np.arange(m_cnt_h - 1)
                        c_comp[idx_c, idx_c + 1] = off_c
                        c_comp[idx_c + 1, idx_c] = off_c
                    comp_mat = np.zeros((2 * m_cnt_h, 2 * m_cnt_h), dtype=np.complex128)
                    comp_mat[:m_cnt_h, m_cnt_h:] = np.eye(m_cnt_h, dtype=np.complex128)
                    comp_mat[m_cnt_h:, :m_cnt_h] = -c_comp
                    comp_mat[m_cnt_h:, m_cnt_h:] = -b_comp
                    for ev in np.linalg.eigvals(comp_mat):
                        if ev.imag < 0.15 * omega0 and w_lo - 4.0 * lor_gamma_w <= ev.real <= w_hi + 4.0 * lor_gamma_w:
                            if all(abs(float(ev.real) - lw) > 0.15 * lor_gamma_w for lw in lorentz_res_ws):
                                lorentz_res_ws.append(float(ev.real))

        def _is_near_lorentz_res(w_r: float) -> bool:
            return bool(lorentz_res_ws) and any(abs(w_r - lw) < 2.2 * lor_gamma_w for lw in lorentz_res_ws)

        def _wrap_diff(p1: float, p0: float) -> float:
            d = p1 - p0
            return (d + math.pi) % (2.0 * math.pi) - math.pi

        def _integrate_segment(
            za: complex, fa: Tuple[float, float], zb: complex, fb: Tuple[float, float],
            depth: int, is_top: bool,
        ) -> float:
            dphi = _wrap_diff(fb[1], fa[1])
            dlm = abs(fb[0] - fa[0])
            need_refine = adaptive_nyquist and depth < 9 and (
                abs(dphi) > 0.30 or dlm > 0.45
            )
            if not need_refine:
                return dphi
            zm = 0.5 * (za + zb)
            if np.any(np.abs(zm + n_vals * Omega) < 1e-4 * omega0):
                return dphi
            fm = _det_ratio_log_phase(zm)
            if is_top and not _is_near_lorentz_res(float(zm.real)) and (
                abs(dphi) > 0.30 or fm[0] < min(fa[0], fb[0]) - 0.15
            ):
                nyquist_dip_ws.append((-abs(dphi), float(zm.real)))
            return _integrate_segment(za, fa, zm, fm, depth + 1, is_top) + _integrate_segment(
                zm, fm, zb, fb, depth + 1, is_top
            )

        for a, b in sub_intervals:
            # Counter-clockwise rectangle [a, b] x [im_bot, im_top]
            # Scale top-edge base points with interval width (step <= 0.025*omega0) + dense stencils
            # right around static & Floquet-shifted Lorentz polariton resonances!
            n_top_seg = max(n_top, int(math.ceil((b - a) / (0.025 * omega0)))) if adaptive_nyquist else n_top
            top_re = np.linspace(b, a, n_top_seg + 1)
            extra_pts: list[float] = [cw for cw in cand_ws if a + 1e-4 * omega0 < cw < b - 1e-4 * omega0]
            if adaptive_nyquist and lorentz_res_ws:
                stencil = np.concatenate([
                    np.linspace(-4.0, -1.5, 6),
                    np.linspace(-1.5, 1.5, 25),
                    np.linspace(1.5, 4.0, 6),
                ]) * lor_gamma_w
                for w_hit in lorentz_res_ws:
                    for off_w in stencil:
                        wp = w_hit + float(off_w)
                        if a + 1e-4 * omega0 < wp < b - 1e-4 * omega0:
                            extra_pts.append(wp)
            if extra_pts:
                top_re = np.sort(np.unique(np.concatenate([top_re, np.asarray(extra_pts, dtype=np.float64)])))[::-1]

            seg_edges = [
                (np.linspace(a, b, n_e + 1) + 1j * im_bot, False),
                (b + 1j * im_down_to_up, False),
                (top_re + 1j * im_top, True),
                (a + 1j * im_up_to_down, False),
            ]
            dphi_sum = 0.0
            for pts, is_top in seg_edges:
                vals = [_det_ratio_log_phase(complex(z)) for z in pts]
                for idx_s in range(pts.size - 1):
                    dphi_sum += _integrate_segment(
                        complex(pts[idx_s]), vals[idx_s],
                        complex(pts[idx_s + 1]), vals[idx_s + 1],
                        0, is_top,
                    )
            total_wind += float(dphi_sum / (2.0 * math.pi))
        nyquist_winding_raw = float(total_wind)
        n_unstable_poles = int(round(total_wind))
    elif check_nyquist:
        nyquist_winding_raw = 0.0
        n_unstable_poles = 0

    # Merge top-edge Nyquist dips (sorted by sharpest phase jump) with real-axis scan dips,
    # then rank by basis-invariant 1/||S(w)||_2 so true high-Q WGM poles always rank #1!
    nyquist_dip_ws.sort(key=lambda item: item[0])
    dedup_ws: list[float] = list(cand_ws)
    for _, dw_pt in nyquist_dip_ws:
        if all(abs(dw_pt - cw) > 0.005 * omega0 for cw in dedup_ws):
            dedup_ws.append(dw_pt)
    if len(dedup_ws) > 1 and track_pole and has_modulation:
        scored = [(_inv_t_norm(complex(w_c, 0.0)), w_c) for w_c in dedup_ws[:24]]
        scored.sort(key=lambda item: item[0])
        pole_seeds = [w_c for _, w_c in scored]
    else:
        pole_seeds = dedup_ws

    # 3. Complex-frequency secant pole search on exact holomorphic Delta_global(w) / Delta_global_static(w)
    nearest_pole: Optional[complex] = None
    pole_converged = False
    pole_im_min: Optional[float] = None
    if track_pole and has_modulation:
        # Constant log-magnitude normalization so |F_scaled(w)| = O(1) everywhere (prevents exp overflow/underflow)
        lm_ref, _ = _det_ratio_log_phase(complex(float(w_scan[w_scan.size // 2]), 0.0))

        def _det_ratio_scaled(w_c: complex) -> complex:
            lm_z, ph_z = _det_ratio_log_phase(w_c)
            return complex(
                math.exp(max(-500.0, min(500.0, lm_z - lm_ref))) * complex(math.cos(ph_z), math.sin(ph_z))
            )

        best_pole: Optional[complex] = None
        best_res = float("inf")
        if n_unstable_poles is not None and n_unstable_poles > 0:
            # Nyquist proved an unstable pole inside Im(w) < 0: target top-edge Nyquist dips first
            active_seeds = pole_seeds[:6]
            im_seeds: Tuple[float, ...] = (-0.003 * omega0, -0.02 * omega0, -0.08 * omega0)
            max_secant_iter = 22
        elif n_unstable_poles == 0:
            # Nyquist proved zero unstable poles in [-Gamma_max, 0): find nearest damped pole (Im > 0)
            active_seeds = cand_ws[:2]
            im_seeds = (+0.005 * omega0, +0.03 * omega0)
            max_secant_iter = 18
        else:
            # check_nyquist=False: probe both half-planes from sharpest real-axis dips
            active_seeds = pole_seeds[:4]
            im_seeds = (-0.003 * omega0, +0.005 * omega0, -0.02 * omega0)
            max_secant_iter = 22

        for cw in active_seeds:
            for im_seed in im_seeds:
                z0 = complex(cw, im_seed)
                z1 = complex(cw + 0.0008 * omega0, im_seed + 0.0008 * omega0)
                try:
                    f0 = _det_ratio_scaled(z0)
                    f1 = _det_ratio_scaled(z1)
                    for _ in range(max_secant_iter):
                        denom = f1 - f0
                        if abs(denom) < 1e-30:
                            break
                        step = f1 * (z1 - z0) / denom
                        max_step = 0.12 * omega0
                        if abs(step) > max_step:
                            step = step * (max_step / abs(step))
                        z2 = z1 - step
                        if np.any(np.abs(z2 + n_vals * Omega) < 1e-3 * omega0):
                            break
                        f2 = _det_ratio_scaled(z2)
                        z0, f0, z1, f1 = z1, f1, z2, f2
                        if abs(f1) < 1e-10 or abs(step) < 1e-10 * omega0:
                            break
                    res_val = abs(f1)
                    if (
                        res_val < 1e-5
                        and omega_range[0] * omega0 - 0.1 * omega0 <= z1.real <= omega_range[1] * omega0 + 0.1 * omega0
                        and _inv_t_norm(z1) < 1e-3  # confirm TRUE physical S-matrix pole
                        and (best_pole is None or z1.imag < best_pole.imag)
                    ):
                        best_pole = z1
                        best_res = res_val
                except (np.linalg.LinAlgError, ValueError):
                    continue
            # If Nyquist guaranteed an unstable pole and we already locked onto one, stop early
            if (
                n_unstable_poles == 1
                and best_pole is not None
                and best_pole.imag < 0.0
                and best_res < 1e-6
            ):
                break
        if best_pole is not None:
            nearest_pole = best_pole
            pole_converged = best_res < 1e-6
            pole_im_min = float(best_pole.imag)

    stable_nyquist = (n_unstable_poles == 0) if n_unstable_poles is not None else True
    stable_pole = (pole_im_min > 0.0) if (pole_converged and pole_im_min is not None) else True
    return FloquetResult(
        omega_scan=w_scan,
        sigma_min_scan=smin_arr,
        min_sigma_min=min_smin,
        omega_at_min=w_at_min,
        nearest_pole=nearest_pole,
        pole_converged=pole_converged,
        pole_im_min=pole_im_min,
        pole_growth_rate_est=(-pole_im_min if pole_im_min is not None else None),
        n_unstable_poles_nyquist=n_unstable_poles,
        nyquist_winding_raw=nyquist_winding_raw,
        stable_est=bool(stable_nyquist and stable_pole and min_smin > 1e-4),
        mod_scale=float(mod_scale),
        m0=int(m0),
        modulation_model=("dispersionless" if lor_mod is None else str(lor_mod["modulation_model"])),
        lorentz_omega_res=(
            None
            if (lor_mod is None or lor_mod.get("omega_res") is None)
            else float(lor_mod["omega_res"])
        ),
        lorentz_gamma_L=(0.0 if lor_mod is None else float(lor_mod["gamma_L"])),
    )


def check_global_floquet_stability(
    r_edges: ArrayLike,
    eps0_layers: ArrayLike,
    deps_layers: Optional[ArrayLike] = None,
    sigma_layers: Optional[ArrayLike] = None,
    *,
    omega0: float = 2.0 * math.pi,
    Omega: float = 1.8 * 2.0 * math.pi,
    p: int = 2,
    n_harmonics: int = 3,
    n_cheb: int = 14,
    m0_values: Union[str, Sequence[int]] = (+1, 0),
    mod_scales: Sequence[float] = (1.0, 1.10),
    omega_range: Tuple[float, float] = (0.3, 1.7),
    n_omega: int = 31,
    track_pole: bool = True,
    adaptive_nyquist: bool = True,
    lorentz_omega_res: Optional[float] = None,
    lorentz_gamma_ratio: float = 0.02,
    gamma_L: Optional[float] = None,
    lorentz_omega_match: Optional[float] = None,
    modulation_model: str = "rhs_wp",
    d_omega_res_sq_layers: Optional[ArrayLike] = None,
    max_stiff_mod_ratio: Optional[float] = None,
) -> FloquetResult:
    """Check adaptive Nyquist + pole stability across azimuthal ladders ``m0_values`` & ``mod_scales``.

    Pass ``m0_values="auto"`` to automatically scan ALL trapped WGM ladders ``0..m_trap``
    (computed by ``recommended_wgm_m0_values``) in addition to ``m_0 = 0, 1``.
    """
    if isinstance(m0_values, str):
        if m0_values.strip().lower() != "auto":
            raise ValueError(f"m0_values string must be 'auto', got {m0_values!r}")
        m0_seq = recommended_wgm_m0_values(
            r_edges, eps0_layers, deps_layers,
            Omega=Omega, d_omega_res_sq_layers=d_omega_res_sq_layers,
        )
    else:
        m0_seq = tuple(int(v) for v in m0_values)

    cases: Dict[str, FloquetResult] = {}
    all_stable = True
    total_unstable = 0
    worst_smin = float("inf")
    worst_gamma: Optional[float] = None
    for ms in mod_scales:
        for m0 in m0_seq:
            key = f"m0_{m0:+d}_scale_{ms:.2f}"
            st = check_floquet_stability_margin(
                r_edges, eps0_layers, deps_layers, sigma_layers,
                omega0=omega0, Omega=Omega, m0=int(m0), p=p,
                n_harmonics=n_harmonics, n_cheb=n_cheb,
                omega_range=omega_range, n_omega=n_omega,
                track_pole=track_pole,
                adaptive_nyquist=adaptive_nyquist,
                mod_scale=float(ms),
                lorentz_omega_res=lorentz_omega_res,
                lorentz_gamma_ratio=lorentz_gamma_ratio,
                gamma_L=gamma_L,
                lorentz_omega_match=lorentz_omega_match,
                modulation_model=modulation_model,
                d_omega_res_sq_layers=d_omega_res_sq_layers,
                max_stiff_mod_ratio=max_stiff_mod_ratio,
            )
            cases[key] = st
            all_stable = all_stable and bool(st["stable_est"])
            if st["n_unstable_poles_nyquist"] is not None:
                total_unstable += int(st["n_unstable_poles_nyquist"])
            worst_smin = min(worst_smin, float(st["min_sigma_min"]))
            g_est = st["pole_growth_rate_est"]
            if st["pole_converged"] and g_est is not None:
                worst_gamma = float(g_est) if worst_gamma is None else max(worst_gamma, float(g_est))
    return FloquetResult(
        all_stable=all_stable,
        total_unstable_poles=total_unstable,
        worst_min_sigma_min=worst_smin,
        worst_pole_growth_rate=worst_gamma,
        cases=cases,
        m0_values=list(m0_seq),
        mod_scales=list(mod_scales),
    )
