"""Exact partial-wave (S-matrix) theory of total light capture by radially layered media.

All quantities are dimensionless (``c = eps0 = mu0 = 1``, ``k0 = omega``) and the
time-harmonic convention is ``e^{+i omega t}`` (passive media: ``Im eps <= 0``,
``Im mu <= 0``).  Pure NumPy/SciPy -- no external electromagnetic solvers.

Geometry
--------
``r_edges = [r_1, ..., r_N]`` (strictly increasing, ``r_N = R``) are the *outer* radii
of ``N`` homogeneous layers; layer ``0`` is the core ``0 <= r < r_1`` and layer ``j``
is the shell ``r_j <= r < r_{j+1}``.  Outside ``R`` is vacuum.

Radial problem (both 2D and 3D)
-------------------------------
In each homogeneous layer the radial field ``u`` is a combination of a *regular*
function ``f`` and an *outgoing-type* function ``g`` of ``z = k r`` with
``k = k0 sqrt(eps mu)`` (branch ``Im k <= 0``):

* 2D cylinder (order ``m``):   ``f = J_m``,            ``g = H_m^{(2)}``
* 3D sphere   (order ``l``):   ``f = psi_l = z j_l``,  ``g = xi_l^{(2)} = z h_l^{(2)}``

Interface conditions are continuity of ``u`` and ``u'/p`` with

* 2D ``TMz`` (``u = E_z``): ``p = mu``;   2D ``TEz`` (``u = H_z``): ``p = eps``
* 3D ``TE`` (magnetic multipoles): ``p = mu``;  3D ``TM`` (electric multipoles): ``p = eps``

The state propagated outward is the radial admittance ``Y = u'/(p u)`` (carried in
projective form so that PEC/PMC terminations ``Y = inf / 0`` are exact).  Across a
layer ``[r_a, r_b]`` with ``gamma = Y p / k`` (log-derivative in ``z``)::

    gamma_b = [rf_b (rg_a - gamma) - (rf_a - gamma) T rg_b] / [(rg_a - gamma) - (rf_a - gamma) T]
    T       = [g(z_b)/g(z_a)] [f(z_a)/f(z_b)]

where ``rf = f'/f`` and ``rg = g'/g``.  The basis ``{f, g}`` stays linearly
independent in *every* regime (centrifugal ``z << m``: ``f ~ z^m``, ``g ~ z^-m``;
strongly lossy ``|Im z| >> 1``: ``f ~ e^{iz}`` grows outward, ``g ~ e^{-iz}``
decays), so ``|T| <~ 1`` always and the recurrence is overflow-free (log-scaled
``jve``/``hankel2e`` with analytic small-argument fall-backs).

Outside ``R``: ``u = 1/2 [F1(k0 r) + S F2(k0 r)]`` with ``F1 = H^{(1)}`` (INCOMING
under ``e^{+i omega t}``) and ``F2 = H^{(2)}`` (OUTGOING) (Riccati-Hankel
``xi^{(1,2)}`` in 3D).

Exact theorems implemented & self-tested (``run_theorem_suite``)
-----------------------------------------------------------------
* **Theorem 1 (Wronskian passivity / unitarity).**  With ``gamma_0 = Y(R)/k0`` and
  ``x = k0 R``: ``A = 1 - |S|^2 = 8 Im(gamma_0) / (pi x |F2'(x) - gamma_0 F2(x)|^2)``
  (identical form in 2D and 3D).  Hence ``|S| <= 1`` *iff* ``Im gamma_0 >= 0``,
  which passivity guarantees; lossless media give ``|S| = 1`` exactly.  ``A`` is
  evaluated with this sign-definite, cancellation-free formula.
* **Theorem 2 (channel optical theorem).**  ``(1-|S|^2) + |1-S|^2 = 2 Re(1-S)``
  for each channel, so ``sigma_abs + sigma_scat = sigma_ext`` exactly.
* **Theorem 3 (Kerker / Plebanski duality zero-backscatter, 3D).**  If
  ``eps(r) == mu(r)`` the TE (``p = mu``) and TM (``p = eps``) radial problems are
  *identical*, so ``S_TE == S_TM`` bit-for-bit and
  ``sigma_back = pi/(4 k0^2) |sum (2l+1)(-1)^l (S_TM - S_TE)|^2 == 0`` identically.
* **Theorem 3' (2D no-go).**  A cylinder has no continuous rotation symmetry about
  the incidence axis, so no helicity/duality protection exists: the 2D echo width
  ``(1/k0) |sum_m (-1)^m (1 - S_m)|^2`` is generically non-zero even for
  ``eps == mu`` (it is only *suppressed* by a smooth Fermi-Dirac capture step).
* **Theorem 4 (impedance Liouville normal form).**  In the optical (tortoise)
  coordinate ``ds = n dr`` the radial equation is exactly
  ``phi_ss + [k0^2 - U(s)] phi = 0`` with
  ``U = c_ang/(n r)^2 + U_geo + U_cross - V_imp``,
  ``V_imp = 1/2 Z_p''/Z_p - 3/4 (Z_p'/Z_p)^2`` (``' = d/ds``), ``Z_p = Z = sqrt(mu/eps)``
  for ``p = mu`` and ``Z_p = 1/Z`` for ``p = eps``.  ``Z == 1`` (``eps == mu``)
  kills ``V_imp`` and ``U_cross`` identically -> zero distributed (WKB/Born)
  impedance reflection for *any* index and loss profile.
* **Theorem 5 (exact log-spiral horizon).**  For ``eps = mu = R/r``:
  ``U == l(l+1)/R^2`` (3D) and ``U == (m^2 + 1/4)/R^2`` (2D) are *constant*; the
  radial solutions are exactly Euler powers ``r^{-1/2 +- i sqrt(k0^2 R^2 - m^2 - 1/4)}``
  (2D) -- the capture threshold is exactly ``m^2 + 1/4 < (k0 R)^2``.
* **Theorem 6 (logarithmic time-dilation horizon).**  ``n = (R - r_h)/(r - r_h)``
  gives optical proper distance ``s(delta) = (R - r_h) ln((R - r_h)/delta) -> inf``;
  with a constant matched loss tangent ``eps = mu = n (1 - i tan_d)`` the radial
  round-trip attenuation ``exp(-4 k0 tan_d s)`` -> 0 for *any* ``tan_d > 0``.
* **Theorem 7 (exact adjoint gradient).**  ``dS/d eps_j`` follows in ``O(N M)``
  from the Riccati identities ``rho' = c(z) - rho^2 (- rho/z in 2D)`` and the
  closed form ``d gamma_b / d gamma = T (rf_b - rg_b)(rf_a - rg_a) / D^2``.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import special as sps
from scipy.optimize import minimize

ArrayLike = Union[float, complex, Sequence[float], Sequence[complex], np.ndarray]

__all__ = [
    "PartialWaveResult",
    "cylindrical_s_matrix_2d",
    "spherical_s_matrix_3d",
    "compute_effective_potentials",
    "born_impedance_reflection",
    "build_plebanski_horizon_layers",
    "build_logarithmic_horizon_layers",
    "build_dielectric_nk_layers",
    "optical_proper_distance",
    "log_horizon_proper_distance",
    "optimize_multipolar_bh_2d",
    "optimize_multipolar_bh_3d",
    "fundamental_size_scaling",
    "mie_sphere_bohren_huffman",
    "cylinder_s_matrix_closed_form",
    "run_theorem_suite",
]


class PartialWaveResult(dict):
    """Dictionary with attribute access (``res.S_m`` == ``res['S_m']``)."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:  # pragma: no cover - attribute protocol
            raise AttributeError(name) from exc


# ---------------------------------------------------------------------------
# Overflow-free Bessel log-derivative / log-magnitude kernels
# ---------------------------------------------------------------------------

_TINY = 1e-280
_HUGE = 1e280


def _j_rho_log(nu: np.ndarray, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(J_nu'(z)/J_nu(z), log J_nu(z))`` overflow-free (broadcasting)."""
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


def _h2_rho_log(nu: np.ndarray, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(H2_nu'(z)/H2_nu(z), log H2_nu(z))`` overflow-free (broadcasting)."""
    nu_b, z_b = np.broadcast_arrays(np.asarray(nu, dtype=float), np.asarray(z, dtype=complex))
    h0 = sps.hankel2e(nu_b, z_b)
    hm1 = sps.hankel2e(nu_b - 1.0, z_b)
    with np.errstate(all="ignore"):
        rho = hm1 / h0 - nu_b / z_b
        logg = np.log(h0 + 0j) - 1j * z_b
    bad = ~(np.isfinite(rho) & np.isfinite(logg)) | (np.abs(h0) > _HUGE)
    if np.any(bad):
        zb = z_b[bad]
        nb = np.maximum(nu_b[bad], 1e-300)
        corr = np.where(nb > 1.0, zb / (2.0 * np.maximum(nb - 1.0, 1e-300)), 0.0)
        rho[bad] = -nb / zb + corr
        logg[bad] = sps.gammaln(nb) - math.log(math.pi) + 0.5j * math.pi + nb * np.log(2.0 / zb)
    return rho, logg


def _real_rho_logabs(
    nu: np.ndarray, z: np.ndarray, kind: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Real-argument ``(rho, log|F|, sign F)`` for ``F = J_nu`` or ``Y_nu`` (z > 0).

    Used for lossless layers so that the whole recurrence stays in exact real
    arithmetic (lossless media then give ``A = 0`` and ``|S| = 1`` to one ulp).
    """
    nu_b, z_b = np.broadcast_arrays(np.asarray(nu, dtype=float), np.asarray(z, dtype=float))
    fn = sps.jv if kind == "J" else sps.yv
    f0 = fn(nu_b, z_b)
    fm1 = fn(nu_b - 1.0, z_b)
    with np.errstate(all="ignore"):
        rho = fm1 / f0 - nu_b / z_b
        logabs = np.log(np.abs(f0))
    sgn = np.sign(f0)
    if kind == "J":
        bad = ~(np.isfinite(rho) & np.isfinite(logabs)) | (np.abs(f0) < _TINY)
    else:
        bad = ~(np.isfinite(rho) & np.isfinite(logabs)) | (np.abs(f0) > _HUGE)
    if np.any(bad):
        zb = z_b[bad]
        nb = nu_b[bad]
        if kind == "J":
            rho[bad] = nb / zb - zb / (2.0 * (nb + 1.0))
            logabs[bad] = nb * np.log(zb / 2.0) - sps.gammaln(nb + 1.0)
            sgn[bad] = 1.0
        else:
            nbp = np.maximum(nb, 1e-300)
            rho[bad] = -nbp / zb + np.where(nbp > 1.0, zb / (2.0 * np.maximum(nbp - 1.0, 1e-300)), 0.0)
            logabs[bad] = sps.gammaln(nbp) - math.log(math.pi) + nbp * np.log(2.0 / zb)
            sgn[bad] = -1.0
    return rho, logabs, sgn


def _rho_prime(rho: np.ndarray, nu: np.ndarray, z: np.ndarray, spherical: bool) -> np.ndarray:
    """Exact Riccati identity for ``d rho / dz`` (Theorem 7)."""
    if spherical:
        return (nu * nu - 0.25) / (z * z) - 1.0 - rho * rho
    return -rho / z - 1.0 + (nu * nu) / (z * z) - rho * rho


def _refractive_index(eps: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Layer index ``n = sqrt(eps mu)`` on the decaying branch ``Im n <= 0``."""
    n = np.sqrt(np.asarray(eps, dtype=complex) * np.asarray(mu, dtype=complex))
    return np.where(n.imag > 0.0, -n, n)


def _prepare_layers(
    r_edges: ArrayLike,
    eps_layers: ArrayLike,
    mu_layers: Optional[ArrayLike],
    allow_gain: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    r = np.atleast_1d(np.asarray(r_edges, dtype=float)).ravel()
    eps = np.atleast_1d(np.asarray(eps_layers, dtype=complex)).ravel()
    if mu_layers is None:
        mu = np.ones_like(eps)
    else:
        mu = np.atleast_1d(np.asarray(mu_layers, dtype=complex)).ravel()
    if eps.size == 1 and r.size > 1:
        eps = np.full(r.size, eps[0])
    if mu.size == 1 and r.size > 1:
        mu = np.full(r.size, mu[0])
    if not (r.size == eps.size == mu.size):
        raise ValueError(
            f"r_edges ({r.size}), eps_layers ({eps.size}) and mu_layers ({mu.size}) must match"
        )
    if r.size == 0 or np.any(r <= 0.0) or np.any(np.diff(r) <= 0.0):
        raise ValueError("r_edges must be strictly increasing and positive")
    if not allow_gain:
        tol = 1e-12
        if np.any(eps.imag > tol * np.maximum(1.0, np.abs(eps))) or np.any(
            mu.imag > tol * np.maximum(1.0, np.abs(mu))
        ):
            raise ValueError(
                "Active (gain) layer detected: e^{+i w t} passivity requires Im(eps), Im(mu) <= 0"
            )
    return r, eps, mu


def _radial_sweep(
    r_edges: np.ndarray,
    k_lay: np.ndarray,
    p_lay: np.ndarray,
    nu: np.ndarray,
    k0: float,
    spherical: bool,
    termination: Optional[str] = None,
    r_term: float = 0.0,
    want_grad: bool = False,
) -> Dict[str, np.ndarray]:
    """Propagate the projective admittance from the core to ``R`` and form ``S``.

    ``termination`` is ``None`` (regular core), ``'dirichlet'`` (``u = 0`` at
    ``r_term``) or ``'neumann'`` (``u' = 0`` at ``r_term``).
    """
    n_lay = r_edges.size
    m_cnt = nu.size
    nu_row = nu[None, :]
    r_in = np.empty(n_lay)
    r_in[0] = r_term if termination is not None else 0.0
    r_in[1:] = r_edges[:-1]

    z_b = (k_lay * r_edges)[:, None] * np.ones((1, m_cnt))
    rf_b, lf_b = _j_rho_log(nu_row, z_b)
    rg_b, lg_b = _h2_rho_log(nu_row, z_b)

    first = 0 if termination is not None else 1
    # inner-edge functions (dummy argument for a regular core, never used)
    z_a_lin = k_lay * np.where(r_in > 0.0, r_in, r_edges)
    z_a = z_a_lin[:, None] * np.ones((1, m_cnt))
    rf_a, lf_a = _j_rho_log(nu_row, z_a)
    rg_a, lg_a = _h2_rho_log(nu_row, z_a)
    if spherical:
        rf_b = rf_b + 0.5 / z_b
        rg_b = rg_b + 0.5 / z_b
        rf_a = rf_a + 0.5 / z_a
        rg_a = rg_a + 0.5 / z_a
    expo = (lg_b - lg_a) + (lf_a - lf_b)
    T = np.exp(np.minimum(expo.real, 700.0) + 1j * expo.imag)

    # Lossless layers (real k > 0 and real p): exact real basis {J, Y}.
    real_lay = (k_lay.imag == 0.0) & (k_lay.real > 0.0) & (np.asarray(p_lay).imag == 0.0)
    if np.any(real_lay):
        idx = np.nonzero(real_lay)[0]
        zb_r = z_b[idx].real
        za_r = z_a[idx].real
        rfb, lfb, sfb = _real_rho_logabs(nu_row, zb_r, "J")
        rgb, lgb, sgb = _real_rho_logabs(nu_row, zb_r, "Y")
        rfa, lfa, sfa = _real_rho_logabs(nu_row, za_r, "J")
        rga, lga, sga = _real_rho_logabs(nu_row, za_r, "Y")
        if spherical:
            rfb, rgb = rfb + 0.5 / zb_r, rgb + 0.5 / zb_r
            rfa, rga = rfa + 0.5 / za_r, rga + 0.5 / za_r
        rf_b[idx], rg_b[idx], rf_a[idx], rg_a[idx] = rfb, rgb, rfa, rga
        t_real = (sgb * sga * sfa * sfb) * np.exp(np.minimum((lgb - lga) + (lfa - lfb), 700.0))
        T[idx] = t_real

    if termination is None:
        y_num = k_lay[0] * rf_b[0]
        y_den = np.full(m_cnt, p_lay[0], dtype=complex)
    elif termination == "dirichlet":
        y_num = np.ones(m_cnt, dtype=complex)
        y_den = np.zeros(m_cnt, dtype=complex)
    elif termination == "neumann":
        y_num = np.zeros(m_cnt, dtype=complex)
        y_den = np.ones(m_cnt, dtype=complex)
    else:
        raise ValueError(f"Unknown termination {termination!r}")

    if want_grad:
        if termination is not None:
            raise ValueError("Gradients are only supported for a regular (dielectric) core")
        dY_dYin = np.zeros((n_lay, m_cnt), dtype=complex)
        dY_dk = np.zeros((n_lay, m_cnt), dtype=complex)
        dY_dp = np.zeros((n_lay, m_cnt), dtype=complex)
        z0 = z_b[0]
        y0 = y_num / y_den
        rp0 = _rho_prime(rf_b[0], nu, z0, spherical)
        dY_dk[0] = (rf_b[0] + z0 * rp0) / p_lay[0]
        dY_dp[0] = -y0 / p_lay[0]

    for j in range(first, n_lay):
        kj = k_lay[j]
        pj = p_lay[j]
        g_num = y_num * pj
        g_den = y_den * kj
        a_c = rg_a[j] * g_den - g_num
        b_c = rf_a[j] * g_den - g_num
        bt = b_c * T[j]
        new_num = rf_b[j] * a_c - bt * rg_b[j]
        new_den = a_c - bt
        if want_grad:
            gam = g_num / g_den
            a_n = rg_a[j] - gam
            b_n = rf_a[j] - gam
            d_n = a_n - b_n * T[j]
            gam_b = (rf_b[j] * a_n - b_n * T[j] * rg_b[j]) / d_n
            dgb_dg = T[j] * (rf_b[j] - rg_b[j]) * (rf_a[j] - rg_a[j]) / (d_n * d_n)
            ra, rb = r_in[j], r_edges[j]
            drf_a = ra * _rho_prime(rf_a[j], nu, z_a[j], spherical)
            drg_a = ra * _rho_prime(rg_a[j], nu, z_a[j], spherical)
            drf_b = rb * _rho_prime(rf_b[j], nu, z_b[j], spherical)
            drg_b = rb * _rho_prime(rg_b[j], nu, z_b[j], spherical)
            d_t = T[j] * (rb * (rg_b[j] - rf_b[j]) + ra * (rf_a[j] - rg_a[j]))
            d_num = (
                drf_b * a_n
                + rf_b[j] * drg_a
                - drf_a * T[j] * rg_b[j]
                - b_n * d_t * rg_b[j]
                - b_n * T[j] * drg_b
            )
            d_den = drg_a - drf_a * T[j] - b_n * d_t
            dgb_dk = (d_num - gam_b * d_den) / d_n
            dY_dYin[j] = dgb_dg
            dY_dk[j] = gam_b / pj + (kj / pj) * dgb_dk - (gam / pj) * dgb_dg
            dY_dp[j] = (-(gam_b * kj / pj) + (gam * kj / pj) * dgb_dg) / pj
        y_num = new_num * kj
        y_den = new_den * pj
        scale = np.maximum(np.abs(y_num), np.abs(y_den))
        scale = np.where(scale > 0.0, scale, 1.0)
        y_num = y_num / scale
        y_den = y_den / scale

    # ---- exterior vacuum matching --------------------------------------------
    x = float(k0 * r_edges[-1])
    rho2, log2 = _h2_rho_log(nu, np.full(m_cnt, x, dtype=complex))
    if spherical:
        rho2 = rho2 + 0.5 / x
    rho1 = np.conj(rho2)
    ratio_12 = np.exp(-2j * log2.imag)  # F1/F2 = conj(F2)/F2 for real x
    gn = y_num
    gd = y_den * k0  # gamma_0 = Y / k0 (exterior p = 1)
    den = rho2 * gd - gn
    S = -ratio_12 * (rho1 * gd - gn) / den
    absorb = (
        8.0 * np.imag(gn * np.conj(gd)) * np.exp(-2.0 * log2.real) / (math.pi * x) / np.abs(den) ** 2
    )
    out: Dict[str, np.ndarray] = {"S": S, "A": absorb, "gamma0_num": gn, "gamma0_den": gd}

    if want_grad:
        gam0 = gn / gd
        dS_dgam0 = -ratio_12 * (rho1 - rho2) / (rho2 - gam0) ** 2
        g_run = dS_dgam0 / k0  # dS/dY_R
        dS_dk = np.zeros((n_lay, m_cnt), dtype=complex)
        dS_dp = np.zeros((n_lay, m_cnt), dtype=complex)
        for j in range(n_lay - 1, -1, -1):
            dS_dk[j] = g_run * dY_dk[j]
            dS_dp[j] = g_run * dY_dp[j]
            if j > 0:
                g_run = g_run * dY_dYin[j]
        out["dS_dk"] = dS_dk
        out["dS_dp"] = dS_dp
    return out


def _chain_material_grad(
    dS_dk: np.ndarray,
    dS_dp: np.ndarray,
    k_lay: np.ndarray,
    eps: np.ndarray,
    mu: np.ndarray,
    p_is_eps: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Map ``(dS/dk_j, dS/dp_j)`` to holomorphic ``(dS/d eps_j, dS/d mu_j)``."""
    d_eps = dS_dk * (k_lay / (2.0 * eps))[:, None]
    d_mu = dS_dk * (k_lay / (2.0 * mu))[:, None]
    if p_is_eps:
        d_eps = d_eps + dS_dp
    else:
        d_mu = d_mu + dS_dp
    return d_eps, d_mu


def _default_order_max(x: float, extra: int = 4) -> int:
    return int(math.ceil(x + 4.05 * x ** (1.0 / 3.0) + extra))


# ---------------------------------------------------------------------------
# 1. Exact 2D cylindrical partial-wave S-matrix
# ---------------------------------------------------------------------------


def _norm_pol(polarization: str) -> str:
    return str(polarization).upper().replace("_", "").replace("Z", "")


def cylindrical_s_matrix_2d(
    r_edges: ArrayLike,
    eps_layers: ArrayLike,
    mu_layers: Optional[ArrayLike] = None,
    k0: float = 2.0 * math.pi,
    m_max: Optional[int] = None,
    polarization: str = "TM",
    *,
    pec_radius: Optional[float] = None,
    return_gradient: bool = False,
    allow_gain: bool = False,
) -> PartialWaveResult:
    """Exact multi-layer cylinder S-matrix ``S_m`` (``m = 0..m_max``) and cross-sections.

    ``u_m(r > R) = 1/2 [H_m^{(1)}(k0 r) + S_m H_m^{(2)}(k0 r)]`` (``H^{(1)}`` incoming
    under ``e^{+i w t}``).  ``S_{-m} = S_m`` (isotropic layers); weights
    ``w_0 = 1``, ``w_{m>0} = 2`` account for ``+-m``.

    Cross-sections (per unit length, plane wave of unit amplitude):
    ``sigma_abs = (1/k0) sum w (1-|S|^2)``, ``sigma_scat = (1/k0) sum w |1-S|^2``,
    ``sigma_ext = (2/k0) sum w Re(1-S)``.  Backscatter: ``dsigma_dphi_back =
    |f|^2/(2 pi k0)`` with ``f = sum_m w_m (-1)^m (1 - S_m)``; ``sigma_back`` is the
    2D echo width ``2 pi dsigma/dphi(pi) = |f|^2 / k0`` (radar convention, matching
    the 3D ``sigma_back``).

    ``pec_radius`` (optional) replaces the core ``r < pec_radius`` by a perfect
    electric conductor (``TM``: ``E_z = 0``; ``TE``: ``E_phi = 0``).
    """
    pol = _norm_pol(polarization)
    if pol not in ("TM", "TE"):
        raise ValueError(f"polarization must be 'TM' or 'TE', got {polarization!r}")
    r, eps, mu = _prepare_layers(r_edges, eps_layers, mu_layers, allow_gain)
    k0 = float(k0)
    if k0 <= 0.0:
        raise ValueError("k0 must be > 0")
    R = float(r[-1])
    x = k0 * R
    if m_max is None:
        m_max = _default_order_max(x)
    m_vals = np.arange(int(m_max) + 1)
    nu = m_vals.astype(float)

    termination = None
    r_term = 0.0
    if pec_radius is not None:
        r_term = float(pec_radius)
        if not (0.0 < r_term <= r[0]):
            raise ValueError("pec_radius must satisfy 0 < pec_radius <= r_edges[0]")
        termination = "dirichlet" if pol == "TM" else "neumann"

    k_lay = k0 * _refractive_index(eps, mu)
    p_is_eps = pol == "TE"
    p_lay = eps if p_is_eps else mu
    sweep = _radial_sweep(
        r, k_lay, p_lay, nu, k0, spherical=False, termination=termination, r_term=r_term,
        want_grad=return_gradient,
    )
    S = sweep["S"]
    A = sweep["A"]
    w = np.where(m_vals == 0, 1.0, 2.0)
    sign = np.where(m_vals % 2 == 0, 1.0, -1.0)

    sigma_abs = float(np.sum(w * A) / k0)
    sigma_scat = float(np.sum(w * np.abs(1.0 - S) ** 2) / k0)
    sigma_ext = float(2.0 * np.sum(w * np.real(1.0 - S)) / k0)
    f_back = complex(np.sum(w * sign * (1.0 - S)))
    sigma_back = float(abs(f_back) ** 2 / k0)
    resid = abs(sigma_abs + sigma_scat - sigma_ext) / max(abs(sigma_ext), 1e-300)

    res = PartialWaveResult(
        dim=2,
        polarization=pol,
        k0=k0,
        R=R,
        size_parameter=x,
        m_vals=m_vals,
        weights=w,
        S_m=S,
        A_m=A,
        abs_S=np.abs(S),
        sigma_abs=sigma_abs,
        sigma_scat=sigma_scat,
        sigma_ext=sigma_ext,
        sigma_back=sigma_back,
        dsigma_dphi_back=float(abs(f_back) ** 2 / (2.0 * math.pi * k0)),
        back_amplitude=f_back,
        q_abs=float(sigma_abs / sigma_ext) if sigma_ext != 0.0 else float("nan"),
        abs_over_geom=float(sigma_abs / (2.0 * R)),
        ext_over_geom=float(sigma_ext / (2.0 * R)),
        back_over_geom=float(sigma_back / (2.0 * R)),
        optical_theorem_residual=float(resid),
        unitarity_excess=float(np.max(np.abs(S)) - 1.0),
        min_A_m=float(np.min(A)),
    )
    if return_gradient:
        d_eps, d_mu = _chain_material_grad(
            sweep["dS_dk"], sweep["dS_dp"], k_lay, eps, mu, p_is_eps
        )
        res["dS_deps"] = d_eps
        res["dS_dmu"] = d_mu
    return res


# ---------------------------------------------------------------------------
# 2. Exact 3D spherical vector-Mie S-matrix
# ---------------------------------------------------------------------------


def spherical_s_matrix_3d(
    r_edges: ArrayLike,
    eps_layers: ArrayLike,
    mu_layers: Optional[ArrayLike] = None,
    k0: float = 2.0 * math.pi,
    l_max: Optional[int] = None,
    *,
    pec_radius: Optional[float] = None,
    return_gradient: bool = False,
    allow_gain: bool = False,
) -> PartialWaveResult:
    """Exact multi-layer sphere vector-Mie S-matrices ``S_TE``, ``S_TM`` (``l = 1..l_max``).

    ``u_l(r > R) = 1/2 [xi_l^{(1)}(k0 r) + S_l xi_l^{(2)}(k0 r)]``.  In Bohren-Huffman
    language ``b_l = (1 - S_TE)/2`` (magnetic) and ``a_l = (1 - S_TM)/2`` (electric).

    Cross-sections::

        sigma_abs  = pi/(2 k0^2) sum (2l+1) [(1-|S_TE|^2) + (1-|S_TM|^2)]
        sigma_scat = pi/(2 k0^2) sum (2l+1) [|1-S_TE|^2 + |1-S_TM|^2]
        sigma_ext  = pi/k0^2     sum (2l+1) Re[(1-S_TE) + (1-S_TM)]
        sigma_back = pi/(4 k0^2) |sum (2l+1) (-1)^l [(1-S_TE) - (1-S_TM)]|^2

    (``sigma_back`` is the radar cross-section ``4 pi dsigma/dOmega(pi)``.)
    ``pec_radius`` replaces the core by a PEC sphere (TE: ``u = 0``; TM: ``u' = 0``).
    """
    r, eps, mu = _prepare_layers(r_edges, eps_layers, mu_layers, allow_gain)
    k0 = float(k0)
    if k0 <= 0.0:
        raise ValueError("k0 must be > 0")
    R = float(r[-1])
    x = k0 * R
    if l_max is None:
        l_max = _default_order_max(x)
    l_vals = np.arange(1, int(l_max) + 1)
    nu = l_vals + 0.5

    term_te = term_tm = None
    r_term = 0.0
    if pec_radius is not None:
        r_term = float(pec_radius)
        if not (0.0 < r_term <= r[0]):
            raise ValueError("pec_radius must satisfy 0 < pec_radius <= r_edges[0]")
        term_te, term_tm = "dirichlet", "neumann"

    k_lay = k0 * _refractive_index(eps, mu)
    sw_te = _radial_sweep(
        r, k_lay, mu, nu, k0, spherical=True, termination=term_te, r_term=r_term,
        want_grad=return_gradient,
    )
    sw_tm = _radial_sweep(
        r, k_lay, eps, nu, k0, spherical=True, termination=term_tm, r_term=r_term,
        want_grad=return_gradient,
    )
    s_te, s_tm = sw_te["S"], sw_tm["S"]
    a_te, a_tm = sw_te["A"], sw_tm["A"]
    w = 2.0 * l_vals + 1.0
    sign = np.where(l_vals % 2 == 0, 1.0, -1.0)
    pref = math.pi / (2.0 * k0 * k0)
    sigma_abs = float(pref * np.sum(w * (a_te + a_tm)))
    sigma_scat = float(pref * np.sum(w * (np.abs(1.0 - s_te) ** 2 + np.abs(1.0 - s_tm) ** 2)))
    sigma_ext = float(2.0 * pref * np.sum(w * np.real((1.0 - s_te) + (1.0 - s_tm))))
    f_back = complex(np.sum(w * sign * ((1.0 - s_te) - (1.0 - s_tm))))
    sigma_back = float(math.pi / (4.0 * k0 * k0) * abs(f_back) ** 2)
    resid = abs(sigma_abs + sigma_scat - sigma_ext) / max(abs(sigma_ext), 1e-300)

    res = PartialWaveResult(
        dim=3,
        k0=k0,
        R=R,
        size_parameter=x,
        l_vals=l_vals,
        weights=w,
        S_TE=s_te,
        S_TM=s_tm,
        A_TE=a_te,
        A_TM=a_tm,
        a_mie=(1.0 - s_tm) / 2.0,
        b_mie=(1.0 - s_te) / 2.0,
        sigma_abs=sigma_abs,
        sigma_scat=sigma_scat,
        sigma_ext=sigma_ext,
        sigma_back=sigma_back,
        back_amplitude=f_back,
        q_abs=float(sigma_abs / sigma_ext) if sigma_ext != 0.0 else float("nan"),
        abs_over_geom=float(sigma_abs / (math.pi * R * R)),
        ext_over_geom=float(sigma_ext / (math.pi * R * R)),
        back_over_geom=float(sigma_back / (math.pi * R * R)),
        optical_theorem_residual=float(resid),
        unitarity_excess=float(max(np.max(np.abs(s_te)), np.max(np.abs(s_tm))) - 1.0),
        te_tm_max_diff=float(np.max(np.abs(s_te - s_tm))),
        min_A=float(min(np.min(a_te), np.min(a_tm))),
    )
    if return_gradient:
        de_te, dm_te = _chain_material_grad(sw_te["dS_dk"], sw_te["dS_dp"], k_lay, eps, mu, False)
        de_tm, dm_tm = _chain_material_grad(sw_tm["dS_dk"], sw_tm["dS_dp"], k_lay, eps, mu, True)
        res["dS_TE_deps"] = de_te
        res["dS_TE_dmu"] = dm_te
        res["dS_TM_deps"] = de_tm
        res["dS_TM_dmu"] = dm_tm
    return res


# ---------------------------------------------------------------------------
# Independent closed-form references (single homogeneous scatterer)
# ---------------------------------------------------------------------------


def cylinder_s_matrix_closed_form(
    R: float, eps: complex, mu: complex = 1.0, k0: float = 2.0 * math.pi, m_max: int = 20,
    polarization: str = "TM",
) -> np.ndarray:
    """Textbook homogeneous-cylinder ``S_m`` from raw ``jv``/``hankel1``/``hankel2``."""
    pol = _norm_pol(polarization)
    n = complex(_refractive_index(np.array([eps]), np.array([mu]))[0])
    p = complex(mu) if pol == "TM" else complex(eps)
    m = np.arange(m_max + 1)
    x = k0 * R
    kin = k0 * n
    j_in = sps.jv(m, kin * R)
    dj_in = sps.jvp(m, kin * R)
    gamma = (kin / p) * dj_in / j_in / k0
    h1, h2 = sps.hankel1(m, x), sps.hankel2(m, x)
    dh1, dh2 = sps.h1vp(m, x), sps.h2vp(m, x)
    return -(dh1 - gamma * h1) / (dh2 - gamma * h2)


def mie_sphere_bohren_huffman(
    R: float, n_rel: complex, k0: float = 2.0 * math.pi, l_max: Optional[int] = None
) -> Dict[str, float]:
    """Independent Bohren-Huffman (``e^{-i w t}``) Mie cross-sections of a homogeneous
    non-magnetic sphere.  ``n_rel`` is given in *our* ``e^{+i w t}`` convention and
    conjugated internally (cross-sections are convention invariant)."""
    m_bh = np.conj(complex(n_rel))
    x = k0 * R
    if l_max is None:
        l_max = _default_order_max(x)
    ell = np.arange(1, l_max + 1)
    mx = m_bh * x

    def psi(z: Any) -> Any:
        return z * sps.spherical_jn(ell, z)

    def dpsi(z: Any) -> Any:
        return sps.spherical_jn(ell, z) + z * sps.spherical_jn(ell, z, derivative=True)

    xi = x * (sps.spherical_jn(ell, x) + 1j * sps.spherical_yn(ell, x))
    dxi = dpsi(x) + 1j * (sps.spherical_yn(ell, x) + x * sps.spherical_yn(ell, x, derivative=True))
    a = (m_bh * psi(mx) * dpsi(x) - psi(x) * dpsi(mx)) / (m_bh * psi(mx) * dxi - xi * dpsi(mx))
    b = (psi(mx) * dpsi(x) - m_bh * psi(x) * dpsi(mx)) / (psi(mx) * dxi - m_bh * xi * dpsi(mx))
    w = 2 * ell + 1
    q_ext = 2.0 / x**2 * np.sum(w * np.real(a + b))
    q_sca = 2.0 / x**2 * np.sum(w * (np.abs(a) ** 2 + np.abs(b) ** 2))
    q_back = abs(np.sum(w * (-1.0) ** ell * (a - b))) ** 2 / x**2
    geom = math.pi * R * R
    return {
        "sigma_ext": float(q_ext * geom),
        "sigma_scat": float(q_sca * geom),
        "sigma_abs": float((q_ext - q_sca) * geom),
        "sigma_back": float(q_back * geom),
        "a": a,
        "b": b,
    }


# ---------------------------------------------------------------------------
# 3. Effective potential & impedance-barrier analyser (Theorem 4)
# ---------------------------------------------------------------------------


def _eval_profile(fn_or_arr: Union[Callable[[np.ndarray], Any], ArrayLike], r: np.ndarray) -> np.ndarray:
    if callable(fn_or_arr):
        return np.asarray(fn_or_arr(r), dtype=complex) * np.ones_like(r, dtype=complex)
    arr = np.asarray(fn_or_arr, dtype=complex)
    return arr * np.ones_like(r, dtype=complex)


def compute_effective_potentials(
    r: ArrayLike,
    eps: Union[Callable[[np.ndarray], Any], ArrayLike],
    mu: Union[Callable[[np.ndarray], Any], ArrayLike] = 1.0,
    k0: float = 2.0 * math.pi,
    order: Union[int, float] = 0,
    dim: int = 2,
    polarization: str = "TM",
) -> PartialWaveResult:
    """Exact Liouville normal form of the radial wave equation (Theorem 4).

    In the optical coordinate ``s = int n dr`` (``d/ds = n^{-1} d/dr``) and with
    ``u = sqrt(Z_p / r^{(dim==2)}) phi`` the radial equation is *exactly*
    ``phi_ss + [k0^2 - U_total(s)] phi = 0`` where::

        U_total = U_cent + U_geo + U_cross - V_imp
        U_cent  = c_ang / (n r)^2,  c_ang = m^2 (2D) or l(l+1) (3D)
        U_geo   = -1/(4 n^2 r^2) - n_r/(2 n^3 r)        (2D only, 0 in 3D)
        U_cross = -Z_p,s / (2 n r Z_p)                  (2D only, 0 in 3D)
        V_imp   = 1/2 Z_p,ss/Z_p - 3/4 (Z_p,s/Z_p)^2   (impedance-mismatch potential)

    ``Z_p = Z = sqrt(mu/eps)`` for ``p = mu`` (2D TM, 3D TE) and ``Z_p = 1/Z`` for
    ``p = eps`` (2D TE, 3D TM).  ``Z == 1`` gives ``V_imp == U_cross == 0``.

    Also returns the naive radial potential ``V_eff_r = (c_ang - 1/4)/r^2 - k0^2 (n^2 - 1)``
    (2D; ``c_ang/r^2 - k0^2 (n^2-1)`` in 3D) relative to the vacuum energy ``k0^2``, split
    into ``V_centrifugal`` and the refractive-index well ``V_well = -k0^2 (n^2 - 1)``.
    Derivatives use second-order finite differences on the supplied ``r`` grid.
    """
    r_arr = np.asarray(r, dtype=float).ravel()
    if r_arr.size < 5 or np.any(np.diff(r_arr) <= 0.0) or np.any(r_arr <= 0.0):
        raise ValueError("r must be a strictly increasing positive grid with >= 5 points")
    eps_r = _eval_profile(eps, r_arr)
    mu_r = _eval_profile(mu, r_arr)
    n = _refractive_index(eps_r, mu_r)
    if np.allclose(eps_r, mu_r, rtol=1e-14, atol=1e-14):
        Z = np.ones_like(eps_r)
    else:
        Z = np.sqrt(mu_r / eps_r)
    pol = _norm_pol(polarization)
    if dim == 2:
        p_is_eps = pol == "TE"
        c_ang = float(order) ** 2
    elif dim == 3:
        p_is_eps = pol == "TM"
        c_ang = float(order) * (float(order) + 1.0)
    else:
        raise ValueError("dim must be 2 or 3")
    Zp = 1.0 / Z if p_is_eps else Z

    def d_s(f: np.ndarray) -> np.ndarray:
        return np.gradient(f, r_arr, edge_order=2) / n

    dr_n = r_arr[1:] - r_arr[:-1]
    s = np.concatenate([[0.0], np.cumsum(0.5 * (n[1:] + n[:-1]) * dr_n)])
    s = s - s[-1]  # s = 0 at the outer radius, s -> -inf toward a horizon

    if np.allclose(Zp, Zp[0], rtol=1e-13, atol=1e-13):
        lzs = np.zeros_like(Zp)
        lzss = np.zeros_like(Zp)
    else:
        lz = np.log(Zp)
        lzs = d_s(lz)  # Z_s / Z
        lzss = d_s(lzs)
    # Z_ss/Z = (log Z)_ss + (log Z)_s^2
    v_imp = 0.5 * (lzss + lzs**2) - 0.75 * lzs**2
    u_cent = c_ang / (n * r_arr) ** 2
    if dim == 2:
        n_r = np.gradient(n, r_arr, edge_order=2)
        u_geo = -1.0 / (4.0 * n**2 * r_arr**2) - n_r / (2.0 * n**3 * r_arr)
        u_cross = -lzs / (2.0 * n * r_arr)
        v_cent_r = (c_ang - 0.25) / r_arr**2
    else:
        u_geo = np.zeros_like(n)
        u_cross = np.zeros_like(n)
        v_cent_r = c_ang / r_arr**2
    u_total = u_cent + u_geo + u_cross - v_imp
    v_well = -(k0**2) * (n**2 - 1.0)
    return PartialWaveResult(
        r=r_arr,
        s=s,
        n=n,
        Z=Z,
        Z_p=Zp,
        k0=float(k0),
        order=order,
        dim=dim,
        polarization=pol,
        V_imp=v_imp,
        U_centrifugal=u_cent,
        U_geo=u_geo,
        U_cross=u_cross,
        U_total=u_total,
        local_radial_k2=k0**2 - u_total,
        V_centrifugal=v_cent_r,
        V_well=v_well,
        V_eff=v_cent_r + v_well,
        V_eff_r=v_cent_r + v_well,
        max_abs_V_imp=float(np.max(np.abs(v_imp))),
        born_reflection=born_impedance_reflection(s, v_imp, float(k0)),
    )


def born_impedance_reflection(s: ArrayLike, v_imp: ArrayLike, k0: float) -> complex:
    """First-order (Born/WKB) reflection amplitude of the impedance potential.

    ``r_B = (1/(2 i k0)) int V_imp(s) e^{-2 i k0 s} ds`` -- vanishes identically for
    ``Z == 1`` (Theorem 4).
    """
    s_arr = np.asarray(s, dtype=complex).ravel()
    v = np.asarray(v_imp, dtype=complex).ravel()
    integrand = v * np.exp(-2j * k0 * s_arr)
    return complex(np.trapezoid(integrand, s_arr) / (2j * k0))


# ---------------------------------------------------------------------------
# 4. Canonical black-hole radial profiles
# ---------------------------------------------------------------------------


def _layer_edges(r_inner: float, R: float, n_shell: int, spacing: str) -> np.ndarray:
    if spacing == "log":
        return np.geomspace(r_inner, R, n_shell + 1)
    return np.linspace(r_inner, R, n_shell + 1)


def _smoothstep(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * t * (10.0 - 15.0 * t + 6.0 * t * t)


def build_plebanski_horizon_layers(
    R: float,
    k0: float = 2.0 * math.pi,
    n_layers: int = 48,
    alpha: float = 1.0,
    r_core: Optional[float] = None,
    n_edge: float = 1.0,
    n_max: Optional[float] = None,
    loss_tangent: float = 0.35,
    loss_onset: float = 0.85,
    core_loss_tangent: Optional[float] = None,
    spacing: str = "log",
) -> PartialWaveResult:
    """Plebanski dual-matched horizon ``eps(r) = mu(r) = n(r) (1 - i tan_d(r))``.

    ``n(r) = n_edge (R/r)^alpha`` on ``r_core <= r <= R`` (capped at ``n_max``), a smoothly
    graded matched loss tangent ``tan_d(r) = loss_tangent * smoothstep((loss_onset R - r) /
    (loss_onset R - r_core))`` (zero near the rim, ``loss_tangent`` at the core) and a
    lossy core ``r < r_core`` with ``tan_d = core_loss_tangent``.  Because ``eps == mu``
    in every layer, ``Z == 1`` identically (lossy layers included): there is no
    impedance reflection anywhere (Theorem 4), and in 3D ``S_TE == S_TM`` so the
    backscatter vanishes identically (Theorem 3).

    Note ``eps = n - i sigma/omega`` with ``sigma = omega n tan_d``.
    """
    R = float(R)
    if r_core is None:
        r_core = 0.2 * R
    if core_loss_tangent is None:
        core_loss_tangent = loss_tangent
    n_shell = max(int(n_layers) - 1, 1)
    edges = _layer_edges(float(r_core), R, n_shell, spacing)
    r_mid = np.sqrt(edges[:-1] * edges[1:]) if spacing == "log" else 0.5 * (edges[:-1] + edges[1:])
    n_shell_vals = n_edge * (R / r_mid) ** alpha
    n_core = n_edge * (R / r_core) ** alpha
    if n_max is not None:
        n_shell_vals = np.minimum(n_shell_vals, n_max)
        n_core = min(n_core, n_max)
    onset = loss_onset * R
    tan_shell = loss_tangent * _smoothstep((onset - r_mid) / max(onset - r_core, 1e-12))
    n_all = np.concatenate([[n_core], n_shell_vals])
    tan_all = np.concatenate([[core_loss_tangent], tan_shell])
    eps = n_all * (1.0 - 1j * tan_all)
    r_edges = edges.copy()  # edges[0] = r_core is the core's outer radius
    return PartialWaveResult(
        name="plebanski_horizon",
        r_edges=r_edges,
        eps_layers=eps.astype(complex),
        mu_layers=eps.astype(complex).copy(),
        n_layers=n_all,
        loss_tangent=tan_all,
        sigma_layers=k0 * n_all * tan_all,
        impedance=np.sqrt(eps / eps),
        R=R,
        k0=float(k0),
        alpha=float(alpha),
        r_core=float(r_core),
    )


def log_horizon_proper_distance(R: float, r_h: float, delta: float, n_bg: float = 1.0) -> float:
    """Theorem 6: ``s = int_{r_h+delta}^{R} n_bg (R-r_h)/(r-r_h) dr = n_bg (R-r_h) ln((R-r_h)/delta)``."""
    return float(n_bg * (R - r_h) * math.log((R - r_h) / delta))


def optical_proper_distance(r_edges: ArrayLike, n_layers: ArrayLike, r_from: float = 0.0) -> float:
    """Layer-exact optical distance ``sum Re(n_j) * dr_j`` from ``r_from`` to ``R``."""
    r = np.asarray(r_edges, dtype=float).ravel()
    n = np.asarray(n_layers, dtype=complex).ravel()
    lo = np.concatenate([[0.0], r[:-1]])
    lo_c = np.maximum(lo, r_from)
    dr = np.clip(r - lo_c, 0.0, None)
    return float(np.sum(np.real(n) * dr))


def build_logarithmic_horizon_layers(
    R: float,
    k0: float = 2.0 * math.pi,
    r_h: Optional[float] = None,
    delta: Optional[float] = None,
    n_layers: int = 48,
    loss_tangent: float = 0.1,
    n_bg: float = 1.0,
    n_max: Optional[float] = None,
) -> PartialWaveResult:
    """Logarithmic time-dilation horizon ``eps = mu = n (1 - i tan_d)`` with
    ``n(r) = n_bg (R - r_h) / max(r - r_h, delta)`` (Theorem 6).

    Shell edges are geometric in ``r - r_h`` from ``delta`` to ``R - r_h`` (equal optical
    thickness per layer); the core ``r < r_h + delta`` holds the capped index
    ``n_bg (R - r_h)/delta`` with the same matched loss tangent.  The optical proper
    distance ``(R - r_h) ln((R - r_h)/delta)`` diverges as ``delta -> 0``.
    """
    R = float(R)
    if r_h is None:
        r_h = 0.25 * R
    if delta is None:
        delta = 0.02 * (R - r_h)
    n_shell = max(int(n_layers) - 1, 1)
    d_edges = np.geomspace(float(delta), R - r_h, n_shell + 1)
    edges = r_h + d_edges
    d_mid = np.sqrt(d_edges[:-1] * d_edges[1:])
    n_shell_vals = n_bg * (R - r_h) / d_mid
    n_core = n_bg * (R - r_h) / delta
    if n_max is not None:
        n_shell_vals = np.minimum(n_shell_vals, n_max)
        n_core = min(n_core, n_max)
    n_all = np.concatenate([[n_core], n_shell_vals])
    eps = n_all * (1.0 - 1j * loss_tangent)
    return PartialWaveResult(
        name="logarithmic_horizon",
        r_edges=edges,
        eps_layers=eps.astype(complex),
        mu_layers=eps.astype(complex).copy(),
        n_layers=n_all,
        loss_tangent=np.full(n_all.size, loss_tangent),
        sigma_layers=k0 * n_all * loss_tangent,
        impedance=np.ones(n_all.size, dtype=complex),
        R=R,
        k0=float(k0),
        r_h=float(r_h),
        delta=float(delta),
        proper_distance_exact=log_horizon_proper_distance(R, r_h, delta, n_bg=n_bg),
        proper_distance_layers=optical_proper_distance(edges, n_all, r_from=r_h + delta),
    )


def build_dielectric_nk_layers(
    R: float,
    k0: float = 2.0 * math.pi,
    n_layers: int = 48,
    r_core: Optional[float] = None,
    core_loss: float = 1.0,
    eps_max: Optional[float] = None,
    spacing: str = "linear",
) -> PartialWaveResult:
    """Baseline non-magnetic Narimanov-Kildishev hole: ``eps = (R/r)^2``, ``mu = 1``,
    lossy core ``eps_core = (R/r_core)^2 - i core_loss`` (``eps`` capped at ``eps_max``)."""
    R = float(R)
    if r_core is None:
        r_core = R / math.sqrt(12.0)
    n_shell = max(int(n_layers) - 1, 1)
    edges = _layer_edges(float(r_core), R, n_shell, spacing)
    r_mid = 0.5 * (edges[:-1] + edges[1:])
    eps_shell = (R / r_mid) ** 2
    eps_core_re = (R / r_core) ** 2
    if eps_max is not None:
        eps_shell = np.minimum(eps_shell, eps_max)
        eps_core_re = min(eps_core_re, eps_max)
    eps = np.concatenate([[eps_core_re - 1j * core_loss], eps_shell + 0j])
    return PartialWaveResult(
        name="dielectric_nk",
        r_edges=edges,
        eps_layers=eps.astype(complex),
        mu_layers=np.ones(eps.size, dtype=complex),
        n_layers=_refractive_index(eps, np.ones(eps.size, dtype=complex)),
        impedance=1.0 / np.sqrt(eps.astype(complex)),
        R=R,
        k0=float(k0),
        r_core=float(r_core),
    )


# ---------------------------------------------------------------------------
# 5. Fast multipolar S -> 0 inverse optimisers (exact adjoint gradients)
# ---------------------------------------------------------------------------


def _real_grad(conj_c: np.ndarray, d_complex: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Gradient of ``Re(...)`` products wrt ``(Re eps, Im eps)``: returns
    ``(2 Re(c dS), 2 Re(i c dS))`` summed over the order axis."""
    prod = conj_c[None, :] * d_complex
    return 2.0 * np.sum(prod.real, axis=1), -2.0 * np.sum(prod.imag, axis=1)


def _initial_guesses(
    r_mid: np.ndarray, R: float, eps_max: float, loss_max: float, n_starts: int, seed: int
) -> list:
    rng = np.random.default_rng(seed)
    n = r_mid.size
    guesses = []
    base_re = np.clip((R / r_mid) ** 2, 1.0, eps_max)
    base_im = -loss_max * _smoothstep((0.55 * R - r_mid) / (0.55 * R))
    guesses.append(np.concatenate([base_re, np.minimum(base_im, -1e-3 * loss_max)]))
    lin_re = np.clip(1.0 + (eps_max - 1.0) * (1.0 - r_mid / R) ** 1.5, 1.0, eps_max)
    lin_im = -0.5 * loss_max * (1.0 - r_mid / R) ** 2
    guesses.append(np.concatenate([lin_re, lin_im]))
    for _ in range(max(0, n_starts - 2)):
        re = np.clip(base_re * rng.uniform(0.6, 1.2, n), 1.0, eps_max)
        im = np.clip(base_im * rng.uniform(0.3, 1.5, n) - 0.05 * loss_max * rng.random(n), -loss_max, 0.0)
        guesses.append(np.concatenate([re, im]))
    return guesses[: max(1, n_starts)]


def optimize_multipolar_bh_2d(
    R: float,
    k0: float = 2.0 * math.pi,
    n_layers: int = 40,
    m_target: Optional[int] = None,
    eps_max: float = 12.25,
    loss_max: float = 3.0,
    polarization: str = "TM",
    back_weight: float = 0.0,
    maxiter: int = 400,
    n_starts: int = 3,
    seed: int = 0,
    x0: Optional[np.ndarray] = None,
) -> PartialWaveResult:
    """Non-magnetic (``mu == 1``) 2D multipolar black hole: minimise
    ``J = sum_{m<=M} w_m |S_m|^2 / sum w_m (+ back_weight * sigma_back/(2R))``
    over ``N`` equal-thickness passive layers (``1 <= Re eps <= eps_max``,
    ``-loss_max <= Im eps <= 0``) with L-BFGS-B and exact adjoint gradients
    (Theorem 7).  ``polarization`` may be ``'TM'``, ``'TE'`` or ``'both'``.
    """
    R = float(R)
    k0 = float(k0)
    n = int(n_layers)
    x_size = k0 * R
    if m_target is None:
        m_target = int(math.floor(x_size))
    m_max = max(_default_order_max(x_size), m_target + 2)
    r_edges = R * np.arange(1, n + 1) / n
    r_mid = r_edges - 0.5 * R / n
    pol_norm = _norm_pol(polarization)
    if pol_norm == "BOTH":
        pols = ["TM", "TE"]
    elif pol_norm in ("TM", "TE"):
        pols = [pol_norm]
    else:
        raise ValueError(f"polarization must be 'TM', 'TE', or 'both', got {polarization!r}")
    ones = np.ones(n, dtype=complex)
    w_all = np.where(np.arange(m_max + 1) == 0, 1.0, 2.0)
    sign = np.where(np.arange(m_max + 1) % 2 == 0, 1.0, -1.0)
    mask = np.arange(m_max + 1) <= m_target
    w_t = np.where(mask, w_all, 0.0)
    w_norm = float(np.sum(w_t)) * len(pols)

    def fobj(xv: np.ndarray) -> Tuple[float, np.ndarray]:
        eps = xv[:n] + 1j * xv[n:]
        total = 0.0
        g_re = np.zeros(n)
        g_im = np.zeros(n)
        for pol in pols:
            res = cylindrical_s_matrix_2d(
                r_edges, eps, ones, k0, m_max, pol, return_gradient=True, allow_gain=True
            )
            S = res["S_m"]
            dS = res["dS_deps"]
            total += float(np.sum(w_t * np.abs(S) ** 2)) / w_norm
            gr, gi = _real_grad(w_t * np.conj(S) / w_norm, dS)
            g_re += gr
            g_im += gi
            if back_weight > 0.0:
                f = np.sum(w_all * sign * (1.0 - S))
                scale = back_weight / (k0 * 2.0 * R * len(pols))
                total += scale * abs(f) ** 2
                df = -(w_all * sign)[None, :] * dS  # (N, M)
                dfs = np.sum(df, axis=1)
                g_re += scale * 2.0 * np.real(np.conj(f) * dfs)
                g_im += scale * 2.0 * np.real(np.conj(f) * 1j * dfs)
        return total, np.concatenate([g_re, g_im])

    bounds = [(1.0, eps_max)] * n + [(-loss_max, 0.0)] * n
    starts = [np.asarray(x0, dtype=float)] if x0 is not None else _initial_guesses(
        r_mid, R, eps_max, loss_max, n_starts, seed
    )
    best = None
    for xs in starts:
        opt = minimize(
            fobj, xs, jac=True, method="L-BFGS-B", bounds=bounds,
            options={"maxiter": int(maxiter), "ftol": 1e-15, "gtol": 1e-12, "maxcor": 30},
        )
        if best is None or opt.fun < best.fun:
            best = opt
    assert best is not None
    eps_opt = best.x[:n] + 1j * best.x[n:]
    finals = {
        pol: cylindrical_s_matrix_2d(r_edges, eps_opt, ones, k0, m_max, pol) for pol in ("TM", "TE")
    }
    main = finals[pols[0]]
    return PartialWaveResult(
        name="multipolar_nonmagnetic_2d",
        r_edges=r_edges,
        eps_layers=eps_opt,
        mu_layers=ones.copy(),
        R=R,
        k0=k0,
        m_target=int(m_target),
        objective=float(best.fun),
        n_iter=int(best.nit),
        converged=bool(best.success),
        m_vals=main["m_vals"],
        S_m=main["S_m"],
        A_m=main["A_m"],
        min_A_target=float(np.min(main["A_m"][: m_target + 1])),
        sigma_abs=main["sigma_abs"],
        sigma_scat=main["sigma_scat"],
        sigma_ext=main["sigma_ext"],
        q_abs=main["q_abs"],
        abs_over_geom=main["abs_over_geom"],
        sigma_back=main["sigma_back"],
        back_over_geom=main["back_over_geom"],
        optical_theorem_residual=main["optical_theorem_residual"],
        unitarity_excess=main["unitarity_excess"],
        result_TM=finals["TM"],
        result_TE=finals["TE"],
        polarization=pol_norm,
    )


def optimize_multipolar_bh_3d(
    R: float,
    k0: float = 2.0 * math.pi,
    n_layers: int = 40,
    l_target: Optional[int] = None,
    eps_max: float = 12.25,
    loss_max: float = 3.0,
    back_weight: float = 0.0,
    maxiter: int = 400,
    n_starts: int = 3,
    seed: int = 0,
    x0: Optional[np.ndarray] = None,
) -> PartialWaveResult:
    """Non-magnetic (``mu == 1``) 3D multipolar black hole: minimise
    ``J = sum_{l<=L} (2l+1)(|S_TE|^2 + |S_TM|^2) / (2 sum (2l+1))
    (+ back_weight * sigma_back/(pi R^2))`` -- BOTH polarisations simultaneously --
    with L-BFGS-B and exact adjoint gradients (Theorem 7)."""
    R = float(R)
    k0 = float(k0)
    n = int(n_layers)
    x_size = k0 * R
    if l_target is None:
        l_target = max(1, int(math.floor(x_size)))
    l_max = max(_default_order_max(x_size), l_target + 2)
    r_edges = R * np.arange(1, n + 1) / n
    r_mid = r_edges - 0.5 * R / n
    ones = np.ones(n, dtype=complex)
    l_vals = np.arange(1, l_max + 1)
    w_all = 2.0 * l_vals + 1.0
    sign = np.where(l_vals % 2 == 0, 1.0, -1.0)
    w_t = np.where(l_vals <= l_target, w_all, 0.0)
    w_norm = 2.0 * float(np.sum(w_t))
    back_scale = back_weight * (math.pi / (4.0 * k0 * k0)) / (math.pi * R * R)

    def fobj(xv: np.ndarray) -> Tuple[float, np.ndarray]:
        eps = xv[:n] + 1j * xv[n:]
        res = spherical_s_matrix_3d(r_edges, eps, ones, k0, l_max, return_gradient=True, allow_gain=True)
        s_te, s_tm = res["S_TE"], res["S_TM"]
        d_te, d_tm = res["dS_TE_deps"], res["dS_TM_deps"]
        total = float(np.sum(w_t * (np.abs(s_te) ** 2 + np.abs(s_tm) ** 2))) / w_norm
        gr1, gi1 = _real_grad(w_t * np.conj(s_te) / w_norm, d_te)
        gr2, gi2 = _real_grad(w_t * np.conj(s_tm) / w_norm, d_tm)
        g_re, g_im = gr1 + gr2, gi1 + gi2
        if back_weight > 0.0:
            f = np.sum(w_all * sign * (s_tm - s_te))
            total += back_scale * abs(f) ** 2
            dfs = np.sum((w_all * sign)[None, :] * (d_tm - d_te), axis=1)
            g_re += back_scale * 2.0 * np.real(np.conj(f) * dfs)
            g_im += back_scale * 2.0 * np.real(np.conj(f) * 1j * dfs)
        return total, np.concatenate([g_re, g_im])

    bounds = [(1.0, eps_max)] * n + [(-loss_max, 0.0)] * n
    starts = [np.asarray(x0, dtype=float)] if x0 is not None else _initial_guesses(
        r_mid, R, eps_max, loss_max, n_starts, seed
    )
    best = None
    for xs in starts:
        opt = minimize(
            fobj, xs, jac=True, method="L-BFGS-B", bounds=bounds,
            options={"maxiter": int(maxiter), "ftol": 1e-15, "gtol": 1e-12, "maxcor": 30},
        )
        if best is None or opt.fun < best.fun:
            best = opt
    assert best is not None
    eps_opt = best.x[:n] + 1j * best.x[n:]
    final = spherical_s_matrix_3d(r_edges, eps_opt, ones, k0, l_max)
    lt = int(l_target)
    return PartialWaveResult(
        name="multipolar_nonmagnetic_3d",
        r_edges=r_edges,
        eps_layers=eps_opt,
        mu_layers=ones.copy(),
        R=R,
        k0=k0,
        l_target=lt,
        objective=float(best.fun),
        n_iter=int(best.nit),
        converged=bool(best.success),
        l_vals=final["l_vals"],
        S_TE=final["S_TE"],
        S_TM=final["S_TM"],
        A_TE=final["A_TE"],
        A_TM=final["A_TM"],
        min_A_target=float(min(np.min(final["A_TE"][:lt]), np.min(final["A_TM"][:lt]))),
        sigma_abs=final["sigma_abs"],
        sigma_scat=final["sigma_scat"],
        sigma_ext=final["sigma_ext"],
        q_abs=final["q_abs"],
        abs_over_geom=final["abs_over_geom"],
        sigma_back=final["sigma_back"],
        back_over_geom=final["back_over_geom"],
        optical_theorem_residual=final["optical_theorem_residual"],
        unitarity_excess=final["unitarity_excess"],
        result=final,
    )


def fundamental_size_scaling(
    R_over_lambda: Sequence[float] = (0.8, 1.5, 2.5, 4.0),
    dim: int = 2,
    eps_max: float = 12.25,
    loss_max: float = 3.0,
    n_layers: int = 40,
    maxiter: int = 300,
    n_starts: int = 2,
    plebanski_kwargs: Optional[Dict[str, Any]] = None,
) -> PartialWaveResult:
    """``sigma_abs / geometric`` vs ``R/lambda0`` for Plebanski (``eps = mu``),
    multipolar non-magnetic (``mu = 1``, optimised) and baseline dielectric NK."""
    lam = 1.0
    k0 = 2.0 * math.pi / lam
    pk = dict(plebanski_kwargs or {})
    rows = []
    for rl in R_over_lambda:
        R = float(rl) * lam
        pleb = build_plebanski_horizon_layers(R, k0, n_layers=n_layers, **pk)
        nk = build_dielectric_nk_layers(R, k0, n_layers=n_layers, eps_max=eps_max)
        if dim == 2:
            rp = cylindrical_s_matrix_2d(pleb.r_edges, pleb.eps_layers, pleb.mu_layers, k0)
            rn = cylindrical_s_matrix_2d(nk.r_edges, nk.eps_layers, nk.mu_layers, k0)
            mp = optimize_multipolar_bh_2d(
                R, k0, n_layers, eps_max=eps_max, loss_max=loss_max, maxiter=maxiter, n_starts=n_starts
            )
            row = {
                "R_over_lambda": float(rl),
                "plebanski": rp["abs_over_geom"],
                "multipolar_nonmag": mp["abs_over_geom"],
                "baseline_nk": rn["abs_over_geom"],
                "plebanski_back": rp["sigma_back"] / (2.0 * R),
                "multipolar_back": mp["sigma_back"] / (2.0 * R),
                "baseline_back": rn["sigma_back"] / (2.0 * R),
            }
        else:
            rp = spherical_s_matrix_3d(pleb.r_edges, pleb.eps_layers, pleb.mu_layers, k0)
            rn = spherical_s_matrix_3d(nk.r_edges, nk.eps_layers, nk.mu_layers, k0)
            mp = optimize_multipolar_bh_3d(
                R, k0, n_layers, eps_max=eps_max, loss_max=loss_max, maxiter=maxiter, n_starts=n_starts
            )
            row = {
                "R_over_lambda": float(rl),
                "plebanski": rp["abs_over_geom"],
                "multipolar_nonmag": mp["abs_over_geom"],
                "baseline_nk": rn["abs_over_geom"],
                "plebanski_back": rp["back_over_geom"],
                "multipolar_back": mp["back_over_geom"],
                "baseline_back": rn["back_over_geom"],
            }
        rows.append(row)
    keys = list(rows[0].keys())
    return PartialWaveResult(
        dim=dim, rows=rows, **{k: np.array([row[k] for row in rows]) for k in keys}
    )


# ---------------------------------------------------------------------------
# Theorem self-test suite
# ---------------------------------------------------------------------------


def run_theorem_suite(verbose: bool = True) -> Dict[str, Any]:
    """Run quick numerical checks of Theorems 1-7; returns a dict of residuals."""
    out: Dict[str, Any] = {}
    k0 = 2.0 * math.pi
    rng = np.random.default_rng(7)
    # random passive magneto-dielectric stack
    r_edges = np.sort(rng.uniform(0.05, 1.3, 9))
    eps = rng.uniform(1.0, 9.0, 9) - 1j * rng.uniform(0.0, 2.0, 9)
    mu = rng.uniform(0.5, 3.0, 9) - 1j * rng.uniform(0.0, 1.0, 9)
    worst_ot = 0.0
    worst_unit = -1.0
    for pol in ("TM", "TE"):
        res = cylindrical_s_matrix_2d(r_edges, eps, mu, k0, 60, pol)
        worst_ot = max(worst_ot, res["optical_theorem_residual"])
        worst_unit = max(worst_unit, res["unitarity_excess"])
        # Theorem 1: Wronskian A vs 1-|S|^2
        out[f"T1_wronskian_vs_direct_{pol}"] = float(
            np.max(np.abs(res["A_m"] - (1.0 - np.abs(res["S_m"]) ** 2)))
        )
    r3 = spherical_s_matrix_3d(r_edges, eps, mu, k0, 60)
    worst_ot = max(worst_ot, r3["optical_theorem_residual"])
    worst_unit = max(worst_unit, r3["unitarity_excess"])
    out["T1_max_unitarity_excess"] = worst_unit
    out["T2_max_optical_theorem_residual"] = worst_ot
    # lossless => |S| == 1
    rl = cylindrical_s_matrix_2d(r_edges, eps.real, mu.real, k0, 60, "TM")
    out["T1_lossless_max_abs_1_minus_absS"] = float(np.max(np.abs(np.abs(rl["S_m"]) - 1.0)))
    # Theorem 3: eps == mu => S_TE == S_TM, sigma_back == 0
    r_dual = spherical_s_matrix_3d(r_edges, eps, eps, k0, 40)
    out["T3_dual_te_tm_diff"] = r_dual["te_tm_max_diff"]
    out["T3_dual_sigma_back"] = r_dual["sigma_back"]
    # closed-form cross-checks
    s_cf = cylinder_s_matrix_closed_form(0.7, 4.0 - 0.7j, 1.3 - 0.2j, k0, 15, "TE")
    s_us = cylindrical_s_matrix_2d([0.7], [4.0 - 0.7j], [1.3 - 0.2j], k0, 15, "TE")["S_m"]
    out["closed_form_cylinder_max_diff"] = float(np.max(np.abs(s_cf - s_us)))
    mie = mie_sphere_bohren_huffman(0.8, 2.0 - 0.3j, k0)
    rs = spherical_s_matrix_3d([0.8], [(2.0 - 0.3j) ** 2], None, k0)
    out["mie_rel_diff"] = float(
        max(
            abs(rs[k] - mie[k]) / abs(mie[k])
            for k in ("sigma_ext", "sigma_scat", "sigma_abs", "sigma_back")
        )
    )
    # Theorem 7: gradient vs finite difference
    res_g = spherical_s_matrix_3d(r_edges, eps, mu, k0, 12, return_gradient=True)
    h = 1e-6
    eps_p = eps.copy()
    eps_p[4] += h
    eps_m = eps.copy()
    eps_m[4] -= h
    fd = (
        spherical_s_matrix_3d(r_edges, eps_p, mu, k0, 12)["S_TM"]
        - spherical_s_matrix_3d(r_edges, eps_m, mu, k0, 12)["S_TM"]
    ) / (2 * h)
    out["T7_grad_rel_err"] = float(np.max(np.abs(fd - res_g["dS_TM_deps"][4])) / np.max(np.abs(fd)))
    if verbose:
        for k, v in out.items():
            print(f"{k}: {v}")
    return out
