"""3D Vector Stiffness-ADE FDTD harness for spinning Kerr-analogue spheres.

Provides:
  - ``KerrSphere3D``: shared concentric layered spinning sphere specification matching
    ``src/exotic/kerr_floquet_3d.py`` (``c = eps0 = mu0 = 1``, ``mu == 1``, ``e^{+i*omega*t}``,
    ``polar_profile in {"uniform", "sin2_theta", "equatorial_belt"}``).
  - ``rasterize_kerr_sphere_3d``: exact staggered-Yee edge rasterizer on tight active bbox.
  - ``vsh_angular_basis``, ``riccati_radial``, ``multipole_fields_3d``: singularity-free
    orthonormal vector spherical harmonics ``(X_{lm}, Z_{lm} = r_hat x X_{lm})`` and exact
    free-space 3D TE/TM multipole fields (co-rotating convention ``e^{+i(omega*t - m*phi)}``).
  - ``SphericalMultipoleTFSF3D`` & ``SphericalVortexPulseTFSF3D``: exact spherical-surface
    3D Yee Huygens TF/SF launchers for CW multipoles and finite-duration OAM vortex pulses.
  - ``SphereVSHMonitor3D``: Gauss-Legendre x uniform-azimuth spherical shell VSH projector
    and multi-frequency Floquet S-matrix / TE<->TM depolarization extractor.
  - ``run_multipole_scattering_3d``, ``run_vortex_pulse_3d``, ``run_zero_input_stability_3d``:
    high-level 3D FDTD runners with exact float64 closed-box energy & pump-work verification.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.special import gammaln, hankel1, hankel2, jv

from src.exotic.kerr_floquet_2d import compute_lorentz_ade_params
from src.fdtd3d.cpml import CPMLParams3D
from src.fdtd3d.grid import YeeGrid3D
from src.fdtd3d.solver import FDTD3DSolver
from src.fdtd3d.stiffness_ade import BBox3D, EnergyBox3D, StiffnessADE3D


_VALID_POLAR_PROFILES = ("uniform", "sin2_theta", "equatorial_belt")


# ---------------------------------------------------------------------------
# Shared 3D Spinning Sphere Specification
# ---------------------------------------------------------------------------


@dataclass
class KerrSphere3D:
    """Concentric layered 3D Hamiltonian stiffness-modulated spinning Kerr-analogue sphere."""

    r_edges: np.ndarray
    eps0_layers: np.ndarray
    sigma_layers: Optional[np.ndarray] = None
    dwres2_over_wres02_layers: Optional[np.ndarray] = None
    deps_layers: Optional[np.ndarray] = None
    d_omega_res_sq_layers: Optional[np.ndarray] = None
    omega_res_over_omega0: float = 3.5
    lorentz_gamma_ratio: float = 0.02
    Omega_over_omega0: float = 1.80
    omega0: float = 2.0 * math.pi
    p: int = 2
    polar_profile: str = "uniform"

    def __post_init__(self) -> None:
        self.r_edges = np.atleast_1d(np.asarray(self.r_edges, dtype=np.float64)).ravel()
        n = int(self.r_edges.size)
        if n < 1 or np.any(self.r_edges <= 0.0) or (n > 1 and np.any(np.diff(self.r_edges) <= 0.0)):
            raise ValueError("r_edges must be strictly positive and strictly increasing")

        self.eps0_layers = np.atleast_1d(np.asarray(self.eps0_layers, dtype=np.float64)).ravel()
        if self.eps0_layers.size == 1 and n > 1:
            self.eps0_layers = np.full(n, self.eps0_layers[0], dtype=np.float64)
        if self.eps0_layers.size != n:
            raise ValueError(f"eps0_layers length ({self.eps0_layers.size}) must match r_edges ({n})")
        if np.any(self.eps0_layers < 1.0 - 1e-12):
            raise ValueError(f"eps0_layers must be >= 1.0, got min={float(np.min(self.eps0_layers))}")

        if self.sigma_layers is None:
            self.sigma_layers = np.zeros(n, dtype=np.float64)
        else:
            self.sigma_layers = np.atleast_1d(np.asarray(self.sigma_layers, dtype=np.float64)).ravel()
            if self.sigma_layers.size == 1 and n > 1:
                self.sigma_layers = np.full(n, self.sigma_layers[0], dtype=np.float64)
            if self.sigma_layers.size != n:
                raise ValueError(f"sigma_layers length ({self.sigma_layers.size}) must match r_edges ({n})")
        if np.any(self.sigma_layers < 0.0):
            raise ValueError(f"sigma_layers must be >= 0, got min={float(np.min(self.sigma_layers))}")

        self.omega0 = float(self.omega0)
        self.omega_res_over_omega0 = float(self.omega_res_over_omega0)
        self.lorentz_gamma_ratio = float(self.lorentz_gamma_ratio)
        self.Omega_over_omega0 = float(self.Omega_over_omega0)
        self.p = int(self.p)
        prof = str(self.polar_profile).strip().lower()
        if prof not in _VALID_POLAR_PROFILES:
            raise ValueError(f"polar_profile must be one of {_VALID_POLAR_PROFILES}, got {self.polar_profile!r}")
        self.polar_profile = prof

        if self.omega0 <= 0.0:
            raise ValueError(f"omega0 must be > 0, got {self.omega0}")
        if self.omega_res_over_omega0 <= 1.05:
            raise ValueError(f"omega_res_over_omega0 must be > 1.05, got {self.omega_res_over_omega0}")
        if self.lorentz_gamma_ratio < 0.0:
            raise ValueError(f"lorentz_gamma_ratio must be >= 0, got {self.lorentz_gamma_ratio}")

        wr2 = self.omega_res_sq
        if self.d_omega_res_sq_layers is not None:
            dw2 = np.atleast_1d(np.asarray(self.d_omega_res_sq_layers, dtype=np.float64)).ravel()
            if dw2.size == 1 and n > 1:
                dw2 = np.full(n, dw2[0], dtype=np.float64)
            if dw2.size != n:
                raise ValueError(f"d_omega_res_sq_layers length ({dw2.size}) must match r_edges ({n})")
            self.d_omega_res_sq_layers = dw2
            self.dwres2_over_wres02_layers = dw2 / wr2
            self.deps_layers = np.zeros(n, dtype=np.float64) if self.deps_layers is None else np.atleast_1d(np.asarray(self.deps_layers, dtype=np.float64)).ravel()
        elif self.dwres2_over_wres02_layers is not None:
            rat = np.atleast_1d(np.asarray(self.dwres2_over_wres02_layers, dtype=np.float64)).ravel()
            if rat.size == 1 and n > 1:
                rat = np.full(n, rat[0], dtype=np.float64)
            if rat.size != n:
                raise ValueError(f"dwres2_over_wres02_layers length ({rat.size}) must match r_edges ({n})")
            self.dwres2_over_wres02_layers = rat
            self.d_omega_res_sq_layers = rat * wr2
            self.deps_layers = np.zeros(n, dtype=np.float64) if self.deps_layers is None else np.atleast_1d(np.asarray(self.deps_layers, dtype=np.float64)).ravel()
        elif self.deps_layers is not None:
            deps = np.atleast_1d(np.asarray(self.deps_layers, dtype=np.float64)).ravel()
            if deps.size == 1 and n > 1:
                deps = np.full(n, deps[0], dtype=np.float64)
            if deps.size != n:
                raise ValueError(f"deps_layers length ({deps.size}) must match r_edges ({n})")
            self.deps_layers = deps
            ade = compute_lorentz_ade_params(
                self.eps0_layers,
                deps,
                self.sigma_layers,
                omega0=self.omega0,
                lorentz_omega_res=self.omega_res,
                lorentz_gamma_ratio=self.lorentz_gamma_ratio,
                modulation_model="stiffness",
            )
            self.d_omega_res_sq_layers = np.asarray(ade["dwres2"], dtype=np.float64).copy()
            self.dwres2_over_wres02_layers = self.d_omega_res_sq_layers / wr2
        else:
            self.deps_layers = np.zeros(n, dtype=np.float64)
            self.d_omega_res_sq_layers = np.zeros(n, dtype=np.float64)
            self.dwres2_over_wres02_layers = np.zeros(n, dtype=np.float64)

        if float(np.max(np.abs(self.dwres2_over_wres02_layers))) >= 1.0 - 1e-12:
            raise ValueError(
                f"Restoring stiffness must stay strictly positive: max |dwres2|/wres0^2 = "
                f"{float(np.max(np.abs(self.dwres2_over_wres02_layers))):.6f}"
            )

    @property
    def R(self) -> float:
        return float(self.r_edges[-1])

    @property
    def Omega(self) -> float:
        return float(self.Omega_over_omega0 * self.omega0)

    @property
    def omega_res(self) -> float:
        return float(self.omega_res_over_omega0 * self.omega0)

    @property
    def omega_res_sq(self) -> float:
        wr = self.omega_res
        return float(wr * wr)

    @property
    def gamma_L(self) -> float:
        return float(self.lorentz_gamma_ratio * self.omega_res)

    def ade_params(self) -> Dict[str, Any]:
        """Return exact Hamiltonian stiffness-ADE layer parameters matching ``compute_lorentz_ade_params``."""
        return compute_lorentz_ade_params(
            self.eps0_layers,
            self.deps_layers,
            self.sigma_layers,
            omega0=self.omega0,
            lorentz_omega_res=self.omega_res,
            lorentz_gamma_ratio=self.lorentz_gamma_ratio,
            modulation_model="stiffness",
            d_omega_res_sq_layers=self.d_omega_res_sq_layers,
        )

    def with_pump_scale(self, pump_scale: float) -> "KerrSphere3D":
        return KerrSphere3D(
            r_edges=self.r_edges.copy(),
            eps0_layers=self.eps0_layers.copy(),
            sigma_layers=self.sigma_layers.copy(),
            dwres2_over_wres02_layers=self.dwres2_over_wres02_layers * float(pump_scale),
            omega_res_over_omega0=self.omega_res_over_omega0,
            lorentz_gamma_ratio=self.lorentz_gamma_ratio,
            Omega_over_omega0=self.Omega_over_omega0,
            omega0=self.omega0,
            p=self.p,
            polar_profile=self.polar_profile,
        )

    def to_npz(self, path: Union[str, Path], extra_meta: Optional[Mapping[str, Any]] = None) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "r_edges": self.r_edges,
            "eps0_layers": self.eps0_layers,
            "sigma_layers": self.sigma_layers,
            "dwres2_over_wres02_layers": self.dwres2_over_wres02_layers,
            "d_omega_res_sq_layers": self.d_omega_res_sq_layers,
            "deps_layers": self.deps_layers,
            "omega_res_over_omega0": np.float64(self.omega_res_over_omega0),
            "lorentz_gamma_ratio": np.float64(self.lorentz_gamma_ratio),
            "Omega_over_omega0": np.float64(self.Omega_over_omega0),
            "omega0": np.float64(self.omega0),
            "p": np.int64(self.p),
            "polar_profile": np.asarray(self.polar_profile),
        }
        if extra_meta:
            for k, v in extra_meta.items():
                payload[k] = np.asarray(v)
        np.savez(out, **payload)
        return out

    @classmethod
    def from_npz(cls, path: Union[str, Path]) -> "KerrSphere3D":
        data = np.load(Path(path), allow_pickle=False)
        prof = str(data["polar_profile"].item()) if "polar_profile" in data else "uniform"
        return cls(
            r_edges=data["r_edges"],
            eps0_layers=data["eps0_layers"],
            sigma_layers=data["sigma_layers"] if "sigma_layers" in data else None,
            dwres2_over_wres02_layers=data["dwres2_over_wres02_layers"] if "dwres2_over_wres02_layers" in data else None,
            d_omega_res_sq_layers=data["d_omega_res_sq_layers"] if "d_omega_res_sq_layers" in data else None,
            deps_layers=data["deps_layers"] if "deps_layers" in data else None,
            omega_res_over_omega0=float(data["omega_res_over_omega0"]) if "omega_res_over_omega0" in data else 3.5,
            lorentz_gamma_ratio=float(data["lorentz_gamma_ratio"]) if "lorentz_gamma_ratio" in data else 0.02,
            Omega_over_omega0=float(data["Omega_over_omega0"]) if "Omega_over_omega0" in data else 1.80,
            omega0=float(data["omega0"]) if "omega0" in data else 2.0 * math.pi,
            p=int(data["p"]) if "p" in data else 2,
            polar_profile=prof,
        )


# ---------------------------------------------------------------------------
# Staggered-Yee 3D Sphere Rasterizer
# ---------------------------------------------------------------------------


def _eval_polar_profile(rho2: np.ndarray, r2: np.ndarray, profile: str) -> np.ndarray:
    if profile == "uniform":
        return np.ones_like(r2)
    sin2 = np.where(r2 > 1e-24, rho2 / np.maximum(r2, 1e-24), 0.0)
    if profile == "sin2_theta":
        return sin2
    if profile == "equatorial_belt":
        return sin2 * sin2
    raise ValueError(f"Unsupported polar_profile {profile!r}")


def rasterize_kerr_sphere_3d(
    grid: YeeGrid3D,
    center: Tuple[float, float, float],
    sphere: KerrSphere3D,
    *,
    supersample: int = 2,
    pad_cells: int = 2,
) -> Dict[str, Any]:
    """Rasterize ``KerrSphere3D`` onto exact staggered 3D Yee edges inside a tight active bbox.

    Returns dict with ``bbox``, ``wp2_0_xyz``, ``dwres2_cos_xyz``, ``dwres2_sin_xyz``,
    ``sigma_rem_xyz`` (full-grid 3-tuple for ``FDTD3DSolver(sigma_e_xyz=...)``), and ``ade_params``.
    """
    xc, yc, zc = (float(c) for c in center)
    R = sphere.R
    px0, px1, py0, py1, pz0, pz1 = grid.npml_tuple

    x0 = max(px0, int(math.floor((xc - R) / grid.dx)) - int(pad_cells))
    x1 = min(grid.nx - px1, int(math.ceil((xc + R) / grid.dx)) + int(pad_cells) + 1)
    y0 = max(py0, int(math.floor((yc - R) / grid.dy)) - int(pad_cells))
    y1 = min(grid.ny - py1, int(math.ceil((yc + R) / grid.dy)) + int(pad_cells) + 1)
    z0 = max(pz0, int(math.floor((zc - R) / grid.dz)) - int(pad_cells))
    z1 = min(grid.nz - pz1, int(math.ceil((zc + R) / grid.dz)) + int(pad_cells) + 1)
    bbox: BBox3D = (x0, x1, y0, y1, z0, z1)
    bsh = (x1 - x0, y1 - y0, z1 - z0)

    ade = sphere.ade_params()
    wp2_lay = np.asarray(ade["wp2_0"], dtype=np.float64)
    dw2_lay = np.asarray(ade["dwres2"], dtype=np.float64)
    sig_lay = np.asarray(ade["sigma_rem"], dtype=np.float64)
    n_lay = len(sphere.r_edges)

    wp2_ext = np.append(wp2_lay, 0.0)
    dw2_ext = np.append(dw2_lay, 0.0)
    sig_ext = np.append(sig_lay, 0.0)

    ss = max(1, int(supersample))
    offs = (np.arange(ss, dtype=np.float64) + 0.5) / float(ss) - 0.5
    inv_n = 1.0 / float(ss ** 3)
    p = int(sphere.p)
    prof = sphere.polar_profile
    r_edges = sphere.r_edges

    # Exact staggered Yee edge base coordinates inside bbox
    coords_per_comp = (
        (grid.x_half[x0:x1] - xc, grid.y_int[y0:y1] - yc, grid.z_int[z0:z1] - zc),  # Ex
        (grid.x_int[x0:x1] - xc, grid.y_half[y0:y1] - yc, grid.z_int[z0:z1] - zc),  # Ey
        (grid.x_int[x0:x1] - xc, grid.y_int[y0:y1] - yc, grid.z_half[z0:z1] - zc),  # Ez
    )

    wp2_xyz: List[np.ndarray] = []
    dwc_xyz: List[np.ndarray] = []
    dws_xyz: List[np.ndarray] = []
    sig_full_xyz: List[np.ndarray] = []
    has_sig = bool(np.any(sig_lay > 0.0))

    for cx0, cy0, cz0 in coords_per_comp:
        wp_acc = np.zeros(bsh, dtype=np.float64)
        sg_acc = np.zeros(bsh, dtype=np.float64)
        wc_acc = np.zeros(bsh, dtype=np.float64)
        ws_acc = np.zeros(bsh, dtype=np.float64)

        for ox in offs:
            xs = (cx0 + ox * grid.dx)[:, None, None]
            xs2 = xs * xs
            for oy in offs:
                ys = (cy0 + oy * grid.dy)[None, :, None]
                rho2 = xs2 + ys * ys
                for oz in offs:
                    zs = (cz0 + oz * grid.dz)[None, None, :]
                    r2 = rho2 + zs * zs
                    r_sub = np.sqrt(r2)
                    idx = np.minimum(np.searchsorted(r_edges, r_sub, side="left"), n_lay)

                    wp_s = wp2_ext[idx]
                    wp_acc += wp_s
                    if has_sig:
                        sg_acc += sig_ext[idx]

                    dw_s = dw2_ext[idx]
                    if np.any(dw_s != 0.0):
                        g_th = _eval_polar_profile(rho2, r2, prof)
                        phi = np.arctan2(ys, xs)
                        pp = float(p) * phi
                        w_dw = wp_s * dw_s * g_th
                        wc_acc += w_dw * np.cos(pp)
                        ws_acc += w_dw * np.sin(pp)

        nz = wp_acc > 1e-12
        dwc = np.zeros(bsh, dtype=np.float64)
        dws = np.zeros(bsh, dtype=np.float64)
        if np.any(nz):
            dwc[nz] = wc_acc[nz] / wp_acc[nz]
            dws[nz] = ws_acc[nz] / wp_acc[nz]
        wp_acc *= inv_n
        sg_acc *= inv_n

        wp2_xyz.append(wp_acc)
        dwc_xyz.append(dwc)
        dws_xyz.append(dws)
        if has_sig:
            s_full = np.zeros(grid.shape, dtype=np.float64)
            s_full[x0:x1, y0:y1, z0:z1] = sg_acc
            sig_full_xyz.append(s_full)

    return {
        "bbox": bbox,
        "wp2_0_xyz": tuple(wp2_xyz),
        "dwres2_cos_xyz": tuple(dwc_xyz),
        "dwres2_sin_xyz": tuple(dws_xyz),
        "sigma_rem_xyz": tuple(sig_full_xyz) if has_sig else None,
        "ade_params": ade,
    }


# ---------------------------------------------------------------------------
# Singularity-Free Orthonormal Vector Spherical Harmonics & 3D Multipole Fields
# ---------------------------------------------------------------------------


def _legendre_p_pi_tau(l: int, k: int, u: np.ndarray, sin_th: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return unnormalized Ferrers ``(P_l^k(u), pi_l^k(u) = P_l^k(u)/sin_th, tau_l^k(u) = dP_l^k/dtheta)``.

    Uses exact singularity-free recurrences with zero division by ``sin(theta)`` (regular at poles ``u = +-1``).
    Here ``k = |m| >= 0`` and ``l >= max(1, k)``.
    """
    u_a = np.asarray(u, dtype=np.float64)
    s_a = np.asarray(sin_th, dtype=np.float64)
    if k == 0:
        # P_0^0 = 1, P_1^0 = u; tau_l^0 = -sin(theta) * dP_l/du = -P_l^1 = -sin_th * pi_l^1
        p_prev2 = np.ones_like(u_a)
        p_prev1 = u_a.copy()
        for n in range(2, l + 1):
            p_cur = ((2 * n - 1) * u_a * p_prev1 - (n - 1) * p_prev2) / float(n)
            p_prev2, p_prev1 = p_prev1, p_cur
        p_l0 = p_prev1 if l >= 1 else p_prev2
        # Compute pi_l^1 = P_l^1 / sin(theta) = dP_l/du
        pi1_prev2 = np.zeros_like(u_a)
        pi1_prev1 = np.ones_like(u_a)
        for n in range(2, l + 1):
            pi1_cur = ((2 * n - 1) * u_a * pi1_prev1 - float(n) * pi1_prev2) / float(n - 1)
            pi1_prev2, pi1_prev1 = pi1_prev1, pi1_cur
        tau_l0 = -s_a * pi1_prev1
        return p_l0, np.zeros_like(u_a), tau_l0

    # k >= 1: pi_k^k(u) = (2k-1)!! * sin_th^(k-1)
    dfact = 1.0
    for j in range(1, 2 * k, 2):
        dfact *= float(j)
    pi_prev2 = np.zeros_like(u_a)
    pi_prev1 = dfact * (s_a ** (k - 1)) if k > 1 else np.full_like(u_a, dfact)
    for n in range(k + 1, l + 1):
        pi_cur = ((2 * n - 1) * u_a * pi_prev1 - float(n + k - 1) * pi_prev2) / float(n - k)
        pi_prev2, pi_prev1 = pi_prev1, pi_cur
    pi_lk = pi_prev1
    p_lk = s_a * pi_lk
    # Exact identity: d(P_l^k(cos theta))/dtheta = l * cos(theta) * pi_l^k - (l + k) * pi_{l-1}^k
    tau_lk = float(l) * u_a * pi_lk - float(l + k) * pi_prev2
    return p_lk, pi_lk, tau_lk


def vsh_angular_basis(
    l: int,
    m: int,
    cos_theta: np.ndarray,
    sin_theta: np.ndarray,
    phi: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Orthonormal co-rotating VSH ``(Y_lm, X_theta, X_phi, Z_theta, Z_phi)`` with ``e^{-i m phi}``.

    Satisfies:
      - ``int |Y_lm|^2 dOmega = 1``
      - ``X_{lm} = (r x grad Y_lm) / sqrt(l(l+1))``, ``Z_{lm} = r_hat x X_{lm}``
      - ``X_{lm}^* = X_{l, -m}``, ``Z_{lm}^* = Z_{l, -m}``
      - ``int (X_{lm} x Z_{lm}^*) . r_hat dOmega = 1``.
    """
    l_i = int(l)
    m_i = int(m)
    k = abs(m_i)
    if l_i < 1 or k > l_i:
        raise ValueError(f"Invalid (l, m)=({l}, {m}); require l >= 1 and |m| <= l")

    log_norm = 0.5 * (
        math.log((2 * l_i + 1) / (4.0 * math.pi)) + gammaln(l_i - k + 1) - gammaln(l_i + k + 1)
    )
    c_lm = math.exp(log_norm)
    inv_sqrt_ll = 1.0 / math.sqrt(float(l_i * (l_i + 1)))

    p_lk, pi_lk, tau_lk = _legendre_p_pi_tau(l_i, k, cos_theta, sin_theta)
    phase = np.exp(-1j * float(m_i) * np.asarray(phi, dtype=np.float64))

    y_lm = (c_lm * p_lk) * phase
    # X_theta = +(i m / sin_theta) Y_lm / sqrt(l(l+1)) = (i m c_lm / sqrt(l(l+1))) * pi_lk * exp(-i m phi)
    x_th = (1j * float(m_i) * c_lm * inv_sqrt_ll) * pi_lk * phase
    # X_phi = (dY_lm / dtheta) / sqrt(l(l+1))
    x_ph = (c_lm * inv_sqrt_ll) * tau_lk * phase
    # Z = r_hat x X = -X_phi theta_hat + X_theta phi_hat
    z_th = -x_ph
    z_ph = x_th
    return y_lm, x_th, x_ph, z_th, z_ph


def riccati_radial(l: int, x: np.ndarray, kind: str = "psi") -> Tuple[np.ndarray, np.ndarray]:
    """Exact Riccati-Bessel/Hankel ``(f_l(x), f_l'(x))`` for ``kind in {"psi", "xi1", "xi2"}``.

    ``psi_l(x) = x j_l(x)``, ``xi_l^{(1)}(x) = x h_l^{(1)}(x)``, ``xi_l^{(2)}(x) = x h_l^{(2)}(x)``.
    """
    l_i = int(l)
    xa = np.asarray(x, dtype=np.float64)
    k_norm = str(kind).strip().lower()
    if k_norm == "psi":
        fn = jv
        x_safe = np.maximum(xa, 1e-12)
        pref = np.sqrt(0.5 * math.pi * x_safe)
        f0 = pref * fn(l_i + 0.5, x_safe)
        fm1 = pref * fn(l_i - 0.5, x_safe)
        fp = fm1 - (float(l_i) / x_safe) * f0
        tiny = xa < 1e-10
        if np.any(tiny):
            # psi_l(x) ~ x^{l+1} / (2l+1)!!
            df = 1.0
            for j in range(1, 2 * l_i + 2, 2):
                df *= float(j)
            xt = xa[tiny]
            f0 = np.where(tiny, (xa ** (l_i + 1)) / df, f0)
            fp = np.where(tiny, (float(l_i + 1) * (xa ** l_i)) / df, fp)
        return f0.astype(np.complex128), fp.astype(np.complex128)
    if k_norm == "xi1":
        fn = hankel1
    elif k_norm == "xi2":
        fn = hankel2
    else:
        raise ValueError(f"Unsupported Riccati kind {kind!r}; expected 'psi', 'xi1', or 'xi2'")

    x_safe = np.maximum(xa, 1e-12)
    pref = np.sqrt(0.5 * math.pi * x_safe)
    f0 = pref * fn(l_i + 0.5, x_safe)
    fm1 = pref * fn(l_i - 0.5, x_safe)
    fp = fm1 - (float(l_i) / x_safe) * f0
    return f0.astype(np.complex128), fp.astype(np.complex128)


def multipole_fields_3d(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    center: Tuple[float, float, float],
    k: float,
    omega: float,
    l: int,
    m: int,
    pol: str = "TM",
    kind: str = "psi",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact complex Cartesian 3D vacuum multipole fields ``(Ex, Ey, Ez, Hx, Hy, Hz)`` under ``e^{+i omega t}``."""
    dx = np.asarray(x, dtype=np.float64) - float(center[0])
    dy = np.asarray(y, dtype=np.float64) - float(center[1])
    dz = np.asarray(z, dtype=np.float64) - float(center[2])

    rho = np.hypot(dx, dy)
    r = np.hypot(rho, dz)
    r_safe = np.maximum(r, 1e-12)
    cos_th = dz / r_safe
    sin_th = rho / r_safe
    phi = np.arctan2(dy, dx)
    cos_ph = np.where(rho > 1e-14, dx / np.maximum(rho, 1e-14), 1.0)
    sin_ph = np.where(rho > 1e-14, dy / np.maximum(rho, 1e-14), 0.0)

    y_lm, x_th, x_ph, z_th, z_ph = vsh_angular_basis(l, m, cos_th, sin_th, phi)
    kr = float(k) * r
    f_l, fp_l = riccati_radial(l, kr, kind=kind)

    s_om = 1.0 if float(omega) >= 0.0 else -1.0
    sqrt_ll = math.sqrt(float(l * (l + 1)))
    inv_r = 1.0 / r_safe
    f_over_r = f_l * inv_r
    fp_over_r = fp_l * inv_r
    rad_coeff = (sqrt_ll / (float(k) * r_safe * r_safe)) * f_l

    if kind == "psi":
        tiny = r < 1e-10
        if np.any(tiny):
            # Regular limit at r=0: f_l/(k r^2) -> 0 for l>=2, k/3 for l=1
            f_over_r = np.where(tiny, 0.0j, f_over_r)
            if l == 1:
                fp_over_r = np.where(tiny, (2.0 / 3.0) * float(k), fp_over_r)
                rad_coeff = np.where(tiny, (sqrt_ll / 3.0) * float(k), rad_coeff)
            else:
                fp_over_r = np.where(tiny, 0.0j, fp_over_r)
                rad_coeff = np.where(tiny, 0.0j, rad_coeff)

    # M = (f_l/r) X_lm; N = (1/k) curl M = (fp_l/r) Z_lm - rad_coeff * Y_lm r_hat
    m_th = f_over_r * x_th
    m_ph = f_over_r * x_ph
    n_r = -rad_coeff * y_lm
    n_th = fp_over_r * z_th
    n_ph = fp_over_r * z_ph

    pol_u = str(pol).strip().upper()
    if pol_u == "TE":
        e_r, e_th, e_ph = np.zeros_like(n_r), m_th, m_ph
        h_r, h_th, h_ph = (1j * s_om) * n_r, (1j * s_om) * n_th, (1j * s_om) * n_ph
    elif pol_u == "TM":
        h_r, h_th, h_ph = np.zeros_like(n_r), m_th, m_ph
        e_r, e_th, e_ph = (-1j * s_om) * n_r, (-1j * s_om) * n_th, (-1j * s_om) * n_ph
    else:
        raise ValueError(f"pol must be 'TE' or 'TM', got {pol!r}")

    def _sph_to_cart(fr: np.ndarray, ft: np.ndarray, fp: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        fx = sin_th * cos_ph * fr + cos_th * cos_ph * ft - sin_ph * fp
        fy = sin_th * sin_ph * fr + cos_th * sin_ph * ft + cos_ph * fp
        fz = cos_th * fr - sin_th * ft
        return fx, fy, fz

    ex, ey, ez = _sph_to_cart(e_r, e_th, e_ph)
    hx, hy, hz = _sph_to_cart(h_r, h_th, h_ph)
    return ex, ey, ez, hx, hy, hz


def _yee_k_num_3d(omega: float, dx: float, dy: float, dz: float, dt: float) -> float:
    """Direction-averaged 3D Yee numerical wavenumber matching ``omega`` on grid ``(dx, dy, dz, dt)``."""
    w = abs(float(omega))
    if w < 1e-12:
        return 0.0
    rhs = (math.sin(0.5 * w * dt) / dt) ** 2
    # Exact 6-vertex + 8-diagonal sphere quadrature directions (octahedral + cubic average)
    a = 1.0 / math.sqrt(3.0)
    b = 1.0 / math.sqrt(2.0)
    dirs = (
        (1.0, 0.0, 0.0, 1.0 / 26.0),
        (0.0, 1.0, 0.0, 1.0 / 26.0),
        (0.0, 0.0, 1.0, 1.0 / 26.0),
        (b, b, 0.0, 2.0 / 26.0),
        (b, 0.0, b, 2.0 / 26.0),
        (0.0, b, b, 2.0 / 26.0),
        (a, a, a, 17.0 / 26.0),
    )
    k_avg = 0.0
    for ux, uy, uz, wt in dirs:
        k = w
        for _ in range(8):
            ax = 0.5 * k * ux * dx
            ay = 0.5 * k * uy * dy
            az = 0.5 * k * uz * dz
            f = (math.sin(ax) / dx) ** 2 + (math.sin(ay) / dy) ** 2 + (math.sin(az) / dz) ** 2 - rhs
            df = (
                (math.sin(2.0 * ax) * 0.5 * ux / dx)
                + (math.sin(2.0 * ay) * 0.5 * uy / dy)
                + (math.sin(2.0 * az) * 0.5 * uz / dz)
            )
            if abs(df) < 1e-15:
                break
            k -= f / df
        k_avg += wt * k
    return float(k_avg)


def _smooth_ramp(t: float, t_ramp: float) -> float:
    if t_ramp <= 0.0 or t >= t_ramp:
        return 1.0
    if t <= 0.0:
        return 0.0
    u = t / t_ramp
    return float((u ** 3) * (10.0 + u * (-15.0 + 6.0 * u)))


# ---------------------------------------------------------------------------
# Exact 3D Spherical-Surface Yee Huygens TF/SF Launchers (CW & Vortex Pulse)
# ---------------------------------------------------------------------------


def _build_spherical_tfsf_stencils(
    grid: YeeGrid3D,
    center: Tuple[float, float, float],
    r_src: float,
) -> Dict[str, List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]]]:
    """Compute exact 3D staggered Yee mask-difference TF/SF boundary couplings on sphere ``r = r_src``.

    Returns dict mapping target component ``"Hx"|"Hy"|"Hz"|"Ex"|"Ey"|"Ez"`` to list of tuples:
    ``(ti, tj, tk, sx, sy, sz, weight_div_du, src_comp)`` where ``src_comp`` is evaluated at
    exact staggered coordinates ``(sx, sy, sz)``.
    """
    xc, yc, zc = (float(c) for c in center)
    xi = grid.x_int - xc
    xh = grid.x_half - xc
    yi = grid.y_int - yc
    yh = grid.y_half - yc
    zi = grid.z_int - zc
    zh = grid.z_half - zc
    r2_lim = float(r_src) ** 2

    def _mask(x1: np.ndarray, y1: np.ndarray, z1: np.ndarray) -> np.ndarray:
        return ((x1[:, None, None] ** 2 + y1[None, :, None] ** 2 + z1[None, None, :] ** 2) <= r2_lim).astype(np.int8)

    m_ex = _mask(xh, yi, zi)
    m_ey = _mask(xi, yh, zi)
    m_ez = _mask(xi, yi, zh)
    m_hx = _mask(xi, yh, zh)
    m_hy = _mask(xh, yi, zh)
    m_hz = _mask(xh, yh, zi)

    coord_map = {
        "Ex": (grid.x_half, grid.y_int, grid.z_int),
        "Ey": (grid.x_int, grid.y_half, grid.z_int),
        "Ez": (grid.x_int, grid.y_int, grid.z_half),
        "Hx": (grid.x_int, grid.y_half, grid.z_half),
        "Hy": (grid.x_half, grid.y_int, grid.z_half),
        "Hz": (grid.x_half, grid.y_half, grid.z_int),
    }

    inv_dx = 1.0 / grid.dx
    inv_dy = 1.0 / grid.dy
    inv_dz = 1.0 / grid.dz

    # Each entry: (target_comp, target_mask, src_comp, src_mask, axis, is_forward, sign_in_update, inv_du)
    # In Faraday H += -(dt/mu) * curl_f(E):
    #   Hx += (dt/mu) * [ -d_yf(Ez) + d_zf(Ey) ]
    #   Hy += (dt/mu) * [ -d_zf(Ex) + d_xf(Ez) ]
    #   Hz += (dt/mu) * [ -d_xf(Ey) + d_yf(Ex) ]
    # In Ampere E += +(dt/eps) * curl_b(H):
    #   Ex += (dt/eps) * [ +d_yb(Hz) - d_zb(Hy) ]
    #   Ey += (dt/eps) * [ +d_zb(Hx) - d_xb(Hz) ]
    #   Ez += (dt/eps) * [ +d_xb(Hy) - d_yb(Hx) ]
    terms = [
        # H updates (forward diffs: p_hi = idx + 1, p_lo = idx)
        ("Hx", m_hx, "Ez", m_ez, 1, True, -1.0, inv_dy),
        ("Hx", m_hx, "Ey", m_ey, 2, True, +1.0, inv_dz),
        ("Hy", m_hy, "Ex", m_ex, 2, True, -1.0, inv_dz),
        ("Hy", m_hy, "Ez", m_ez, 0, True, +1.0, inv_dx),
        ("Hz", m_hz, "Ey", m_ey, 0, True, -1.0, inv_dx),
        ("Hz", m_hz, "Ex", m_ex, 1, True, +1.0, inv_dy),
        # E updates (backward diffs: p_hi = idx, p_lo = idx - 1)
        ("Ex", m_ex, "Hz", m_hz, 1, False, +1.0, inv_dy),
        ("Ex", m_ex, "Hy", m_hy, 2, False, -1.0, inv_dz),
        ("Ey", m_ey, "Hx", m_hx, 2, False, +1.0, inv_dz),
        ("Ey", m_ey, "Hz", m_hz, 0, False, -1.0, inv_dx),
        ("Ez", m_ez, "Hy", m_hy, 0, False, +1.0, inv_dx),
        ("Ez", m_ez, "Hx", m_hx, 1, False, -1.0, inv_dy),
    ]

    out: Dict[str, List[Tuple[Any, ...]]] = {k: [] for k in coord_map}
    nx, ny, nz = grid.shape
    for t_comp, m_t, s_comp, m_s, ax, is_fwd, sgn, inv_du in terms:
        cx_s, cy_s, cz_s = coord_map[s_comp]
        if is_fwd:
            # +1 * u[idx + 1] - 1 * u[idx]
            # p_hi: shift +1 along ax
            if ax == 0:
                diff_hi = m_t[:-1, :, :] - m_s[1:, :, :]
            elif ax == 1:
                diff_hi = m_t[:, :-1, :] - m_s[:, 1:, :]
            else:
                diff_hi = m_t[:, :, :-1] - m_s[:, :, 1:]
            nz_hi = np.argwhere(diff_hi != 0)
            if nz_hi.size > 0:
                ti, tj, tk = nz_hi[:, 0], nz_hi[:, 1], nz_hi[:, 2]
                si = ti + (1 if ax == 0 else 0)
                sj = tj + (1 if ax == 1 else 0)
                sk = tk + (1 if ax == 2 else 0)
                w = (sgn * inv_du) * diff_hi[ti, tj, tk].astype(np.float64)
                out[t_comp].append((ti, tj, tk, cx_s[si], cy_s[sj], cz_s[sk], w, s_comp))

            diff_lo = m_t - m_s
            nz_lo = np.argwhere(diff_lo != 0)
            if nz_lo.size > 0:
                ti, tj, tk = nz_lo[:, 0], nz_lo[:, 1], nz_lo[:, 2]
                w = (-sgn * inv_du) * diff_lo[ti, tj, tk].astype(np.float64)
                out[t_comp].append((ti, tj, tk, cx_s[ti], cy_s[tj], cz_s[tk], w, s_comp))
        else:
            # +1 * u[idx] - 1 * u[idx - 1]
            diff_hi = m_t - m_s
            nz_hi = np.argwhere(diff_hi != 0)
            if nz_hi.size > 0:
                ti, tj, tk = nz_hi[:, 0], nz_hi[:, 1], nz_hi[:, 2]
                w = (sgn * inv_du) * diff_hi[ti, tj, tk].astype(np.float64)
                out[t_comp].append((ti, tj, tk, cx_s[ti], cy_s[tj], cz_s[tk], w, s_comp))

            if ax == 0:
                diff_lo = m_t[1:, :, :] - m_s[:-1, :, :]
            elif ax == 1:
                diff_lo = m_t[:, 1:, :] - m_s[:, :-1, :]
            else:
                diff_lo = m_t[:, :, 1:] - m_s[:, :, :-1]
            nz_lo = np.argwhere(diff_lo != 0)
            if nz_lo.size > 0:
                ti = nz_lo[:, 0] + (1 if ax == 0 else 0)
                tj = nz_lo[:, 1] + (1 if ax == 1 else 0)
                tk = nz_lo[:, 2] + (1 if ax == 2 else 0)
                si = nz_lo[:, 0]
                sj = nz_lo[:, 1]
                sk = nz_lo[:, 2]
                w = (-sgn * inv_du) * diff_lo[si, sj, sk].astype(np.float64)
                out[t_comp].append((ti, tj, tk, cx_s[si], cy_s[sj], cz_s[sk], w, s_comp))
    return out


class SphericalMultipoleTFSF3D:
    """Exact 3D spherical Huygens TF/SF launcher for CW vector spherical multipole ``(l0, m0, TE/TM)``.

    Injects the nonsingular standing wave ``psi_{l0}(k_num * r)`` inside ``r <= r_src`` with smooth
    C^2 quintic turn-on ramp, leaving pure outgoing scattered fields in ``r > r_src``.
    """

    def __init__(
        self,
        grid: YeeGrid3D,
        center: Tuple[float, float, float],
        r_src: float,
        omega0: float,
        l0: int,
        m0: int,
        pol0: str,
        dt: float,
        *,
        t_ramp: float = 4.0,
        amplitude: float = 1.0,
        use_yee_k: bool = True,
    ) -> None:
        self.grid = grid
        self.center = (float(center[0]), float(center[1]), float(center[2]))
        self.r_src = float(r_src)
        self.omega0 = float(omega0)
        self.l0 = int(l0)
        self.m0 = int(m0)
        self.pol0 = str(pol0).strip().upper()
        self.dt = float(dt)
        self.t_ramp = float(t_ramp)
        self.amplitude = float(amplitude)
        self.k_inc = _yee_k_num_3d(self.omega0, grid.dx, grid.dy, grid.dz, self.dt) if use_yee_k else self.omega0

        stencils = _build_spherical_tfsf_stencils(grid, self.center, self.r_src)
        comp_idx = {"Ex": 0, "Ey": 1, "Ez": 2, "Hx": 3, "Hy": 4, "Hz": 5}
        ny, nz = grid.ny, grid.nz

        self._flat_idx: Dict[str, np.ndarray] = {}
        self._phasor_re: Dict[str, np.ndarray] = {}
        self._phasor_im: Dict[str, np.ndarray] = {}

        for t_comp, parts in stencils.items():
            if not parts:
                self._flat_idx[t_comp] = np.zeros(0, dtype=np.int64)
                self._phasor_re[t_comp] = np.zeros(0, dtype=np.float64)
                self._phasor_im[t_comp] = np.zeros(0, dtype=np.float64)
                continue
            acc: Dict[int, complex] = {}
            for ti, tj, tk, sx, sy, sz, w, s_comp in parts:
                flds = multipole_fields_3d(
                    sx, sy, sz, self.center, self.k_inc, self.omega0, self.l0, self.m0, self.pol0, kind="psi"
                )
                contrib = self.amplitude * w * flds[comp_idx[s_comp]]
                flat = (ti.astype(np.int64) * ny + tj.astype(np.int64)) * nz + tk.astype(np.int64)
                # Merge duplicate target indices cleanly
                order = np.argsort(flat)
                flat_s = flat[order]
                c_s = contrib[order]
                uniq, idx_start = np.unique(flat_s, return_index=True)
                summed = np.add.reduceat(c_s, idx_start)
                for u_id, c_v in zip(uniq, summed):
                    uid = int(u_id)
                    acc[uid] = acc.get(uid, 0.0j) + complex(c_v)
            u_keys = np.array(sorted(acc.keys()), dtype=np.int64)
            vals = np.array([acc[int(k)] for k in u_keys], dtype=np.complex128)
            self._flat_idx[t_comp] = u_keys
            self._phasor_re[t_comp] = vals.real.copy()
            self._phasor_im[t_comp] = vals.imag.copy()

    def _apply_group(self, solver: FDTD3DSolver, comps: Tuple[str, ...], t_eval: float) -> None:
        ramp = _smooth_ramp(t_eval, self.t_ramp)
        if ramp <= 0.0:
            return
        scale = ramp * solver.dt
        c_wt = scale * math.cos(self.omega0 * t_eval)
        s_wt = scale * math.sin(self.omega0 * t_eval)
        # Re[(re + i*im) * (cos + i*sin)] = re*cos - im*sin
        for comp in comps:
            idx = self._flat_idx[comp]
            if idx.size == 0:
                continue
            delta = (c_wt * self._phasor_re[comp] - s_wt * self._phasor_im[comp]).astype(solver.dtype)
            getattr(solver, comp).ravel()[idx] += delta

    def inject_h(self, solver: FDTD3DSolver, step: int) -> None:
        self._apply_group(solver, ("Hx", "Hy", "Hz"), float(step) * solver.dt)

    def inject_e(self, solver: FDTD3DSolver, step: int) -> None:
        self._apply_group(solver, ("Ex", "Ey", "Ez"), (float(step) + 0.5) * solver.dt)


class SphericalVortexPulseTFSF3D:
    """Broadband Gaussian-enveloped pure-inward 3D vector spherical OAM pulse TF/SF launcher.

    Uses Gauss-Legendre spectral quadrature over ``xi_{l0}^{(1)}(k_q r)`` (pure inward wave on
    ``r = r_src``) so an exact finite-energy chiral OAM wave packet focuses onto the sphere and
    scatters cleanly outward without any origin singularity.
    """

    def __init__(
        self,
        grid: YeeGrid3D,
        center: Tuple[float, float, float],
        r_src: float,
        omega0: float,
        l0: int,
        m0: int,
        pol0: str,
        dt: float,
        *,
        fwidth: float = 0.35,
        t0: Optional[float] = None,
        t_total: Optional[float] = None,
        n_quad: Optional[int] = None,
        amplitude: float = 1.0,
        use_yee_k: bool = True,
    ) -> None:
        self.grid = grid
        self.center = (float(center[0]), float(center[1]), float(center[2]))
        self.r_src = float(r_src)
        self.omega0 = float(omega0)
        self.l0 = int(l0)
        self.m0 = int(m0)
        self.pol0 = str(pol0).strip().upper()
        self.dt = float(dt)
        self.fwidth = float(fwidth)
        self.sigma_w = 2.0 * math.pi * self.fwidth / math.sqrt(2.0 * math.log(2.0))
        self.tau = 1.0 / max(self.sigma_w, 1e-12)
        self.t0 = float(t0) if t0 is not None else float(4.2 * self.tau + self.r_src)
        self.amplitude = float(amplitude)

        # Gauss-Legendre spectral quadrature over [w_min, w_max] with anti-aliasing guarantee
        w_span = 4.2 * self.sigma_w
        w_min = max(0.25 * self.omega0, self.omega0 - w_span)
        w_max = self.omega0 + w_span
        t_span = float(t_total) if t_total is not None else (2.5 * self.t0 + 6.0 * self.tau)
        # Uniform-step anti-alias threshold is (w_max - w_min) * T / (2*pi); Gauss-Legendre spacing near center is
        # pi/2 larger than mean, so use factor /2 (i.e. >= 1.5x Nyquist) to prevent any spectral replica!
        nq_auto = max(48, int(math.ceil(0.65 * (w_max - w_min) * t_span)) + 8)
        nq = max(16, int(n_quad)) if n_quad is not None else nq_auto
        u_gl, w_gl = np.polynomial.legendre.leggauss(nq)
        self.omega_q = 0.5 * (w_max - w_min) * u_gl + 0.5 * (w_max + w_min)
        dw_q = 0.5 * (w_max - w_min) * w_gl
        # Spectral amplitude A(w) = amp * exp(-0.5*((w-w0)/sigma_w)^2) * exp(-i*w*t0)
        spec_env = self.amplitude * np.exp(-0.5 * (((self.omega_q - self.omega0) / self.sigma_w) ** 2))
        self.weights_q = (dw_q / (2.0 * math.pi)) * spec_env * np.exp(-1j * self.omega_q * self.t0)
        self.k_q = np.array(
            [_yee_k_num_3d(float(wq), grid.dx, grid.dy, grid.dz, self.dt) if use_yee_k else float(wq) for wq in self.omega_q],
            dtype=np.float64,
        )

        # Exact analytical total incident energy of inward wave packet:
        # For f(t) = Re[int (dw/2pi) A(w) xi^{(1)}(kr) e^{iwt}], instantaneous P_in = 0.5 * |a(t)|^2
        # By Parseval: E_in = (1/4) * int (dw / (2*pi)) |A(w)|^2 (factor 1/2 from Re[...]^2, 1/2 from P_in = 0.5*|A|^2)
        # Wait: verify! For CW Re[A e^{iwt} xi^{(1)}], time-avg P_in = 0.5 * |A|^2.
        # For wavepacket a(t) = sum_q W_q e^{i w_q t}, a(t) has positive-freq spectrum W(w) = A(w)/(2pi):
        # int |Re[a(t) xi]|^2 dt = 0.5 * int |a(t)|^2 dt = 0.5 * (1/(2pi)) int |A(w)|^2 dw!
        # Since unit xi^{(1)} carries P_in = 0.5, total E_in = 0.5 * (1/(2pi)) * int |A(w)|^2 dw!
        self.e_in_analytic = float(0.5 * np.sum((dw_q / (2.0 * math.pi)) * (spec_env ** 2)))

        stencils = _build_spherical_tfsf_stencils(grid, self.center, self.r_src)
        comp_idx = {"Ex": 0, "Ey": 1, "Ez": 2, "Hx": 3, "Hy": 4, "Hz": 5}
        ny, nz = grid.ny, grid.nz

        self._flat_idx: Dict[str, np.ndarray] = {}
        self._spec_mat: Dict[str, np.ndarray] = {}

        for t_comp, parts in stencils.items():
            if not parts:
                self._flat_idx[t_comp] = np.zeros(0, dtype=np.int64)
                self._spec_mat[t_comp] = np.zeros((nq, 0), dtype=np.complex128)
                continue
            # First gather unique target indices
            all_flat = []
            for ti, tj, tk, *_ in parts:
                all_flat.append((ti.astype(np.int64) * ny + tj.astype(np.int64)) * nz + tk.astype(np.int64))
            uniq_flat = np.unique(np.concatenate(all_flat))
            mat = np.zeros((nq, uniq_flat.size), dtype=np.complex128)
            for ti, tj, tk, sx, sy, sz, w, s_comp in parts:
                flat = (ti.astype(np.int64) * ny + tj.astype(np.int64)) * nz + tk.astype(np.int64)
                pos = np.searchsorted(uniq_flat, flat)
                c_i = comp_idx[s_comp]
                for q in range(nq):
                    flds = multipole_fields_3d(
                        sx, sy, sz, self.center, float(self.k_q[q]), float(self.omega_q[q]),
                        self.l0, self.m0, self.pol0, kind="xi1",
                    )
                    np.add.at(mat[q], pos, self.weights_q[q] * w * flds[c_i])
            self._flat_idx[t_comp] = uniq_flat
            self._spec_mat[t_comp] = mat

    def _apply_group(self, solver: FDTD3DSolver, comps: Tuple[str, ...], t_eval: float) -> None:
        exp_t = np.exp(1j * self.omega_q * float(t_eval)) * float(solver.dt)
        for comp in comps:
            idx = self._flat_idx[comp]
            if idx.size == 0:
                continue
            delta = np.real(exp_t @ self._spec_mat[comp]).astype(solver.dtype)
            getattr(solver, comp).ravel()[idx] += delta

    def inject_h(self, solver: FDTD3DSolver, step: int) -> None:
        self._apply_group(solver, ("Hx", "Hy", "Hz"), float(step) * solver.dt)

    def inject_e(self, solver: FDTD3DSolver, step: int) -> None:
        self._apply_group(solver, ("Ex", "Ey", "Ez"), (float(step) + 0.5) * solver.dt)


# ---------------------------------------------------------------------------
# 3D Spherical VSH Monitor & Multi-Frequency Floquet Demodulator
# ---------------------------------------------------------------------------


class _TrilinearYeeSampler:
    """Precomputed 3D trilinear interpolation weights for a single staggered Yee array."""

    def __init__(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        zs: np.ndarray,
        grid: YeeGrid3D,
        offset: Tuple[float, float, float],
    ) -> None:
        fx = xs / grid.dx - float(offset[0])
        fy = ys / grid.dy - float(offset[1])
        fz = zs / grid.dz - float(offset[2])
        ix = np.floor(fx).astype(np.int64)
        iy = np.floor(fy).astype(np.int64)
        iz = np.floor(fz).astype(np.int64)
        if (
            np.any(ix < 0) or np.any(ix + 1 >= grid.nx)
            or np.any(iy < 0) or np.any(iy + 1 >= grid.ny)
            or np.any(iz < 0) or np.any(iz + 1 >= grid.nz)
        ):
            raise ValueError("Spherical monitor shell exceeds 3D Yee grid bounds")
        tx = fx - ix
        ty = fy - iy
        tz = fz - iz
        ny, nz = grid.ny, grid.nz

        def _f(i: np.ndarray, j: np.ndarray, k: np.ndarray) -> np.ndarray:
            return (i * ny + j) * nz + k

        self.idx = (
            _f(ix, iy, iz),
            _f(ix + 1, iy, iz),
            _f(ix, iy + 1, iz),
            _f(ix + 1, iy + 1, iz),
            _f(ix, iy, iz + 1),
            _f(ix + 1, iy, iz + 1),
            _f(ix, iy + 1, iz + 1),
            _f(ix + 1, iy + 1, iz + 1),
        )
        self.w = (
            (1.0 - tx) * (1.0 - ty) * (1.0 - tz),
            tx * (1.0 - ty) * (1.0 - tz),
            (1.0 - tx) * ty * (1.0 - tz),
            tx * ty * (1.0 - tz),
            (1.0 - tx) * (1.0 - ty) * tz,
            tx * (1.0 - ty) * tz,
            (1.0 - tx) * ty * tz,
            tx * ty * tz,
        )

    def sample(self, field_3d: np.ndarray) -> np.ndarray:
        flat = field_3d.ravel()
        out = self.w[0] * flat[self.idx[0]]
        for k in range(1, 8):
            out = out + self.w[k] * flat[self.idx[k]]
        return out


class SphereVSHMonitor3D:
    """On-the-fly Gauss-Legendre x uniform-azimuth 3D VSH projector on a spherical monitor shell."""

    def __init__(
        self,
        grid: YeeGrid3D,
        center: Tuple[float, float, float],
        r_mon: float,
        lm_list: Sequence[Tuple[int, int]],
        *,
        n_theta: Optional[int] = None,
        n_phi: Optional[int] = None,
        step_start: int = 0,
        stride: int = 1,
    ) -> None:
        self.grid = grid
        self.center = (float(center[0]), float(center[1]), float(center[2]))
        self.r_mon = float(r_mon)
        self.lm_list: List[Tuple[int, int]] = [(int(l), int(m)) for l, m in lm_list]
        self.step_start = int(step_start)
        self.stride = max(1, int(stride))

        l_max = max((l for l, _ in self.lm_list), default=1)
        m_max = max((abs(m) for _, m in self.lm_list), default=1)
        nt = int(n_theta) if n_theta is not None else max(2 * l_max + 8, 20)
        np_ = int(n_phi) if n_phi is not None else max(2 * m_max + 10, 28)

        u_gl, w_gl = np.polynomial.legendre.leggauss(nt)
        sin_th_1d = np.sqrt(np.maximum(1.0 - u_gl * u_gl, 0.0))
        phi_1d = np.linspace(0.0, 2.0 * math.pi, np_, endpoint=False)
        dphi = 2.0 * math.pi / float(np_)

        cos_th = np.repeat(u_gl, np_)
        sin_th = np.repeat(sin_th_1d, np_)
        phi = np.tile(phi_1d, nt)
        w_ang = np.repeat(w_gl, np_) * dphi  # sum == 4*pi

        cos_ph = np.cos(phi)
        sin_ph = np.sin(phi)
        xs = self.center[0] + self.r_mon * sin_th * cos_ph
        ys = self.center[1] + self.r_mon * sin_th * sin_ph
        zs = self.center[2] + self.r_mon * cos_th

        self._sx = _TrilinearYeeSampler(xs, ys, zs, grid, (0.5, 0.0, 0.0))
        self._sy = _TrilinearYeeSampler(xs, ys, zs, grid, (0.0, 0.5, 0.0))
        self._sz = _TrilinearYeeSampler(xs, ys, zs, grid, (0.0, 0.0, 0.5))

        # Spherical tangent unit vectors at each quadrature point
        self._th_x = cos_th * cos_ph
        self._th_y = cos_th * sin_ph
        self._th_z = -sin_th
        self._ph_x = -sin_ph
        self._ph_y = cos_ph

        # Build exact projection matrices (n_lm, n_pts) for X_{lm}^* (TE) and Z_{lm}^* (TM)
        n_lm = len(self.lm_list)
        n_pts = cos_th.size
        self._px_th = np.empty((n_lm, n_pts), dtype=np.complex128)
        self._px_ph = np.empty((n_lm, n_pts), dtype=np.complex128)
        self._pz_th = np.empty((n_lm, n_pts), dtype=np.complex128)
        self._pz_ph = np.empty((n_lm, n_pts), dtype=np.complex128)
        for idx, (l_i, m_i) in enumerate(self.lm_list):
            _, x_th, x_ph, z_th, z_ph = vsh_angular_basis(l_i, m_i, cos_th, sin_th, phi)
            self._px_th[idx] = np.conj(x_th) * w_ang
            self._px_ph[idx] = np.conj(x_ph) * w_ang
            self._pz_th[idx] = np.conj(z_th) * w_ang
            self._pz_ph[idx] = np.conj(z_ph) * w_ang

        self.times: List[float] = []
        self.c_te: List[np.ndarray] = []
        self.c_tm: List[np.ndarray] = []

    def reset(self) -> None:
        self.times.clear()
        self.c_te.clear()
        self.c_tm.clear()

    def record(self, solver: FDTD3DSolver, step: int) -> None:
        if step < self.step_start or ((step - self.step_start) % self.stride != 0):
            return
        ex = self._sx.sample(solver.Ex)
        ey = self._sy.sample(solver.Ey)
        ez = self._sz.sample(solver.Ez)
        e_th = self._th_x * ex + self._th_y * ey + self._th_z * ez
        e_ph = self._ph_x * ex + self._ph_y * ey
        self.c_te.append(self._px_th @ e_th + self._px_ph @ e_ph)
        self.c_tm.append(self._pz_th @ e_th + self._pz_ph @ e_ph)
        self.times.append(float(step + 1) * float(solver.dt))

    def get_arrays(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            np.asarray(self.times, dtype=np.float64),
            np.asarray(self.c_te, dtype=np.complex128),
            np.asarray(self.c_tm, dtype=np.complex128),
        )


def _demodulate_vsh_floquet(
    monitors: Sequence[SphereVSHMonitor3D],
    *,
    omega0: float,
    Omega: float,
    l0: int,
    m0: int,
    pol0: str,
    p: int,
    n_harmonics: int,
    l_max: int,
    dx: float,
    dy: float,
    dz: float,
    dt: float,
    use_yee_k: bool = True,
) -> Dict[str, Any]:
    """Extract exact unit-flux 3D Floquet S-matrix column across all ``(n, l, m_n, TE/TM)`` channels."""
    n_vals = np.arange(-int(n_harmonics), int(n_harmonics) + 1, dtype=int)
    omega_n = float(omega0) + n_vals * float(Omega)
    m_n = int(m0) + n_vals * int(p)
    pol0_u = str(pol0).strip().upper()

    # Build list of output channels (n, l, m_n, pol)
    chan_defs: List[Tuple[int, int, int, str, float]] = []
    for n_i, wn, mn in zip(n_vals, omega_n, m_n):
        if abs(float(wn)) < 1e-9:
            continue
        l_lo = max(1, abs(int(mn)))
        for l_i in range(l_lo, int(l_max) + 1):
            chan_defs.append((int(n_i), l_i, int(mn), "TE", float(wn)))
            chan_defs.append((int(n_i), l_i, int(mn), "TM", float(wn)))

    s_accum = np.zeros(len(chan_defs), dtype=np.complex128)
    for mon in monitors:
        times, c_te_arr, c_tm_arr = mon.get_arrays()
        lm_to_col = {lm: idx for idx, lm in enumerate(mon.lm_list)}
        r_mon = mon.r_mon

        # Precompute least-squares design per unique m present in m_n
        unique_m = sorted(set(int(m) for m in m_n))
        demod_te: Dict[Tuple[int, int], complex] = {}  # (n_idx_in_nvals, l) -> E_n_l^TE(r_mon)
        demod_tm: Dict[Tuple[int, int], complex] = {}

        for m_val in unique_m:
            pos_idx = [idx for idx, mv in enumerate(m_n) if int(mv) == m_val]
            neg_idx = [idx for idx, mv in enumerate(m_n) if -int(mv) == m_val]
            freqs: List[float] = []
            tags: List[Tuple[str, int]] = []
            for idx in pos_idx:
                w = float(omega_n[idx])
                if abs(w) > 1e-9:
                    freqs.append(+w)
                    tags.append(("pos", idx))
            for idx in neg_idx:
                w = float(omega_n[idx])
                if abs(w) > 1e-9 and all(abs((-w) - f0) > 1e-6 * omega0 for f0 in freqs):
                    freqs.append(-w)
                    tags.append(("neg", idx))
            if not freqs:
                continue
            design = np.exp(1j * times[:, None] * np.asarray(freqs, dtype=np.float64)[None, :])
            l_lo = max(1, abs(m_val))
            cols_l = [lm_to_col[(l_i, m_val)] for l_i in range(l_lo, int(l_max) + 1) if (l_i, m_val) in lm_to_col]
            l_list = [l_i for l_i in range(l_lo, int(l_max) + 1) if (l_i, m_val) in lm_to_col]
            if not cols_l:
                continue
            rhs_te = c_te_arr[:, cols_l]
            rhs_tm = c_tm_arr[:, cols_l]
            # Solve all l for this m in one batched lstsq
            sol_te, _, _, _ = np.linalg.lstsq(design, rhs_te, rcond=None)
            sol_tm, _, _, _ = np.linalg.lstsq(design, rhs_tm, rcond=None)
            for row_k, (kind, n_idx) in enumerate(tags):
                if kind == "pos":
                    for col_j, l_i in enumerate(l_list):
                        demod_te[(n_idx, l_i)] = 2.0 * complex(sol_te[row_k, col_j])
                        demod_tm[(n_idx, l_i)] = 2.0 * complex(sol_tm[row_k, col_j])

        # Convert E_scat(r_mon) to unit-flux S elements using Riccati-Hankel
        n_to_idx = {int(nv): idx for idx, nv in enumerate(n_vals)}
        for c_k, (n_i, l_i, mn, pol_c, wn) in enumerate(chan_defs):
            w_abs = abs(wn)
            k_abs = _yee_k_num_3d(w_abs, dx, dy, dz, dt) if use_yee_k else w_abs
            kind_out = "xi2" if wn > 0.0 else "xi1"
            xi_v, xip_v = riccati_radial(l_i, np.array([k_abs * r_mon]), kind=kind_out)
            n_idx = n_to_idx[n_i]
            if pol_c == "TE":
                e_sc = demod_te.get((n_idx, l_i), 0.0j)
                c_sc = (r_mon * e_sc) / complex(xi_v[0])
            else:
                e_sc = demod_tm.get((n_idx, l_i), 0.0j)
                s_w = 1.0 if wn > 0.0 else -1.0
                c_sc = (1j * s_w * r_mon * e_sc) / complex(xip_v[0])
            is_in = (n_i == 0) and (l_i == int(l0)) and (pol_c == pol0_u)
            s_val = (1.0 if is_in else 0.0) + 2.0 * c_sc
            s_accum[c_k] += s_val

    s_col = s_accum / float(len(monitors))
    channels_out: List[Dict[str, Any]] = []
    g_fund_diag = 0.0
    g_fund = 0.0
    p_idler = 0.0
    p_upper = 0.0
    p_upper_by_n: Dict[int, float] = {}
    p_te = 0.0
    p_tm = 0.0
    r_tot = 0.0
    mr_act = 0.0

    for s_val, (n_i, l_i, mn, pol_c, wn) in zip(s_col, chan_defs):
        p_out = float(abs(s_val) ** 2)
        is_in = (n_i == 0) and (l_i == int(l0)) and (pol_c == pol0_u)
        r_tot += p_out
        if pol_c == "TE":
            p_te += p_out
        else:
            p_tm += p_out
        if n_i == 0:
            g_fund += p_out
            if is_in:
                g_fund_diag = p_out
        elif n_i == -1:
            p_idler += p_out
        elif n_i == +1:
            p_upper += p_out
        if n_i >= 1:
            p_upper_by_n[n_i] = p_upper_by_n.get(n_i, 0.0) + p_out
        mr_act += (p_out - (1.0 if is_in else 0.0)) / wn
        channels_out.append(
            {
                "n": n_i,
                "l": l_i,
                "m": mn,
                "pol": pol_c,
                "omega_n": wn,
                "S_real": float(s_val.real),
                "S_imag": float(s_val.imag),
                "S_abs": float(abs(s_val)),
                "P_out": p_out,
            }
        )

    cross_pol_power = p_te if pol0_u == "TM" else p_tm
    return {
        "l0": int(l0),
        "m0": int(m0),
        "pol0": pol0_u,
        "S_col": s_col,
        "channels": channels_out,
        "G_fund_diag": float(g_fund_diag),
        "G_fund": float(g_fund),
        "P_idler": float(p_idler),
        "P_upper": float(p_upper),
        "P_upper_max": float(max(p_upper_by_n.values(), default=0.0)),
        "R_tot": float(r_tot),
        "A_tot": float(1.0 - r_tot),
        "P_te_total": float(p_te),
        "P_tm_total": float(p_tm),
        "cross_pol_power": float(cross_pol_power),
        "cross_pol_fraction": float(cross_pol_power / max(r_tot, 1e-30)),
        "manley_rowe_action_net": float(mr_act * float(omega0)),
    }


# ---------------------------------------------------------------------------
# High-Level 3D FDTD Runners
# ---------------------------------------------------------------------------


def _build_3d_grid_and_sphere_solver(
    sphere: KerrSphere3D,
    *,
    dx: float,
    r_outer_margin: float,
    npml: int,
    courant: float,
    dtype: Any,
    supersample: int,
    pump_scale: float = 1.0,
    cpml_params: CPMLParams3D | Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """Construct centered odd-sized 3D Yee grid, rasterized StiffnessADE3D, and FDTD3DSolver."""
    domain_half = sphere.R + float(r_outer_margin)
    n_half = int(math.ceil(domain_half / float(dx))) + int(npml)
    n_grid = 2 * n_half + 1
    grid = YeeGrid3D(nx=n_grid, ny=n_grid, nz=n_grid, dx=float(dx), npml=int(npml))
    center = (float(n_half) * grid.dx, float(n_half) * grid.dy, float(n_half) * grid.dz)

    rast = rasterize_kerr_sphere_3d(grid, center, sphere, supersample=supersample, pad_cells=2)
    ade_p = rast["ade_params"]
    ade = StiffnessADE3D(
        bbox=rast["bbox"],
        wp2_0_xyz=rast["wp2_0_xyz"],
        dwres2_cos_xyz=rast["dwres2_cos_xyz"],
        dwres2_sin_xyz=rast["dwres2_sin_xyz"],
        omega_res_sq=float(ade_p["omega_res_sq"]),
        gamma_L=float(ade_p["gamma_L"]),
        Omega=sphere.Omega,
        dtype=dtype,
        pump_scale=float(pump_scale),
    )
    solver = FDTD3DSolver(
        grid=grid,
        eps=1.0,
        mu=1.0,
        sigma_e_xyz=rast["sigma_rem_xyz"],
        courant=float(courant),
        dtype=dtype,
        cpml_params=cpml_params,
        stiffness_ade=ade,
    )
    return {
        "grid": grid,
        "center": center,
        "center_idx": (n_half, n_half, n_half),
        "rast": rast,
        "ade": ade,
        "solver": solver,
    }


def run_multipole_scattering_3d(
    sphere: KerrSphere3D,
    *,
    l0: int = 1,
    m0: int = +1,
    pol0: str = "TM",
    dx: float = 0.05,
    npml: int = 10,
    courant: float = 0.90,
    dtype: Any = np.float32,
    supersample: int = 2,
    n_cycles_ramp: float = 4.0,
    n_cycles_settle: float = 12.0,
    n_cycles_measure: float = 8.0,
    n_harmonics: int = 2,
    l_max: int = 5,
    r_src_pad: float = 0.20,
    r_mon_pad: float = 0.18,
    pump_scale: float = 1.0,
    attach_energy_box: bool = True,
    cpml_params: CPMLParams3D | Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """Run full-wave 3D vector stiffness-ADE FDTD for a pure ``(l0, m0, TE/TM)`` spherical wave."""
    t_start = time.perf_counter()
    r_src = sphere.R + max(float(r_src_pad), 3.0 * float(dx))
    if attach_energy_box:
        # Ensure the closed cubic Yee energy box enclosing the sphere bbox fits strictly inside r_src
        ebox_half = sphere.R + 3.5 * float(dx)
        r_src = max(r_src, math.sqrt(3.0) * ebox_half + 2.0 * float(dx))
    r_mon1 = r_src + max(float(r_mon_pad), 2.5 * float(dx))
    r_mon2 = r_mon1 + 0.5 * float(dx)
    r_outer_margin = (r_mon2 - sphere.R) + max(0.18, 3.0 * float(dx))

    ctx = _build_3d_grid_and_sphere_solver(
        sphere,
        dx=dx,
        r_outer_margin=r_outer_margin,
        npml=npml,
        courant=courant,
        dtype=dtype,
        supersample=supersample,
        pump_scale=pump_scale,
        cpml_params=cpml_params,
    )
    grid: YeeGrid3D = ctx["grid"]
    center: Tuple[float, float, float] = ctx["center"]
    ade: StiffnessADE3D = ctx["ade"]
    solver: FDTD3DSolver = ctx["solver"]
    dt = solver.dt

    # Energy box sits strictly inside r_src? Note: a cube enclosing sphere has corner sqrt(3)*R.
    # Place energy box strictly enclosing the TF/SF sphere OR strictly enclosing the dielectric sphere.
    # For closed-box conservation with NO sources inside, if sqrt(3)*(R + dx) < r_src put box inside r_src;
    # otherwise put energy box enclosing sphere bbox (if TF/SF overlaps corners, energy box stays strictly
    # inside the non-PML interior; for exact zero-source closed-box check, see r_src_pad or internal box).
    ebox: Optional[EnergyBox3D] = None
    if attach_energy_box:
        bx0, bx1, by0, by1, bz0, bz1 = ade.bbox
        # Tight box around the sphere (1 cell margin outside sphere bbox)
        ex0 = max(npml + 1, bx0 - 1)
        ex1 = min(grid.nx - npml - 1, bx1 + 1)
        ey0 = max(npml + 1, by0 - 1)
        ey1 = min(grid.ny - npml - 1, by1 + 1)
        ez0 = max(npml + 1, bz0 - 1)
        ez1 = min(grid.nz - npml - 1, bz1 + 1)
        # Ensure TF/SF sphere lies strictly outside the energy box corners so zero TF/SF currents cross inside!
        half_diag = math.sqrt(
            max(abs(grid.x_half[ex0 - 1] - center[0]), abs(grid.x_half[ex1 - 1] - center[0])) ** 2
            + max(abs(grid.y_half[ey0 - 1] - center[1]), abs(grid.y_half[ey1 - 1] - center[1])) ** 2
            + max(abs(grid.z_half[ez0 - 1] - center[2]), abs(grid.z_half[ez1 - 1] - center[2])) ** 2
        )
        if half_diag + 1.5 * dx < r_src:
            ebox = ade.attach_energy_box(solver, (ex0, ex1, ey0, ey1, ez0, ez1))
        else:
            # Place energy box on the tightest interior cube that still stays inside r_src?
            # No: if r_src was smaller than sqrt(3)*R, expand r_src only if user didn't force tight grid,
            # OR attach box strictly around the full sphere only when it fits inside r_src!
            # Wait: check if a slightly larger r_src fits inside grid — no, here r_src is already chosen.
            # If user wants exact energy box on any sphere, pass r_src_pad >= (sqrt(3)-1)*R + 3*dx!
            ebox = None

    t0_cyc = 2.0 * math.pi / sphere.omega0
    t_ramp = float(n_cycles_ramp) * t0_cyc
    t_meas_start = (float(n_cycles_ramp) + float(n_cycles_settle)) * t0_cyc
    t_total = t_meas_start + float(n_cycles_measure) * t0_cyc
    n_steps = int(math.ceil(t_total / dt))
    step_meas_start = int(math.floor(t_meas_start / dt))
    steps_per_cyc = max(1, int(round(t0_cyc / dt)))
    meas_stride = max(1, steps_per_cyc // 20)

    src = SphericalMultipoleTFSF3D(
        grid=grid,
        center=center,
        r_src=r_src,
        omega0=sphere.omega0,
        l0=l0,
        m0=m0,
        pol0=pol0,
        dt=dt,
        t_ramp=t_ramp,
    )

    n_vals = np.arange(-int(n_harmonics), int(n_harmonics) + 1, dtype=int)
    unique_m = sorted(set(int(m0 + n * sphere.p) for n in n_vals))
    lm_list = [(l_i, m_i) for m_i in unique_m for l_i in range(max(1, abs(m_i)), int(l_max) + 1)]

    mon1 = SphereVSHMonitor3D(grid, center, r_mon1, lm_list, step_start=step_meas_start, stride=meas_stride)
    mon2 = SphereVSHMonitor3D(grid, center, r_mon2, lm_list, step_start=step_meas_start, stride=meas_stride)

    solver.run(n_steps, sources=[src], monitors=[mon1, mon2])

    res = _demodulate_vsh_floquet(
        [mon1, mon2],
        omega0=sphere.omega0,
        Omega=sphere.Omega,
        l0=l0,
        m0=m0,
        pol0=pol0,
        p=sphere.p,
        n_harmonics=n_harmonics,
        l_max=l_max,
        dx=grid.dx,
        dy=grid.dy,
        dz=grid.dz,
        dt=dt,
    )

    # Exact incident energy delivered by CW standing wave (incoming power P_in = 1/8 for psi_l)
    t_arr = (np.arange(n_steps, dtype=np.float64) + 0.5) * dt
    ramps = np.array([_smooth_ramp(float(t), t_ramp) for t in t_arr], dtype=np.float64)
    e_in_cw = float(0.125 * np.sum(ramps * ramps) * dt)

    res.update(
        {
            "grid_shape": list(grid.shape),
            "dx": float(grid.dx),
            "dt": float(dt),
            "n_steps": int(n_steps),
            "r_src": float(r_src),
            "r_mon": float(0.5 * (r_mon1 + r_mon2)),
            "dtype": str(np.dtype(dtype)),
            "polar_profile": sphere.polar_profile,
            "runtime_s": float(time.perf_counter() - t_start),
        }
    )
    if ebox is not None:
        eb = ebox.summary(solver, e_in_ref=e_in_cw)
        res["energy_balance"] = eb
        res["energy_balance_rel_err"] = float(eb["energy_balance_rel_err"])
        res["energy_balance_exact_rel_err"] = float(eb["energy_balance_exact_rel_err"])
    return res


def run_vortex_pulse_3d(
    sphere: KerrSphere3D,
    *,
    l0: int = 1,
    m0: int = +1,
    pol0: str = "TM",
    dx: float = 0.05,
    npml: int = 10,
    courant: float = 0.90,
    dtype: Any = np.float32,
    supersample: int = 2,
    fwidth: float = 0.35,
    n_cycles_total: float = 16.0,
    l_max: int = 4,
    n_harmonics: int = 2,
    pump_scale: float = 1.0,
    record_slices: bool = True,
    slice_stride: int = 4,
    cpml_params: CPMLParams3D | Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """Launch a finite-duration 3D chiral vector OAM vortex pulse (``m0 = +1`` vs ``-1``).

    Measures real-space ``E_out / E_in``, ``E_pump / E_in``, closed-box energy conservation,
    time-integrated ``TE <-> TM`` cross-polarization conversion on the outer VSH monitor shell,
    and optionally records equatorial (``xy, z=zc``) and meridional (``xz, y=yc``) slices.
    """
    t_start = time.perf_counter()
    # Size r_src strictly outside sqrt(3) * (R + 3.5*dx) so the entire closed energy box sits inside TF!
    box_half_r = sphere.R + 3.5 * float(dx)
    r_src = math.sqrt(3.0) * box_half_r + 2.0 * float(dx)
    r_mon = r_src + 2.5 * float(dx)
    r_outer_margin = (r_mon - sphere.R) + max(0.15, 2.5 * float(dx))

    ctx = _build_3d_grid_and_sphere_solver(
        sphere,
        dx=dx,
        r_outer_margin=r_outer_margin,
        npml=npml,
        courant=courant,
        dtype=dtype,
        supersample=supersample,
        pump_scale=pump_scale,
        cpml_params=cpml_params,
    )
    grid: YeeGrid3D = ctx["grid"]
    center: Tuple[float, float, float] = ctx["center"]
    cix, ciy, ciz = ctx["center_idx"]
    ade: StiffnessADE3D = ctx["ade"]
    solver: FDTD3DSolver = ctx["solver"]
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
    n_vals = np.arange(-int(n_harmonics), int(n_harmonics) + 1, dtype=int)
    unique_m = sorted(set(int(m0 + n * sphere.p) for n in n_vals))
    lm_list = [(l_i, m_i) for m_i in unique_m for l_i in range(max(1, abs(m_i)), int(l_max) + 1)]
    mon_stride = max(1, int(round(t0_cyc / (16.0 * dt))))
    mon = SphereVSHMonitor3D(grid, center, r_mon, lm_list, step_start=0, stride=mon_stride)

    eq_frames: List[np.ndarray] = []
    mer_frames: List[np.ndarray] = []
    slice_times: List[float] = []
    e_out_trace: List[float] = []
    e_pump_trace: List[float] = []
    trace_times: List[float] = []
    trace_stride = max(1, int(round(t0_cyc / (8.0 * dt))))

    for step in range(n_steps):
        solver.step(sources=[src], monitors=[mon])
        if (step + 1) % trace_stride == 0 or step == n_steps - 1:
            trace_times.append(float(step + 1) * dt)
            e_out_trace.append(float(ebox.e_out))
            e_pump_trace.append(float(ebox.e_pump))
        if record_slices and ((step + 1) % int(slice_stride) == 0):
            # Record |E| magnitude on equatorial xy (z=ciz) and meridional xz (y=ciy) planes
            ex_xy = solver.Ex[:, :, ciz]
            ey_xy = solver.Ey[:, :, ciz]
            ez_xy = solver.Ez[:, :, ciz]
            eq_frames.append(np.sqrt(ex_xy * ex_xy + ey_xy * ey_xy + ez_xy * ez_xy).astype(np.float32))
            ex_xz = solver.Ex[:, ciy, :]
            ey_xz = solver.Ey[:, ciy, :]
            ez_xz = solver.Ez[:, ciy, :]
            mer_frames.append(np.sqrt(ex_xz * ex_xz + ey_xz * ey_xz + ez_xz * ez_xz).astype(np.float32))
            slice_times.append(float(step + 1) * dt)

    e_in = src.e_in_analytic
    eb = ebox.summary(solver, e_in_ref=e_in)
    # Net outward energy across closed box = E_out_total - E_in_entered => E_out / E_in = 1 + E_net_out / E_in
    e_out_over_e_in = float(1.0 + eb["E_out"] / max(e_in, 1e-30))
    e_pump_over_e_in = float(eb["E_pump"] / max(e_in, 1e-30))
    e_diss_over_e_in = float(eb["E_diss"] / max(e_in, 1e-30))

    # Time-integrated TE vs TM scattered field energy on the outer SF spherical shell (Parseval)
    _, c_te_t, c_tm_t = mon.get_arrays()
    te_int = float(np.sum(np.abs(c_te_t) ** 2))
    tm_int = float(np.sum(np.abs(c_tm_t) ** 2))
    pol0_u = str(pol0).strip().upper()
    cross_pol_frac = float((te_int if pol0_u == "TM" else tm_int) / max(te_int + tm_int, 1e-30))

    out: Dict[str, Any] = {
        "l0": int(l0),
        "m0": int(m0),
        "pol0": pol0_u,
        "polar_profile": sphere.polar_profile,
        "grid_shape": list(grid.shape),
        "dx": float(grid.dx),
        "dt": float(dt),
        "n_steps": int(n_steps),
        "E_in_analytic": float(e_in),
        "E_net_out": float(eb["E_out"]),
        "E_out_over_E_in": e_out_over_e_in,
        "E_pump_over_E_in": e_pump_over_e_in,
        "E_diss_over_E_in": e_diss_over_e_in,
        "cross_pol_scattered_fraction": cross_pol_frac,
        "energy_balance": eb,
        "energy_balance_rel_err": float(eb["energy_balance_rel_err"]),
        "energy_balance_exact_rel_err": float(eb["energy_balance_exact_rel_err"]),
        "trace_times": trace_times,
        "e_out_trace": e_out_trace,
        "e_pump_trace": e_pump_trace,
        "runtime_s": float(time.perf_counter() - t_start),
    }
    if record_slices:
        out["equatorial_xy_frames"] = np.asarray(eq_frames, dtype=np.float32)
        out["meridional_xz_frames"] = np.asarray(mer_frames, dtype=np.float32)
        out["slice_times"] = np.asarray(slice_times, dtype=np.float64)
        out["center"] = list(center)
        out["R"] = float(sphere.R)
    return out


def run_zero_input_stability_3d(
    sphere: KerrSphere3D,
    *,
    n_pump_periods: float = 100.0,
    pump_scale: float = 1.0,
    seed: int = 42,
    seed_amplitude: float = 1.0e-4,
    dx: float = 0.06,
    npml: int = 10,
    courant: float = 0.90,
    dtype: Any = np.float32,
    supersample: int = 1,
    r_margin: float = 0.30,
    cpml_params: CPMLParams3D | Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """Seed broadband 3D random electric fields inside the sphere and evolve ``n_pump_periods`` with zero source.

    Measures late-time exponential growth/decay rate ``gamma`` (per ``1/f_0``) to certify strict
    absolute stability (``gamma < 0``) at ``1.00x`` and ``1.10x`` pump.
    """
    t_start = time.perf_counter()
    ctx = _build_3d_grid_and_sphere_solver(
        sphere,
        dx=dx,
        r_outer_margin=r_margin,
        npml=npml,
        courant=courant,
        dtype=dtype,
        supersample=supersample,
        pump_scale=pump_scale,
        cpml_params=cpml_params,
    )
    grid: YeeGrid3D = ctx["grid"]
    center: Tuple[float, float, float] = ctx["center"]
    cix, ciy, ciz = ctx["center_idx"]
    ade: StiffnessADE3D = ctx["ade"]
    solver: FDTD3DSolver = ctx["solver"]
    dt = solver.dt
    sl = ade.slices
    bsh = ade.box_shape

    # Seed broadband random 3D electric field strictly inside the active sphere bbox
    rng = np.random.default_rng(int(seed))
    amp = float(seed_amplitude)
    for comp, wp2 in zip(("Ex", "Ey", "Ez"), ade._wp2_0):
        mask = (wp2 > 1e-12)
        noise = (amp * rng.standard_normal(bsh) * mask).astype(solver.dtype)
        getattr(solver, comp)[sl] = noise

    t_pump = 2.0 * math.pi / sphere.Omega
    t0_cyc = 2.0 * math.pi / sphere.omega0
    n_steps = int(math.ceil(float(n_pump_periods) * t_pump / dt))
    sample_stride = max(1, int(round(0.5 * t_pump / dt)))
    fine_start = max(0, n_steps - int(round(20.0 * t_pump / dt)))
    fine_stride = max(1, int(round(0.08 * t_pump / dt)))

    t_norm_list: List[float] = []
    t_pump_list: List[float] = []
    e_norm_list: List[float] = []
    probe_t: List[float] = []
    probe_v: List[float] = []
    px_i = min(grid.nx - npml - 1, cix + max(1, int(round(0.5 * sphere.R / grid.dx))))

    for step in range(n_steps):
        solver.step()
        if (step + 1) % sample_stride == 0 or step == n_steps - 1:
            t_s = float(step + 1) * dt
            t_norm_list.append(t_s / t0_cyc)
            t_pump_list.append(t_s / t_pump)
            ex_b = solver.Ex[sl].astype(np.float64)
            ey_b = solver.Ey[sl].astype(np.float64)
            ez_b = solver.Ez[sl].astype(np.float64)
            en = math.sqrt(float(np.sum(ex_b * ex_b + ey_b * ey_b + ez_b * ez_b)))
            e_norm_list.append(en)
        if step >= fine_start and ((step - fine_start) % fine_stride == 0):
            probe_t.append(float(step + 1) * dt)
            probe_v.append(float(solver.Ez[px_i, ciy, ciz]))

    t_norm = np.asarray(t_norm_list, dtype=np.float64)
    t_p = np.asarray(t_pump_list, dtype=np.float64)
    en_arr = np.asarray(e_norm_list, dtype=np.float64)

    n_s = len(t_norm)
    i_l0 = int(0.45 * n_s)
    y_safe = np.maximum(en_arr[i_l0:], 1e-300)
    gamma = float(np.polyfit(t_norm[i_l0:], np.log(y_safe), 1)[0]) if len(y_safe) >= 3 else 0.0
    e_init = float(en_arr[max(0, int(0.05 * n_s))])
    e_mid = float(en_arr[n_s // 2])
    e_end = float(en_arr[-1])
    e_peak = float(np.max(en_arr[int(0.15 * n_s) :])) if n_s > 6 else float(np.max(en_arr))

    stable = bool(np.isfinite(e_end) and (gamma < 0.0) and (e_end < e_mid) and (e_end < 10.0 * max(e_init, 1e-30)))

    dom_omega_over_w0 = 0.0
    if len(probe_v) >= 16:
        pv = np.asarray(probe_v, dtype=np.float64) - float(np.mean(probe_v))
        dt_p = float(probe_t[1] - probe_t[0])
        spec = np.abs(np.fft.rfft(pv * np.hanning(len(pv))))
        freqs = np.fft.rfftfreq(len(pv), d=dt_p)
        if spec.size > 1:
            dom_omega_over_w0 = float(2.0 * math.pi * freqs[int(np.argmax(spec[1:])) + 1] / sphere.omega0)

    return {
        "stable": stable,
        "gamma": gamma,
        "gamma_per_pump_period": float(gamma * (t_pump / t0_cyc)),
        "pump_scale": float(pump_scale),
        "seed": int(seed),
        "e_norm_init": e_init,
        "e_norm_mid": e_mid,
        "e_norm_end": e_end,
        "e_norm_peak": e_peak,
        "end_over_mid": float(e_end / max(e_mid, 1e-300)),
        "dominant_omega_over_omega0": dom_omega_over_w0,
        "n_pump_periods": float(n_pump_periods),
        "grid_shape": list(grid.shape),
        "dx": float(grid.dx),
        "dt": float(dt),
        "n_steps": int(n_steps),
        "t_pump_periods": t_p.tolist(),
        "e_norm_trace": en_arr.tolist(),
        "runtime_s": float(time.perf_counter() - t_start),
    }


__all__ = [
    "KerrSphere3D",
    "SphereVSHMonitor3D",
    "SphericalMultipoleTFSF3D",
    "SphericalVortexPulseTFSF3D",
    "multipole_fields_3d",
    "rasterize_kerr_sphere_3d",
    "riccati_radial",
    "run_multipole_scattering_3d",
    "run_vortex_pulse_3d",
    "run_zero_input_stability_3d",
    "vsh_angular_basis",
]
