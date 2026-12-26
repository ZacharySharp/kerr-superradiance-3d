"""Conservative 2D TM space-time D-field FDTD & causal Lorentz ADE engine for spinning Kerr black hole analogues.

Conventions:
  - Normalized Maxwell units: ``c = eps_0 = mu_0 = 1``, ``mu == 1``, ``e^{+i*omega*t}``.
  - 2D TM_z Yee grid: ``Ez[i, j]`` at ``(i*dx, j*dy)``, ``Hx[i, j]`` at ``(i*dx, (j+0.5)*dy)``,
    ``Hy[i, j]`` at ``((i+0.5)*dx, j*dy)``.
  - Spatiotemporally modulated concentric cylinder:
        ``eps(r, theta, t) = eps_0(r) + d_eps(r) * cos(p * theta - Omega * t)``, ``sigma_e(r) >= 0``.
  - Positive ``Omega / p > 0`` rotates counter-clockwise (``+theta``):
      * ``m0 = +1`` (``e^{+i(omega0*t - theta)}``) co-rotates with the cylinder.
      * ``m0 = -1`` (``e^{+i(omega0*t + theta)}``) counter-rotates against the cylinder.
      * For a ``+x``-propagating Gaussian beam, ``impact_b > 0`` launches at ``y0 = yc - impact_b``
        (bottom grazing edge, moving in ``+x``, co-rotating, ``L_z > 0``), while ``impact_b < 0``
        launches at ``y0 = yc - impact_b > yc`` (top grazing edge, moving in ``-x``, counter-rotating).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.special import hankel1, hankel2, jv

NPMLSpec = Union[int, Tuple[int, int], Tuple[int, int, int, int]]


def _normalize_npml_2d(npml: NPMLSpec) -> Tuple[int, int, int, int]:
    """Normalize 2D PML layer counts to a 4-tuple ``(x0, x1, y0, y1)``."""
    if isinstance(npml, (int, np.integer)):
        n = int(npml)
        if n < 0:
            raise ValueError(f"npml must be non-negative, got {n}")
        return (n, n, n, n)
    if len(npml) == 2:
        nx_pml, ny_pml = int(npml[0]), int(npml[1])
        if nx_pml < 0 or ny_pml < 0:
            raise ValueError(f"npml values must be non-negative, got {npml}")
        return (nx_pml, nx_pml, ny_pml, ny_pml)
    if len(npml) == 4:
        vals = tuple(int(v) for v in npml)
        if any(v < 0 for v in vals):
            raise ValueError(f"npml values must be non-negative, got {npml}")
        return vals  # type: ignore[return-value]
    raise ValueError(f"npml must be an int, 2-tuple, or 4-tuple; got {npml!r}")


def _normalize_pol_2d(polarization: str) -> str:
    pol = str(polarization).strip().upper()
    if pol in ("TM", "TMZ"):
        return "TM"
    if pol in ("TE", "TEZ"):
        return "TE"
    raise ValueError(f"Unsupported 2D polarization {polarization!r}; expected 'TM' or 'TE'")


@dataclass
class YeeGrid:
    """Standalone 2D staggered Yee grid of shape ``(nx, ny)`` for 2D FDTD."""

    nx: int
    ny: int
    dx: float
    dy: Optional[float] = None
    npml: NPMLSpec = (15, 15)

    def __post_init__(self) -> None:
        self.nx = int(self.nx)
        self.ny = int(self.ny)
        self.dx = float(self.dx)
        self.dy = float(self.dx if self.dy is None else self.dy)
        if self.nx < 2 or self.ny < 2:
            raise ValueError(f"Grid dimensions must be >= 2, got ({self.nx}, {self.ny})")
        if self.dx <= 0 or self.dy <= 0:
            raise ValueError(f"Grid spacings must be > 0, got dx={self.dx}, dy={self.dy}")
        pml_tuple = _normalize_npml_2d(self.npml)
        pml_x0, pml_x1, pml_y0, pml_y1 = pml_tuple
        if pml_x0 + pml_x1 >= self.nx:
            raise ValueError(f"x PML layers ({pml_x0} + {pml_x1}) must be < nx ({self.nx})")
        if pml_y0 + pml_y1 >= self.ny:
            raise ValueError(f"y PML layers ({pml_y0} + {pml_y1}) must be < ny ({self.ny})")
        self.npml_tuple: Tuple[int, int, int, int] = pml_tuple
        self.npml = pml_tuple  # type: ignore[assignment]
        self.x_int: np.ndarray = np.arange(self.nx, dtype=np.float64) * self.dx
        self.x_half: np.ndarray = (np.arange(self.nx, dtype=np.float64) + 0.5) * self.dx
        self.y_int: np.ndarray = np.arange(self.ny, dtype=np.float64) * self.dy
        self.y_half: np.ndarray = (np.arange(self.ny, dtype=np.float64) + 0.5) * self.dy

    @property
    def shape(self) -> Tuple[int, int]:
        return (self.nx, self.ny)

    @property
    def size(self) -> int:
        return self.nx * self.ny

    @property
    def lx(self) -> float:
        return self.nx * self.dx

    @property
    def ly(self) -> float:
        return self.ny * self.dy

    @property
    def pml_x0(self) -> int:
        return self.npml_tuple[0]

    @property
    def pml_x1(self) -> int:
        return self.npml_tuple[1]

    @property
    def pml_y0(self) -> int:
        return self.npml_tuple[2]

    @property
    def pml_y1(self) -> int:
        return self.npml_tuple[3]

    @property
    def x_slice(self) -> slice:
        return slice(self.pml_x0, self.nx - self.pml_x1)

    @property
    def y_slice(self) -> slice:
        return slice(self.pml_y0, self.ny - self.pml_y1)

    @property
    def interior_slice(self) -> Tuple[slice, slice]:
        return (self.x_slice, self.y_slice)

    @property
    def interior_bounds(self) -> Tuple[int, int, int, int]:
        return (self.pml_x0, self.nx - self.pml_x1, self.pml_y0, self.ny - self.pml_y1)

    @property
    def nx_phys(self) -> int:
        return self.nx - self.pml_x0 - self.pml_x1

    @property
    def ny_phys(self) -> int:
        return self.ny - self.pml_y0 - self.pml_y1

    def interior_mask(self) -> np.ndarray:
        mask = np.zeros(self.shape, dtype=bool)
        mask[self.interior_slice] = True
        return mask

    def mesh_int(self) -> Tuple[np.ndarray, np.ndarray]:
        return np.meshgrid(self.x_int, self.y_int, indexing="ij")

    def mesh_half(self) -> Tuple[np.ndarray, np.ndarray]:
        return np.meshgrid(self.x_half, self.y_half, indexing="ij")


@dataclass
class CPMLParams:
    """Parameters for polynomial-graded Recursive Convolutional PML (CPML)."""

    m: float = 3.0
    sigma_scale: float = 1.1
    kappa_max: float = 1.0
    alpha_max: float = 0.08
    alpha_order: float = 1.0

    @classmethod
    def coerce(cls, params: "CPMLParams | Mapping[str, Any] | None") -> "CPMLParams":
        if params is None:
            return cls()
        if isinstance(params, cls):
            return params
        if isinstance(params, Mapping):
            return cls(**params)
        raise TypeError(f"Expected CPMLParams, mapping, or None; got {type(params)!r}")


def _cpml_1d_coeffs(
    n: int,
    du: float,
    npml_low: int,
    npml_high: int,
    dt: float,
    cfg: CPMLParams,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute staggered 1D CPML update coefficients."""
    u_int = np.arange(n, dtype=np.float64) * du
    u_half = (np.arange(n, dtype=np.float64) + 0.5) * du
    l_low = float(npml_low) * du
    l_high = float(npml_high) * du
    u_iface_low = float(npml_low) * du
    u_iface_high = float(n - npml_high) * du
    sigma_opt = cfg.sigma_scale * 0.8 * (cfg.m + 1.0) / du

    def _eval(u_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        sigma = np.zeros_like(u_arr)
        kappa = np.ones_like(u_arr)
        alpha = np.zeros_like(u_arr)
        if l_low > 0.0:
            mask = u_arr < u_iface_low
            if np.any(mask):
                d_norm = np.clip((u_iface_low - u_arr[mask]) / l_low, 0.0, 1.0)
                sigma[mask] = sigma_opt * (d_norm ** cfg.m)
                kappa[mask] = 1.0 + (cfg.kappa_max - 1.0) * (d_norm ** cfg.m)
                alpha[mask] = cfg.alpha_max * ((1.0 - d_norm) ** cfg.alpha_order)
        if l_high > 0.0:
            mask = u_arr > u_iface_high
            if np.any(mask):
                d_norm = np.clip((u_arr[mask] - u_iface_high) / l_high, 0.0, 1.0)
                sigma[mask] = sigma_opt * (d_norm ** cfg.m)
                kappa[mask] = 1.0 + (cfg.kappa_max - 1.0) * (d_norm ** cfg.m)
                alpha[mask] = cfg.alpha_max * ((1.0 - d_norm) ** cfg.alpha_order)
        b = np.exp(-((sigma / kappa) + alpha) * dt)
        a = np.zeros_like(u_arr)
        nz = sigma > 0.0
        if np.any(nz):
            denom = sigma[nz] * kappa[nz] + (kappa[nz] ** 2) * alpha[nz]
            a[nz] = (sigma[nz] / denom) * (b[nz] - 1.0)
        return b, a, 1.0 / kappa

    b_int, a_int, inv_k_int = _eval(u_int)
    b_half, a_half, inv_k_half = _eval(u_half)
    return b_int, a_int, inv_k_int, b_half, a_half, inv_k_half


class CPMLState:
    """Vectorized 2D CPML auxiliary fields and recursive-convolution updates."""

    def __init__(
        self,
        grid: YeeGrid,
        dt: float,
        polarization: str = "TM",
        params: CPMLParams | Mapping[str, Any] | None = None,
        npml: Union[int, Tuple[int, int], Tuple[int, int, int, int], None] = None,
    ) -> None:
        self.grid = grid
        self.dt = float(dt)
        self.polarization = _normalize_pol_2d(polarization)
        self.params = CPMLParams.coerce(params)
        self.npml = grid.npml_tuple if npml is None else _normalize_npml_2d(npml)

        bx_i, ax_i, ikx_i, bx_h, ax_h, ikx_h = _cpml_1d_coeffs(
            grid.nx, grid.dx, self.npml[0], self.npml[1], self.dt, self.params
        )
        by_i, ay_i, iky_i, by_h, ay_h, iky_h = _cpml_1d_coeffs(
            grid.ny, grid.dy, self.npml[2], self.npml[3], self.dt, self.params
        )
        self.bx_int = bx_i[:, None]
        self.ax_int = ax_i[:, None]
        self.inv_kx_int = ikx_i[:, None]
        self.bx_half = bx_h[:, None]
        self.ax_half = ax_h[:, None]
        self.inv_kx_half = ikx_h[:, None]
        self.by_int = by_i[None, :]
        self.ay_int = ay_i[None, :]
        self.inv_ky_int = iky_i[None, :]
        self.by_half = by_h[None, :]
        self.ay_half = ay_h[None, :]
        self.inv_ky_half = iky_h[None, :]

        px0, px1, py0, py1 = self.npml
        self.x_strips = tuple(
            sl for sl in (
                slice(0, px0) if px0 > 0 else None,
                slice(grid.nx - px1, grid.nx) if px1 > 0 else None,
            )
            if sl is not None
        )
        self.y_strips = tuple(
            sl for sl in (
                slice(0, py0) if py0 > 0 else None,
                slice(grid.ny - py1, grid.ny) if py1 > 0 else None,
            )
            if sl is not None
        )

        shape = grid.shape
        if self.polarization == "TM":
            self.psi_hx_y = np.zeros(shape, dtype=np.float64)
            self.psi_hy_x = np.zeros(shape, dtype=np.float64)
            self.psi_ez_x = np.zeros(shape, dtype=np.float64)
            self.psi_ez_y = np.zeros(shape, dtype=np.float64)
        else:
            self.psi_hz_x = np.zeros(shape, dtype=np.float64)
            self.psi_hz_y = np.zeros(shape, dtype=np.float64)
            self.psi_ex_y = np.zeros(shape, dtype=np.float64)
            self.psi_ey_x = np.zeros(shape, dtype=np.float64)

    def reset(self) -> None:
        if self.polarization == "TM":
            self.psi_hx_y.fill(0.0)
            self.psi_hy_x.fill(0.0)
            self.psi_ez_x.fill(0.0)
            self.psi_ez_y.fill(0.0)
        else:
            self.psi_hz_x.fill(0.0)
            self.psi_hz_y.fill(0.0)
            self.psi_ex_y.fill(0.0)
            self.psi_ey_x.fill(0.0)

    def stretch_x_int(self, d_dx: np.ndarray, psi: np.ndarray) -> np.ndarray:
        for sl in self.x_strips:
            psi[sl, :] = self.bx_int[sl, :] * psi[sl, :] + self.ax_int[sl, :] * d_dx[sl, :]
        return self.inv_kx_int * d_dx + psi

    def stretch_x_half(self, d_dx: np.ndarray, psi: np.ndarray) -> np.ndarray:
        for sl in self.x_strips:
            psi[sl, :] = self.bx_half[sl, :] * psi[sl, :] + self.ax_half[sl, :] * d_dx[sl, :]
        return self.inv_kx_half * d_dx + psi

    def stretch_y_int(self, d_dy: np.ndarray, psi: np.ndarray) -> np.ndarray:
        for sl in self.y_strips:
            psi[:, sl] = self.by_int[:, sl] * psi[:, sl] + self.ay_int[:, sl] * d_dy[:, sl]
        return self.inv_ky_int * d_dy + psi

    def stretch_y_half(self, d_dy: np.ndarray, psi: np.ndarray) -> np.ndarray:
        for sl in self.y_strips:
            psi[:, sl] = self.by_half[:, sl] * psi[:, sl] + self.ay_half[:, sl] * d_dy[:, sl]
        return self.inv_ky_half * d_dy + psi



# ---------------------------------------------------------------------------
# Material Specification & 4x4 Sub-Pixel Supersampling
# ---------------------------------------------------------------------------


@dataclass
class KerrCylinder2D:
    """Concentric layered 2D spinning Kerr-analogue cylinder specification."""

    r_edges: np.ndarray
    eps0_layers: np.ndarray
    deps_layers: np.ndarray
    sigma_layers: np.ndarray
    p: int = 2
    Omega: float = 1.8 * 2.0 * math.pi
    omega0: float = 2.0 * math.pi
    d_omega_res_sq_layers: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.r_edges = np.asarray(self.r_edges, dtype=np.float64).ravel()
        self.eps0_layers = np.asarray(self.eps0_layers, dtype=np.float64).ravel()
        self.deps_layers = np.asarray(self.deps_layers, dtype=np.float64).ravel()
        self.sigma_layers = np.asarray(self.sigma_layers, dtype=np.float64).ravel()
        if self.d_omega_res_sq_layers is not None:
            self.d_omega_res_sq_layers = np.asarray(self.d_omega_res_sq_layers, dtype=np.float64).ravel()
        self.p = int(self.p)
        self.Omega = float(self.Omega)
        self.omega0 = float(self.omega0)

        n = len(self.r_edges)
        if n < 1:
            raise ValueError("r_edges must have at least 1 layer")
        if not (len(self.eps0_layers) == len(self.deps_layers) == len(self.sigma_layers) == n):
            raise ValueError("r_edges, eps0_layers, deps_layers, and sigma_layers must have identical length")
        if self.d_omega_res_sq_layers is not None and len(self.d_omega_res_sq_layers) != n:
            raise ValueError("d_omega_res_sq_layers must have the same length as r_edges")
        if np.any(self.r_edges <= 0.0) or (n > 1 and np.any(np.diff(self.r_edges) <= 0.0)):
            raise ValueError("r_edges must be strictly positive and strictly increasing")
        if np.any(self.sigma_layers < 0.0):
            raise ValueError(f"sigma_layers must be >= 0 (strictly passive), got min={np.min(self.sigma_layers)}")
        if np.any(self.eps0_layers < 1.0 - 1e-12):
            raise ValueError(f"eps0_layers must be >= 1.0, got min={np.min(self.eps0_layers)}")
        min_eps_inst = float(np.min(self.eps0_layers - np.abs(self.deps_layers)))
        if self.d_omega_res_sq_layers is None and min_eps_inst < 1.0 - 1e-12:
            raise ValueError(
                f"Instantaneous permittivity eps_0 - |d_eps| must be >= 1.0 everywhere, got min={min_eps_inst:.6f}"
            )
        if self.omega0 <= 0.0:
            raise ValueError(f"omega0 must be > 0, got {self.omega0}")

    @property
    def R(self) -> float:
        return float(self.r_edges[-1])

    @property
    def eps_min_global(self) -> float:
        if self.d_omega_res_sq_layers is not None:
            return float(min(1.0, float(np.min(self.eps0_layers))))
        return float(min(1.0, float(np.min(self.eps0_layers - np.abs(self.deps_layers)))))

    def with_omega_mod(self, Omega: float) -> "KerrCylinder2D":
        return KerrCylinder2D(
            r_edges=self.r_edges.copy(),
            eps0_layers=self.eps0_layers.copy(),
            deps_layers=self.deps_layers.copy(),
            sigma_layers=self.sigma_layers.copy(),
            p=self.p,
            Omega=float(Omega),
            omega0=self.omega0,
            d_omega_res_sq_layers=None if self.d_omega_res_sq_layers is None else self.d_omega_res_sq_layers.copy(),
        )

    @classmethod
    def from_npz(
        cls,
        path: Union[str, Path],
        *,
        Omega: Optional[float] = None,
        omega0: Optional[float] = None,
        p: Optional[int] = None,
    ) -> "KerrCylinder2D":
        data = np.load(Path(path), allow_pickle=False)
        r_edges = np.asarray(data["r_edges"], dtype=np.float64)
        eps0 = np.asarray(
            data["eps0_layers"] if "eps0_layers" in data else data["eps_0_layers"],
            dtype=np.float64,
        )
        if "deps_layers" in data:
            deps = np.asarray(data["deps_layers"], dtype=np.float64)
        elif "d_eps_layers" in data:
            deps = np.asarray(data["d_eps_layers"], dtype=np.float64)
        else:
            deps = np.zeros_like(eps0)
        if "sigma_layers" in data:
            sigma = np.asarray(data["sigma_layers"], dtype=np.float64)
        elif "sigma_e_layers" in data:
            sigma = np.asarray(data["sigma_e_layers"], dtype=np.float64)
        else:
            sigma = np.zeros_like(eps0)
        dwres2 = None
        if "d_omega_res_sq_layers" in data:
            dwres2 = np.asarray(data["d_omega_res_sq_layers"], dtype=np.float64)
        elif "dwres2_layers" in data:
            dwres2 = np.asarray(data["dwres2_layers"], dtype=np.float64)

        w0 = float(data["omega0"]) if (omega0 is None and "omega0" in data) else float(omega0 or 2.0 * math.pi)
        om = float(data["Omega"]) if (Omega is None and "Omega" in data) else float(Omega if Omega is not None else 1.8 * w0)
        p_val = int(data["p"]) if (p is None and "p" in data) else int(p if p is not None else 2)
        return cls(
            r_edges=r_edges,
            eps0_layers=eps0,
            deps_layers=deps,
            sigma_layers=sigma,
            p=p_val,
            Omega=om,
            omega0=w0,
            d_omega_res_sq_layers=dwres2,
        )


def _rasterize_kerr_cylinder(
    grid: YeeGrid,
    center: Tuple[float, float],
    cyl: KerrCylinder2D,
    supersample: int = 4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize concentric modulated cylinder onto ``Ez`` nodes with ``S x S`` sub-pixel averaging.

    Returns ``(eps0_grid, sigma_grid, c_cos_grid, c_sin_grid)`` where:
        ``eps(x, y, t) = eps0_grid + cos(Omega * t) * c_cos_grid + sin(Omega * t) * c_sin_grid``
    """
    ss = max(1, int(supersample))
    offs = (np.arange(ss, dtype=np.float64) + 0.5) / ss - 0.5
    xc, yc = float(center[0]), float(center[1])
    x0 = grid.x_int - xc
    y0 = grid.y_int - yc

    n_layers = len(cyl.r_edges)
    eps0_ext = np.append(cyl.eps0_layers, 1.0)
    deps_ext = np.append(cyl.deps_layers, 0.0)
    sig_ext = np.append(cyl.sigma_layers, 0.0)

    eps0_acc = np.zeros(grid.shape, dtype=np.float64)
    sig_acc = np.zeros(grid.shape, dtype=np.float64)
    ccos_acc = np.zeros(grid.shape, dtype=np.float64)
    csin_acc = np.zeros(grid.shape, dtype=np.float64)

    inv_n = 1.0 / float(ss * ss)
    p = int(cyl.p)

    # Loop only over small supersample offsets (<= 16 iterations), 100% vectorized over grid
    for ox in offs:
        xs = (x0 + ox * grid.dx)[:, None]
        xs2 = xs * xs
        for oy in offs:
            ys = (y0 + oy * grid.dy)[None, :]
            r_sub = np.sqrt(xs2 + ys * ys)
            idx = np.searchsorted(cyl.r_edges, r_sub, side="left")
            idx = np.minimum(idx, n_layers)

            eps0_acc += eps0_ext[idx]
            sig_acc += sig_ext[idx]

            de = deps_ext[idx]
            if np.any(de != 0.0):
                theta = np.arctan2(ys, xs)
                pt = float(p) * theta
                ccos_acc += de * np.cos(pt)
                csin_acc += de * np.sin(pt)

    eps0_acc *= inv_n
    sig_acc *= inv_n
    ccos_acc *= inv_n
    csin_acc *= inv_n
    return eps0_acc, sig_acc, ccos_acc, csin_acc


def _rasterize_stiffness_cylinder(
    grid: YeeGrid,
    center: Tuple[float, float],
    cyl: KerrCylinder2D,
    wp2_0_layers: np.ndarray,
    dwres2_layers: np.ndarray,
    sigma_rem_layers: np.ndarray,
    supersample: int = 4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize Hamiltonian stiffness-ADE fields ``(wp2_0, sigma_rem, dwres2_cos, dwres2_sin)``."""
    ss = max(1, int(supersample))
    offs = (np.arange(ss, dtype=np.float64) + 0.5) / ss - 0.5
    xc, yc = float(center[0]), float(center[1])
    x0 = grid.x_int - xc
    y0 = grid.y_int - yc

    n_layers = len(cyl.r_edges)
    wp2_ext = np.append(wp2_0_layers, 0.0)
    dw_ext = np.append(dwres2_layers, 0.0)
    sig_ext = np.append(sigma_rem_layers, 0.0)

    wp2_acc = np.zeros(grid.shape, dtype=np.float64)
    sig_acc = np.zeros(grid.shape, dtype=np.float64)
    dw_w_cos_acc = np.zeros(grid.shape, dtype=np.float64)
    dw_w_sin_acc = np.zeros(grid.shape, dtype=np.float64)

    inv_n = 1.0 / float(ss * ss)
    p = int(cyl.p)

    for ox in offs:
        xs = (x0 + ox * grid.dx)[:, None]
        xs2 = xs * xs
        for oy in offs:
            ys = (y0 + oy * grid.dy)[None, :]
            r_sub = np.sqrt(xs2 + ys * ys)
            idx = np.searchsorted(cyl.r_edges, r_sub, side="left")
            idx = np.minimum(idx, n_layers)

            wp_s = wp2_ext[idx]
            wp2_acc += wp_s
            sig_acc += sig_ext[idx]

            dw_s = dw_ext[idx]
            if np.any(dw_s != 0.0):
                theta = np.arctan2(ys, xs)
                pt = float(p) * theta
                w_dw = wp_s * dw_s
                dw_w_cos_acc += w_dw * np.cos(pt)
                dw_w_sin_acc += w_dw * np.sin(pt)

    nz = wp2_acc > 1e-12
    dw_cos = np.zeros(grid.shape, dtype=np.float64)
    dw_sin = np.zeros(grid.shape, dtype=np.float64)
    if np.any(nz):
        dw_cos[nz] = dw_w_cos_acc[nz] / wp2_acc[nz]
        dw_sin[nz] = dw_w_sin_acc[nz] / wp2_acc[nz]

    wp2_acc *= inv_n
    sig_acc *= inv_n
    return wp2_acc, sig_acc, dw_cos, dw_sin


# ---------------------------------------------------------------------------
# Smooth Turn-On Envelope & Circular Chiral TF/SF Contour
# ---------------------------------------------------------------------------


def _smooth_ramp(t: float, t_ramp: float) -> float:
    """C^2 quintic turn-on ramp from 0 to 1 over ``[0, t_ramp]``."""
    if t_ramp <= 0.0 or t >= t_ramp:
        return 1.0
    if t <= 0.0:
        return 0.0
    u = t / t_ramp
    return float((u ** 3) * (10.0 + u * (-15.0 + 6.0 * u)))


def _cylindrical_bessel_fields(
    x: np.ndarray,
    y: np.ndarray,
    xc: float,
    yc: float,
    k0: float,
    omega0: float,
    m0: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact complex TM_z fields ``(Ez, Hx, Hy)`` of regular standing wave ``J_{m0}(k0*r)*exp(-i*m0*theta)``."""
    dx = x - xc
    dy = y - yc
    r = np.hypot(dx, dy)
    theta = np.arctan2(dy, dx)
    kr = k0 * r
    phase = np.exp(-1j * float(m0) * theta)

    jm = jv(m0, kr)
    jm_p = 0.5 * (jv(m0 - 1, kr) - jv(m0 + 1, kr))
    ez = jm * phase

    cos_t = np.where(r > 1e-14, dx / np.maximum(r, 1e-14), 1.0)
    sin_t = np.where(r > 1e-14, dy / np.maximum(r, 1e-14), 0.0)

    d_dr = k0 * jm_p * phase
    inv_r_d_dt = np.where(r > 1e-14, (-1j * float(m0) / np.maximum(r, 1e-14)) * ez, 0.0j)

    dez_dx = cos_t * d_dr - sin_t * inv_r_d_dt
    dez_dy = sin_t * d_dr + cos_t * inv_r_d_dt

    # Under e^{+i*omega*t}: curl E = -i*omega*H => Hx = +(i/omega)*dEz/dy, Hy = -(i/omega)*dEz/dx
    hx = (1j / omega0) * dez_dy
    hy = (-1j / omega0) * dez_dx
    return ez, hx, hy


def _yee_k_num(omega0: float, dx: float, dt: float) -> float:
    """Azimuthally averaged 2D Yee numerical wavenumber matching ``omega0`` on grid ``(dx, dt)``."""
    # Exact 2D Yee dispersion along theta=pi/8 (midpoint between 0 and pi/4 anisotropy)
    rhs = (math.sin(0.5 * omega0 * dt) / dt) ** 2
    k = omega0
    c8 = math.cos(math.pi / 8.0)
    s8 = math.sin(math.pi / 8.0)
    inv_dx2 = 1.0 / (dx * dx)
    for _ in range(8):
        kx = 0.5 * k * c8 * dx
        ky = 0.5 * k * s8 * dx
        f = (math.sin(kx) ** 2 + math.sin(ky) ** 2) * inv_dx2 - rhs
        df = (math.sin(2.0 * kx) * 0.5 * c8 + math.sin(2.0 * ky) * 0.5 * s8) / dx
        if abs(df) < 1e-15:
            break
        k -= f / df
    return float(k)


class CircularChiralTFSF:
    """Closed circular TF/SF Huygens contour injecting pure chiral Bessel wave ``J_{m0}(k r) e^{i(w0 t - m0 theta)}``."""

    def __init__(
        self,
        grid: YeeGrid,
        center: Tuple[float, float],
        r_src: float,
        omega0: float,
        m0: int,
        dt: float,
        t_ramp: float,
        amplitude: float = 1.0,
        use_yee_k: bool = True,
    ) -> None:
        self.omega0 = float(omega0)
        self.m0 = int(m0)
        self.t_ramp = float(t_ramp)
        self.amplitude = float(amplitude)
        self.r_src = float(r_src)
        self.k_eff = _yee_k_num(self.omega0, grid.dx, dt) if use_yee_k else self.omega0

        xc, yc = float(center[0]), float(center[1])
        xe, ye = np.meshgrid(grid.x_int, grid.y_int, indexing="ij")
        xh, yh = np.meshgrid(grid.x_int, grid.y_half, indexing="ij")
        xyx, xyy = np.meshgrid(grid.x_half, grid.y_int, indexing="ij")

        m_ez = (np.hypot(xe - xc, ye - yc) <= r_src).astype(np.int8)
        m_hx = (np.hypot(xh - xc, yh - yc) <= r_src).astype(np.int8)
        m_hy = (np.hypot(xyx - xc, xyy - yc) <= r_src).astype(np.int8)

        # Precompute exact sparse TF/SF boundary edge couplings
        inv_dx = 1.0 / grid.dx
        inv_dy = 1.0 / grid.dy

        # 1) Hx corrections from Ez:
        #    dHx[i, j] = -(dt/dy) * ((m_hx[i,j] - m_ez[i,j+1])*Ez_inc[i,j+1] - (m_hx[i,j] - m_ez[i,j])*Ez_inc[i,j])
        hx_coeff_p = np.zeros(grid.shape, dtype=np.float64)
        hx_coeff_p[:, :-1] = -(m_hx[:, :-1] - m_ez[:, 1:]) * inv_dy
        hx_coeff_0 = (m_hx - m_ez) * inv_dy

        # Collect non-zero Hx boundary terms
        nz_hp = np.argwhere(hx_coeff_p != 0.0)
        nz_h0 = np.argwhere(hx_coeff_0 != 0.0)
        hx_i = np.concatenate([nz_hp[:, 0], nz_h0[:, 0]]) if (len(nz_hp) + len(nz_h0)) else np.empty(0, dtype=int)
        hx_j = np.concatenate([nz_hp[:, 1], nz_h0[:, 1]]) if (len(nz_hp) + len(nz_h0)) else np.empty(0, dtype=int)
        ez_x_for_hx = np.concatenate([xe[nz_hp[:, 0], nz_hp[:, 1] + 1], xe[nz_h0[:, 0], nz_h0[:, 1]]])
        ez_y_for_hx = np.concatenate([ye[nz_hp[:, 0], nz_hp[:, 1] + 1], ye[nz_h0[:, 0], nz_h0[:, 1]]])
        hx_w = np.concatenate([hx_coeff_p[nz_hp[:, 0], nz_hp[:, 1]], hx_coeff_0[nz_h0[:, 0], nz_h0[:, 1]]])
        ez_c_hx, _, _ = _cylindrical_bessel_fields(ez_x_for_hx, ez_y_for_hx, xc, yc, self.k_eff, self.omega0, self.m0)
        self._hx_i = hx_i
        self._hx_j = hx_j
        self._hx_amp = self.amplitude * hx_w * ez_c_hx

        # 2) Hy corrections from Ez:
        #    dHy[i, j] = +(dt/dx) * ((m_hy[i,j] - m_ez[i+1,j])*Ez_inc[i+1,j] - (m_hy[i,j] - m_ez[i,j])*Ez_inc[i,j])
        hy_coeff_p = np.zeros(grid.shape, dtype=np.float64)
        hy_coeff_p[:-1, :] = (m_hy[:-1, :] - m_ez[1:, :]) * inv_dx
        hy_coeff_0 = -(m_hy - m_ez) * inv_dx

        nz_yp = np.argwhere(hy_coeff_p != 0.0)
        nz_y0 = np.argwhere(hy_coeff_0 != 0.0)
        hy_i = np.concatenate([nz_yp[:, 0], nz_y0[:, 0]])
        hy_j = np.concatenate([nz_yp[:, 1], nz_y0[:, 1]])
        ez_x_for_hy = np.concatenate([xe[nz_yp[:, 0] + 1, nz_yp[:, 1]], xe[nz_y0[:, 0], nz_y0[:, 1]]])
        ez_y_for_hy = np.concatenate([ye[nz_yp[:, 0] + 1, nz_yp[:, 1]], ye[nz_y0[:, 0], nz_y0[:, 1]]])
        hy_w = np.concatenate([hy_coeff_p[nz_yp[:, 0], nz_yp[:, 1]], hy_coeff_0[nz_y0[:, 0], nz_y0[:, 1]]])
        ez_c_hy, _, _ = _cylindrical_bessel_fields(ez_x_for_hy, ez_y_for_hy, xc, yc, self.k_eff, self.omega0, self.m0)
        self._hy_i = hy_i
        self._hy_j = hy_j
        self._hy_amp = self.amplitude * hy_w * ez_c_hy

        # 3) Dz corrections from Hy and Hx:
        #    dDz[i,j] = +(dt/dx)*((m_ez[i,j]-m_hy[i,j])*Hy_inc[i,j] - (m_ez[i,j]-m_hy[i-1,j])*Hy_inc[i-1,j])
        #               -(dt/dy)*((m_ez[i,j]-m_hx[i,j])*Hx_inc[i,j] - (m_ez[i,j]-m_hx[i,j-1])*Hx_inc[i,j-1])
        dz_y0 = (m_ez - m_hy) * inv_dx
        dz_ym = np.zeros(grid.shape, dtype=np.float64)
        dz_ym[1:, :] = -(m_ez[1:, :] - m_hy[:-1, :]) * inv_dx
        dz_x0 = -(m_ez - m_hx) * inv_dy
        dz_xm = np.zeros(grid.shape, dtype=np.float64)
        dz_xm[:, 1:] = (m_ez[:, 1:] - m_hx[:, :-1]) * inv_dy

        parts_i: List[np.ndarray] = []
        parts_j: List[np.ndarray] = []
        parts_amp: List[np.ndarray] = []

        for coeff, gx, gy, shift_i, shift_j, is_hx in (
            (dz_y0, xyx, xyy, 0, 0, False),
            (dz_ym, xyx, xyy, -1, 0, False),
            (dz_x0, xh, yh, 0, 0, True),
            (dz_xm, xh, yh, 0, -1, True),
        ):
            nz = np.argwhere(coeff != 0.0)
            if len(nz) == 0:
                continue
            ii = nz[:, 0]
            jj = nz[:, 1]
            px = gx[ii + shift_i, jj + shift_j]
            py = gy[ii + shift_i, jj + shift_j]
            _, hx_c, hy_c = _cylindrical_bessel_fields(px, py, xc, yc, self.k_eff, self.omega0, self.m0)
            h_comp = hx_c if is_hx else hy_c
            parts_i.append(ii)
            parts_j.append(jj)
            parts_amp.append(self.amplitude * coeff[ii, jj] * h_comp)

        self._dz_i = np.concatenate(parts_i)
        self._dz_j = np.concatenate(parts_j)
        self._dz_amp = np.concatenate(parts_amp)

    def inject_h(self, hx: np.ndarray, hy: np.ndarray, t_e: float, dt: float) -> None:
        env = _smooth_ramp(t_e, self.t_ramp) * np.exp(1j * self.omega0 * t_e)
        if self._hx_i.size > 0:
            np.add.at(hx, (self._hx_i, self._hx_j), dt * np.real(self._hx_amp * env))
        if self._hy_i.size > 0:
            np.add.at(hy, (self._hy_i, self._hy_j), dt * np.real(self._hy_amp * env))

    def dz_rhs(self, t_h: float, dt: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        env = _smooth_ramp(t_h, self.t_ramp) * np.exp(1j * self.omega0 * t_h)
        return self._dz_i, self._dz_j, dt * np.real(self._dz_amp * env)

    def incident_power(self, t: float) -> float:
        """Exact time-averaged incoming cylindrical power ``(w(t)*A)^2 / (2*omega0)``."""
        w = _smooth_ramp(t, self.t_ramp) * self.amplitude
        return float((w * w) / (2.0 * self.omega0))


def _cylindrical_hankel1_fields(
    x: np.ndarray,
    y: np.ndarray,
    xc: float,
    yc: float,
    k0: float,
    omega0: float,
    m0: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact complex TM_z fields ``(Ez, Hx, Hy)`` of incoming wave ``0.5*H_{m0}^{(1)}(k0*r)*exp(-i*m0*theta)``."""
    dx = x - xc
    dy = y - yc
    r = np.hypot(dx, dy)
    theta = np.arctan2(dy, dx)
    kr = k0 * np.maximum(r, 1e-12)
    phase = np.exp(-1j * float(m0) * theta)

    h1 = hankel1(m0, kr)
    h1_p = 0.5 * (hankel1(m0 - 1, kr) - hankel1(m0 + 1, kr))
    ez = 0.5 * h1 * phase

    cos_t = np.where(r > 1e-14, dx / np.maximum(r, 1e-14), 1.0)
    sin_t = np.where(r > 1e-14, dy / np.maximum(r, 1e-14), 0.0)

    d_dr = 0.5 * k0 * h1_p * phase
    inv_r_d_dt = np.where(r > 1e-14, (-1j * float(m0) / np.maximum(r, 1e-14)) * ez, 0.0j)

    dez_dx = cos_t * d_dr - sin_t * inv_r_d_dt
    dez_dy = sin_t * d_dr + cos_t * inv_r_d_dt

    hx = (1j / omega0) * dez_dy
    hy = (-1j / omega0) * dez_dx
    return ez, hx, hy


class InwardChiralPulseTFSF:
    """Unidirectional inward circular TF/SF contour launching a Gaussian-enveloped chiral spiral pulse.

    Uses multi-frequency Maxwell-exact ``0.5 * H_{m0}^{(1)}(k(omega)*r) * exp(i*(omega*t - m0*theta))``
    spectral quadrature so exterior ``r > r_src`` receives zero direct launch leakage and sees ONLY
    the reflected/superradiant outgoing spiral rebound.
    """

    def __init__(
        self,
        grid: YeeGrid,
        center: Tuple[float, float],
        r_src: float,
        omega0: float,
        m0: int,
        dt: float,
        pulse_fwidth_ratio: float = 0.05,
        t0_pulse: Optional[float] = None,
        amplitude: float = 1.0,
        n_quad: int = 31,
        use_yee_k: bool = True,
    ) -> None:
        self.omega0 = float(omega0)
        self.m0 = int(m0)
        self.r_src = float(r_src)
        self.amplitude = float(amplitude)
        self.sigma_w = float(pulse_fwidth_ratio) * self.omega0
        if self.sigma_w <= 0.0:
            raise ValueError(f"pulse_fwidth_ratio must be > 0, got {pulse_fwidth_ratio}")
        self.tau = 1.0 / self.sigma_w
        self.t0_pulse = float(3.4 * self.tau) if t0_pulse is None else float(t0_pulse)

        w_lo = max(0.25 * self.omega0, self.omega0 - 4.5 * self.sigma_w)
        w_hi = self.omega0 + 4.5 * self.sigma_w
        nq = max(15, int(n_quad))
        self.omega_q = np.linspace(w_lo, w_hi, nq, dtype=np.float64)
        dw = float(self.omega_q[1] - self.omega_q[0])
        gauss_w = (dw / (math.sqrt(2.0 * math.pi) * self.sigma_w)) * np.exp(
            -0.5 * (((self.omega_q - self.omega0) / self.sigma_w) ** 2)
        )
        self.weights_q = self.amplitude * gauss_w * np.exp(-1j * self.omega_q * self.t0_pulse)
        self.k_q = np.array(
            [_yee_k_num(float(wq), grid.dx, dt) if use_yee_k else float(wq) for wq in self.omega_q],
            dtype=np.float64,
        )

        # Exact incoming radial wave coefficients at r = r_src for instantaneous P_in(t)
        h1_r = hankel1(self.m0, self.k_q * self.r_src)
        h1_p_r = 0.5 * (hankel1(self.m0 - 1, self.k_q * self.r_src) - hankel1(self.m0 + 1, self.k_q * self.r_src))
        self._a_in_q = self.weights_q * (0.5 * h1_r)
        self._b_in_q = self.weights_q * (0.5 * (-1j * self.k_q / self.omega_q) * h1_p_r)

        xc, yc = float(center[0]), float(center[1])
        xe, ye = np.meshgrid(grid.x_int, grid.y_int, indexing="ij")
        xh, yh = np.meshgrid(grid.x_int, grid.y_half, indexing="ij")
        xyx, xyy = np.meshgrid(grid.x_half, grid.y_int, indexing="ij")

        m_ez = (np.hypot(xe - xc, ye - yc) <= r_src).astype(np.int8)
        m_hx = (np.hypot(xh - xc, yh - yc) <= r_src).astype(np.int8)
        m_hy = (np.hypot(xyx - xc, xyy - yc) <= r_src).astype(np.int8)

        inv_dx = 1.0 / grid.dx
        inv_dy = 1.0 / grid.dy

        # 1) Hx boundary couplings
        hx_coeff_p = np.zeros(grid.shape, dtype=np.float64)
        hx_coeff_p[:, :-1] = -(m_hx[:, :-1] - m_ez[:, 1:]) * inv_dy
        hx_coeff_0 = (m_hx - m_ez) * inv_dy
        nz_hp = np.argwhere(hx_coeff_p != 0.0)
        nz_h0 = np.argwhere(hx_coeff_0 != 0.0)
        self._hx_i = np.concatenate([nz_hp[:, 0], nz_h0[:, 0]])
        self._hx_j = np.concatenate([nz_hp[:, 1], nz_h0[:, 1]])
        ez_x_hx = np.concatenate([xe[nz_hp[:, 0], nz_hp[:, 1] + 1], xe[nz_h0[:, 0], nz_h0[:, 1]]])
        ez_y_hx = np.concatenate([ye[nz_hp[:, 0], nz_hp[:, 1] + 1], ye[nz_h0[:, 0], nz_h0[:, 1]]])
        hx_w = np.concatenate([hx_coeff_p[nz_hp[:, 0], nz_hp[:, 1]], hx_coeff_0[nz_h0[:, 0], nz_h0[:, 1]]])

        # 2) Hy boundary couplings
        hy_coeff_p = np.zeros(grid.shape, dtype=np.float64)
        hy_coeff_p[:-1, :] = (m_hy[:-1, :] - m_ez[1:, :]) * inv_dx
        hy_coeff_0 = -(m_hy - m_ez) * inv_dx
        nz_yp = np.argwhere(hy_coeff_p != 0.0)
        nz_y0 = np.argwhere(hy_coeff_0 != 0.0)
        self._hy_i = np.concatenate([nz_yp[:, 0], nz_y0[:, 0]])
        self._hy_j = np.concatenate([nz_yp[:, 1], nz_y0[:, 1]])
        ez_x_hy = np.concatenate([xe[nz_yp[:, 0] + 1, nz_yp[:, 1]], xe[nz_y0[:, 0], nz_y0[:, 1]]])
        ez_y_hy = np.concatenate([ye[nz_yp[:, 0] + 1, nz_yp[:, 1]], ye[nz_y0[:, 0], nz_y0[:, 1]]])
        hy_w = np.concatenate([hy_coeff_p[nz_yp[:, 0], nz_yp[:, 1]], hy_coeff_0[nz_y0[:, 0], nz_y0[:, 1]]])

        # 3) Dz boundary couplings
        dz_y0 = (m_ez - m_hy) * inv_dx
        dz_ym = np.zeros(grid.shape, dtype=np.float64)
        dz_ym[1:, :] = -(m_ez[1:, :] - m_hy[:-1, :]) * inv_dx
        dz_x0 = -(m_ez - m_hx) * inv_dy
        dz_xm = np.zeros(grid.shape, dtype=np.float64)
        dz_xm[:, 1:] = (m_ez[:, 1:] - m_hx[:, :-1]) * inv_dy

        dz_parts_meta = []
        dz_i_list: List[np.ndarray] = []
        dz_j_list: List[np.ndarray] = []
        for coeff, gx, gy, shift_i, shift_j, is_hx in (
            (dz_y0, xyx, xyy, 0, 0, False),
            (dz_ym, xyx, xyy, -1, 0, False),
            (dz_x0, xh, yh, 0, 0, True),
            (dz_xm, xh, yh, 0, -1, True),
        ):
            nz = np.argwhere(coeff != 0.0)
            if len(nz) == 0:
                continue
            ii = nz[:, 0]
            jj = nz[:, 1]
            dz_i_list.append(ii)
            dz_j_list.append(jj)
            dz_parts_meta.append((gx[ii + shift_i, jj + shift_j], gy[ii + shift_i, jj + shift_j], coeff[ii, jj], is_hx))
        self._dz_i = np.concatenate(dz_i_list)
        self._dz_j = np.concatenate(dz_j_list)

        # Precompute (nq, n_bnd) spectral boundary matrices
        self._hx_mat = np.empty((nq, len(self._hx_i)), dtype=np.complex128)
        self._hy_mat = np.empty((nq, len(self._hy_i)), dtype=np.complex128)
        self._dz_mat = np.empty((nq, len(self._dz_i)), dtype=np.complex128)
        for q in range(nq):
            wq = float(self.omega_q[q])
            kq = float(self.k_q[q])
            wt = self.weights_q[q]
            ez_hx, _, _ = _cylindrical_hankel1_fields(ez_x_hx, ez_y_hx, xc, yc, kq, wq, self.m0)
            self._hx_mat[q] = wt * hx_w * ez_hx
            ez_hy, _, _ = _cylindrical_hankel1_fields(ez_x_hy, ez_y_hy, xc, yc, kq, wq, self.m0)
            self._hy_mat[q] = wt * hy_w * ez_hy
            dz_row_parts = []
            for px, py, cw, is_hx in dz_parts_meta:
                _, hx_c, hy_c = _cylindrical_hankel1_fields(px, py, xc, yc, kq, wq, self.m0)
                dz_row_parts.append(wt * cw * (hx_c if is_hx else hy_c))
            self._dz_mat[q] = np.concatenate(dz_row_parts)

    def inject_h(self, hx: np.ndarray, hy: np.ndarray, t_e: float, dt: float) -> None:
        exp_t = np.exp(1j * self.omega_q * float(t_e))
        if self._hx_i.size > 0:
            np.add.at(hx, (self._hx_i, self._hx_j), dt * np.real(exp_t @ self._hx_mat))
        if self._hy_i.size > 0:
            np.add.at(hy, (self._hy_i, self._hy_j), dt * np.real(exp_t @ self._hy_mat))

    def dz_rhs(self, t_h: float, dt: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        exp_t = np.exp(1j * self.omega_q * float(t_h))
        return self._dz_i, self._dz_j, dt * np.real(exp_t @ self._dz_mat)

    def incident_power(self, t: float) -> float:
        """Exact instantaneous inward power crossing ``r = r_src`` integrated over ``theta in [0, 2*pi)``."""
        exp_t = np.exp(1j * self.omega_q * float(t))
        a_val = complex(np.dot(exp_t, self._a_in_q))
        b_val = complex(np.dot(exp_t, self._b_in_q))
        if self.m0 == 0:
            return float(2.0 * math.pi * self.r_src * (a_val.real * b_val.real))
        return float(math.pi * self.r_src * (a_val * np.conj(b_val)).real)


# ---------------------------------------------------------------------------
# Unidirectional +x 2D Gaussian Beam Huygens Sheet (Grazing Asymmetry Test)
# ---------------------------------------------------------------------------


class _Aux1DTMWave:
    """Tiny 1D auxiliary TM_z Yee line along ``+x`` for exact dispersion-matched GaussianBeam2D."""

    def __init__(
        self,
        nx: int,
        dx: float,
        dt: float,
        x_src: int,
        waveform_fn: Any,
        npml: int = 16,
    ) -> None:
        self.nx = int(nx)
        self.dx = float(dx)
        self.dt = float(dt)
        self.pad = 24
        self.n_tot = self.nx + 2 * self.pad
        self.src_i = self.pad + int(x_src) - 3
        self.waveform_fn = waveform_fn

        self.e = np.zeros(self.n_tot, dtype=np.float64)
        self.h = np.zeros(self.n_tot, dtype=np.float64)
        self.psi_e = np.zeros(self.n_tot, dtype=np.float64)
        self.psi_h = np.zeros(self.n_tot, dtype=np.float64)

        sigma_max = 1.2 * 4.0 / self.dx
        m = 3.0
        u_int = np.arange(self.n_tot, dtype=np.float64) * self.dx
        u_half = (np.arange(self.n_tot, dtype=np.float64) + 0.5) * self.dx
        l_pml = float(npml) * self.dx
        u_lo = l_pml
        u_hi = (self.n_tot - npml) * self.dx

        def _coeffs(u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            sig = np.zeros_like(u)
            alp = np.zeros_like(u)
            ml = u < u_lo
            mh = u > u_hi
            if np.any(ml):
                dn = np.clip((u_lo - u[ml]) / l_pml, 0.0, 1.0)
                sig[ml] = sigma_max * (dn ** m)
                alp[ml] = 0.05 * (1.0 - dn)
            if np.any(mh):
                dn = np.clip((u[mh] - u_hi) / l_pml, 0.0, 1.0)
                sig[mh] = sigma_max * (dn ** m)
                alp[mh] = 0.05 * (1.0 - dn)
            b = np.exp(-(sig + alp) * self.dt)
            a = np.zeros_like(u)
            nz = sig > 0.0
            a[nz] = (sig[nz] / (sig[nz] + alp[nz])) * (b[nz] - 1.0)
            return b, a

        self.bi, self.ai = _coeffs(u_int)
        self.bh, self.ah = _coeffs(u_half)

    def step_h(self, t_e: float) -> None:
        # 1D TM_z along x: dHy/dt = +dEz/dx
        de = np.empty(self.n_tot, dtype=np.float64)
        de[:-1] = (self.e[1:] - self.e[:-1]) / self.dx
        de[-1] = -self.e[-1] / self.dx
        self.psi_h = self.bh * self.psi_h + self.ah * de
        self.h += self.dt * (de + self.psi_h)
        s_val = float(self.waveform_fn(t_e))
        # Unidirectional +x launch: Hy = -Ez in +x
        self.h[self.src_i - 1] -= (self.dt / self.dx) * s_val

    def step_e(self, t_h: float) -> None:
        # dEz/dt = +dHy/dx
        dh = np.empty(self.n_tot, dtype=np.float64)
        dh[1:] = (self.h[1:] - self.h[:-1]) / self.dx
        dh[0] = self.h[0] / self.dx
        self.psi_e = self.bi * self.psi_e + self.ai * dh
        self.e += self.dt * (dh + self.psi_e)
        s_val = float(self.waveform_fn(t_h))
        self.e[self.src_i] += (self.dt / self.dx) * s_val

    def e_at(self, idx: int) -> float:
        return float(self.e[self.pad + idx])

    def h_at(self, idx: int) -> float:
        return float(self.h[self.pad + idx])


class GaussianBeam2D:
    """Unidirectional ``+x`` 2D TM_z Gaussian beam Huygens sheet on ``x = x_src``."""

    def __init__(
        self,
        grid: YeeGrid,
        x_src: int,
        y0: float,
        w0: float,
        dt: float,
        waveform_fn: Any,
    ) -> None:
        self.x_src = int(x_src)
        self.y0 = float(y0)
        self.w0 = float(w0)
        self.inv_dx = 1.0 / grid.dx
        self.aux = _Aux1DTMWave(grid.nx, grid.dx, dt, self.x_src, waveform_fn)

        env = np.exp(-(((grid.y_int - self.y0) / self.w0) ** 2))
        _, _, py0, py1 = grid.npml_tuple
        ty = np.ones(grid.ny, dtype=np.float64)
        if py0 > 0:
            ty[:py0] = 0.5 * (1.0 - np.cos(math.pi * np.arange(py0) / py0))
        if py1 > 0:
            ty[grid.ny - py1 :] = 0.5 * (1.0 - np.cos(math.pi * np.arange(py1 - 1, -1, -1) / py1))
        self.prof = env * ty

    def inject_h(self, hx: np.ndarray, hy: np.ndarray, t_e: float, dt: float) -> None:
        self.aux.step_h(t_e)
        e_val = self.aux.e_at(self.x_src)
        hy[self.x_src - 1, :] -= dt * self.inv_dx * e_val * self.prof

    def inject_dz(self, dz: np.ndarray, t_h: float, dt: float) -> None:
        self.aux.step_e(t_h)
        h_val = self.aux.h_at(self.x_src - 1)
        dz[self.x_src, :] -= dt * self.inv_dx * h_val * self.prof


# ---------------------------------------------------------------------------
# Circular Scattered-Field Ring Sampler & Exact Harmonic-Azimuthal Demodulator
# ---------------------------------------------------------------------------


class _RingSampler2D:
    """Precomputed bilinear interpolation sampler on a circle ``r = r_mon``."""

    def __init__(
        self,
        grid: YeeGrid,
        center: Tuple[float, float],
        r_mon: float,
        n_theta: int = 160,
    ) -> None:
        self.r_mon = float(r_mon)
        self.n_theta = int(n_theta)
        self.thetas = np.linspace(0.0, 2.0 * math.pi, self.n_theta, endpoint=False)
        xs = float(center[0]) + self.r_mon * np.cos(self.thetas)
        ys = float(center[1]) + self.r_mon * np.sin(self.thetas)

        fx = xs / grid.dx
        fy = ys / grid.dy
        ix0 = np.floor(fx).astype(int)
        iy0 = np.floor(fy).astype(int)
        if np.any(ix0 < 0) or np.any(ix0 + 1 >= grid.nx) or np.any(iy0 < 0) or np.any(iy0 + 1 >= grid.ny):
            raise ValueError(f"Monitor ring r_mon={r_mon:.3f} exceeds grid bounds")
        tx = fx - ix0
        ty = fy - iy0

        self.ix0 = ix0
        self.iy0 = iy0
        self.w00 = (1.0 - tx) * (1.0 - ty)
        self.w10 = tx * (1.0 - ty)
        self.w01 = (1.0 - tx) * ty
        self.w11 = tx * ty

    def sample(self, ez: np.ndarray) -> np.ndarray:
        return (
            self.w00 * ez[self.ix0, self.iy0]
            + self.w10 * ez[self.ix0 + 1, self.iy0]
            + self.w01 * ez[self.ix0, self.iy0 + 1]
            + self.w11 * ez[self.ix0 + 1, self.iy0 + 1]
        )


def _demodulate_floquet_s_column(
    ring_samples: np.ndarray,
    thetas: np.ndarray,
    times: np.ndarray,
    r_mon: float,
    omega0: float,
    Omega: float,
    m0: int,
    p: int,
    n_harmonics: int,
    dx: float,
    dt: float,
    use_yee_k: bool = True,
) -> Dict[str, Any]:
    """Exact angular projection + multi-frequency least-squares extraction of ``S_{n, 0}``."""
    n_vals = np.arange(-int(n_harmonics), int(n_harmonics) + 1, dtype=int)
    omega_n = omega0 + n_vals * Omega
    m_n = m0 + n_vals * p

    # Step 1: exact azimuthal Fourier projection c_m(t) = (1/N_theta) sum_q Ez(r_mon, theta_q, t) exp(+i m theta_q)
    # Note: for Ez = Re[sum_n E_n exp(+i(w_n t - m_n theta))],
    #       c_m(t) receives (1/2) E_n exp(+i w_n t) whenever m_n == m,
    #       AND (1/2) conj(E_{n'}) exp(-i w_{n'} t) whenever -m_{n'} == m.
    unique_m = sorted(set(int(m) for m in m_n))
    exp_m = {m: np.exp(1j * float(m) * thetas) / float(len(thetas)) for m in unique_m}
    cm_t = {m: ring_samples @ exp_m[m] for m in unique_m}

    # Step 2: for each unique angular order m, build exact active frequency basis and solve least-squares
    e_scat_n = np.zeros(len(n_vals), dtype=np.complex128)
    for m in unique_m:
        pos_idx = [idx for idx, mv in enumerate(m_n) if int(mv) == m]
        neg_idx = [idx for idx, mv in enumerate(m_n) if -int(mv) == m]

        freqs: List[float] = []
        tags: List[Tuple[str, int]] = []
        for idx in pos_idx:
            w = float(omega_n[idx])
            if abs(w) > 1e-9:
                freqs.append(+w)
                tags.append(("pos", idx))
        for idx in neg_idx:
            w = float(omega_n[idx])
            # Avoid exact collinearity if -w equals an already included +w (e.g. Omega == 2*omega0)
            if abs(w) > 1e-9 and all(abs((-w) - f0) > 1e-6 * omega0 for f0 in freqs):
                freqs.append(-w)
                tags.append(("neg", idx))

        if not freqs:
            continue
        design = np.exp(1j * times[:, None] * np.asarray(freqs, dtype=np.float64)[None, :])
        coeffs, _, _, _ = np.linalg.lstsq(design, cm_t[m], rcond=None)
        for c_val, (kind, idx) in zip(coeffs, tags):
            if kind == "pos":
                # c_m(t) contains (1/2) * E_n * exp(+i * omega_n * t)
                e_scat_n[idx] = 2.0 * c_val

    # Step 3: convert scattered amplitudes at r_mon to unit-flux S_{n, 0}
    s_col0 = np.zeros(len(n_vals), dtype=np.complex128)
    for idx, (n, wn, mn) in enumerate(zip(n_vals, omega_n, m_n)):
        w_abs = abs(float(wn))
        if w_abs < 1e-9:
            s_col0[idx] = 0.0j
            continue
        k_abs = _yee_k_num(w_abs, dx, dt) if use_yee_k else w_abs
        h_out = hankel2(int(mn), k_abs * r_mon) if wn > 0.0 else hankel1(int(mn), k_abs * r_mon)
        if int(n) == 0:
            s_col0[idx] = 1.0 + 2.0 * e_scat_n[idx] / h_out
        else:
            s_col0[idx] = math.sqrt(omega0 / w_abs) * (2.0 * e_scat_n[idx] / h_out)

    p_out_n = np.abs(s_col0) ** 2
    idx0 = int(n_harmonics)
    g_fund = float(p_out_n[idx0])
    r_tot = float(np.sum(p_out_n))
    a_tot = float(1.0 - r_tot)
    p_idler = float(p_out_n[idx0 - 1]) if idx0 - 1 >= 0 else 0.0
    upper_slice = p_out_n[idx0 + 1 :]
    p_upper_max = float(np.max(upper_slice)) if upper_slice.size > 0 else 0.0
    mr_num = float(np.sum((p_out_n - (n_vals == 0).astype(np.float64)) / np.where(np.abs(omega_n) > 1e-9, omega_n, 1.0)))
    mr_res = abs(mr_num) * omega0

    return {
        "n_vals": n_vals,
        "omega_n": omega_n,
        "m_n": m_n,
        "S_col0": s_col0,
        "P_out_n": p_out_n,
        "G_fund": g_fund,
        "R_tot": r_tot,
        "A_tot": a_tot,
        "P_idler": p_idler,
        "P_upper_max": p_upper_max,
        "manley_rowe_residual": mr_res,
    }


# ---------------------------------------------------------------------------
# Conservative 2D D-Field Space-Time FDTD + Causal Lorentz ADE Solver
# ---------------------------------------------------------------------------


class KerrFDTD2DSolver:
    """100% vectorized 2D TM_z conservative ``D_z``-field space-time FDTD & causal Lorentz ADE solver."""

    def __init__(
        self,
        cylinder: KerrCylinder2D,
        *,
        dx: float = 0.03,
        domain_half_width: Optional[float] = None,
        npml: int = 16,
        courant: float = 0.90,
        supersample: int = 4,
        lorentz_omega_res: Optional[float] = None,
        lorentz_gamma_ratio: float = 0.02,
        gamma_L: Optional[float] = None,
        modulation_model: str = "rhs_wp",
        d_omega_res_sq_layers: Optional[np.ndarray] = None,
        max_stiff_mod_ratio: Optional[float] = None,
        cpml_params: CPMLParams | Mapping[str, Any] | None = None,
    ) -> None:
        self.cylinder = cylinder
        self.dx = float(dx)
        self.dy = float(dx)
        self.npml = int(npml)
        mod_norm = str(modulation_model).strip().lower()
        if mod_norm not in ("rhs_wp", "stiffness"):
            raise ValueError(f"Unsupported modulation_model {modulation_model!r}; expected 'rhs_wp' or 'stiffness'")
        self.modulation_model = mod_norm

        if domain_half_width is None:
            l_box = cylinder.R + 0.14
            r_src = max(cylinder.R + 0.60, math.sqrt(2.0) * l_box + 0.18)
            domain_half_width = r_src + 0.62
        self.domain_half_width = float(domain_half_width)

        n_half = int(math.ceil(self.domain_half_width / self.dx)) + self.npml
        n_grid = 2 * n_half + 1  # odd grid so center sits exactly on integer Ez node (n_half, n_half)
        self.grid = YeeGrid(nx=n_grid, ny=n_grid, dx=self.dx, dy=self.dy, npml=self.npml)
        self.center = (float(n_half * self.dx), float(n_half * self.dy))
        self.center_idx = (n_half, n_half)

        self.eps0_grid, self.sigma_grid, self.c_cos_grid, self.c_sin_grid = _rasterize_kerr_cylinder(
            self.grid, self.center, cylinder, supersample=supersample
        )
        if self.modulation_model == "stiffness":
            self.eps_min = float(min(1.0, float(np.min(self.eps0_grid))))
        else:
            self.eps_min = float(np.min(self.eps0_grid - np.hypot(self.c_cos_grid, self.c_sin_grid)))
        if self.eps_min < 1.0 - 1e-9:
            raise ValueError(f"Rasterized min permittivity {self.eps_min:.6f} < 1.0")

        c_val = float(courant)
        if not (0.0 < c_val <= 0.98):
            raise ValueError(f"courant must be in (0, 0.98], got {courant}")
        # Strict CFL against global minimum permittivity across space and time
        self.dt_cfl = self.dx / math.sqrt(2.0 / max(self.eps_min, 1e-12))
        self.dt = float(c_val * self.dt_cfl)

        self.cpml = CPMLState(self.grid, dt=self.dt, polarization="TM", params=cpml_params)

        # Optional Causal Lorentz ADE parameters
        self.lorentz_omega_res = None if lorentz_omega_res is None else float(lorentz_omega_res)
        self.lorentz_gamma_ratio = float(lorentz_gamma_ratio)
        self.use_lorentz = self.lorentz_omega_res is not None
        if self.modulation_model == "stiffness" and not self.use_lorentz:
            raise ValueError("modulation_model='stiffness' requires lorentz_omega_res to be set")

        if self.use_lorentz:
            assert self.lorentz_omega_res is not None
            if self.lorentz_omega_res <= cylinder.omega0 * 1.05:
                raise ValueError(
                    f"lorentz_omega_res ({self.lorentz_omega_res}) must exceed 1.05*omega0 ({1.05*cylinder.omega0})"
                )
            self.gamma_L = (
                float(gamma_L) if gamma_L is not None else self.lorentz_gamma_ratio * self.lorentz_omega_res
            )
            if self.gamma_L < 0.0:
                raise ValueError(f"gamma_L must be >= 0 (strictly passive), got {self.gamma_L}")
            w0 = cylinder.omega0
            wr = self.lorentz_omega_res
            wr2_0 = wr * wr
            wr2_m_w02 = wr2_0 - w0 * w0
            k_match = (wr2_m_w02 ** 2 + (self.gamma_L * w0) ** 2) / wr2_m_w02

            if self.modulation_model == "rhs_wp":
                self._wp2_0 = k_match * np.maximum(self.eps0_grid - 1.0, 0.0)
                self._wp2_cos = k_match * self.c_cos_grid
                self._wp2_sin = k_match * self.c_sin_grid

                # Intrinsic Lorentz absorption at omega0 subtracted from ohmic sigma (clamped >= 0)
                sigma_lor_0 = np.maximum(self.eps0_grid - 1.0, 0.0) * (self.gamma_L * w0 * w0 / wr2_m_w02)
                self.sigma_ohmic = np.maximum(0.0, self.sigma_grid - sigma_lor_0)

                dt = self.dt
                self._a_p = 2.0 / (dt * dt) + self.gamma_L / dt + 0.5 * wr2_0
                self._c_p = (2.0 / (dt * dt) + self.gamma_L / dt - 0.5 * wr2_0) / self._a_p
                self._c_j = (2.0 / dt) / self._a_p
                self._inv_2ap = 0.5 / self._a_p
                self._sigma_lorentz_0 = sigma_lor_0
                self._wres2_0 = wr2_0
                self._dwres2_cos = np.zeros(self.grid.shape, dtype=np.float64)
                self._dwres2_sin = np.zeros(self.grid.shape, dtype=np.float64)
                self.d_omega_res_sq_layers = np.zeros_like(cylinder.eps0_layers)
            else:
                # Exact Hamiltonian varactor-stiffness model:
                #   d^2 P/dt^2 + gamma_L dP/dt + (wr2_0 - dwres2*cos(p*theta - Omega*t)) P = wp2_0 * E
                wp2_0_layers = k_match * np.maximum(cylinder.eps0_layers - 1.0, 0.0)
                sig_lor_layers = np.maximum(cylinder.eps0_layers - 1.0, 0.0) * (self.gamma_L * w0 * w0 / wr2_m_w02)
                sig_rem_layers = np.maximum(0.0, cylinder.sigma_layers - sig_lor_layers)

                dw_override = (
                    d_omega_res_sq_layers
                    if d_omega_res_sq_layers is not None
                    else cylinder.d_omega_res_sq_layers
                )
                if dw_override is not None:
                    dwres2_layers = np.asarray(dw_override, dtype=np.float64).ravel()
                    if len(dwres2_layers) != len(cylinder.r_edges):
                        raise ValueError("d_omega_res_sq_layers length must match r_edges")
                else:
                    chi0_layers = np.maximum(cylinder.eps0_layers - 1.0, 1e-12)
                    dwres2_layers = np.where(
                        cylinder.deps_layers != 0.0,
                        (cylinder.deps_layers / chi0_layers) * wr2_m_w02,
                        0.0,
                    )

                # Hard Gate 1: strictly positive restoring stiffness omega_res^2(t) > 0 everywhere
                if not np.all(np.isfinite(dwres2_layers)):
                    raise ValueError("d_omega_res_sq_layers must be finite")
                stiff_ratios = np.abs(dwres2_layers) / wr2_0
                if float(np.max(stiff_ratios)) >= 1.0 - 1e-12:
                    raise ValueError(
                        f"Restoring stiffness omega_res^2(t) must remain strictly > 0, got max |dwres2|/wr2_0={np.max(stiff_ratios):.6f}"
                    )
                if max_stiff_mod_ratio is not None and float(np.max(stiff_ratios)) > float(max_stiff_mod_ratio) + 1e-12:
                    raise ValueError(
                        f"Stiffness modulation ratio {np.max(stiff_ratios):.6f} exceeds max_stiff_mod_ratio={max_stiff_mod_ratio}"
                    )

                self.d_omega_res_sq_layers = dwres2_layers.copy()
                self._wres2_0 = wr2_0
                self._wp2_0, self.sigma_ohmic, self._dwres2_cos, self._dwres2_sin = _rasterize_stiffness_cylinder(
                    self.grid,
                    self.center,
                    cylinder,
                    wp2_0_layers,
                    dwres2_layers,
                    sig_rem_layers,
                    supersample=supersample,
                )
                min_wres2 = float(np.min(self._wres2_0 - np.hypot(self._dwres2_cos, self._dwres2_sin)))
                if min_wres2 <= 0.0:
                    raise ValueError(f"Rasterized min omega_res^2(t) = {min_wres2:.6f} <= 0")
                self._wp2_cos = np.zeros(self.grid.shape, dtype=np.float64)
                self._wp2_sin = np.zeros(self.grid.shape, dtype=np.float64)
                self._stiff_a_base = 2.0 / (self.dt * self.dt) + self.gamma_L / self.dt
                self._stiff_2_over_dt = 2.0 / self.dt
        else:
            self.gamma_L = 0.0
            self.sigma_ohmic = self.sigma_grid
            self._wres2_0 = 0.0
            self.d_omega_res_sq_layers = np.zeros_like(cylinder.eps0_layers)

        # Fields
        shape = self.grid.shape
        self.Dz = np.zeros(shape, dtype=np.float64)
        self.Ez = np.zeros(shape, dtype=np.float64)
        self.Hx = np.zeros(shape, dtype=np.float64)
        self.Hy = np.zeros(shape, dtype=np.float64)
        self.Hx_prev = np.zeros(shape, dtype=np.float64)
        self.Hy_prev = np.zeros(shape, dtype=np.float64)
        self.Pz = np.zeros(shape, dtype=np.float64)
        self.Jp = np.zeros(shape, dtype=np.float64)

        self.eps_curr = self.eval_eps(0.0)
        self.step_index: int = 0

        # Scratch arrays
        self._d1 = np.empty(shape, dtype=np.float64)
        self._d2 = np.empty(shape, dtype=np.float64)
        self._inv_dx = 1.0 / self.dx
        self._inv_dy = 1.0 / self.dy

        # Energy-box bookkeeping state (optional)
        self._box: Optional[Tuple[int, int, int, int]] = None
        self._e_flux_out: float = 0.0
        self._e_ohm: float = 0.0
        self._e_ohm_static: float = 0.0
        self._e_lor: float = 0.0
        self._e_pump_exact: float = 0.0
        self._e_pump_mid: float = 0.0
        self._u_em_init: float = 0.0
        self._u_em_exact_init: float = 0.0
        self._u_pol_init: float = 0.0

    def reset(self) -> None:
        self.Dz.fill(0.0)
        self.Ez.fill(0.0)
        self.Hx.fill(0.0)
        self.Hy.fill(0.0)
        self.Hx_prev.fill(0.0)
        self.Hy_prev.fill(0.0)
        self.Pz.fill(0.0)
        self.Jp.fill(0.0)
        self.cpml.reset()
        self.eps_curr = self.eval_eps(0.0)
        self.step_index = 0
        self._e_flux_out = 0.0
        self._e_ohm = 0.0
        self._e_ohm_static = 0.0
        self._e_lor = 0.0
        self._e_pump_exact = 0.0
        self._e_pump_mid = 0.0
        self._e_pump_midpoint_quad = 0.0
        self._u_em_init = 0.0
        self._u_em_exact_init = 0.0
        self._u_pol_init = 0.0

    def eval_eps(self, t: float) -> np.ndarray:
        """Evaluate ``eps(x, y, t) = eps_0 + d_eps * cos(p*theta - Omega*t)`` (zero 2D trig calls)."""
        om_t = self.cylinder.Omega * float(t)
        return self.eps0_grid + math.cos(om_t) * self.c_cos_grid + math.sin(om_t) * self.c_sin_grid

    def eval_wp2(self, t: float) -> np.ndarray:
        if self.modulation_model == "stiffness":
            return self._wp2_0
        om_t = self.cylinder.Omega * float(t)
        return self._wp2_0 + math.cos(om_t) * self._wp2_cos + math.sin(om_t) * self._wp2_sin

    def eval_wres2(self, t: float) -> np.ndarray:
        """Evaluate restoring stiffness ``omega_res^2(x, y, t) = omega_res0^2 - dwres2 * cos(p*theta - Omega*t)``."""
        om_t = self.cylinder.Omega * float(t)
        return self._wres2_0 - math.cos(om_t) * self._dwres2_cos - math.sin(om_t) * self._dwres2_sin

    def init_energy_box(self, i0: int, i1: int, j0: int, j1: int) -> None:
        """Attach closed Yee flux & energy conservation box ``[i0, i1] x [j0, j1]`` (inclusive Ez nodes)."""
        if not (1 <= i0 < i1 < self.grid.nx - 1 and 1 <= j0 < j1 < self.grid.ny - 1):
            raise ValueError(f"Invalid energy box {(i0, i1, j0, j1)} for grid {self.grid.shape}")
        self._box = (int(i0), int(i1), int(j0), int(j1))
        self._e_flux_out = 0.0
        self._e_ohm = 0.0
        self._e_ohm_static = 0.0
        self._e_lor = 0.0
        self._e_pump_exact = 0.0
        self._e_pump_mid = 0.0
        self._e_pump_midpoint_quad = 0.0
        self._u_em_init = self.box_em_energy(exact_collocated=False)
        self._u_em_exact_init = self.box_em_energy(exact_collocated=True)
        self._u_pol_init = self.box_pol_energy()

    def box_pol_energy(self) -> float:
        """Compute instantaneous stored Lorentz polarization energy ``U_pol`` inside the attached box."""
        if not self.use_lorentz:
            return 0.0
        dA = self.dx * self.dy
        t_now = self.step_index * self.dt
        if self.modulation_model == "stiffness":
            wp2 = self._wp2_0
            wr2_arr = self.eval_wres2(t_now)
        else:
            wp2 = self.eval_wp2(t_now)
            wr2_arr = None
            wr2_s = (self.lorentz_omega_res or 1.0) ** 2

        if self._box is None:
            nz = wp2 > 1e-12
            if not np.any(nz):
                return 0.0
            wr2_nz = wr2_arr[nz] if wr2_arr is not None else wr2_s
            return float(0.5 * np.sum((self.Jp[nz] ** 2 + wr2_nz * (self.Pz[nz] ** 2)) / wp2[nz]) * dA)
        i0, i1, j0, j1 = self._box
        wp2_b = wp2[i0 : i1 + 1, j0 : j1 + 1]
        nz = wp2_b > 1e-12
        if not np.any(nz):
            return 0.0
        jp_b = self.Jp[i0 : i1 + 1, j0 : j1 + 1][nz]
        pz_b = self.Pz[i0 : i1 + 1, j0 : j1 + 1][nz]
        wr2_nz = wr2_arr[i0 : i1 + 1, j0 : j1 + 1][nz] if wr2_arr is not None else wr2_s
        return float(0.5 * np.sum((jp_b * jp_b + wr2_nz * (pz_b * pz_b)) / wp2_b[nz]) * dA)

    def box_em_energy(self, *, exact_collocated: bool = False) -> float:
        """Compute instantaneous Yee-aligned EM energy inside the attached box (or full grid if None)."""
        dA = self.dx * self.dy
        if self._box is None:
            if exact_collocated:
                u_h = 0.5 * (np.sum(self.Hx * self.Hx_prev) + np.sum(self.Hy * self.Hy_prev))
            else:
                u_h = 0.5 * (np.sum(self.Hx * self.Hx) + np.sum(self.Hy * self.Hy))
            if self.use_lorentz:
                u_e = 0.5 * float(np.sum(self.Ez * self.Ez)) * dA + self.box_pol_energy()
                return float(u_e + u_h * dA)
            u_e = 0.5 * np.sum(self.eps_curr * (self.Ez * self.Ez))
            return float((u_e + u_h) * dA)

        i0, i1, j0, j1 = self._box
        ez_b = self.Ez[i0 : i1 + 1, j0 : j1 + 1]
        if self.use_lorentz:
            u_e_total = 0.5 * float(np.sum(ez_b * ez_b)) * dA + self.box_pol_energy()
        else:
            eps_b = self.eps_curr[i0 : i1 + 1, j0 : j1 + 1]
            u_e_total = 0.5 * float(np.sum(eps_b * (ez_b * ez_b))) * dA

        # Exact Yee-box weights for Hx and Hy matching half-cell averaged boundary faces.
        # Compute non-mutating half-step to H^{N+1/2} strictly inside interior box so BOTH:
        #   - exact_collocated=True  uses U_H^N = 0.5 * H^{N+1/2} * H^{N-1/2} (machine-exact discrete identity)
        #   - exact_collocated=False uses U_H^N = 0.5 * (0.5*(H^{N+1/2} + H^{N-1/2}))^2 (time-collocated at t_N, O(dt^2))
        d_dy = np.zeros_like(self.Ez)
        d_dy[:, :-1] = (self.Ez[:, 1:] - self.Ez[:, :-1]) * self._inv_dy
        d_dx = np.zeros_like(self.Ez)
        d_dx[:-1, :] = (self.Ez[1:, :] - self.Ez[:-1, :]) * self._inv_dx
        hx_next = self.Hx - self.dt * d_dy
        hy_next = self.Hy + self.dt * d_dx
        if exact_collocated:
            hx_sq = hx_next * self.Hx
            hy_sq = hy_next * self.Hy
        else:
            hx_mid = 0.5 * (hx_next + self.Hx)
            hy_mid = 0.5 * (hy_next + self.Hy)
            hx_sq = hx_mid * hx_mid
            hy_sq = hy_mid * hy_mid

        u_hy = (
            float(np.sum(hy_sq[i0:i1, j0 : j1 + 1]))
            + 0.5 * float(np.sum(hy_sq[i0 - 1, j0 : j1 + 1]))
            + 0.5 * float(np.sum(hy_sq[i1, j0 : j1 + 1]))
        )
        u_hx = (
            float(np.sum(hx_sq[i0 : i1 + 1, j0:j1]))
            + 0.5 * float(np.sum(hx_sq[i0 : i1 + 1, j0 - 1]))
            + 0.5 * float(np.sum(hx_sq[i0 : i1 + 1, j1]))
        )
        return float(u_e_total + 0.5 * (u_hx + u_hy) * dA)

    def total_em_energy(self) -> float:
        """Compute instantaneous total EM energy across the entire grid."""
        saved_box = self._box
        self._box = None
        try:
            return self.box_em_energy(exact_collocated=False)
        finally:
            self._box = saved_box

    def _box_face_flux(self, ez_mid: np.ndarray) -> float:
        """Outward Yee-face Poynting power at step ``n + 1/2`` across ``self._box``."""
        assert self._box is not None
        i0, i1, j0, j1 = self._box
        # TM_z: S_x = -Ez * Hy, S_y = +Ez * Hx
        fx_r = -0.5 * float(np.sum((ez_mid[i1, j0 : j1 + 1] + ez_mid[i1 + 1, j0 : j1 + 1]) * self.Hy[i1, j0 : j1 + 1])) * self.dy
        fx_l = +0.5 * float(np.sum((ez_mid[i0 - 1, j0 : j1 + 1] + ez_mid[i0, j0 : j1 + 1]) * self.Hy[i0 - 1, j0 : j1 + 1])) * self.dy
        fy_t = +0.5 * float(np.sum((ez_mid[i0 : i1 + 1, j1] + ez_mid[i0 : i1 + 1, j1 + 1]) * self.Hx[i0 : i1 + 1, j1])) * self.dx
        fy_b = -0.5 * float(np.sum((ez_mid[i0 : i1 + 1, j0 - 1] + ez_mid[i0 : i1 + 1, j0]) * self.Hx[i0 : i1 + 1, j0 - 1])) * self.dx
        return float(fx_r + fx_l + fy_t + fy_b)

    def step(self, source: Any = None) -> None:
        """Advance fields by one conservative Yee leapfrog step ``n -> n + 1``."""
        n = self.step_index
        dt = self.dt
        t_e = float(n) * dt
        t_h = (float(n) + 0.5) * dt
        t_next = float(n + 1) * dt

        # Save H^{n-1/2} for exact collocated energy diagnostic
        np.copyto(self.Hx_prev, self.Hx)
        np.copyto(self.Hy_prev, self.Hy)

        # 1) Faraday update: H^{n+1/2} = H^{n-1/2} - dt * curl_tilde(E_z^n)
        d_dy = self._d1
        np.subtract(self.Ez[:, 1:], self.Ez[:, :-1], out=d_dy[:, :-1])
        d_dy[:, :-1] *= self._inv_dy
        np.multiply(self.Ez[:, -1], -self._inv_dy, out=d_dy[:, -1])
        d_dy_s = self.cpml.stretch_y_half(d_dy, self.cpml.psi_hx_y)
        self.Hx -= dt * d_dy_s

        d_dx = self._d2
        np.subtract(self.Ez[1:, :], self.Ez[:-1, :], out=d_dx[:-1, :])
        d_dx[:-1, :] *= self._inv_dx
        np.multiply(self.Ez[-1, :], -self._inv_dx, out=d_dx[-1, :])
        d_dx_s = self.cpml.stretch_x_half(d_dx, self.cpml.psi_hy_x)
        self.Hy += dt * d_dx_s

        if source is not None and hasattr(source, "inject_h"):
            source.inject_h(self.Hx, self.Hy, t_e, dt)

        # 2) Curl of H^{n+1/2} with CPML
        dhy_dx = self._d1
        np.subtract(self.Hy[1:, :], self.Hy[:-1, :], out=dhy_dx[1:, :])
        dhy_dx[1:, :] *= self._inv_dx
        np.multiply(self.Hy[0, :], self._inv_dx, out=dhy_dx[0, :])
        dhy_dx_s = self.cpml.stretch_x_int(dhy_dx, self.cpml.psi_ez_x)

        dhx_dy = self._d2
        np.subtract(self.Hx[:, 1:], self.Hx[:, :-1], out=dhx_dy[:, 1:])
        dhx_dy[:, 1:] *= self._inv_dy
        np.multiply(self.Hx[:, 0], self._inv_dy, out=dhx_dy[:, 0])
        dhx_dy_s = self.cpml.stretch_y_int(dhx_dy, self.cpml.psi_ez_y)

        curl_h = dhy_dx_s - dhx_dy_s

        ez_prev = self.Ez.copy()
        eps_prev = self.eps_curr

        if not self.use_lorentz:
            # 3a) Exact Conservative D_z-Field Update (dispersionless space-time eps(x,y,t))
            eps_next = self.eval_eps(t_next)
            rhs_d = self.Dz - 0.5 * self.sigma_grid * dt * ez_prev + dt * curl_h
            if source is not None:
                if hasattr(source, "dz_rhs"):
                    di, dj, dv = source.dz_rhs(t_h, dt)
                    if di.size > 0:
                        np.add.at(rhs_d, (di, dj), dv)
                elif hasattr(source, "inject_dz"):
                    source.inject_dz(rhs_d, t_h, dt)

            denom = 1.0 + 0.5 * self.sigma_grid * dt / eps_next
            self.Dz = rhs_d / denom
            self.Ez = self.Dz / eps_next
            self.eps_curr = eps_next

            if self._box is not None:
                i0, i1, j0, j1 = self._box
                dA = self.dx * self.dy
                ez_mid = 0.5 * (self.Ez + ez_prev)
                ez_m_b = ez_mid[i0 : i1 + 1, j0 : j1 + 1]
                sig_b = self.sigma_grid[i0 : i1 + 1, j0 : j1 + 1]
                deps_b = eps_next[i0 : i1 + 1, j0 : j1 + 1] - eps_prev[i0 : i1 + 1, j0 : j1 + 1]

                self._e_flux_out += self._box_face_flux(ez_mid) * dt
                ohm_s = float(np.sum(sig_b * (ez_m_b * ez_m_b))) * dA * dt
                self._e_ohm += ohm_s
                self._e_ohm_static += ohm_s
                # Exact discrete pump work: -0.5 * (eps^{n+1}-eps^n) * Ez^{n+1} * Ez^n * dA
                self._e_pump_exact += (
                    -0.5
                    * float(
                        np.sum(
                            deps_b
                            * self.Ez[i0 : i1 + 1, j0 : j1 + 1]
                            * ez_prev[i0 : i1 + 1, j0 : j1 + 1]
                        )
                    )
                    * dA
                )
                # Continuous midpoint pump work: -0.5 * (eps^{n+1}-eps^n) * Ez_mid^2 * dA
                self._e_pump_mid += -0.5 * float(np.sum(deps_b * (ez_m_b * ez_m_b))) * dA
        elif self.modulation_model == "rhs_wp":
            # 3b) Coupled Unconditionally-Stable Trapezoidal Causal Lorentz ADE Update (RHS wp^2(t)).
            # Using the exact harmonic-mean step frequency 1/wp2_step = 0.5*(1/wp2(t_n) + 1/wp2(t_{n+1}))
            # yields an exact discrete energy + U_pol + Lorentz damping + pump-work balance to machine precision.
            wp2_prev_full = self.eval_wp2(t_e)
            wp2_next_full = self.eval_wp2(t_next)
            nz_full = (wp2_prev_full > 1e-12) & (wp2_next_full > 1e-12)
            wp2_step = np.zeros_like(wp2_prev_full)
            if np.any(nz_full):
                wp2_step[nz_full] = (
                    2.0 * wp2_prev_full[nz_full] * wp2_next_full[nz_full]
                ) / (wp2_prev_full[nz_full] + wp2_next_full[nz_full])

            chi_step = wp2_step * self._inv_2ap
            p_free = self._c_p * self.Pz + self._c_j * self.Jp + chi_step * ez_prev

            rhs_d = self.Dz - 0.5 * self.sigma_ohmic * dt * ez_prev + dt * curl_h
            if source is not None:
                if hasattr(source, "dz_rhs"):
                    di, dj, dv = source.dz_rhs(t_h, dt)
                    if di.size > 0:
                        np.add.at(rhs_d, (di, dj), dv)
                elif hasattr(source, "inject_dz"):
                    source.inject_dz(rhs_d, t_h, dt)

            ez_next = (rhs_d - p_free) / (1.0 + chi_step + 0.5 * self.sigma_ohmic * dt)
            pz_next = p_free + chi_step * ez_next
            jp_next = (2.0 / dt) * (pz_next - self.Pz) - self.Jp

            if self._box is not None:
                i0, i1, j0, j1 = self._box
                dA = self.dx * self.dy
                ez_mid = 0.5 * (ez_next + ez_prev)
                ez_m_b = ez_mid[i0 : i1 + 1, j0 : j1 + 1]
                jp_n_b = jp_next[i0 : i1 + 1, j0 : j1 + 1]
                jp_p_b = self.Jp[i0 : i1 + 1, j0 : j1 + 1]
                jp_m_b = 0.5 * (jp_n_b + jp_p_b)
                pz_n_b = pz_next[i0 : i1 + 1, j0 : j1 + 1]
                pz_p_b = self.Pz[i0 : i1 + 1, j0 : j1 + 1]
                sig_b = self.sigma_ohmic[i0 : i1 + 1, j0 : j1 + 1]
                wp2_prev_b = wp2_prev_full[i0 : i1 + 1, j0 : j1 + 1]
                wp2_next_b = wp2_next_full[i0 : i1 + 1, j0 : j1 + 1]
                wp2_s_b = wp2_step[i0 : i1 + 1, j0 : j1 + 1]
                nz = (wp2_prev_b > 1e-12) & (wp2_next_b > 1e-12)

                self._e_flux_out += self._box_face_flux(ez_mid) * dt
                ohm_static = float(np.sum(sig_b * (ez_m_b * ez_m_b))) * dA * dt
                lor_loss = 0.0
                if np.any(nz):
                    lor_loss = float(np.sum(self.gamma_L * (jp_m_b[nz] ** 2) / wp2_s_b[nz])) * dA * dt
                self._e_ohm_static += ohm_static
                self._e_lor += lor_loss
                self._e_ohm += ohm_static + lor_loss

                # Exact discrete polariton pump work: +0.5 * (1/wp2^{n+1} - 1/wp2^n) * 0.5*(q^{n+1} + q^n) * dA
                # where q = Jp^2 + omega_res^2 * Pz^2 (trapezoidal quadrature of continuous ADE pump work).
                if np.any(nz):
                    wr2 = (self.lorentz_omega_res or 1.0) ** 2
                    d_inv_wp2 = (1.0 / wp2_next_b[nz]) - (1.0 / wp2_prev_b[nz])
                    q_avg = 0.5 * (
                        jp_n_b[nz] ** 2 + jp_p_b[nz] ** 2 + wr2 * (pz_n_b[nz] ** 2 + pz_p_b[nz] ** 2)
                    )
                    dpump = 0.5 * float(np.sum(d_inv_wp2 * q_avg)) * dA
                    self._e_pump_exact += dpump
                    self._e_pump_mid += dpump

            self.Ez = ez_next
            self.Pz = pz_next
            self.Jp = jp_next
            self.Dz = ez_next + pz_next
            self.eps_curr = self.eval_eps(t_next)
        else:
            # 3c) Exact Hamiltonian Stiffness-Modulated Trapezoidal ADE Update:
            #     d^2 P/dt^2 + gamma_L dP/dt + omega_res^2(r,theta,t) P = omega_{p0}^2(r) E
            #     with w_{n+1/2} = 0.5*(w_n + w_{n+1}) yielding exact discrete energy + pump-work balance.
            w_prev_full = self.eval_wres2(t_e)
            w_next_full = self.eval_wres2(t_next)
            w_mid_full = 0.5 * (w_prev_full + w_next_full)

            a_p = self._stiff_a_base + 0.5 * w_mid_full
            inv_ap = 1.0 / a_p
            chi_step = 0.5 * self._wp2_0 * inv_ap
            p_free = (
                (self._stiff_a_base - 0.5 * w_mid_full) * self.Pz + self._stiff_2_over_dt * self.Jp
            ) * inv_ap + chi_step * ez_prev

            rhs_d = self.Dz - 0.5 * self.sigma_ohmic * dt * ez_prev + dt * curl_h
            if source is not None:
                if hasattr(source, "dz_rhs"):
                    di, dj, dv = source.dz_rhs(t_h, dt)
                    if di.size > 0:
                        np.add.at(rhs_d, (di, dj), dv)
                elif hasattr(source, "inject_dz"):
                    source.inject_dz(rhs_d, t_h, dt)

            ez_next = (rhs_d - p_free) / (1.0 + chi_step + 0.5 * self.sigma_ohmic * dt)
            pz_next = p_free + chi_step * ez_next
            jp_next = self._stiff_2_over_dt * (pz_next - self.Pz) - self.Jp

            if self._box is not None:
                i0, i1, j0, j1 = self._box
                dA = self.dx * self.dy
                ez_mid = 0.5 * (ez_next + ez_prev)
                ez_m_b = ez_mid[i0 : i1 + 1, j0 : j1 + 1]
                jp_n_b = jp_next[i0 : i1 + 1, j0 : j1 + 1]
                jp_p_b = self.Jp[i0 : i1 + 1, j0 : j1 + 1]
                jp_m_b = 0.5 * (jp_n_b + jp_p_b)
                pz_n_b = pz_next[i0 : i1 + 1, j0 : j1 + 1]
                pz_p_b = self.Pz[i0 : i1 + 1, j0 : j1 + 1]
                pz_m_b = 0.5 * (pz_n_b + pz_p_b)
                sig_b = self.sigma_ohmic[i0 : i1 + 1, j0 : j1 + 1]
                wp2_b = self._wp2_0[i0 : i1 + 1, j0 : j1 + 1]
                nz = wp2_b > 1e-12

                self._e_flux_out += self._box_face_flux(ez_mid) * dt
                ohm_static = float(np.sum(sig_b * (ez_m_b * ez_m_b))) * dA * dt
                lor_loss = 0.0
                if np.any(nz):
                    lor_loss = float(np.sum(self.gamma_L * (jp_m_b[nz] ** 2) / wp2_b[nz])) * dA * dt
                self._e_ohm_static += ohm_static
                self._e_lor += lor_loss
                self._e_ohm += ohm_static + lor_loss

                if np.any(nz):
                    dw_b = w_next_full[i0 : i1 + 1, j0 : j1 + 1][nz] - w_prev_full[i0 : i1 + 1, j0 : j1 + 1][nz]
                    inv_wp2_nz = 1.0 / wp2_b[nz]
                    # Exact 2nd-order trapezoidal stiffness pump work (matching rhs_wp trapezoidal rule):
                    #   +0.5/wp2_0 * (w_{n+1}-w_n) * 0.5*(P_{n+1}^2 + P_n^2) * dA
                    dpump_trap = 0.5 * float(np.sum(dw_b * inv_wp2_nz * 0.5 * (pz_n_b[nz] ** 2 + pz_p_b[nz] ** 2))) * dA
                    # Also track midpoint-quadrature P_mid^2 (differs by -0.25*dt^2*Q_mid^2 per step)
                    dpump_mquad = 0.5 * float(np.sum(dw_b * inv_wp2_nz * (pz_m_b[nz] ** 2))) * dA
                    self._e_pump_exact += dpump_trap
                    self._e_pump_mid += dpump_trap
                    self._e_pump_midpoint_quad += dpump_mquad

            self.Ez = ez_next
            self.Pz = pz_next
            self.Jp = jp_next
            self.Dz = ez_next + pz_next
            self.eps_curr = self.eval_eps(t_next)

        self.step_index = n + 1

    def energy_balance_summary(self, e_in_ref: float) -> Dict[str, float]:
        """Return integrated energy conservation & pump-work residuals normalized by ``e_in_ref``."""
        u_end = self.box_em_energy(exact_collocated=False)
        u_end_exact = self.box_em_energy(exact_collocated=True)
        u_pol_end = self.box_pol_energy()
        du_em = u_end - self._u_em_init
        du_em_exact = u_end_exact - self._u_em_exact_init

        res_mid = du_em + self._e_flux_out + self._e_ohm - self._e_pump_mid
        res_exact = du_em_exact + self._e_flux_out + self._e_ohm - self._e_pump_exact
        denom = max(float(e_in_ref), 1e-12)
        return {
            "Delta_U_EM": float(du_em),
            "Delta_U_EM_exact": float(du_em_exact),
            "Delta_U_pol": float(u_pol_end - self._u_pol_init),
            "U_pol_final": float(u_pol_end),
            "E_net_out": float(self._e_flux_out),
            "E_ohm": float(self._e_ohm),
            "E_ohm_static": float(self._e_ohm_static),
            "E_lorentz": float(self._e_lor),
            "E_pump_mid": float(self._e_pump_mid),
            "E_pump_exact": float(self._e_pump_exact),
            "E_pump_midpoint_quad": float(self._e_pump_midpoint_quad),
            "E_in_ref": float(e_in_ref),
            "residual_mid": float(res_mid),
            "residual_exact": float(res_exact),
            "energy_balance_rel_err": float(abs(res_mid) / denom),
            "energy_balance_exact_rel_err": float(abs(res_exact) / denom),
        }


# ---------------------------------------------------------------------------
# High-Level Verification & Experiment Runners
# ---------------------------------------------------------------------------


def run_chiral_wave_fdtd(
    cylinder: KerrCylinder2D,
    *,
    m0: int = +1,
    dx: float = 0.03,
    n_cycles_ramp: float = 5.0,
    n_cycles_settle: float = 12.0,
    n_cycles_measure: float = 10.0,
    n_harmonics: int = 3,
    lorentz_omega_res: Optional[float] = None,
    lorentz_gamma_ratio: float = 0.02,
    gamma_L: Optional[float] = None,
    modulation_model: str = "rhs_wp",
    d_omega_res_sq_layers: Optional[np.ndarray] = None,
    max_stiff_mod_ratio: Optional[float] = None,
    npml: int = 16,
    courant: float = 0.90,
    supersample: int = 4,
    record_snapshots: bool = False,
    snapshot_stride: int = 10,
) -> Dict[str, Any]:
    """Run full-wave 2D space-time FDTD for a pure chiral cylindrical wave ``m0`` (+1 or -1)."""
    l_box = cylinder.R + 0.14
    r_src = max(cylinder.R + 0.55, math.sqrt(2.0) * l_box + 0.18)
    r_mon = r_src + 0.30
    domain_half = r_mon + 0.32

    solver = KerrFDTD2DSolver(
        cylinder,
        dx=dx,
        domain_half_width=domain_half,
        npml=npml,
        courant=courant,
        supersample=supersample,
        lorentz_omega_res=lorentz_omega_res,
        lorentz_gamma_ratio=lorentz_gamma_ratio,
        gamma_L=gamma_L,
        modulation_model=modulation_model,
        d_omega_res_sq_layers=d_omega_res_sq_layers,
        max_stiff_mod_ratio=max_stiff_mod_ratio,
    )

    ci, cj = solver.center_idx
    half_box_cells = int(round(l_box / solver.dx))
    solver.init_energy_box(ci - half_box_cells, ci + half_box_cells, cj - half_box_cells, cj + half_box_cells)

    t0_cycle = 2.0 * math.pi / cylinder.omega0
    t_ramp = float(n_cycles_ramp) * t0_cycle
    t_meas_start = (float(n_cycles_ramp) + float(n_cycles_settle)) * t0_cycle
    t_total = t_meas_start + float(n_cycles_measure) * t0_cycle
    n_steps = int(math.ceil(t_total / solver.dt))
    step_meas_start = int(math.floor(t_meas_start / solver.dt))

    src = CircularChiralTFSF(
        solver.grid,
        solver.center,
        r_src=r_src,
        omega0=cylinder.omega0,
        m0=m0,
        dt=solver.dt,
        t_ramp=t_ramp,
        amplitude=1.0,
        use_yee_k=True,
    )

    # Sample at two closely spaced radii inside SF zone and average S_{n,0} to suppress pixel interpolation ripple
    ring1 = _RingSampler2D(solver.grid, solver.center, r_mon=r_mon, n_theta=160)
    ring2 = _RingSampler2D(solver.grid, solver.center, r_mon=r_mon + 0.08, n_theta=160)

    n_meas = max(1, n_steps - step_meas_start)
    samples1 = np.empty((n_meas, ring1.n_theta), dtype=np.float64)
    samples2 = np.empty((n_meas, ring2.n_theta), dtype=np.float64)
    meas_times = np.empty(n_meas, dtype=np.float64)

    e_in_total = 0.0
    snapshots: List[np.ndarray] = []
    snap_times: List[float] = []

    for step in range(n_steps):
        t_mid = (float(step) + 0.5) * solver.dt
        e_in_total += src.incident_power(t_mid) * solver.dt
        solver.step(source=src)

        if step >= step_meas_start:
            k_m = step - step_meas_start
            samples1[k_m] = ring1.sample(solver.Ez)
            samples2[k_m] = ring2.sample(solver.Ez)
            meas_times[k_m] = float(step + 1) * solver.dt

        if record_snapshots and step >= step_meas_start and ((step - step_meas_start) % max(1, int(snapshot_stride)) == 0):
            snapshots.append(solver.Ez.copy())
            snap_times.append(float(step + 1) * solver.dt)

    d1 = _demodulate_floquet_s_column(
        samples1,
        ring1.thetas,
        meas_times,
        ring1.r_mon,
        cylinder.omega0,
        cylinder.Omega,
        m0,
        cylinder.p,
        n_harmonics,
        solver.dx,
        solver.dt,
        use_yee_k=True,
    )
    d2 = _demodulate_floquet_s_column(
        samples2,
        ring2.thetas,
        meas_times,
        ring2.r_mon,
        cylinder.omega0,
        cylinder.Omega,
        m0,
        cylinder.p,
        n_harmonics,
        solver.dx,
        solver.dt,
        use_yee_k=True,
    )

    s_col0 = 0.5 * (d1["S_col0"] + d2["S_col0"])
    p_out_n = np.abs(s_col0) ** 2
    idx0 = int(n_harmonics)
    n_vals = d1["n_vals"]
    omega_n = d1["omega_n"]
    upper_slice = p_out_n[idx0 + 1 :]
    mr_num = float(
        np.sum((p_out_n - (n_vals == 0).astype(np.float64)) / np.where(np.abs(omega_n) > 1e-9, omega_n, 1.0))
    )

    energy = solver.energy_balance_summary(e_in_total)
    out: Dict[str, Any] = {
        "m0": int(m0),
        "dx": float(dx),
        "dt": float(solver.dt),
        "n_steps": int(n_steps),
        "grid_shape": tuple(solver.grid.shape),
        "lorentz_omega_res": lorentz_omega_res,
        "modulation_model": solver.modulation_model,
        "n_vals": n_vals,
        "omega_n": omega_n,
        "m_n": d1["m_n"],
        "S_col0": s_col0,
        "P_out_n": p_out_n,
        "G_fund": float(p_out_n[idx0]),
        "R_tot": float(np.sum(p_out_n)),
        "A_tot": float(1.0 - float(np.sum(p_out_n))),
        "P_idler": float(p_out_n[idx0 - 1]) if idx0 - 1 >= 0 else 0.0,
        "P_upper_max": float(np.max(upper_slice)) if upper_slice.size > 0 else 0.0,
        "manley_rowe_residual": abs(mr_num) * cylinder.omega0,
        "energy_balance": energy,
        "energy_balance_rel_err": energy["energy_balance_rel_err"],
        "energy_balance_exact_rel_err": energy["energy_balance_exact_rel_err"],
        "Ez_final": solver.Ez.copy(),
        "eps0_grid": solver.eps0_grid,
        "center": solver.center,
    }
    if record_snapshots:
        out["snapshots"] = snapshots
        out["snap_times"] = np.asarray(snap_times, dtype=np.float64)
    return out


def run_zero_input_stability(
    cylinder: KerrCylinder2D,
    *,
    dx: float = 0.03,
    n_mod_periods: float = 26.0,
    seed: int = 42,
    noise_amp: float = 1e-8,
    lorentz_omega_res: Optional[float] = None,
    lorentz_gamma_ratio: float = 0.02,
    gamma_L: Optional[float] = None,
    modulation_model: str = "rhs_wp",
    d_omega_res_sq_layers: Optional[np.ndarray] = None,
    max_stiff_mod_ratio: Optional[float] = None,
    npml: int = 14,
    courant: float = 0.90,
    supersample: int = 4,
) -> Dict[str, Any]:
    """Hard Gate 5: Zero-input broadband noise stability check over ``>= 25`` modulation periods.

    Fits ``log(U_EM(t)) ~ a + 2*gamma*t`` (amplitude growth/decay rate ``gamma``) over the second half.
    Requires ``gamma < 0`` and bounded fields for ``stable = True``.
    """
    domain_half = cylinder.R + 0.85
    solver = KerrFDTD2DSolver(
        cylinder,
        dx=dx,
        domain_half_width=domain_half,
        npml=npml,
        courant=courant,
        supersample=supersample,
        lorentz_omega_res=lorentz_omega_res,
        lorentz_gamma_ratio=lorentz_gamma_ratio,
        gamma_L=gamma_L,
        modulation_model=modulation_model,
        d_omega_res_sq_layers=d_omega_res_sq_layers,
        max_stiff_mod_ratio=max_stiff_mod_ratio,
    )

    t_mod = (2.0 * math.pi / abs(cylinder.Omega)) if abs(cylinder.Omega) > 1e-9 else (2.0 * math.pi / cylinder.omega0)
    t_total = float(n_mod_periods) * t_mod
    n_steps = int(math.ceil(t_total / solver.dt))

    # Seed broadband random noise strictly inside r <= R
    rng = np.random.default_rng(int(seed))
    xe, ye = np.meshgrid(solver.grid.x_int, solver.grid.y_int, indexing="ij")
    mask = np.hypot(xe - solver.center[0], ye - solver.center[1]) <= cylinder.R
    noise = rng.standard_normal(solver.grid.shape) * float(noise_amp)
    solver.Ez[mask] = noise[mask]
    if solver.use_lorentz:
        solver.Dz[mask] = solver.Ez[mask]
    else:
        solver.Dz[mask] = solver.eps_curr[mask] * solver.Ez[mask]

    sample_stride = max(1, n_steps // 260)
    t_list: List[float] = []
    u_list: List[float] = []
    max_field = float(np.max(np.abs(solver.Ez)))
    diverged = False

    for step in range(n_steps):
        solver.step(source=None)
        if (step + 1) % sample_stride == 0 or step == n_steps - 1:
            u_val = solver.total_em_energy()
            f_max = float(np.max(np.abs(solver.Ez)))
            if not math.isfinite(u_val) or not math.isfinite(f_max) or f_max > 1e6:
                diverged = True
                t_list.append(float(step + 1) * solver.dt)
                u_list.append(float("inf"))
                max_field = float("inf")
                break
            max_field = max(max_field, f_max)
            t_list.append(float(step + 1) * solver.dt)
            u_list.append(u_val)

    t_arr = np.asarray(t_list, dtype=np.float64)
    u_arr = np.asarray(u_list, dtype=np.float64)

    if diverged:
        gamma = float("+inf")
        stable = False
        ratio_end_mid = float("inf")
    else:
        mid = len(t_arr) // 2
        t_fit = t_arr[mid:]
        u_fit = np.maximum(u_arr[mid:], 1e-300)
        # U_EM ~ exp(2 * gamma * t) => amplitude rate gamma = 0.5 * slope(log U_EM)
        slope = float(np.polyfit(t_fit, np.log(u_fit), 1)[0])
        gamma = 0.5 * slope
        ratio_end_mid = float(u_arr[-1] / max(u_arr[mid], 1e-300))
        # Also guard against floating-underflow floor (if u dropped below 1e-30 of initial energy, strictly stable)
        if u_arr[-1] < 1e-28 * max(u_arr[0], 1e-30):
            gamma = min(gamma, -1.0)
            stable = True
        else:
            stable = bool(gamma < 0.0 and ratio_end_mid < 1.0)

    return {
        "stable": bool(stable),
        "gamma": float(gamma),
        "n_mod_periods": float(n_mod_periods),
        "t_total": float(t_total),
        "n_steps": int(n_steps),
        "ratio_end_to_mid": float(ratio_end_mid),
        "u_init": float(u_arr[0]) if u_arr.size else 0.0,
        "u_final": float(u_arr[-1]) if u_arr.size else 0.0,
        "max_field": float(max_field),
        "lorentz_omega_res": lorentz_omega_res,
        "t": t_arr,
        "u_em": u_arr,
    }


def run_grazing_beam_fdtd(
    cylinder: KerrCylinder2D,
    *,
    impact_b_over_R: float = +0.55,
    impact_b: Optional[float] = None,
    w0: float = 0.50,
    dx: float = 0.03,
    n_cycles: float = 18.0,
    pulse_fwidth_ratio: float = 0.16,
    lorentz_omega_res: Optional[float] = None,
    lorentz_gamma_ratio: float = 0.02,
    gamma_L: Optional[float] = None,
    modulation_model: str = "rhs_wp",
    d_omega_res_sq_layers: Optional[np.ndarray] = None,
    max_stiff_mod_ratio: Optional[float] = None,
    npml: int = 16,
    courant: float = 0.90,
    supersample: int = 4,
    record_snapshots: bool = True,
    snapshot_stride: int = 10,
) -> Dict[str, Any]:
    """Launch a unidirectional ``+x`` grazing Gaussian beam past the spinning Kerr cylinder.

    Sign convention (CCW rotation ``cos(p*theta - Omega*t)`` for ``Omega > 0``):
      - ``impact_b > 0`` (e.g. ``+0.55 R``): launched at ``y0 = yc - impact_b`` (bottom edge moving in ``+x``,
        **CO-ROTATING**, ``L_z > 0`` -> ergosphere superradiant boost).
      - ``impact_b < 0`` (e.g. ``-0.55 R``): launched at ``y0 = yc - impact_b`` (top edge moving in ``-x``,
        **COUNTER-ROTATING**, ``L_z < 0`` -> black-hole plunge capture).
    """
    b_val = float(impact_b) if impact_b is not None else float(impact_b_over_R) * cylinder.R
    domain_half = max(cylinder.R + 1.15, abs(b_val) + 2.2 * float(w0) + 0.45)

    solver = KerrFDTD2DSolver(
        cylinder,
        dx=dx,
        domain_half_width=domain_half,
        npml=npml,
        courant=courant,
        supersample=supersample,
        lorentz_omega_res=lorentz_omega_res,
        lorentz_gamma_ratio=lorentz_gamma_ratio,
        gamma_L=gamma_L,
        modulation_model=modulation_model,
        d_omega_res_sq_layers=d_omega_res_sq_layers,
        max_stiff_mod_ratio=max_stiff_mod_ratio,
    )
    vac_cyl = KerrCylinder2D(
        r_edges=np.array([cylinder.R]),
        eps0_layers=np.array([1.0]),
        deps_layers=np.array([0.0]),
        sigma_layers=np.array([0.0]),
        p=cylinder.p,
        Omega=0.0,
        omega0=cylinder.omega0,
    )
    solver_vac = KerrFDTD2DSolver(
        vac_cyl,
        dx=dx,
        domain_half_width=domain_half,
        npml=npml,
        courant=courant,
        supersample=1,
    )

    x_src = npml + 6
    y0 = solver.center[1] - b_val  # exact CCW co-rotating (+b -> bottom edge, +x velocity)
    omega0 = cylinder.omega0
    fwidth = float(pulse_fwidth_ratio) * omega0
    tau = 1.0 / fwidth
    t0_pulse = 3.2 * tau

    def _wf(t: float) -> float:
        dt_p = float(t) - t0_pulse
        return math.exp(-0.5 * (dt_p / tau) ** 2) * math.cos(omega0 * dt_p)

    t_total = max(float(n_cycles) * (2.0 * math.pi / omega0), t0_pulse + 4.5 * tau + 2.5 * domain_half)
    n_steps = int(math.ceil(t_total / solver.dt))

    # Box enclosing cylinder strictly to the right of x_src (no source inside box!)
    i0 = x_src + 2
    i1 = solver.grid.nx - npml - 4
    j0 = npml + 4
    j1 = solver.grid.ny - npml - 4
    solver.init_energy_box(i0, i1, j0, j1)

    beam_vac = GaussianBeam2D(solver_vac.grid, x_src=x_src, y0=y0, w0=w0, dt=solver_vac.dt, waveform_fn=_wf)
    beam = GaussianBeam2D(solver.grid, x_src=x_src, y0=y0, w0=w0, dt=solver.dt, waveform_fn=_wf)

    # 1) Reference vacuum run for exact incident beam energy and forward/backward ratio
    e_in_beam = 0.0
    e_bwd_vac = 0.0
    x_fwd = x_src + 2
    x_bwd = x_src - 3
    for _ in range(n_steps):
        ez_p = solver_vac.Ez.copy()
        solver_vac.step(source=beam_vac)
        ez_m = 0.5 * (solver_vac.Ez + ez_p)
        # +x flux at x_fwd + 1/2: S_x = -Ez * Hy
        sx_f = -0.5 * float(np.sum((ez_m[x_fwd, :] + ez_m[x_fwd + 1, :]) * solver_vac.Hy[x_fwd, :])) * solver_vac.dy
        sx_b = +0.5 * float(np.sum((ez_m[x_bwd, :] + ez_m[x_bwd + 1, :]) * solver_vac.Hy[x_bwd, :])) * solver_vac.dy
        e_in_beam += sx_f * solver_vac.dt
        e_bwd_vac += sx_b * solver_vac.dt

    # 2) Active spinning Kerr cylinder run
    snapshots: List[np.ndarray] = []
    snap_times: List[float] = []
    e_trans = 0.0
    e_back = 0.0
    x_trans = i1
    for step in range(n_steps):
        ez_p = solver.Ez.copy()
        solver.step(source=beam)
        ez_m = 0.5 * (solver.Ez + ez_p)
        sx_tr = -0.5 * float(np.sum((ez_m[x_trans, j0 : j1 + 1] + ez_m[x_trans + 1, j0 : j1 + 1]) * solver.Hy[x_trans, j0 : j1 + 1])) * solver.dy
        sx_bk = +0.5 * float(np.sum((ez_m[x_bwd, :] + ez_m[x_bwd + 1, :]) * solver.Hy[x_bwd, :])) * solver.dy
        e_trans += sx_tr * solver.dt
        e_back += sx_bk * solver.dt
        if record_snapshots and (step % max(1, int(snapshot_stride)) == 0 or step == n_steps - 1):
            snapshots.append(solver.Ez.copy())
            snap_times.append(float(step + 1) * solver.dt)

    energy = solver.energy_balance_summary(e_in_beam)
    # Net scattered+transmitted energy exiting the box relative to incident beam energy:
    # Since E_net_out = E_out_total - E_in_beam, E_out_total = E_in_beam + E_net_out
    e_out_total = e_in_beam + energy["E_net_out"]
    net_gain = e_out_total / max(e_in_beam, 1e-12)
    fb_db = 10.0 * math.log10(max(e_in_beam, 1e-30) / max(abs(e_bwd_vac), 1e-30))

    return {
        "impact_b": float(b_val),
        "impact_b_over_R": float(b_val / cylinder.R),
        "co_rotating": bool(b_val > 0.0),
        "y0": float(y0),
        "w0": float(w0),
        "dx": float(dx),
        "dt": float(solver.dt),
        "n_steps": int(n_steps),
        "E_in_beam": float(e_in_beam),
        "E_out_total": float(e_out_total),
        "E_trans_right": float(e_trans),
        "E_back_scat": float(max(0.0, e_back - e_bwd_vac)),
        "E_ohm": energy["E_ohm"],
        "E_pump_mid": energy["E_pump_mid"],
        "E_pump_exact": energy["E_pump_exact"],
        "net_gain": float(net_gain),
        "net_absorption": float(1.0 - net_gain),
        "beam_fb_db": float(fb_db),
        "energy_balance": energy,
        "energy_balance_rel_err": energy["energy_balance_rel_err"],
        "energy_balance_exact_rel_err": energy["energy_balance_exact_rel_err"],
        "snapshots": snapshots,
        "snap_times": np.asarray(snap_times, dtype=np.float64),
        "eps0_grid": solver.eps0_grid,
        "center": solver.center,
        "grid_extent": (0.0, solver.grid.lx, 0.0, solver.grid.ly),
    }


def run_chiral_vortex_pulse_fdtd(
    cylinder: KerrCylinder2D,
    *,
    m0: int = +1,
    dx: float = 0.02,
    pulse_fwidth_ratio: float = 0.05,
    n_cycles_total: Optional[float] = None,
    n_frames: int = 60,
    lorentz_omega_res: Optional[float] = None,
    lorentz_gamma_ratio: float = 0.02,
    gamma_L: Optional[float] = None,
    modulation_model: str = "rhs_wp",
    d_omega_res_sq_layers: Optional[np.ndarray] = None,
    max_stiff_mod_ratio: Optional[float] = None,
    npml: int = 18,
    courant: float = 0.90,
    supersample: int = 4,
    record_frames: bool = True,
) -> Dict[str, Any]:
    """Launch a finite-duration inward chiral spiral wavepacket ``m0`` and track its rebound & HUD energy.

    Uses ``InwardChiralPulseTFSF`` at ``r_src > R`` so exterior ``r > r_src`` sees zero launch artifact
    and captures purely the rebounded / superradiant outgoing spiral across an exterior Yee box ``box_ext``.
    """
    l_in = cylinder.R + 0.14
    r_src = max(cylinder.R + 0.65, math.sqrt(2.0) * l_in + 0.20)
    l_ext = r_src + 0.24
    domain_half = l_ext + 0.36

    solver = KerrFDTD2DSolver(
        cylinder,
        dx=dx,
        domain_half_width=domain_half,
        npml=npml,
        courant=courant,
        supersample=supersample,
        lorentz_omega_res=lorentz_omega_res,
        lorentz_gamma_ratio=lorentz_gamma_ratio,
        gamma_L=gamma_L,
        modulation_model=modulation_model,
        d_omega_res_sq_layers=d_omega_res_sq_layers,
        max_stiff_mod_ratio=max_stiff_mod_ratio,
    )

    ci, cj = solver.center_idx
    half_in = int(round(l_in / solver.dx))
    half_ext = int(round(l_ext / solver.dx))
    solver.init_energy_box(ci - half_in, ci + half_in, cj - half_in, cj + half_in)
    ex_i0, ex_i1 = ci - half_ext, ci + half_ext
    ex_j0, ex_j1 = cj - half_ext, cj + half_ext

    src = InwardChiralPulseTFSF(
        solver.grid,
        solver.center,
        r_src=r_src,
        omega0=cylinder.omega0,
        m0=m0,
        dt=solver.dt,
        pulse_fwidth_ratio=pulse_fwidth_ratio,
        amplitude=1.0,
        n_quad=31,
        use_yee_k=True,
    )

    t0_cycle = 2.0 * math.pi / cylinder.omega0
    t_default = src.t0_pulse + 4.2 * src.tau + 2.6 * r_src + 4.0 * cylinder.R
    t_total = t_default if n_cycles_total is None else float(n_cycles_total) * t0_cycle
    n_steps = int(math.ceil(t_total / solver.dt))

    t_frame_start = max(0.0, src.t0_pulse - 2.1 * src.tau)
    step_frame_start = min(n_steps - 1, int(math.floor(t_frame_start / solver.dt)))
    nf = max(2, int(n_frames))
    frame_steps = set(int(s) for s in np.linspace(step_frame_start, n_steps - 1, nf).round())

    t_arr = np.empty(n_steps, dtype=np.float64)
    e_in_cum = np.empty(n_steps, dtype=np.float64)
    e_out_cum = np.empty(n_steps, dtype=np.float64)
    e_pump_cum = np.empty(n_steps, dtype=np.float64)
    e_ohm_cum = np.empty(n_steps, dtype=np.float64)
    u_em_arr = np.empty(n_steps, dtype=np.float64)

    frames_ez: List[np.ndarray] = []
    frames_abs_ez: List[np.ndarray] = []
    frame_times: List[float] = []
    frame_e_in: List[float] = []
    frame_e_out: List[float] = []
    frame_e_pump: List[float] = []
    frame_u_em: List[float] = []

    e_in_acc = 0.0
    e_out_acc = 0.0
    dt = solver.dt

    for step in range(n_steps):
        t_mid = (float(step) + 0.5) * dt
        e_in_acc += src.incident_power(t_mid) * dt

        ez_prev = solver.Ez.copy()
        solver.step(source=src)
        ez_mid = 0.5 * (solver.Ez + ez_prev)

        # Outward Yee-face Poynting flux across exterior box strictly outside r_src (pure rebounded spiral!)
        fx_r = -0.5 * float(np.sum((ez_mid[ex_i1, ex_j0 : ex_j1 + 1] + ez_mid[ex_i1 + 1, ex_j0 : ex_j1 + 1]) * solver.Hy[ex_i1, ex_j0 : ex_j1 + 1])) * solver.dy
        fx_l = +0.5 * float(np.sum((ez_mid[ex_i0 - 1, ex_j0 : ex_j1 + 1] + ez_mid[ex_i0, ex_j0 : ex_j1 + 1]) * solver.Hy[ex_i0 - 1, ex_j0 : ex_j1 + 1])) * solver.dy
        fy_t = +0.5 * float(np.sum((ez_mid[ex_i0 : ex_i1 + 1, ex_j1] + ez_mid[ex_i0 : ex_i1 + 1, ex_j1 + 1]) * solver.Hx[ex_i0 : ex_i1 + 1, ex_j1])) * solver.dx
        fy_b = -0.5 * float(np.sum((ez_mid[ex_i0 : ex_i1 + 1, ex_j0 - 1] + ez_mid[ex_i0 : ex_i1 + 1, ex_j0]) * solver.Hx[ex_i0 : ex_i1 + 1, ex_j0 - 1])) * solver.dx
        e_out_acc += (fx_r + fx_l + fy_t + fy_b) * dt

        u_box = solver.box_em_energy(exact_collocated=False)
        t_now = float(step + 1) * dt
        t_arr[step] = t_now
        e_in_cum[step] = e_in_acc
        e_out_cum[step] = e_out_acc
        e_pump_cum[step] = solver._e_pump_mid
        e_ohm_cum[step] = solver._e_ohm
        u_em_arr[step] = u_box

        if record_frames and step in frame_steps:
            ez_f32 = solver.Ez.astype(np.float32, copy=True)
            frames_ez.append(ez_f32)
            frames_abs_ez.append(np.abs(ez_f32))
            frame_times.append(t_now)
            frame_e_in.append(e_in_acc)
            frame_e_out.append(e_out_acc)
            frame_e_pump.append(solver._e_pump_mid)
            frame_u_em.append(u_box)

    energy = solver.energy_balance_summary(e_in_acc)
    denom_in = max(e_in_acc, 1e-12)
    return {
        "m0": int(m0),
        "dx": float(dx),
        "dt": float(dt),
        "n_steps": int(n_steps),
        "grid_shape": tuple(solver.grid.shape),
        "r_src": float(r_src),
        "pulse_fwidth_ratio": float(pulse_fwidth_ratio),
        "lorentz_omega_res": lorentz_omega_res,
        "t": t_arr,
        "e_in_cum": e_in_cum,
        "e_out_cum": e_out_cum,
        "e_pump_cum": e_pump_cum,
        "e_ohm_cum": e_ohm_cum,
        "u_em": u_em_arr,
        "e_in_final": float(e_in_acc),
        "e_out_final": float(e_out_acc),
        "e_pump_final": float(solver._e_pump_mid),
        "e_ohm_final": float(solver._e_ohm),
        "e_out_over_e_in_final": float(e_out_acc / denom_in),
        "e_pump_over_e_in_final": float(solver._e_pump_mid / denom_in),
        "energy_balance": energy,
        "energy_balance_rel_err": energy["energy_balance_rel_err"],
        "energy_balance_exact_rel_err": energy["energy_balance_exact_rel_err"],
        "frames_ez": frames_ez,
        "frames_abs_ez": frames_abs_ez,
        "frame_times": np.asarray(frame_times, dtype=np.float64),
        "frame_e_in": np.asarray(frame_e_in, dtype=np.float64),
        "frame_e_out": np.asarray(frame_e_out, dtype=np.float64),
        "frame_e_pump": np.asarray(frame_e_pump, dtype=np.float64),
        "frame_u_em": np.asarray(frame_u_em, dtype=np.float64),
        "eps0_grid": solver.eps0_grid,
        "center": solver.center,
        "grid_extent": (0.0, solver.grid.lx, 0.0, solver.grid.ly),
    }


__all__ = [
    "CircularChiralTFSF",
    "GaussianBeam2D",
    "InwardChiralPulseTFSF",
    "KerrCylinder2D",
    "KerrFDTD2DSolver",
    "run_chiral_vortex_pulse_fdtd",
    "run_chiral_wave_fdtd",
    "run_grazing_beam_fdtd",
    "run_zero_input_stability",
]
