"""Slab-allocated 3D Convolutional Perfectly Matched Layer (CPML) for Yee FDTD."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from src.fdtd3d.grid import NPML3DSpec, YeeGrid3D, normalize_npml_3d


@dataclass
class CPMLParams3D:
    """Parameters for polynomial-graded 3D Recursive Convolutional PML (CPML)."""

    m: float = 3.0
    ma: float = 1.0
    kappa_max: float = 1.0
    alpha_max: float = 0.05
    r0: float = 1e-8

    @classmethod
    def coerce(cls, params: CPMLParams3D | Mapping[str, Any] | None) -> CPMLParams3D:
        if params is None:
            return cls()
        if isinstance(params, cls):
            return params
        if isinstance(params, Mapping):
            return cls(**params)
        raise TypeError(f"Expected CPMLParams3D, mapping, or None; got {type(params)!r}")


def _cpml_1d_slab_coeffs(
    n: int,
    du: float,
    p_low: int,
    p_high: int,
    dt: float,
    cfg: CPMLParams3D,
) -> Dict[str, Optional[np.ndarray]]:
    """Compute 1D CPML ``(b, a, inv_k)`` arrays restricted to the low/high PML slabs."""
    u_int = np.arange(n, dtype=np.float64) * du
    u_half = (np.arange(n, dtype=np.float64) + 0.5) * du

    def _eval_side(u_arr: np.ndarray, l_pml: int, is_low: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        l_phys = float(l_pml) * du
        sigma_max = -(cfg.m + 1.0) * math.log(max(cfg.r0, 1e-16)) / (2.0 * l_phys)
        if is_low:
            u_iface = float(l_pml) * du
            d_norm = np.clip((u_iface - u_arr) / l_phys, 0.0, 1.0)
        else:
            u_iface = float(n - l_pml) * du
            d_norm = np.clip((u_arr - u_iface) / l_phys, 0.0, 1.0)

        sigma = sigma_max * (d_norm ** cfg.m)
        kappa = 1.0 + (cfg.kappa_max - 1.0) * (d_norm ** cfg.m)
        alpha = cfg.alpha_max * ((1.0 - d_norm) ** cfg.ma)

        b = np.exp(-((sigma / kappa) + alpha) * dt)
        a = np.zeros_like(u_arr)
        nz = sigma > 0.0
        if np.any(nz):
            denom = sigma[nz] * kappa[nz] + (kappa[nz] ** 2) * alpha[nz]
            a[nz] = (sigma[nz] / denom) * (b[nz] - 1.0)
        inv_k = 1.0 / kappa
        return b, a, inv_k

    out: Dict[str, Optional[np.ndarray]] = {
        "b_int_low": None,
        "a_int_low": None,
        "ik_int_low": None,
        "b_half_low": None,
        "a_half_low": None,
        "ik_half_low": None,
        "b_int_high": None,
        "a_int_high": None,
        "ik_int_high": None,
        "b_half_high": None,
        "a_half_high": None,
        "ik_half_high": None,
    }

    if p_low > 0:
        b, a, ik = _eval_side(u_int[:p_low], p_low, is_low=True)
        out["b_int_low"], out["a_int_low"], out["ik_int_low"] = b, a, ik
        b, a, ik = _eval_side(u_half[:p_low], p_low, is_low=True)
        out["b_half_low"], out["a_half_low"], out["ik_half_low"] = b, a, ik

    if p_high > 0:
        b, a, ik = _eval_side(u_int[n - p_high :], p_high, is_low=False)
        out["b_int_high"], out["a_int_high"], out["ik_int_high"] = b, a, ik
        b, a, ik = _eval_side(u_half[n - p_high :], p_high, is_low=False)
        out["b_half_high"], out["a_half_high"], out["ik_half_high"] = b, a, ik

    return out


class CPMLState3D:
    """Slab-allocated 3D CPML auxiliary fields (zero interior memory/FLOP overhead)."""

    def __init__(
        self,
        grid: YeeGrid3D,
        dt: float,
        dtype: Any = np.float32,
        params: CPMLParams3D | Mapping[str, Any] | None = None,
        npml: Optional[NPML3DSpec] = None,
    ) -> None:
        self.grid = grid
        self.dt = float(dt)
        self.dtype = np.dtype(dtype)
        self.params = CPMLParams3D.coerce(params)
        self.npml: Tuple[int, int, int, int, int, int] = (
            grid.npml_tuple if npml is None else normalize_npml_3d(npml)
        )
        px0, px1, py0, py1, pz0, pz1 = self.npml
        nx, ny, nz = grid.shape

        cx = _cpml_1d_slab_coeffs(nx, grid.dx, px0, px1, self.dt, self.params)
        cy = _cpml_1d_slab_coeffs(ny, grid.dy, py0, py1, self.dt, self.params)
        cz = _cpml_1d_slab_coeffs(nz, grid.dz, pz0, pz1, self.dt, self.params)

        def _cast(arr: Optional[np.ndarray], shape: Tuple[int, int, int]) -> Optional[np.ndarray]:
            if arr is None:
                return None
            return np.asarray(arr, dtype=self.dtype).reshape(shape)

        # Broadcasted 1D coefficient slabs
        self._x_int_low = (
            _cast(cx["b_int_low"], (px0, 1, 1)),
            _cast(cx["a_int_low"], (px0, 1, 1)),
            _cast(cx["ik_int_low"], (px0, 1, 1)),
        ) if px0 > 0 else None
        self._x_half_low = (
            _cast(cx["b_half_low"], (px0, 1, 1)),
            _cast(cx["a_half_low"], (px0, 1, 1)),
            _cast(cx["ik_half_low"], (px0, 1, 1)),
        ) if px0 > 0 else None
        self._x_int_high = (
            _cast(cx["b_int_high"], (px1, 1, 1)),
            _cast(cx["a_int_high"], (px1, 1, 1)),
            _cast(cx["ik_int_high"], (px1, 1, 1)),
        ) if px1 > 0 else None
        self._x_half_high = (
            _cast(cx["b_half_high"], (px1, 1, 1)),
            _cast(cx["a_half_high"], (px1, 1, 1)),
            _cast(cx["ik_half_high"], (px1, 1, 1)),
        ) if px1 > 0 else None

        self._y_int_low = (
            _cast(cy["b_int_low"], (1, py0, 1)),
            _cast(cy["a_int_low"], (1, py0, 1)),
            _cast(cy["ik_int_low"], (1, py0, 1)),
        ) if py0 > 0 else None
        self._y_half_low = (
            _cast(cy["b_half_low"], (1, py0, 1)),
            _cast(cy["a_half_low"], (1, py0, 1)),
            _cast(cy["ik_half_low"], (1, py0, 1)),
        ) if py0 > 0 else None
        self._y_int_high = (
            _cast(cy["b_int_high"], (1, py1, 1)),
            _cast(cy["a_int_high"], (1, py1, 1)),
            _cast(cy["ik_int_high"], (1, py1, 1)),
        ) if py1 > 0 else None
        self._y_half_high = (
            _cast(cy["b_half_high"], (1, py1, 1)),
            _cast(cy["a_half_high"], (1, py1, 1)),
            _cast(cy["ik_half_high"], (1, py1, 1)),
        ) if py1 > 0 else None

        self._z_int_low = (
            _cast(cz["b_int_low"], (1, 1, pz0)),
            _cast(cz["a_int_low"], (1, 1, pz0)),
            _cast(cz["ik_int_low"], (1, 1, pz0)),
        ) if pz0 > 0 else None
        self._z_half_low = (
            _cast(cz["b_half_low"], (1, 1, pz0)),
            _cast(cz["a_half_low"], (1, 1, pz0)),
            _cast(cz["ik_half_low"], (1, 1, pz0)),
        ) if pz0 > 0 else None
        self._z_int_high = (
            _cast(cz["b_int_high"], (1, 1, pz1)),
            _cast(cz["a_int_high"], (1, 1, pz1)),
            _cast(cz["ik_int_high"], (1, 1, pz1)),
        ) if pz1 > 0 else None
        self._z_half_high = (
            _cast(cz["b_half_high"], (1, 1, pz1)),
            _cast(cz["a_half_high"], (1, 1, pz1)),
            _cast(cz["ik_half_high"], (1, 1, pz1)),
        ) if pz1 > 0 else None

        # Slab-only auxiliary memory psi arrays: (low_slab, high_slab) per curl term
        self.psi_x: Dict[str, Tuple[Optional[np.ndarray], Optional[np.ndarray]]] = {
            name: (
                np.zeros((px0, ny, nz), dtype=self.dtype) if px0 > 0 else None,
                np.zeros((px1, ny, nz), dtype=self.dtype) if px1 > 0 else None,
            )
            for name in ("hy_x", "hz_x", "ey_x", "ez_x")
        }
        self.psi_y: Dict[str, Tuple[Optional[np.ndarray], Optional[np.ndarray]]] = {
            name: (
                np.zeros((nx, py0, nz), dtype=self.dtype) if py0 > 0 else None,
                np.zeros((nx, py1, nz), dtype=self.dtype) if py1 > 0 else None,
            )
            for name in ("hx_y", "hz_y", "ex_y", "ez_y")
        }
        self.psi_z: Dict[str, Tuple[Optional[np.ndarray], Optional[np.ndarray]]] = {
            name: (
                np.zeros((nx, ny, pz0), dtype=self.dtype) if pz0 > 0 else None,
                np.zeros((nx, ny, pz1), dtype=self.dtype) if pz1 > 0 else None,
            )
            for name in ("hx_z", "hy_z", "ex_z", "ey_z")
        }
        self._scratch_x0 = np.empty((px0, ny, nz), dtype=self.dtype) if px0 > 0 else None
        self._scratch_x1 = np.empty((px1, ny, nz), dtype=self.dtype) if px1 > 0 else None
        self._scratch_y0 = np.empty((nx, py0, nz), dtype=self.dtype) if py0 > 0 else None
        self._scratch_y1 = np.empty((nx, py1, nz), dtype=self.dtype) if py1 > 0 else None
        self._scratch_z0 = np.empty((nx, ny, pz0), dtype=self.dtype) if pz0 > 0 else None
        self._scratch_z1 = np.empty((nx, ny, pz1), dtype=self.dtype) if pz1 > 0 else None

        self._px0, self._px1 = px0, px1
        self._py0, self._py1 = py0, py1
        self._pz0, self._pz1 = pz0, pz1

    def reset(self) -> None:
        """Zero all CPML slab auxiliary arrays."""
        for store in (self.psi_x, self.psi_y, self.psi_z):
            for low, high in store.values():
                if low is not None:
                    low.fill(0.0)
                if high is not None:
                    high.fill(0.0)

    def _stretch_slab(
        self,
        slab_view: np.ndarray,
        psi: np.ndarray,
        coeffs: Tuple[np.ndarray, np.ndarray, np.ndarray],
        scratch: np.ndarray,
    ) -> None:
        b, a, inv_k = coeffs
        # psi = b * psi + a * slab_view  (in-place using slab scratch buffer)
        psi *= b
        np.multiply(a, slab_view, out=scratch)
        psi += scratch
        # slab_view = inv_k * slab_view + psi
        slab_view *= inv_k
        slab_view += psi

    def apply_x_half(self, d_dx: np.ndarray, name: str) -> None:
        """Stretch x-derivative ``d_dx`` in place on the x PML half-grid slabs."""
        psi_low, psi_high = self.psi_x[name]
        if self._x_half_low is not None and psi_low is not None and self._scratch_x0 is not None:
            self._stretch_slab(d_dx[: self._px0, :, :], psi_low, self._x_half_low, self._scratch_x0)
        if self._x_half_high is not None and psi_high is not None and self._scratch_x1 is not None:
            self._stretch_slab(d_dx[-self._px1 :, :, :], psi_high, self._x_half_high, self._scratch_x1)

    def apply_x_int(self, d_dx: np.ndarray, name: str) -> None:
        """Stretch x-derivative ``d_dx`` in place on the x PML integer-grid slabs."""
        psi_low, psi_high = self.psi_x[name]
        if self._x_int_low is not None and psi_low is not None and self._scratch_x0 is not None:
            self._stretch_slab(d_dx[: self._px0, :, :], psi_low, self._x_int_low, self._scratch_x0)
        if self._x_int_high is not None and psi_high is not None and self._scratch_x1 is not None:
            self._stretch_slab(d_dx[-self._px1 :, :, :], psi_high, self._x_int_high, self._scratch_x1)

    def apply_y_half(self, d_dy: np.ndarray, name: str) -> None:
        """Stretch y-derivative ``d_dy`` in place on the y PML half-grid slabs."""
        psi_low, psi_high = self.psi_y[name]
        if self._y_half_low is not None and psi_low is not None and self._scratch_y0 is not None:
            self._stretch_slab(d_dy[:, : self._py0, :], psi_low, self._y_half_low, self._scratch_y0)
        if self._y_half_high is not None and psi_high is not None and self._scratch_y1 is not None:
            self._stretch_slab(d_dy[:, -self._py1 :, :], psi_high, self._y_half_high, self._scratch_y1)

    def apply_y_int(self, d_dy: np.ndarray, name: str) -> None:
        """Stretch y-derivative ``d_dy`` in place on the y PML integer-grid slabs."""
        psi_low, psi_high = self.psi_y[name]
        if self._y_int_low is not None and psi_low is not None and self._scratch_y0 is not None:
            self._stretch_slab(d_dy[:, : self._py0, :], psi_low, self._y_int_low, self._scratch_y0)
        if self._y_int_high is not None and psi_high is not None and self._scratch_y1 is not None:
            self._stretch_slab(d_dy[:, -self._py1 :, :], psi_high, self._y_int_high, self._scratch_y1)

    def apply_z_half(self, d_dz: np.ndarray, name: str) -> None:
        """Stretch z-derivative ``d_dz`` in place on the z PML half-grid slabs."""
        psi_low, psi_high = self.psi_z[name]
        if self._z_half_low is not None and psi_low is not None and self._scratch_z0 is not None:
            self._stretch_slab(d_dz[:, :, : self._pz0], psi_low, self._z_half_low, self._scratch_z0)
        if self._z_half_high is not None and psi_high is not None and self._scratch_z1 is not None:
            self._stretch_slab(d_dz[:, :, -self._pz1 :], psi_high, self._z_half_high, self._scratch_z1)

    def apply_z_int(self, d_dz: np.ndarray, name: str) -> None:
        """Stretch z-derivative ``d_dz`` in place on the z PML integer-grid slabs."""
        psi_low, psi_high = self.psi_z[name]
        if self._z_int_low is not None and psi_low is not None and self._scratch_z0 is not None:
            self._stretch_slab(d_dz[:, :, : self._pz0], psi_low, self._z_int_low, self._scratch_z0)
        if self._z_int_high is not None and psi_high is not None and self._scratch_z1 is not None:
            self._stretch_slab(d_dz[:, :, -self._pz1 :], psi_high, self._z_int_high, self._scratch_z1)


__all__ = ["CPMLParams3D", "CPMLState3D"]
