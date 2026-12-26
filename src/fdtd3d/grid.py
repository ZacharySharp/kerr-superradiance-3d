"""3D staggered Yee grid geometry and staggered permittivity averaging/VJPs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, Union

import numpy as np


NPML3DSpec = Union[
    int,
    Tuple[int, int, int],
    Tuple[int, int, int, int, int, int],
]


def normalize_npml_3d(npml: NPML3DSpec) -> Tuple[int, int, int, int, int, int]:
    """Normalize 3D PML thickness to a 6-tuple ``(px0, px1, py0, py1, pz0, pz1)``."""
    if isinstance(npml, (int, np.integer)):
        n = int(npml)
        if n < 0:
            raise ValueError(f"npml must be >= 0, got {n}")
        return (n, n, n, n, n, n)
    if len(npml) == 3:
        px, py, pz = (int(v) for v in npml)
        if px < 0 or py < 0 or pz < 0:
            raise ValueError(f"npml values must be >= 0, got {npml}")
        return (px, px, py, py, pz, pz)
    if len(npml) == 6:
        vals = tuple(int(v) for v in npml)
        if any(v < 0 for v in vals):
            raise ValueError(f"npml values must be >= 0, got {npml}")
        return vals  # type: ignore[return-value]
    raise ValueError(f"npml must be an int, 3-tuple, or 6-tuple; got {npml!r}")


def average_staggered_3d(
    eps: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Average node permittivity ``eps`` onto 3D Yee edge locations.

    Edge positions:
      - ``eps_x[i, j, k]`` at ``(i + 1/2, j, k)``
      - ``eps_y[i, j, k]`` at ``(i, j + 1/2, k)``
      - ``eps_z[i, j, k]`` at ``(i, j, k + 1/2)``
    with clamped upper-boundary faces.
    """
    arr = np.asarray(eps)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array for eps, got shape {arr.shape}")

    eps_x = np.empty_like(arr)
    eps_x[:-1, :, :] = 0.5 * (arr[:-1, :, :] + arr[1:, :, :])
    eps_x[-1, :, :] = arr[-1, :, :]

    eps_y = np.empty_like(arr)
    eps_y[:, :-1, :] = 0.5 * (arr[:, :-1, :] + arr[:, 1:, :])
    eps_y[:, -1, :] = arr[:, -1, :]

    eps_z = np.empty_like(arr)
    eps_z[:, :, :-1] = 0.5 * (arr[:, :, :-1] + arr[:, :, 1:])
    eps_z[:, :, -1] = arr[:, :, -1]

    return eps_x, eps_y, eps_z


def average_face_3d(
    mu: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Average node permeability ``mu`` onto 3D Yee face centers `(Hx, Hy, Hz)`."""
    arr = np.asarray(mu)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array for mu, got shape {arr.shape}")

    # Temporary padded clamped view along axes to do exact 4-corner average cleanly
    py_hi = np.empty_like(arr)
    py_hi[:, :-1, :] = arr[:, 1:, :]
    py_hi[:, -1, :] = arr[:, -1, :]

    pz_hi = np.empty_like(arr)
    pz_hi[:, :, :-1] = arr[:, :, 1:]
    pz_hi[:, :, -1] = arr[:, :, -1]

    px_hi = np.empty_like(arr)
    px_hi[:-1, :, :] = arr[1:, :, :]
    px_hi[-1, :, :] = arr[-1, :, :]

    pyz_hi = np.empty_like(arr)
    pyz_hi[:, :-1, :] = pz_hi[:, 1:, :]
    pyz_hi[:, -1, :] = pz_hi[:, -1, :]
    mu_x = 0.25 * (arr + py_hi + pz_hi + pyz_hi)

    pxz_hi = np.empty_like(arr)
    pxz_hi[:-1, :, :] = pz_hi[1:, :, :]
    pxz_hi[-1, :, :] = pz_hi[-1, :, :]
    mu_y = 0.25 * (arr + px_hi + pz_hi + pxz_hi)

    pxy_hi = np.empty_like(arr)
    pxy_hi[:-1, :, :] = py_hi[1:, :, :]
    pxy_hi[-1, :, :] = py_hi[-1, :, :]
    mu_z = 0.25 * (arr + px_hi + py_hi + pxy_hi)

    return mu_x, mu_y, mu_z


def avg_x_3d_vjp(gx: np.ndarray) -> np.ndarray:
    """Exact vector-Jacobian product (transpose) of x-edge staggered averaging."""
    g = np.zeros_like(gx)
    g[:-1, :, :] += 0.5 * gx[:-1, :, :]
    g[1:, :, :] += 0.5 * gx[:-1, :, :]
    g[-1, :, :] += gx[-1, :, :]
    return g


def avg_y_3d_vjp(gy: np.ndarray) -> np.ndarray:
    """Exact vector-Jacobian product (transpose) of y-edge staggered averaging."""
    g = np.zeros_like(gy)
    g[:, :-1, :] += 0.5 * gy[:, :-1, :]
    g[:, 1:, :] += 0.5 * gy[:, :-1, :]
    g[:, -1, :] += gy[:, -1, :]
    return g


def avg_z_3d_vjp(gz: np.ndarray) -> np.ndarray:
    """Exact vector-Jacobian product (transpose) of z-edge staggered averaging."""
    g = np.zeros_like(gz)
    g[:, :, :-1] += 0.5 * gz[:, :, :-1]
    g[:, :, 1:] += 0.5 * gz[:, :, :-1]
    g[:, :, -1] += gz[:, :, -1]
    return g


@dataclass
class YeeGrid3D:
    """3D staggered Yee grid of shape ``(nx, ny, nz)``."""

    nx: int
    ny: int
    nz: int
    dx: float
    dy: float | None = None
    dz: float | None = None
    npml: NPML3DSpec = 10

    def __post_init__(self) -> None:
        self.nx = int(self.nx)
        self.ny = int(self.ny)
        self.nz = int(self.nz)
        self.dx = float(self.dx)
        self.dy = float(self.dx if self.dy is None else self.dy)
        self.dz = float(self.dx if self.dz is None else self.dz)

        if self.nx < 2 or self.ny < 2 or self.nz < 2:
            raise ValueError(
                f"Grid dimensions must be >= 2, got ({self.nx}, {self.ny}, {self.nz})"
            )
        if self.dx <= 0.0 or self.dy <= 0.0 or self.dz <= 0.0:
            raise ValueError(
                f"Grid spacings must be > 0, got dx={self.dx}, dy={self.dy}, dz={self.dz}"
            )

        self.npml_tuple: Tuple[int, int, int, int, int, int] = normalize_npml_3d(self.npml)
        px0, px1, py0, py1, pz0, pz1 = self.npml_tuple
        if px0 + px1 >= self.nx:
            raise ValueError(f"x PML layers ({px0}+{px1}) must be < nx ({self.nx})")
        if py0 + py1 >= self.ny:
            raise ValueError(f"y PML layers ({py0}+{py1}) must be < ny ({self.ny})")
        if pz0 + pz1 >= self.nz:
            raise ValueError(f"z PML layers ({pz0}+{pz1}) must be < nz ({self.nz})")

    @property
    def shape(self) -> Tuple[int, int, int]:
        return (self.nx, self.ny, self.nz)

    @property
    def size(self) -> int:
        return self.nx * self.ny * self.nz

    @property
    def dv(self) -> float:
        return self.dx * self.dy * self.dz

    @property
    def lx(self) -> float:
        return self.nx * self.dx

    @property
    def ly(self) -> float:
        return self.ny * self.dy

    @property
    def lz(self) -> float:
        return self.nz * self.dz

    @property
    def x_int(self) -> np.ndarray:
        return np.arange(self.nx, dtype=np.float64) * self.dx

    @property
    def x_half(self) -> np.ndarray:
        return (np.arange(self.nx, dtype=np.float64) + 0.5) * self.dx

    @property
    def y_int(self) -> np.ndarray:
        return np.arange(self.ny, dtype=np.float64) * self.dy

    @property
    def y_half(self) -> np.ndarray:
        return (np.arange(self.ny, dtype=np.float64) + 0.5) * self.dy

    @property
    def z_int(self) -> np.ndarray:
        return np.arange(self.nz, dtype=np.float64) * self.dz

    @property
    def z_half(self) -> np.ndarray:
        return (np.arange(self.nz, dtype=np.float64) + 0.5) * self.dz

    @property
    def interior_bounds(self) -> Tuple[int, int, int, int, int, int]:
        px0, px1, py0, py1, pz0, pz1 = self.npml_tuple
        return (px0, self.nx - px1, py0, self.ny - py1, pz0, self.nz - pz1)

    def interior_slices(self) -> Tuple[slice, slice, slice]:
        """Return ``(slice_x, slice_y, slice_z)`` covering the non-PML interior."""
        x0, x1, y0, y1, z0, z1 = self.interior_bounds
        return (slice(x0, x1), slice(y0, y1), slice(z0, z1))

    def dt_cfl(self, eps_min: float = 1.0, mu_min: float = 1.0) -> float:
        """Compute exact 3D Yee Courant-Friedrichs-Lewy time-step stability limit."""
        if eps_min <= 0.0 or mu_min <= 0.0:
            raise ValueError(
                f"eps_min and mu_min must be > 0, got eps_min={eps_min}, mu_min={mu_min}"
            )
        inv_ds2 = (1.0 / (self.dx ** 2)) + (1.0 / (self.dy ** 2)) + (1.0 / (self.dz ** 2))
        return float(np.sqrt(float(eps_min) * float(mu_min)) / np.sqrt(inv_ds2))


__all__ = [
    "NPML3DSpec",
    "YeeGrid3D",
    "average_face_3d",
    "average_staggered_3d",
    "avg_x_3d_vjp",
    "avg_y_3d_vjp",
    "avg_z_3d_vjp",
    "normalize_npml_3d",
]
