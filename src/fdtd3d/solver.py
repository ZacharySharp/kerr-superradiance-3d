"""6-component 3D vectorized Yee leapfrog FDTD solver under c=eps0=mu0=1 and e^{+i*omega*t}."""

from __future__ import annotations

import importlib.util
from typing import Any, Mapping, Optional, Protocol, Sequence, Tuple, Union

import numpy as np

from src.fdtd3d.cpml import CPMLParams3D, CPMLState3D
from src.fdtd3d.grid import YeeGrid3D, average_face_3d, average_staggered_3d


MaterialSpec3D = Union[float, np.ndarray]


class Source3DLike(Protocol):
    """Protocol for 3D FDTD sources."""

    def inject_h(self, solver: "FDTD3DSolver", step: int) -> None:
        ...

    def inject_e(self, solver: "FDTD3DSolver", step: int) -> None:
        ...


class Monitor3DLike(Protocol):
    """Protocol for 3D FDTD monitors."""

    def record(self, solver: "FDTD3DSolver", step: int) -> None:
        ...


def _coerce_sigma_3d(
    sigma: Optional[MaterialSpec3D],
    shape: Tuple[int, int, int],
    dtype: np.dtype,
    stagger_fn: Any,
    name: str,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Validate non-negative scalar or 3D conductivity and stagger onto Yee components."""
    if sigma is None:
        return None
    raw = np.asarray(sigma, dtype=np.float64)
    if not np.all(np.isfinite(raw)):
        raise ValueError(f"{name} must contain only finite values")
    if float(np.min(raw)) < 0.0:
        raise ValueError(f"{name} must be >= 0 everywhere, got min={float(np.min(raw))}")
    if raw.ndim == 0:
        val = float(raw.item())
        return (
            np.full(shape, val, dtype=dtype),
            np.full(shape, val, dtype=dtype),
            np.full(shape, val, dtype=dtype),
        )
    if raw.shape == shape:
        sx, sy, sz = stagger_fn(raw)
        return sx.astype(dtype), sy.astype(dtype), sz.astype(dtype)
    raise ValueError(f"Expected scalar {name} or 3D array of shape {shape}, got {raw.shape}")


class FDTD3DSolver:
    """Allocation-free 6-component 3D Yee FDTD engine with slab-allocated CPML."""

    def __init__(
        self,
        grid: YeeGrid3D,
        eps: MaterialSpec3D = 1.0,
        mu: MaterialSpec3D = 1.0,
        eps_xyz: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
        dt: Optional[float] = None,
        courant: float = 0.95,
        dtype: Any = np.float32,
        cpml_params: CPMLParams3D | Mapping[str, Any] | None = None,
        backend: str = "numpy",
        sigma_e: Optional[MaterialSpec3D] = None,
        sigma_m: Optional[MaterialSpec3D] = None,
        sigma_e_xyz: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
        stiffness_ade: Optional[Any] = None,
    ) -> None:
        backend_norm = str(backend).strip().lower()
        if backend_norm == "numpy":
            pass
        elif backend_norm in ("numba", "torch"):
            if importlib.util.find_spec(backend_norm) is None:
                raise ImportError(
                    f"Requested 3D FDTD backend {backend_norm!r} is not installed"
                )
            raise ImportError(
                f"Optional backend {backend_norm!r} is not compiled/enabled in this build; use backend='numpy'"
            )
        else:
            raise ValueError(
                f"Unsupported backend {backend!r}; expected 'numpy', 'numba', or 'torch'"
            )

        self.backend = backend_norm
        self.grid = grid
        self.dtype = np.dtype(dtype)
        if self.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError(f"dtype must be float32 or float64, got {dtype!r}")

        shape = grid.shape
        if eps_xyz is not None:
            if len(eps_xyz) != 3:
                raise ValueError("eps_xyz must be a 3-tuple (eps_x, eps_y, eps_z)")
            ex_arr, ey_arr, ez_arr = (
                np.asarray(arr, dtype=np.float64) for arr in eps_xyz
            )
            for name, arr in (("eps_x", ex_arr), ("eps_y", ey_arr), ("eps_z", ez_arr)):
                if arr.shape != shape:
                    raise ValueError(f"Expected {name} shape {shape}, got {arr.shape}")
            self.eps_x = ex_arr.astype(self.dtype)
            self.eps_y = ey_arr.astype(self.dtype)
            self.eps_z = ez_arr.astype(self.dtype)
        else:
            eps_raw = np.asarray(eps, dtype=np.float64)
            if eps_raw.ndim == 0:
                val = float(eps_raw.item())
                self.eps_x = np.full(shape, val, dtype=self.dtype)
                self.eps_y = np.full(shape, val, dtype=self.dtype)
                self.eps_z = np.full(shape, val, dtype=self.dtype)
            elif eps_raw.shape == shape:
                ex_arr, ey_arr, ez_arr = average_staggered_3d(eps_raw)
                self.eps_x = ex_arr.astype(self.dtype)
                self.eps_y = ey_arr.astype(self.dtype)
                self.eps_z = ez_arr.astype(self.dtype)
            else:
                raise ValueError(
                    f"Expected scalar eps or 3D array of shape {shape}, got {eps_raw.shape}"
                )

        mu_raw = np.asarray(mu, dtype=np.float64)
        if mu_raw.ndim == 0:
            val_mu = float(mu_raw.item())
            self.mu_x = np.full(shape, val_mu, dtype=self.dtype)
            self.mu_y = np.full(shape, val_mu, dtype=self.dtype)
            self.mu_z = np.full(shape, val_mu, dtype=self.dtype)
        elif mu_raw.shape == shape:
            mx_arr, my_arr, mz_arr = average_face_3d(mu_raw)
            self.mu_x = mx_arr.astype(self.dtype)
            self.mu_y = my_arr.astype(self.dtype)
            self.mu_z = mz_arr.astype(self.dtype)
        else:
            raise ValueError(
                f"Expected scalar mu or 3D array of shape {shape}, got {mu_raw.shape}"
            )

        eps_min = float(min(np.min(self.eps_x), np.min(self.eps_y), np.min(self.eps_z)))
        mu_min = float(min(np.min(self.mu_x), np.min(self.mu_y), np.min(self.mu_z)))
        if eps_min <= 0.0 or mu_min <= 0.0:
            raise ValueError(
                f"All material values must be > 0, got eps_min={eps_min}, mu_min={mu_min}"
            )

        self.dt_cfl: float = grid.dt_cfl(eps_min=eps_min, mu_min=mu_min)
        if dt is None:
            c_val = float(courant)
            if not (0.0 < c_val <= 0.99):
                raise ValueError(f"courant must be in (0, 0.99], got {courant}")
            self.dt = float(c_val * self.dt_cfl)
        else:
            dt_val = float(dt)
            if dt_val <= 0.0:
                raise ValueError(f"dt must be > 0, got {dt_val}")
            if dt_val > 0.99 * self.dt_cfl:
                raise ValueError(
                    f"dt={dt_val:.6g} exceeds strict 3D CFL limit 0.99*dt_cfl={0.99 * self.dt_cfl:.6g}"
                )
            self.dt = dt_val

        self.cpml_params = CPMLParams3D.coerce(cpml_params)
        self.cpml = CPMLState3D(
            grid=self.grid,
            dt=self.dt,
            dtype=self.dtype,
            params=self.cpml_params,
        )

        # Optional Ohmic electric conductivity (sigma_e or pre-staggered sigma_e_xyz) and magnetic conductivity (sigma_m)
        if sigma_e_xyz is not None:
            if len(sigma_e_xyz) != 3:
                raise ValueError("sigma_e_xyz must be a 3-tuple (sigma_ex, sigma_ey, sigma_ez)")
            se_arrs = []
            for name, arr in zip(("sigma_ex", "sigma_ey", "sigma_ez"), sigma_e_xyz):
                a64 = np.asarray(arr, dtype=np.float64)
                if a64.shape != shape:
                    raise ValueError(f"Expected {name} shape {shape}, got {a64.shape}")
                if not np.all(np.isfinite(a64)) or float(np.min(a64)) < 0.0:
                    raise ValueError(f"{name} must be finite and >= 0 everywhere")
                se_arrs.append(a64.astype(self.dtype))
            sig_e_tuple: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = tuple(se_arrs)  # type: ignore[assignment]
        else:
            sig_e_tuple = _coerce_sigma_3d(sigma_e, shape, self.dtype, average_staggered_3d, "sigma_e")
        sig_m_tuple = _coerce_sigma_3d(sigma_m, shape, self.dtype, average_face_3d, "sigma_m")

        self._inv_dx = self.dtype.type(1.0 / grid.dx)
        self._inv_dy = self.dtype.type(1.0 / grid.dy)
        self._inv_dz = self.dtype.type(1.0 / grid.dz)

        if sig_m_tuple is None:
            self._has_sigma_m = False
            self.sigma_mx: Optional[np.ndarray] = None
            self.sigma_my: Optional[np.ndarray] = None
            self.sigma_mz: Optional[np.ndarray] = None
            self._ca_hx: Optional[np.ndarray] = None
            self._ca_hy: Optional[np.ndarray] = None
            self._ca_hz: Optional[np.ndarray] = None
            self._dt_over_mu_x = (self.dt / self.mu_x.astype(np.float64)).astype(self.dtype)
            self._dt_over_mu_y = (self.dt / self.mu_y.astype(np.float64)).astype(self.dtype)
            self._dt_over_mu_z = (self.dt / self.mu_z.astype(np.float64)).astype(self.dtype)
        else:
            self._has_sigma_m = True
            self.sigma_mx, self.sigma_my, self.sigma_mz = sig_m_tuple
            ca_m = []
            cb_m = []
            for m_arr, sm_arr in (
                (self.mu_x, self.sigma_mx),
                (self.mu_y, self.sigma_my),
                (self.mu_z, self.sigma_mz),
            ):
                m64 = m_arr.astype(np.float64)
                alpha_m = 0.5 * self.dt * sm_arr.astype(np.float64) / m64
                ca_m.append(((1.0 - alpha_m) / (1.0 + alpha_m)).astype(self.dtype))
                cb_m.append(((self.dt / m64) / (1.0 + alpha_m)).astype(self.dtype))
            self._ca_hx, self._ca_hy, self._ca_hz = ca_m
            self._dt_over_mu_x, self._dt_over_mu_y, self._dt_over_mu_z = cb_m

        if sig_e_tuple is None:
            self._has_sigma_e = False
            self.sigma_ex: Optional[np.ndarray] = None
            self.sigma_ey: Optional[np.ndarray] = None
            self.sigma_ez: Optional[np.ndarray] = None
            self._ca_ex: Optional[np.ndarray] = None
            self._ca_ey: Optional[np.ndarray] = None
            self._ca_ez: Optional[np.ndarray] = None
            self._dt_over_eps_x = (self.dt / self.eps_x.astype(np.float64)).astype(self.dtype)
            self._dt_over_eps_y = (self.dt / self.eps_y.astype(np.float64)).astype(self.dtype)
            self._dt_over_eps_z = (self.dt / self.eps_z.astype(np.float64)).astype(self.dtype)
        else:
            self._has_sigma_e = True
            self.sigma_ex, self.sigma_ey, self.sigma_ez = sig_e_tuple
            ca_e = []
            cb_e = []
            for e_arr, se_arr in (
                (self.eps_x, self.sigma_ex),
                (self.eps_y, self.sigma_ey),
                (self.eps_z, self.sigma_ez),
            ):
                e64 = e_arr.astype(np.float64)
                alpha_e = 0.5 * self.dt * se_arr.astype(np.float64) / e64
                ca_e.append(((1.0 - alpha_e) / (1.0 + alpha_e)).astype(self.dtype))
                cb_e.append(((self.dt / e64) / (1.0 + alpha_e)).astype(self.dtype))
            self._ca_ex, self._ca_ey, self._ca_ez = ca_e
            self._dt_over_eps_x, self._dt_over_eps_y, self._dt_over_eps_z = cb_e

        # Contiguous 6-component Yee fields
        self.Ex = np.zeros(shape, dtype=self.dtype)
        self.Ey = np.zeros(shape, dtype=self.dtype)
        self.Ez = np.zeros(shape, dtype=self.dtype)
        self.Hx = np.zeros(shape, dtype=self.dtype)
        self.Hy = np.zeros(shape, dtype=self.dtype)
        self.Hz = np.zeros(shape, dtype=self.dtype)

        # Persistent scratch buffers for allocation-free inner loop
        self._d1 = np.empty(shape, dtype=self.dtype)
        self._d2 = np.empty(shape, dtype=self.dtype)

        # Optional 3D Hamiltonian stiffness-ADE dispersive/time-modulated oscillator hook
        self.stiffness_ade: Optional[Any] = stiffness_ade
        if self.stiffness_ade is not None:
            bx0, bx1, by0, by1, bz0, bz1 = self.stiffness_ade.bbox
            if not (0 <= bx0 < bx1 <= grid.nx and 0 <= by0 < by1 <= grid.ny and 0 <= bz0 < bz1 <= grid.nz):
                raise ValueError(
                    f"stiffness_ade bbox {self.stiffness_ade.bbox} out of bounds for grid shape {shape}"
                )
            if np.dtype(self.stiffness_ade.dtype) != self.dtype:
                raise ValueError(
                    f"stiffness_ade dtype ({self.stiffness_ade.dtype}) must match FDTD3DSolver dtype ({self.dtype})"
                )

        self.step_index: int = 0

    def reset(self) -> None:
        """Zero all 6 EM fields, CPML slab arrays, optional stiffness-ADE state, and step counter."""
        self.Ex.fill(0.0)
        self.Ey.fill(0.0)
        self.Ez.fill(0.0)
        self.Hx.fill(0.0)
        self.Hy.fill(0.0)
        self.Hz.fill(0.0)
        self.cpml.reset()
        if self.stiffness_ade is not None:
            self.stiffness_ade.reset()
        self.step_index = 0

    def _diff_x_forward(self, f: np.ndarray, out: np.ndarray) -> None:
        np.subtract(f[1:, :, :], f[:-1, :, :], out=out[:-1, :, :])
        out[:-1, :, :] *= self._inv_dx
        np.multiply(f[-1, :, :], -self._inv_dx, out=out[-1, :, :])

    def _diff_y_forward(self, f: np.ndarray, out: np.ndarray) -> None:
        np.subtract(f[:, 1:, :], f[:, :-1, :], out=out[:, :-1, :])
        out[:, :-1, :] *= self._inv_dy
        np.multiply(f[:, -1, :], -self._inv_dy, out=out[:, -1, :])

    def _diff_z_forward(self, f: np.ndarray, out: np.ndarray) -> None:
        np.subtract(f[:, :, 1:], f[:, :, :-1], out=out[:, :, :-1])
        out[:, :, :-1] *= self._inv_dz
        np.multiply(f[:, :, -1], -self._inv_dz, out=out[:, :, -1])

    def _diff_x_backward(self, f: np.ndarray, out: np.ndarray) -> None:
        np.subtract(f[1:, :, :], f[:-1, :, :], out=out[1:, :, :])
        out[1:, :, :] *= self._inv_dx
        np.multiply(f[0, :, :], self._inv_dx, out=out[0, :, :])

    def _diff_y_backward(self, f: np.ndarray, out: np.ndarray) -> None:
        np.subtract(f[:, 1:, :], f[:, :-1, :], out=out[:, 1:, :])
        out[:, 1:, :] *= self._inv_dy
        np.multiply(f[:, 0, :], self._inv_dy, out=out[:, 0, :])

    def _diff_z_backward(self, f: np.ndarray, out: np.ndarray) -> None:
        np.subtract(f[:, :, 1:], f[:, :, :-1], out=out[:, :, 1:])
        out[:, :, 1:] *= self._inv_dz
        np.multiply(f[:, :, 0], self._inv_dz, out=out[:, :, 0])

    def step(
        self,
        sources: Union[Source3DLike, Sequence[Source3DLike], None] = None,
        monitors: Union[Monitor3DLike, Sequence[Monitor3DLike], None] = None,
    ) -> None:
        """Advance fields by one Yee leapfrog step ``n -> n + 1``."""
        n = self.step_index
        src_list = _coerce_sequence(sources)
        mon_list = _coerce_sequence(monitors)

        d1 = self._d1
        d2 = self._d2
        cpml = self.cpml

        # 1) Faraday update: H^{(n+1/2)} = C_ah * H^{(n-1/2)} - C_bh * curl_tilde(E^n)
        # Hx: -(dEz/dy - dEy/dz)
        self._diff_y_forward(self.Ez, d1)
        cpml.apply_y_half(d1, "hx_y")
        self._diff_z_forward(self.Ey, d2)
        cpml.apply_z_half(d2, "hx_z")
        d1 -= d2
        d1 *= self._dt_over_mu_x
        if self._has_sigma_m:
            self.Hx *= self._ca_hx
        self.Hx -= d1

        # Hy: -(dEx/dz - dEz/dx)
        self._diff_z_forward(self.Ex, d1)
        cpml.apply_z_half(d1, "hy_z")
        self._diff_x_forward(self.Ez, d2)
        cpml.apply_x_half(d2, "hy_x")
        d1 -= d2
        d1 *= self._dt_over_mu_y
        if self._has_sigma_m:
            self.Hy *= self._ca_hy
        self.Hy -= d1

        # Hz: -(dEy/dx - dEx/dy)
        self._diff_x_forward(self.Ey, d1)
        cpml.apply_x_half(d1, "hz_x")
        self._diff_y_forward(self.Ex, d2)
        cpml.apply_y_half(d2, "hz_y")
        d1 -= d2
        d1 *= self._dt_over_mu_z
        if self._has_sigma_m:
            self.Hz *= self._ca_hz
        self.Hz -= d1

        # 2) Magnetic source / TFSF injection at H^{(n+1/2)}, E^n
        for src in src_list:
            src.inject_h(self, n)

        ade = self.stiffness_ade
        ade_snap = ade.snapshot_e(self) if ade is not None else None

        # 3) Ampere update: E^{(n+1)} = C_ae * E^n + C_be * curl_tilde(H^{(n+1/2)})
        # Ex: +(dHz/dy - dHy/dz)
        self._diff_y_backward(self.Hz, d1)
        cpml.apply_y_int(d1, "ex_y")
        self._diff_z_backward(self.Hy, d2)
        cpml.apply_z_int(d2, "ex_z")
        d1 -= d2
        d1 *= self._dt_over_eps_x
        if self._has_sigma_e:
            self.Ex *= self._ca_ex
        self.Ex += d1

        # Ey: +(dHx/dz - dHz/dx)
        self._diff_z_backward(self.Hx, d1)
        cpml.apply_z_int(d1, "ey_z")
        self._diff_x_backward(self.Hz, d2)
        cpml.apply_x_int(d2, "ey_x")
        d1 -= d2
        d1 *= self._dt_over_eps_y
        if self._has_sigma_e:
            self.Ey *= self._ca_ey
        self.Ey += d1

        # Ez: +(dHy/dx - dHx/dy)
        self._diff_x_backward(self.Hy, d1)
        cpml.apply_x_int(d1, "ez_x")
        self._diff_y_backward(self.Hx, d2)
        cpml.apply_y_int(d2, "ez_y")
        d1 -= d2
        d1 *= self._dt_over_eps_z
        if self._has_sigma_e:
            self.Ez *= self._ca_ez
        self.Ez += d1

        # 4) Electric source / TFSF injection at E^{(n+1)}, H^{(n+1/2)}
        for src in src_list:
            src.inject_e(self, n)

        if ade is not None:
            ade.finish_step(self, ade_snap, n, src_list)

        self.step_index = n + 1

        # 5) Record monitors (E at (n+1)*dt, H at (n+0.5)*dt)
        for mon in mon_list:
            mon.record(self, n)

    def region_em_energy(
        self,
        region: Union[
            Tuple[slice, slice, slice],
            Tuple[int, int, int, int, int, int],
            np.ndarray,
        ],
    ) -> float:
        """Compute instantaneous EM energy ``U`` inside a 3D slice box or boolean mask."""
        if isinstance(region, np.ndarray):
            if region.shape != self.grid.shape:
                raise ValueError(f"Expected mask shape {self.grid.shape}, got {region.shape}")
            idx: Any = region
        elif len(region) == 6:
            x0, x1, y0, y1, z0, z1 = (int(v) for v in region)
            idx = (slice(x0, x1), slice(y0, y1), slice(z0, z1))
        elif len(region) == 3:
            idx = tuple(region)
        else:
            raise ValueError(f"Invalid region {region!r}")

        ex = self.Ex[idx].astype(np.float64)
        ey = self.Ey[idx].astype(np.float64)
        ez = self.Ez[idx].astype(np.float64)
        hx = self.Hx[idx].astype(np.float64)
        hy = self.Hy[idx].astype(np.float64)
        hz = self.Hz[idx].astype(np.float64)
        u_density = (
            self.eps_x[idx].astype(np.float64) * (ex * ex)
            + self.eps_y[idx].astype(np.float64) * (ey * ey)
            + self.eps_z[idx].astype(np.float64) * (ez * ez)
            + self.mu_x[idx].astype(np.float64) * (hx * hx)
            + self.mu_y[idx].astype(np.float64) * (hy * hy)
            + self.mu_z[idx].astype(np.float64) * (hz * hz)
        )
        return float(0.5 * np.sum(u_density) * self.grid.dv)

    def total_em_energy(self) -> float:
        """Compute instantaneous 3D electromagnetic energy ``U(t)`` over the entire grid."""
        return self.region_em_energy((slice(None), slice(None), slice(None)))

    def run(
        self,
        n_steps: int,
        sources: Union[Source3DLike, Sequence[Source3DLike], None] = None,
        monitors: Union[Monitor3DLike, Sequence[Monitor3DLike], None] = None,
    ) -> "FDTD3DSolver":
        """Run ``n_steps`` Yee leapfrog steps and return ``self``."""
        steps = int(n_steps)
        if steps < 1:
            raise ValueError(f"n_steps must be >= 1, got {n_steps}")
        src_list = _coerce_sequence(sources)
        mon_list = _coerce_sequence(monitors)
        for _ in range(steps):
            self.step(sources=src_list, monitors=mon_list)
        return self


def _coerce_sequence(item: Any) -> Tuple[Any, ...]:
    if item is None:
        return ()
    if isinstance(item, (list, tuple)):
        return tuple(item)
    return (item,)


__all__ = ["FDTD3DSolver", "MaterialSpec3D", "Monitor3DLike", "Source3DLike"]
