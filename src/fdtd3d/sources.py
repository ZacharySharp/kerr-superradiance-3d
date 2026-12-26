"""3D FDTD sources: point electric/magnetic dipoles and stratified 3D PlaneWaveTFSF."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np

from src.fdtd3d.grid import normalize_npml_3d

if TYPE_CHECKING:
    from src.fdtd3d.solver import FDTD3DSolver


class Waveform:
    """Base class for real-valued FDTD source waveforms."""

    def __call__(self, t: float) -> float:
        return float(np.real(self.complex_envelope(t)))

    def complex_envelope(self, t: float) -> complex:
        raise NotImplementedError


@dataclass
class GaussianPulse(Waveform):
    """Gaussian-modulated cosine pulse centered at ``omega0``."""

    omega0: float
    fwidth: Optional[float] = None
    t0: Optional[float] = None
    amplitude: complex = 1.0

    def __post_init__(self) -> None:
        self.omega0 = float(self.omega0)
        if self.omega0 <= 0:
            raise ValueError(f"omega0 must be > 0, got {self.omega0}")
        if self.fwidth is None:
            self.fwidth = 0.25 * self.omega0
        else:
            self.fwidth = float(self.fwidth)
        self.tau = 2.0 / self.fwidth
        if self.t0 is None:
            self.t0 = 3.5 * self.tau
        else:
            self.t0 = float(self.t0)
        self.amplitude = complex(self.amplitude)

    def complex_envelope(self, t: float) -> complex:
        env = np.exp(-(((t - self.t0) / self.tau) ** 2))
        return self.amplitude * env * np.exp(1j * self.omega0 * (t - self.t0))


@dataclass
class SmoothCWSource(Waveform):
    """Cosine-tapered continuous-wave sinusoid at ``omega``."""

    omega: float
    ramp_periods: float = 3.0
    amplitude: complex = 1.0

    def __post_init__(self) -> None:
        self.omega = float(self.omega)
        if self.omega <= 0:
            raise ValueError(f"omega must be > 0, got {self.omega}")
        self.ramp_periods = float(self.ramp_periods)
        self.t_ramp = self.ramp_periods * (2.0 * np.pi / self.omega)
        self.amplitude = complex(self.amplitude)

    def complex_envelope(self, t: float) -> complex:
        if t <= 0.0:
            return 0.0j
        if self.t_ramp > 0.0 and t < self.t_ramp:
            ramp = 0.5 * (1.0 - np.cos(np.pi * t / self.t_ramp))
        else:
            ramp = 1.0
        return self.amplitude * ramp * np.exp(1j * self.omega * t)


@dataclass
class RickerSource(Waveform):
    """Ricker wavelet source centered near ``omega0``."""

    omega0: float
    t0: Optional[float] = None
    amplitude: float = 1.0

    def __post_init__(self) -> None:
        self.omega0 = float(self.omega0)
        self.f0 = self.omega0 / (2.0 * np.pi)
        if self.t0 is None:
            self.t0 = 1.5 / self.f0
        else:
            self.t0 = float(self.t0)
        self.amplitude = float(self.amplitude)

    def complex_envelope(self, t: float) -> complex:
        arg = (np.pi * self.f0 * (t - self.t0)) ** 2
        val = self.amplitude * (1.0 - 2.0 * arg) * np.exp(-arg)
        return complex(val, 0.0)


CWSource = SmoothCWSource


@dataclass
class PhasedGaussianPulse(Waveform):
    """Gaussian-modulated cosine pulse with explicit complex carrier phase."""

    omega0: float
    fwidth: Optional[float] = None
    t0: Optional[float] = None
    amplitude: float = 1.0
    phase: float = 0.0

    def __post_init__(self) -> None:
        self._base = GaussianPulse(
            omega0=float(self.omega0),
            fwidth=self.fwidth,
            t0=self.t0,
            amplitude=complex(self.amplitude) * np.exp(1j * float(self.phase)),
        )
        self.omega0 = self._base.omega0
        self.fwidth = self._base.fwidth
        self.tau = self._base.tau
        self.t0 = self._base.t0

    def complex_envelope(self, t: Union[float, np.ndarray]) -> Union[complex, np.ndarray]:
        return self._base.complex_envelope(t)


def _eval_waveform(wf: Waveform, t: float) -> float:
    return float(wf(t))


@dataclass
class PointDipole3D:
    """Point electric (``J``) or magnetic (``M``) dipole at grid index ``(ix, iy, iz)``."""

    ix: int
    iy: int
    iz: int
    component: str = "Ez"
    waveform: Waveform = field(default_factory=lambda: GaussianPulse(omega0=2.0 * np.pi))
    scale_by_dv: bool = True

    def __post_init__(self) -> None:
        self.ix = int(self.ix)
        self.iy = int(self.iy)
        self.iz = int(self.iz)
        comp = str(self.component).strip()
        if comp not in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
            raise ValueError(f"component must be Ex/Ey/Ez/Hx/Hy/Hz, got {self.component!r}")
        self.component = comp
        self.is_magnetic = comp.startswith("H")

    def inject_h(self, solver: FDTD3DSolver, step: int) -> None:
        if not self.is_magnetic:
            return
        t_e = float(step) * solver.dt
        val = _eval_waveform(self.waveform, t_e)
        if self.scale_by_dv:
            val /= solver.grid.dv
        axis = self.component[1].lower()
        arr = getattr(solver, self.component)
        mult = getattr(solver, f"_dt_over_mu_{axis}")
        arr[self.ix, self.iy, self.iz] -= solver.dtype.type(float(mult[self.ix, self.iy, self.iz]) * val)

    def inject_e(self, solver: FDTD3DSolver, step: int) -> None:
        if self.is_magnetic:
            return
        t_h = (float(step) + 0.5) * solver.dt
        val = _eval_waveform(self.waveform, t_h)
        if self.scale_by_dv:
            val /= solver.grid.dv
        axis = self.component[1].lower()
        arr = getattr(solver, self.component)
        mult = getattr(solver, f"_dt_over_eps_{axis}")
        arr[self.ix, self.iy, self.iz] -= solver.dtype.type(float(mult[self.ix, self.iy, self.iz]) * val)

    def source_spectrum(
        self,
        freqs: Optional[Sequence[float]] = None,
        *,
        dt: float,
        n_steps: int,
        omegas: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        """Integrated dipole current DFT ``I_0(omega) = int J(t) dV exp(-i*omega*t) dt``."""
        if omegas is not None:
            omega_arr = np.atleast_1d(np.asarray(omegas, dtype=np.float64))
        elif freqs is not None:
            omega_arr = 2.0 * np.pi * np.atleast_1d(np.asarray(freqs, dtype=np.float64))
        else:
            raise ValueError("Provide 'freqs' or 'omegas'")

        n_arr = np.arange(int(n_steps), dtype=np.float64)
        t_arr = n_arr * float(dt) if self.is_magnetic else (n_arr + 0.5) * float(dt)
        vals = np.array([_eval_waveform(self.waveform, float(t)) for t in t_arr], dtype=np.float64)
        if not self.scale_by_dv:
            # If user disabled dv scaling, integrated moment is val * dv? Wait: return point density * 1.
            pass
        phase = np.exp(-1j * omega_arr[:, None] * t_arr[None, :])
        return np.sum(phase * vals[None, :], axis=1) * float(dt)

    def j_dft_dict(
        self,
        grid_shape: Tuple[int, int, int],
        freq: Optional[float] = None,
        *,
        dt: float,
        n_steps: int,
        dv: float,
        omega: Optional[float] = None,
    ) -> Dict[str, np.ndarray]:
        """Return 3D complex current density dict ``{Jx, Jy, Jz}`` at a single frequency."""
        if omega is not None:
            spec = self.source_spectrum(omegas=[float(omega)], dt=dt, n_steps=n_steps)[0]
        elif freq is not None:
            spec = self.source_spectrum(freqs=[float(freq)], dt=dt, n_steps=n_steps)[0]
        else:
            raise ValueError("Provide 'freq' or 'omega'")

        zeros = np.zeros(grid_shape, dtype=np.complex128)
        out = {"Jx": zeros.copy(), "Jy": zeros.copy(), "Jz": zeros.copy()}
        if not self.is_magnetic:
            j_key = "J" + self.component[1]
            out[j_key][self.ix, self.iy, self.iz] = spec / (float(dv) if self.scale_by_dv else 1.0)
        return out


# ---------------------------------------------------------------------------
# 1D Auxiliary FDTD Line for Stratified 3D PlaneWaveTFSF3D
# ---------------------------------------------------------------------------
_AXIS_POL_MAP = {
    ("z", "Ex"): ("Hy", -1, "x", "y"),  # pair (E_pol, H_trans, sign_pair, perp_ax_E, perp_ax_H)
    ("z", "Ey"): ("Hx", +1, "y", "x"),
    ("x", "Ey"): ("Hz", -1, "y", "z"),
    ("x", "Ez"): ("Hy", +1, "z", "y"),
    ("y", "Ez"): ("Hx", -1, "z", "x"),
    ("y", "Ex"): ("Hz", +1, "x", "z"),
}


class _Aux1DWave3D:
    """Exact 1D Yee FDTD auxiliary wave supporting homogeneous or stratified ``eps_profile``."""

    def __init__(
        self,
        n_cells: int,
        du: float,
        dt: float,
        sign_pair: int,
        eps_profile: np.ndarray,
        mu_bg: float,
        direction: int,
        inject_idx: int,
        waveform: Waveform,
        npml: int = 16,
    ) -> None:
        self.n_cells = int(n_cells)
        self.du = float(du)
        self.dt = float(dt)
        self.sign_pair = int(sign_pair)  # -1 -> (Ex, Hy) etc.; +1 -> (Ey, Hx) etc.
        self.mu_bg = float(mu_bg)
        self.direction = int(direction)
        self.inject_idx = int(inject_idx)
        self.waveform = waveform

        self.pad = 24
        self.n_tot = self.n_cells + 2 * self.pad
        self.src_i = self.pad + self.inject_idx

        eps_arr = np.asarray(eps_profile, dtype=np.float64)
        if eps_arr.shape != (self.n_cells,):
            raise ValueError(f"Expected eps_profile shape ({self.n_cells},), got {eps_arr.shape}")
        self.eps_1d = np.empty(self.n_tot, dtype=np.float64)
        self.eps_1d[: self.pad] = eps_arr[0]
        self.eps_1d[self.pad : self.pad + self.n_cells] = eps_arr
        self.eps_1d[self.pad + self.n_cells :] = eps_arr[-1]

        self.e = np.zeros(self.n_tot, dtype=np.float64)
        self.h = np.zeros(self.n_tot, dtype=np.float64)

        sigma_max = 1.2 * 4.0 / self.du
        m = 3.0
        u_int = np.arange(self.n_tot, dtype=np.float64) * self.du
        u_half = (np.arange(self.n_tot, dtype=np.float64) + 0.5) * self.du
        l_pml = float(npml) * self.du
        u_low = l_pml
        u_high = (self.n_tot - npml) * self.du

        def _1d_cpml(u_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            sig = np.zeros_like(u_arr)
            alp = np.zeros_like(u_arr)
            ml = u_arr < u_low
            mh = u_arr > u_high
            if np.any(ml):
                dn = np.clip((u_low - u_arr[ml]) / l_pml, 0.0, 1.0)
                sig[ml] = sigma_max * (dn ** m)
                alp[ml] = 0.05 * (1.0 - dn)
            if np.any(mh):
                dn = np.clip((u_arr[mh] - u_high) / l_pml, 0.0, 1.0)
                sig[mh] = sigma_max * (dn ** m)
                alp[mh] = 0.05 * (1.0 - dn)
            b = np.exp(-(sig + alp) * self.dt)
            a = np.zeros_like(u_arr)
            nz = sig > 0.0
            a[nz] = (sig[nz] / (sig[nz] + alp[nz])) * (b[nz] - 1.0)
            return b, a

        self.bi, self.ai = _1d_cpml(u_int)
        self.bh, self.ah = _1d_cpml(u_half)
        self.psi_e = np.zeros(self.n_tot, dtype=np.float64)
        self.psi_h = np.zeros(self.n_tot, dtype=np.float64)

        self.eta_src = np.sqrt(self.mu_bg / float(self.eps_1d[self.src_i]))
        self._de = np.empty(self.n_tot, dtype=np.float64)
        self._dh = np.empty(self.n_tot, dtype=np.float64)

    def step_h(self, t_e: float) -> None:
        de = self._de
        de[:-1] = (self.e[1:] - self.e[:-1]) / self.du
        de[-1] = -self.e[-1] / self.du
        self.psi_h = self.bh * self.psi_h + self.ah * de
        de_s = de + self.psi_h

        self.h += self.sign_pair * (self.dt / self.mu_bg) * de_s
        s_val = _eval_waveform(self.waveform, t_e)
        h_idx = self.src_i - (1 if self.direction > 0 else 0)
        self.h[h_idx] -= self.sign_pair * self.direction * (self.dt / (self.mu_bg * self.du)) * s_val

    def step_e(self, t_h: float) -> None:
        dh = self._dh
        dh[1:] = (self.h[1:] - self.h[:-1]) / self.du
        dh[0] = self.h[0] / self.du
        self.psi_e = self.bi * self.psi_e + self.ai * dh
        dh_s = dh + self.psi_e

        self.e += self.sign_pair * (self.dt / self.eps_1d) * dh_s
        s_val = _eval_waveform(self.waveform, t_h)
        self.e[self.src_i] += (self.dt / (self.eps_1d[self.src_i] * self.du * self.eta_src)) * s_val

    @property
    def e_slice(self) -> np.ndarray:
        return self.e[self.pad : self.pad + self.n_cells]

    @property
    def h_slice(self) -> np.ndarray:
        return self.h[self.pad : self.pad + self.n_cells]


class PlaneWaveTFSF3D:
    """Exact 3D Total-Field / Scattered-Field (TFSF) box source along ``x``, ``y``, or ``z``.

    Supports both homogeneous ``eps_bg`` and 1D stratified background ``eps_profile``
    along the propagation axis (e.g., glass substrate -> air).
    """

    def __init__(
        self,
        bounds: Tuple[int, int, int, int, int, int],
        waveform: Waveform,
        axis: str = "z",
        direction: int = 1,
        pol: str = "Ex",
        eps_bg: float = 1.0,
        mu_bg: float = 1.0,
        eps_profile: Optional[np.ndarray] = None,
        npml_aux: int = 16,
    ) -> None:
        if len(bounds) != 6:
            raise ValueError(f"Expected 6-tuple (x0, x1, y0, y1, z0, z1), got {bounds}")
        self.bounds: Tuple[int, int, int, int, int, int] = tuple(int(v) for v in bounds)  # type: ignore[assignment]
        self.waveform = waveform
        self.axis = str(axis).strip().lower()
        if self.axis not in ("x", "y", "z"):
            raise ValueError(f"axis must be 'x', 'y', or 'z', got {axis!r}")
        self.direction = int(direction)
        if self.direction not in (1, -1):
            raise ValueError(f"direction must be +1 or -1, got {direction}")

        pol_norm = str(pol).strip().capitalize()
        if (self.axis, pol_norm) not in _AXIS_POL_MAP:
            valid = [k[1] for k in _AXIS_POL_MAP if k[0] == self.axis]
            raise ValueError(f"For axis={self.axis!r}, pol must be one of {valid}, got {pol!r}")
        self.pol = pol_norm
        self.h_comp, self.sign_pair, _, _ = _AXIS_POL_MAP[(self.axis, self.pol)]

        self.eps_bg = float(eps_bg)
        self.mu_bg = float(mu_bg)
        self.eps_profile = None if eps_profile is None else np.asarray(eps_profile, dtype=np.float64).copy()
        self.npml_aux = int(npml_aux)
        self._aux: Optional[_Aux1DWave3D] = None
        self._aux_key: Optional[Tuple[int, float, float]] = None

    def reset(self) -> None:
        self._aux = None
        self._aux_key = None

    def _build_aux(self, n_cells: int, du: float, dt: float) -> _Aux1DWave3D:
        ax_idx = {"x": 0, "y": 1, "z": 2}[self.axis]
        u0 = self.bounds[2 * ax_idx]
        u1 = self.bounds[2 * ax_idx + 1]
        inj = (u0 - 3) if self.direction > 0 else (u1 + 2)
        if self.eps_profile is not None:
            prof = self.eps_profile
        else:
            prof = np.full(n_cells, self.eps_bg, dtype=np.float64)
        return _Aux1DWave3D(
            n_cells=n_cells,
            du=du,
            dt=dt,
            sign_pair=self.sign_pair,
            eps_profile=prof,
            mu_bg=self.mu_bg,
            direction=self.direction,
            inject_idx=inj,
            waveform=self.waveform,
            npml=self.npml_aux,
        )

    def _ensure_aux(self, solver: FDTD3DSolver, step: int) -> _Aux1DWave3D:
        ax_idx = {"x": 0, "y": 1, "z": 2}[self.axis]
        n_cells = solver.grid.shape[ax_idx]
        du = (solver.grid.dx, solver.grid.dy, solver.grid.dz)[ax_idx]
        key = (n_cells, float(du), float(solver.dt))
        if step == 0 or self._aux is None or self._aux_key != key:
            self._aux = self._build_aux(n_cells, du, solver.dt)
            self._aux_key = key
        return self._aux

    def inject_h(self, solver: FDTD3DSolver, step: int) -> None:
        aux = self._ensure_aux(solver, step)
        t_e = float(step) * solver.dt
        aux.step_h(t_e)
        e_1d = aux.e_slice.astype(solver.dtype)

        x0, x1, y0, y1, z0, z1 = self.bounds
        dx, dy, dz = solver.grid.dx, solver.grid.dy, solver.grid.dz

        if self.axis == "z" and self.pol == "Ex":
            inv_dz = solver.dtype.type(1.0 / dz)
            inv_dy = solver.dtype.type(1.0 / dy)
            solver.Hy[x0 : x1 - 1, y0:y1, z0 - 1] += solver._dt_over_mu_y[x0 : x1 - 1, y0:y1, z0 - 1] * inv_dz * e_1d[z0]
            solver.Hy[x0 : x1 - 1, y0:y1, z1 - 1] -= solver._dt_over_mu_y[x0 : x1 - 1, y0:y1, z1 - 1] * inv_dz * e_1d[z1 - 1]
            e_z = e_1d[z0:z1][None, :]
            solver.Hz[x0 : x1 - 1, y0 - 1, z0:z1] -= solver._dt_over_mu_z[x0 : x1 - 1, y0 - 1, z0:z1] * inv_dy * e_z
            solver.Hz[x0 : x1 - 1, y1 - 1, z0:z1] += solver._dt_over_mu_z[x0 : x1 - 1, y1 - 1, z0:z1] * inv_dy * e_z
        elif self.axis == "z" and self.pol == "Ey":
            inv_dz = solver.dtype.type(1.0 / dz)
            inv_dx = solver.dtype.type(1.0 / dx)
            solver.Hx[x0:x1, y0 : y1 - 1, z0 - 1] -= solver._dt_over_mu_x[x0:x1, y0 : y1 - 1, z0 - 1] * inv_dz * e_1d[z0]
            solver.Hx[x0:x1, y0 : y1 - 1, z1 - 1] += solver._dt_over_mu_x[x0:x1, y0 : y1 - 1, z1 - 1] * inv_dz * e_1d[z1 - 1]
            e_z = e_1d[z0:z1][None, :]
            solver.Hz[x0 - 1, y0 : y1 - 1, z0:z1] += solver._dt_over_mu_z[x0 - 1, y0 : y1 - 1, z0:z1] * inv_dx * e_z
            solver.Hz[x1 - 1, y0 : y1 - 1, z0:z1] -= solver._dt_over_mu_z[x1 - 1, y0 : y1 - 1, z0:z1] * inv_dx * e_z
        elif self.axis == "x" and self.pol == "Ey":
            inv_dx = solver.dtype.type(1.0 / dx)
            inv_dz = solver.dtype.type(1.0 / dz)
            solver.Hz[x0 - 1, y0 : y1 - 1, z0:z1] += solver._dt_over_mu_z[x0 - 1, y0 : y1 - 1, z0:z1] * inv_dx * e_1d[x0]
            solver.Hz[x1 - 1, y0 : y1 - 1, z0:z1] -= solver._dt_over_mu_z[x1 - 1, y0 : y1 - 1, z0:z1] * inv_dx * e_1d[x1 - 1]
            e_x = e_1d[x0:x1][:, None]
            solver.Hx[x0:x1, y0 : y1 - 1, z0 - 1] -= solver._dt_over_mu_x[x0:x1, y0 : y1 - 1, z0 - 1] * inv_dz * e_x
            solver.Hx[x0:x1, y0 : y1 - 1, z1 - 1] += solver._dt_over_mu_x[x0:x1, y0 : y1 - 1, z1 - 1] * inv_dz * e_x
        elif self.axis == "x" and self.pol == "Ez":
            inv_dx = solver.dtype.type(1.0 / dx)
            inv_dy = solver.dtype.type(1.0 / dy)
            solver.Hy[x0 - 1, y0:y1, z0 : z1 - 1] -= solver._dt_over_mu_y[x0 - 1, y0:y1, z0 : z1 - 1] * inv_dx * e_1d[x0]
            solver.Hy[x1 - 1, y0:y1, z0 : z1 - 1] += solver._dt_over_mu_y[x1 - 1, y0:y1, z0 : z1 - 1] * inv_dx * e_1d[x1 - 1]
            e_x = e_1d[x0:x1][:, None]
            solver.Hx[x0:x1, y0 - 1, z0 : z1 - 1] += solver._dt_over_mu_x[x0:x1, y0 - 1, z0 : z1 - 1] * inv_dy * e_x
            solver.Hx[x0:x1, y1 - 1, z0 : z1 - 1] -= solver._dt_over_mu_x[x0:x1, y1 - 1, z0 : z1 - 1] * inv_dy * e_x
        elif self.axis == "y" and self.pol == "Ez":
            inv_dy = solver.dtype.type(1.0 / dy)
            inv_dx = solver.dtype.type(1.0 / dx)
            solver.Hx[x0:x1, y0 - 1, z0 : z1 - 1] += solver._dt_over_mu_x[x0:x1, y0 - 1, z0 : z1 - 1] * inv_dy * e_1d[y0]
            solver.Hx[x0:x1, y1 - 1, z0 : z1 - 1] -= solver._dt_over_mu_x[x0:x1, y1 - 1, z0 : z1 - 1] * inv_dy * e_1d[y1 - 1]
            e_y = e_1d[y0:y1][:, None]
            solver.Hy[x0 - 1, y0:y1, z0 : z1 - 1] -= solver._dt_over_mu_y[x0 - 1, y0:y1, z0 : z1 - 1] * inv_dx * e_y
            solver.Hy[x1 - 1, y0:y1, z0 : z1 - 1] += solver._dt_over_mu_y[x1 - 1, y0:y1, z0 : z1 - 1] * inv_dx * e_y
        elif self.axis == "y" and self.pol == "Ex":
            inv_dy = solver.dtype.type(1.0 / dy)
            inv_dz = solver.dtype.type(1.0 / dz)
            solver.Hz[x0 : x1 - 1, y0 - 1, z0:z1] -= solver._dt_over_mu_z[x0 : x1 - 1, y0 - 1, z0:z1] * inv_dy * e_1d[y0]
            solver.Hz[x0 : x1 - 1, y1 - 1, z0:z1] += solver._dt_over_mu_z[x0 : x1 - 1, y1 - 1, z0:z1] * inv_dy * e_1d[y1 - 1]
            e_y = e_1d[y0:y1][None, :]
            solver.Hy[x0 : x1 - 1, y0:y1, z0 - 1] += solver._dt_over_mu_y[x0 : x1 - 1, y0:y1, z0 - 1] * inv_dz * e_y
            solver.Hy[x0 : x1 - 1, y0:y1, z1 - 1] -= solver._dt_over_mu_y[x0 : x1 - 1, y0:y1, z1 - 1] * inv_dz * e_y

    def inject_e(self, solver: FDTD3DSolver, step: int) -> None:
        assert self._aux is not None
        t_h = (float(step) + 0.5) * solver.dt
        self._aux.step_e(t_h)
        h_1d = self._aux.h_slice.astype(solver.dtype)

        x0, x1, y0, y1, z0, z1 = self.bounds
        dx, dy, dz = solver.grid.dx, solver.grid.dy, solver.grid.dz

        if self.axis == "z" and self.pol == "Ex":
            inv_dz = solver.dtype.type(1.0 / dz)
            inv_dx = solver.dtype.type(1.0 / dx)
            solver.Ex[x0 : x1 - 1, y0:y1, z0] += solver._dt_over_eps_x[x0 : x1 - 1, y0:y1, z0] * inv_dz * h_1d[z0 - 1]
            solver.Ex[x0 : x1 - 1, y0:y1, z1 - 1] -= solver._dt_over_eps_x[x0 : x1 - 1, y0:y1, z1 - 1] * inv_dz * h_1d[z1 - 1]
            h_z = h_1d[z0 : z1 - 1][None, :]
            solver.Ez[x0, y0:y1, z0 : z1 - 1] -= solver._dt_over_eps_z[x0, y0:y1, z0 : z1 - 1] * inv_dx * h_z
            solver.Ez[x1 - 1, y0:y1, z0 : z1 - 1] += solver._dt_over_eps_z[x1 - 1, y0:y1, z0 : z1 - 1] * inv_dx * h_z
        elif self.axis == "z" and self.pol == "Ey":
            inv_dz = solver.dtype.type(1.0 / dz)
            inv_dy = solver.dtype.type(1.0 / dy)
            solver.Ey[x0:x1, y0 : y1 - 1, z0] -= solver._dt_over_eps_y[x0:x1, y0 : y1 - 1, z0] * inv_dz * h_1d[z0 - 1]
            solver.Ey[x0:x1, y0 : y1 - 1, z1 - 1] += solver._dt_over_eps_y[x0:x1, y0 : y1 - 1, z1 - 1] * inv_dz * h_1d[z1 - 1]
            h_z = h_1d[z0 : z1 - 1][None, :]
            solver.Ez[x0:x1, y0, z0 : z1 - 1] += solver._dt_over_eps_z[x0:x1, y0, z0 : z1 - 1] * inv_dy * h_z
            solver.Ez[x0:x1, y1 - 1, z0 : z1 - 1] -= solver._dt_over_eps_z[x0:x1, y1 - 1, z0 : z1 - 1] * inv_dy * h_z
        elif self.axis == "x" and self.pol == "Ey":
            inv_dx = solver.dtype.type(1.0 / dx)
            inv_dy = solver.dtype.type(1.0 / dy)
            solver.Ey[x0, y0 : y1 - 1, z0:z1] += solver._dt_over_eps_y[x0, y0 : y1 - 1, z0:z1] * inv_dx * h_1d[x0 - 1]
            solver.Ey[x1 - 1, y0 : y1 - 1, z0:z1] -= solver._dt_over_eps_y[x1 - 1, y0 : y1 - 1, z0:z1] * inv_dx * h_1d[x1 - 1]
            h_x = h_1d[x0 : x1 - 1][:, None]
            solver.Ex[x0 : x1 - 1, y0, z0:z1] -= solver._dt_over_eps_x[x0 : x1 - 1, y0, z0:z1] * inv_dy * h_x
            solver.Ex[x0 : x1 - 1, y1 - 1, z0:z1] += solver._dt_over_eps_x[x0 : x1 - 1, y1 - 1, z0:z1] * inv_dy * h_x
        elif self.axis == "x" and self.pol == "Ez":
            inv_dx = solver.dtype.type(1.0 / dx)
            inv_dz = solver.dtype.type(1.0 / dz)
            solver.Ez[x0, y0:y1, z0 : z1 - 1] -= solver._dt_over_eps_z[x0, y0:y1, z0 : z1 - 1] * inv_dx * h_1d[x0 - 1]
            solver.Ez[x1 - 1, y0:y1, z0 : z1 - 1] += solver._dt_over_eps_z[x1 - 1, y0:y1, z0 : z1 - 1] * inv_dx * h_1d[x1 - 1]
            h_x = h_1d[x0 : x1 - 1][:, None]
            solver.Ex[x0 : x1 - 1, y0:y1, z0] += solver._dt_over_eps_x[x0 : x1 - 1, y0:y1, z0] * inv_dz * h_x
            solver.Ex[x0 : x1 - 1, y0:y1, z1 - 1] -= solver._dt_over_eps_x[x0 : x1 - 1, y0:y1, z1 - 1] * inv_dz * h_x
        elif self.axis == "y" and self.pol == "Ez":
            inv_dy = solver.dtype.type(1.0 / dy)
            inv_dz = solver.dtype.type(1.0 / dz)
            solver.Ez[x0:x1, y0, z0 : z1 - 1] += solver._dt_over_eps_z[x0:x1, y0, z0 : z1 - 1] * inv_dy * h_1d[y0 - 1]
            solver.Ez[x0:x1, y1 - 1, z0 : z1 - 1] -= solver._dt_over_eps_z[x0:x1, y1 - 1, z0 : z1 - 1] * inv_dy * h_1d[y1 - 1]
            h_y = h_1d[y0 : y1 - 1][None, :]
            solver.Ey[x0:x1, y0 : y1 - 1, z0] -= solver._dt_over_eps_y[x0:x1, y0 : y1 - 1, z0] * inv_dz * h_y
            solver.Ey[x0:x1, y0 : y1 - 1, z1 - 1] += solver._dt_over_eps_y[x0:x1, y0 : y1 - 1, z1 - 1] * inv_dz * h_y
        elif self.axis == "y" and self.pol == "Ex":
            inv_dy = solver.dtype.type(1.0 / dy)
            inv_dx = solver.dtype.type(1.0 / dx)
            solver.Ex[x0 : x1 - 1, y0, z0:z1] -= solver._dt_over_eps_x[x0 : x1 - 1, y0, z0:z1] * inv_dy * h_1d[y0 - 1]
            solver.Ex[x0 : x1 - 1, y1 - 1, z0:z1] += solver._dt_over_eps_x[x0 : x1 - 1, y1 - 1, z0:z1] * inv_dy * h_1d[y1 - 1]
            h_y = h_1d[y0 : y1 - 1][:, None]
            solver.Ey[x0, y0 : y1 - 1, z0:z1] += solver._dt_over_eps_y[x0, y0 : y1 - 1, z0:z1] * inv_dx * h_y
            solver.Ey[x1 - 1, y0 : y1 - 1, z0:z1] -= solver._dt_over_eps_y[x1 - 1, y0 : y1 - 1, z0:z1] * inv_dx * h_y

    def incident_spectrum(
        self,
        freqs: Optional[Sequence[float]] = None,
        *,
        n_cells: int,
        du: float,
        dt: float,
        n_steps: int,
        omegas: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        """Run 1D auxiliary line to obtain exact incident DFT ``(E, H)`` along propagation axis."""
        if omegas is not None:
            omega_arr = np.atleast_1d(np.asarray(omegas, dtype=np.float64))
            freq_arr = omega_arr / (2.0 * np.pi)
        elif freqs is not None:
            freq_arr = np.atleast_1d(np.asarray(freqs, dtype=np.float64))
            omega_arr = 2.0 * np.pi * freq_arr
        else:
            raise ValueError("Provide 'freqs' or 'omegas'")

        aux = self._build_aux(n_cells, du, dt)
        n_f = len(omega_arr)
        e_dft = np.zeros((n_f, n_cells), dtype=np.complex128)
        h_dft = np.zeros((n_f, n_cells), dtype=np.complex128)
        for step in range(int(n_steps)):
            aux.step_h(float(step) * dt)
            t_h = (float(step) + 0.5) * dt
            w_h = np.exp(-1j * omega_arr * t_h) * dt
            h_dft += w_h[:, None] * aux.h_slice[None, :]
            aux.step_e(t_h)
            t_e = float(step + 1) * dt
            w_e = np.exp(-1j * omega_arr * t_e) * dt
            e_dft += w_e[:, None] * aux.e_slice[None, :]
        return {"freqs": freq_arr, "omegas": omega_arr, "E": e_dft, "H": h_dft}

    def incident_fields_at(
        self,
        idx: int,
        freqs: Optional[Sequence[float]] = None,
        *,
        n_cells: int,
        du: float,
        dt: float,
        n_steps: int,
        omegas: Optional[Sequence[float]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return 1D incident DFT arrays ``(E_at_idx, H_at_idx)`` at propagation index ``idx``."""
        spec = self.incident_spectrum(freqs=freqs, n_cells=n_cells, du=du, dt=dt, n_steps=n_steps, omegas=omegas)
        return spec["E"][:, int(idx)], spec["H"][:, int(idx)]


@dataclass
class GaussianBeam3D:
    """Unidirectional ``+z`` or ``-z`` 3D Gaussian beam Huygens sheet on ``z = z_src``.

    Injects a matched transverse electric current sheet (``J_x`` or ``J_y``) and
    magnetic current sheet (``M_y`` or ``M_x``) across ``z = z_src`` so the beam
    launches cleanly into the ``+z`` (``direction=+1``) or ``-z`` (``direction=-1``)
    half-space with negligible backward emission.
    """

    z_src: int
    w0: float
    x0: Optional[float] = None
    y0: Optional[float] = None
    pol: str = "Ex"
    waveform: Waveform = field(default_factory=lambda: GaussianPulse(omega0=2.0 * np.pi))
    direction: int = 1
    eps_bg: float = 1.0
    mu_bg: float = 1.0
    taper_pml: bool = True

    def __post_init__(self) -> None:
        self.z_src = int(self.z_src)
        self.w0 = float(self.w0)
        if self.w0 <= 0.0:
            raise ValueError(f"w0 must be > 0, got {self.w0}")
        pol_norm = str(self.pol).strip().capitalize()
        if pol_norm not in ("Ex", "Ey"):
            raise ValueError(f"pol must be 'Ex' or 'Ey', got {self.pol!r}")
        self.pol = pol_norm
        self.direction = int(self.direction)
        if self.direction not in (1, -1):
            raise ValueError(f"direction must be +1 or -1, got {self.direction}")
        self.eps_bg = float(self.eps_bg)
        self.mu_bg = float(self.mu_bg)
        if self.eps_bg <= 0.0 or self.mu_bg <= 0.0:
            raise ValueError("eps_bg and mu_bg must be > 0")
        self._profile_key: Optional[Tuple[Any, ...]] = None
        self._profile: Optional[np.ndarray] = None
        self._aux: Optional[_Aux1DWave3D] = None
        self._aux_key: Optional[Tuple[int, float, float]] = None

    def reset(self) -> None:
        self._profile_key = None
        self._profile = None
        self._aux = None
        self._aux_key = None

    def _ensure_aux(self, solver: FDTD3DSolver, step: int) -> _Aux1DWave3D:
        nz = solver.grid.shape[2]
        dz = solver.grid.dz
        key = (nz, float(dz), float(solver.dt))
        if step == 0 or self._aux is None or self._aux_key != key:
            sign_pair = -1 if self.pol == "Ex" else +1
            inj = (self.z_src - 3) if self.direction > 0 else (self.z_src + 3)
            prof = np.full(nz, self.eps_bg, dtype=np.float64)
            self._aux = _Aux1DWave3D(
                n_cells=nz,
                du=dz,
                dt=solver.dt,
                sign_pair=sign_pair,
                eps_profile=prof,
                mu_bg=self.mu_bg,
                direction=self.direction,
                inject_idx=inj,
                waveform=self.waveform,
                npml=16,
            )
            self._aux_key = key
        return self._aux

    def _ensure_profile(self, solver: FDTD3DSolver) -> np.ndarray:
        grid = solver.grid
        nx, ny, nz = grid.shape
        if not (1 <= self.z_src < nz - 1):
            raise ValueError(f"z_src={self.z_src} must be in [1, {nz - 2}] for nz={nz}")
        key = (nx, ny, grid.dx, grid.dy, solver.dtype.name, grid.npml)
        if self._profile is not None and self._profile_key == key:
            return self._profile

        cx = 0.5 * grid.lx if self.x0 is None else float(self.x0)
        cy = 0.5 * grid.ly if self.y0 is None else float(self.y0)
        if self.pol == "Ex":
            # Ex and Hy both live at (x_half, y_int) in the transverse plane
            x_coords = grid.x_half
            y_coords = grid.y_int
        else:
            # Ey and Hx both live at (x_int, y_half) in the transverse plane
            x_coords = grid.x_int
            y_coords = grid.y_half

        dx2 = (x_coords[:, None] - cx) ** 2
        dy2 = (y_coords[None, :] - cy) ** 2
        env = np.exp(-(dx2 + dy2) / (self.w0 ** 2))

        if self.taper_pml:
            px0, px1, py0, py1, _, _ = normalize_npml_3d(grid.npml)
            tx = np.ones(nx, dtype=np.float64)
            ty = np.ones(ny, dtype=np.float64)
            if px0 > 0:
                tx[:px0] = 0.5 * (1.0 - np.cos(np.pi * np.arange(px0) / px0))
            if px1 > 0:
                tx[nx - px1 :] = 0.5 * (1.0 - np.cos(np.pi * np.arange(px1 - 1, -1, -1) / px1))
            if py0 > 0:
                ty[:py0] = 0.5 * (1.0 - np.cos(np.pi * np.arange(py0) / py0))
            if py1 > 0:
                ty[ny - py1 :] = 0.5 * (1.0 - np.cos(np.pi * np.arange(py1 - 1, -1, -1) / py1))
            env *= tx[:, None] * ty[None, :]

        self._profile = env.astype(solver.dtype)
        self._profile_key = key
        return self._profile

    def inject_h(self, solver: FDTD3DSolver, step: int) -> None:
        prof = self._ensure_profile(solver)
        aux = self._ensure_aux(solver, step)
        aux.step_h(float(step) * solver.dt)
        e_val = solver.dtype.type(float(aux.e_slice[self.z_src]) / solver.grid.dz)
        if self.direction > 0:
            k_h = self.z_src - 1
            if self.pol == "Ex":
                solver.Hy[:, :, k_h] += solver._dt_over_mu_y[:, :, k_h] * e_val * prof
            else:
                solver.Hx[:, :, k_h] -= solver._dt_over_mu_x[:, :, k_h] * e_val * prof
        else:
            k_h = self.z_src
            if self.pol == "Ex":
                solver.Hy[:, :, k_h] -= solver._dt_over_mu_y[:, :, k_h] * e_val * prof
            else:
                solver.Hx[:, :, k_h] += solver._dt_over_mu_x[:, :, k_h] * e_val * prof

    def inject_e(self, solver: FDTD3DSolver, step: int) -> None:
        prof = self._ensure_profile(solver)
        assert self._aux is not None
        self._aux.step_e((float(step) + 0.5) * solver.dt)
        k_e = self.z_src
        if self.direction > 0:
            h_val = solver.dtype.type(float(self._aux.h_slice[self.z_src - 1]) / solver.grid.dz)
            if self.pol == "Ex":
                solver.Ex[:, :, k_e] += solver._dt_over_eps_x[:, :, k_e] * h_val * prof
            else:
                solver.Ey[:, :, k_e] -= solver._dt_over_eps_y[:, :, k_e] * h_val * prof
        else:
            h_val = solver.dtype.type(float(self._aux.h_slice[self.z_src]) / solver.grid.dz)
            if self.pol == "Ex":
                solver.Ex[:, :, k_e] -= solver._dt_over_eps_x[:, :, k_e] * h_val * prof
            else:
                solver.Ey[:, :, k_e] += solver._dt_over_eps_y[:, :, k_e] * h_val * prof


Source3DSpec = Union[PointDipole3D, PlaneWaveTFSF3D, GaussianBeam3D]

__all__ = [
    "CWSource",
    "GaussianBeam3D",
    "GaussianPulse",
    "PhasedGaussianPulse",
    "PlaneWaveTFSF3D",
    "PointDipole3D",
    "RickerSource",
    "SmoothCWSource",
    "Source3DSpec",
    "Waveform",
]
