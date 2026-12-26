"""3D FDTD monitors, snapshot recorders, and exact Yee-face Poynting flux."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

if TYPE_CHECKING:
    from src.fdtd3d.solver import FDTD3DSolver


Region3DSpec = Optional[
    Union[
        Tuple[int, int, int, int, int, int],
        Tuple[Union[slice, int], Union[slice, int], Union[slice, int]],
    ]
]
FieldBundle3D = Union[Mapping[str, np.ndarray], Sequence[np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]]
SliceOrPair = Optional[Union[slice, Tuple[int, int]]]

_VALID_COMPS = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")


def _parse_region(region: Region3DSpec, shape: Tuple[int, int, int]) -> Tuple[Any, ...]:
    """Normalize a 3D region spec into a numpy indexing tuple."""
    if region is None:
        return (slice(None), slice(None), slice(None))
    if len(region) == 6:
        x0, x1, y0, y1, z0, z1 = (int(v) for v in region)
        return (slice(x0, x1), slice(y0, y1), slice(z0, z1))
    if len(region) == 3:
        return tuple(region)
    raise ValueError(f"Expected None, 3-tuple of slices/ints, or 6-tuple bounds; got {region!r}")


def _resolve_1d_slice(spec: SliceOrPair, length: int) -> slice:
    if spec is None:
        return slice(0, length)
    if isinstance(spec, slice):
        return spec
    if len(spec) == 2:
        return slice(int(spec[0]), int(spec[1]))
    raise ValueError(f"Expected None, slice, or (start, stop); got {spec!r}")


def _unpack_e_fields(e_bundle: FieldBundle3D) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if isinstance(e_bundle, Mapping):
        ex = np.asarray(e_bundle.get("Ex", e_bundle.get("ex")))
        ey = np.asarray(e_bundle.get("Ey", e_bundle.get("ey")))
        ez = np.asarray(e_bundle.get("Ez", e_bundle.get("ez")))
        return ex, ey, ez
    if len(e_bundle) == 3:
        return tuple(np.asarray(arr) for arr in e_bundle)  # type: ignore[return-value]
    raise ValueError("Expected mapping with Ex/Ey/Ez or 3-tuple (Ex, Ey, Ez)")


def _unpack_h_fields(h_bundle: FieldBundle3D) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if isinstance(h_bundle, Mapping):
        hx = np.asarray(h_bundle.get("Hx", h_bundle.get("hx")))
        hy = np.asarray(h_bundle.get("Hy", h_bundle.get("hy")))
        hz = np.asarray(h_bundle.get("Hz", h_bundle.get("hz")))
        return hx, hy, hz
    if len(h_bundle) == 3:
        return tuple(np.asarray(arr) for arr in h_bundle)  # type: ignore[return-value]
    raise ValueError("Expected mapping with Hx/Hy/Hz or 3-tuple (Hx, Hy, Hz)")


class DFTMonitor3D:
    """On-the-fly vectorized 3D DFT accumulator under ``e^{+i*omega*t}``.

    Computes ``F(omega) = sum_n f(t_n) * exp(-1j * omega * t_n) * dt`` with:
      - ``t_e = (n + 1) * dt`` for electric components ``Ex, Ey, Ez``
      - ``t_h = (n + 0.5) * dt`` for magnetic components ``Hx, Hy, Hz``

    Parameters
    ----------
    freqs:
        Linear frequencies ``f = 1/lambda_0 = omega / (2*pi)``.
        Mutually exclusive with ``omegas``.
    omegas:
        Optional angular frequencies ``omega`` directly (if ``freqs is None``).
    region:
        Optional sub-box ``(x0, x1, y0, y1, z0, z1)`` or 3-tuple of slices/ints.
    components:
        Subset of ``("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")`` to accumulate.
    """

    def __init__(
        self,
        freqs: Optional[Sequence[float]] = None,
        region: Region3DSpec = None,
        components: Sequence[str] = _VALID_COMPS,
        *,
        omegas: Optional[Sequence[float]] = None,
    ) -> None:
        if omegas is not None and freqs is not None:
            raise ValueError("Specify either 'freqs' or 'omegas', not both")
        if omegas is not None:
            self.omegas = np.atleast_1d(np.asarray(omegas, dtype=np.float64)).copy()
            self.freqs = self.omegas / (2.0 * np.pi)
        elif freqs is not None:
            self.freqs = np.atleast_1d(np.asarray(freqs, dtype=np.float64)).copy()
            self.omegas = 2.0 * np.pi * self.freqs
        else:
            raise ValueError("Must provide 'freqs' or 'omegas'")

        if np.any(self.omegas <= 0.0):
            raise ValueError(f"Frequencies must be > 0, got {self.freqs}")

        comps = tuple(str(c) for c in components)
        for c in comps:
            if c not in _VALID_COMPS:
                raise ValueError(f"Unknown field component {c!r}; valid: {_VALID_COMPS}")
        self.components: Tuple[str, ...] = comps
        self.region_spec: Region3DSpec = region
        self._region_idx: Optional[Tuple[Any, ...]] = None
        self._acc: Dict[str, np.ndarray] = {}
        self.n_samples: int = 0
        self.dt: Optional[float] = None

    def reset(self) -> None:
        """Zero accumulated DFT arrays."""
        for arr in self._acc.values():
            arr.fill(0.0j)
        self.n_samples = 0

    def _ensure_init(self, grid_shape: Tuple[int, int, int], dt: float) -> None:
        if self._acc:
            return
        self.dt = float(dt)
        self._region_idx = _parse_region(self.region_spec, grid_shape)
        sub_shape = np.empty(grid_shape, dtype=np.int8)[self._region_idx].shape
        n_f = len(self.omegas)
        for comp in self.components:
            self._acc[comp] = np.zeros((n_f, *sub_shape), dtype=np.complex128)

    def record(self, solver: FDTD3DSolver, step: int) -> None:
        """Accumulate DFT contributions at Yee step ``step`` (``E`` at ``(n+1)*dt``, ``H`` at ``(n+0.5)*dt``)."""
        self._ensure_init(solver.grid.shape, solver.dt)
        assert self._region_idx is not None
        dt = solver.dt
        reg = self._region_idx

        t_e = float(step + 1) * dt
        t_h = (float(step) + 0.5) * dt
        w_e = np.exp(-1j * self.omegas * t_e) * dt
        w_h = np.exp(-1j * self.omegas * t_h) * dt

        for comp in self.components:
            arr_acc = self._acc[comp]
            src_view = getattr(solver, comp)[reg]
            weights = w_e if comp[0] == "E" else w_h
            for k in range(len(self.omegas)):
                arr_acc[k] += weights[k] * src_view
        self.n_samples += 1

    def _resolve_freq_idx(self, freq: Optional[float] = None, omega: Optional[float] = None) -> int:
        if omega is not None:
            target = float(omega)
            idx = int(np.argmin(np.abs(self.omegas - target)))
            if abs(self.omegas[idx] - target) > 1e-6 * max(abs(target), 1.0):
                raise KeyError(f"omega={omega} not found in {self.omegas}")
            return idx
        if freq is None:
            if len(self.freqs) != 1:
                raise ValueError(f"Specify freq explicitly among {self.freqs}")
            return 0
        target_f = float(freq)
        idx = int(np.argmin(np.abs(self.freqs - target_f)))
        if abs(self.freqs[idx] - target_f) > 1e-6 * max(abs(target_f), 1.0):
            raise KeyError(f"freq={freq} not found in {self.freqs}")
        return idx

    def get_fields(self, freq: Optional[float] = None, *, omega: Optional[float] = None) -> Dict[str, np.ndarray]:
        """Return dict ``{comp: complex_array}`` at the selected frequency."""
        if not self._acc:
            raise RuntimeError("Monitor has recorded zero samples")
        idx = self._resolve_freq_idx(freq=freq, omega=omega)
        return {comp: self._acc[comp][idx].copy() for comp in self.components}

    def get_e_h(
        self,
        freq: Optional[float] = None,
        *,
        omega: Optional[float] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """Return ``(E_dict, H_dict)`` at the selected frequency."""
        fields = self.get_fields(freq=freq, omega=omega)
        e_dict = {k: fields[k] for k in ("Ex", "Ey", "Ez") if k in fields}
        h_dict = {k: fields[k] for k in ("Hx", "Hy", "Hz") if k in fields}
        return e_dict, h_dict


class SliceRecorder3D:
    """Record 2D orthogonal field snapshots during 3D FDTD stepping."""

    def __init__(
        self,
        axis: str = "y",
        index: int = 0,
        component: str = "Ex",
        stride: int = 5,
    ) -> None:
        ax = str(axis).strip().lower()
        if ax not in ("x", "y", "z"):
            raise ValueError(f"axis must be 'x', 'y', or 'z', got {axis!r}")
        if component not in _VALID_COMPS:
            raise ValueError(f"component must be one of {_VALID_COMPS}, got {component!r}")
        if int(stride) < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        self.axis = ax
        self.index = int(index)
        self.component = str(component)
        self.stride = int(stride)
        self.frames: list[np.ndarray] = []
        self.times: list[float] = []

    def reset(self) -> None:
        self.frames.clear()
        self.times.clear()

    def record(self, solver: FDTD3DSolver, step: int) -> None:
        if (step + 1) % self.stride != 0:
            return
        field = getattr(solver, self.component)
        if self.axis == "x":
            sl = field[self.index, :, :].copy()
        elif self.axis == "y":
            sl = field[:, self.index, :].copy()
        else:
            sl = field[:, :, self.index].copy()
        t = (float(step + 1) if self.component[0] == "E" else (float(step) + 0.5)) * solver.dt
        self.frames.append(sl)
        self.times.append(t)


def plane_flux_3d(
    e_dft: FieldBundle3D,
    h_dft: FieldBundle3D,
    axis: str,
    index: int,
    dx: float,
    dy: float,
    dz: float,
    x_slice: SliceOrPair = None,
    y_slice: SliceOrPair = None,
    z_slice: SliceOrPair = None,
) -> float:
    """Exact Yee-face time-averaged Poynting flux ``0.5 * Re int (E x H*) . n dA``.

    Evaluated at the half-integer dual face ``axis_coord = index + 1/2`` where ``H``
    tangential components live and adjacent ``E`` components are averaged onto the face:
      - ``axis='x'`` (``x = index + 1/2``): ``0.5 * Re(Ey_avg * Hz* - Ez_avg * Hy*) * dy * dz``
      - ``axis='y'`` (``y = index + 1/2``): ``0.5 * Re(Ez_avg * Hx* - Ex_avg * Hz*) * dx * dz``
      - ``axis='z'`` (``z = index + 1/2``): ``0.5 * Re(Ex_avg * Hy* - Ey_avg * Hx*) * dx * dy``
    """
    ex, ey, ez = _unpack_e_fields(e_dft)
    hx, hy, hz = _unpack_h_fields(h_dft)
    nx, ny, nz = ex.shape
    ax = str(axis).strip().lower()
    idx = int(index)

    if ax == "x":
        if not (0 <= idx < nx):
            raise IndexError(f"index={idx} out of bounds for nx={nx}")
        ys = _resolve_1d_slice(y_slice, ny)
        zs = _resolve_1d_slice(z_slice, nz)
        ey_avg = 0.5 * (ey[idx, ys, zs] + ey[idx + 1, ys, zs]) if idx + 1 < nx else 0.5 * ey[idx, ys, zs]
        ez_avg = 0.5 * (ez[idx, ys, zs] + ez[idx + 1, ys, zs]) if idx + 1 < nx else 0.5 * ez[idx, ys, zs]
        sx = 0.5 * np.real(ey_avg * np.conj(hz[idx, ys, zs]) - ez_avg * np.conj(hy[idx, ys, zs]))
        return float(np.sum(sx) * float(dy) * float(dz))

    if ax == "y":
        if not (0 <= idx < ny):
            raise IndexError(f"index={idx} out of bounds for ny={ny}")
        xs = _resolve_1d_slice(x_slice, nx)
        zs = _resolve_1d_slice(z_slice, nz)
        ez_avg = 0.5 * (ez[xs, idx, zs] + ez[xs, idx + 1, zs]) if idx + 1 < ny else 0.5 * ez[xs, idx, zs]
        ex_avg = 0.5 * (ex[xs, idx, zs] + ex[xs, idx + 1, zs]) if idx + 1 < ny else 0.5 * ex[xs, idx, zs]
        sy = 0.5 * np.real(ez_avg * np.conj(hx[xs, idx, zs]) - ex_avg * np.conj(hz[xs, idx, zs]))
        return float(np.sum(sy) * float(dx) * float(dz))

    if ax == "z":
        if not (0 <= idx < nz):
            raise IndexError(f"index={idx} out of bounds for nz={nz}")
        xs = _resolve_1d_slice(x_slice, nx)
        ys = _resolve_1d_slice(y_slice, ny)
        ex_avg = 0.5 * (ex[xs, ys, idx] + ex[xs, ys, idx + 1]) if idx + 1 < nz else 0.5 * ex[xs, ys, idx]
        ey_avg = 0.5 * (ey[xs, ys, idx] + ey[xs, ys, idx + 1]) if idx + 1 < nz else 0.5 * ey[xs, ys, idx]
        sz = 0.5 * np.real(ex_avg * np.conj(hy[xs, ys, idx]) - ey_avg * np.conj(hx[xs, ys, idx]))
        return float(np.sum(sz) * float(dx) * float(dy))

    raise ValueError(f"axis must be 'x', 'y', or 'z', got {axis!r}")


def box_flux_3d(
    e_dft: FieldBundle3D,
    h_dft: FieldBundle3D,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    z0: int,
    z1: int,
    dx: float,
    dy: float,
    dz: float,
) -> float:
    """Compute net outward Yee-face Poynting flux across all 6 faces of ``[x0, x1) x [y0, y1) x [z0, z1)``."""
    ex, _, _ = _unpack_e_fields(e_dft)
    nx, ny, nz = ex.shape
    i1, i2 = int(x0), int(x1) - 1
    j1, j2 = int(y0), int(y1) - 1
    k1, k2 = int(z0), int(z1) - 1
    if not (0 <= i1 <= i2 < nx and 0 <= j1 <= j2 < ny and 0 <= k1 <= k2 < nz):
        raise ValueError(f"Invalid box bounds ({x0}, {x1}, {y0}, {y1}, {z0}, {z1}) for shape {(nx, ny, nz)}")

    xs = (i1, i2 + 1)
    ys = (j1, j2 + 1)
    zs = (k1, k2 + 1)

    fx_r = plane_flux_3d(e_dft, h_dft, "x", i2, dx, dy, dz, y_slice=ys, z_slice=zs)
    fx_l = plane_flux_3d(e_dft, h_dft, "x", i1 - 1, dx, dy, dz, y_slice=ys, z_slice=zs) if i1 > 0 else 0.0

    fy_t = plane_flux_3d(e_dft, h_dft, "y", j2, dx, dy, dz, x_slice=xs, z_slice=zs)
    fy_b = plane_flux_3d(e_dft, h_dft, "y", j1 - 1, dx, dy, dz, x_slice=xs, z_slice=zs) if j1 > 0 else 0.0

    fz_f = plane_flux_3d(e_dft, h_dft, "z", k2, dx, dy, dz, x_slice=xs, y_slice=ys)
    fz_k = plane_flux_3d(e_dft, h_dft, "z", k1 - 1, dx, dy, dz, x_slice=xs, y_slice=ys) if k1 > 0 else 0.0

    return float((fx_r - fx_l) + (fy_t - fy_b) + (fz_f - fz_k))


def dipole_power_3d(
    e_dft: FieldBundle3D,
    j_dft: FieldBundle3D,
    dx: float,
    dy: float,
    dz: float,
) -> float:
    """Exact time-averaged 3D electric source power ``P_in = -0.5 * Re sum(E . J*) dx dy dz``."""
    ex, ey, ez = _unpack_e_fields(e_dft)
    if isinstance(j_dft, Mapping):
        jx = np.asarray(j_dft.get("Ex", j_dft.get("Jx", j_dft.get("jx", 0.0))))
        jy = np.asarray(j_dft.get("Ey", j_dft.get("Jy", j_dft.get("jy", 0.0))))
        jz = np.asarray(j_dft.get("Ez", j_dft.get("Jz", j_dft.get("jz", 0.0))))
    elif len(j_dft) == 3:
        jx, jy, jz = (np.asarray(arr) for arr in j_dft)
    else:
        raise ValueError("Expected j_dft as mapping (Jx/Jy/Jz or Ex/Ey/Ez) or 3-tuple")

    dv = float(dx) * float(dy) * float(dz)
    p = -0.5 * float(np.real(np.sum(ex * np.conj(jx) + ey * np.conj(jy) + ez * np.conj(jz)))) * dv
    return float(p)


def ohmic_absorption_3d(
    e_dft: Optional[FieldBundle3D],
    h_dft: Optional[FieldBundle3D],
    sigma_ex: Optional[np.ndarray],
    sigma_ey: Optional[np.ndarray],
    sigma_ez: Optional[np.ndarray],
    dx: float,
    dy: float,
    dz: float,
    sigma_mx: Optional[np.ndarray] = None,
    sigma_my: Optional[np.ndarray] = None,
    sigma_mz: Optional[np.ndarray] = None,
    region: Region3DSpec = None,
) -> float:
    """Compute time-averaged 3D Ohmic and magnetic absorption power ``P_abs``."""
    ref_sig = next(
        (s for s in (sigma_ex, sigma_ey, sigma_ez, sigma_mx, sigma_my, sigma_mz) if s is not None),
        None,
    )
    if ref_sig is None:
        return 0.0

    full_shape = np.asarray(ref_sig).shape
    reg = _parse_region(region, full_shape) if region is not None else None
    total = 0.0

    def _accum(bundle: Optional[FieldBundle3D], unpack_fn: Any, sigmas: Tuple[Optional[np.ndarray], ...], label: str) -> float:
        if not any(s is not None for s in sigmas):
            return 0.0
        if bundle is None:
            raise ValueError(f"{label} must be provided when corresponding conductivity arrays are set")
        comps = unpack_fn(bundle)
        acc = 0.0
        for comp, sig in zip(comps, sigmas):
            if sig is None:
                continue
            s_arr = np.asarray(sig, dtype=np.float64)
            if reg is not None:
                s_arr = s_arr[reg]
                c_arr = comp[reg] if comp.shape != s_arr.shape else comp
            else:
                c_arr = comp
            acc += float(np.sum(s_arr * (np.abs(c_arr) ** 2)))
        return acc

    total += _accum(e_dft, _unpack_e_fields, (sigma_ex, sigma_ey, sigma_ez), "e_dft")
    total += _accum(h_dft, _unpack_h_fields, (sigma_mx, sigma_my, sigma_mz), "h_dft")
    dv = float(dx) * float(dy) * float(dz)
    return float(0.5 * total * dv)


__all__ = [
    "DFTMonitor3D",
    "SliceRecorder3D",
    "box_flux_3d",
    "dipole_power_3d",
    "ohmic_absorption_3d",
    "plane_flux_3d",
]
