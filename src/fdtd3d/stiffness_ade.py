"""3D vectorized conservative trapezoidal Hamiltonian stiffness-ADE & closed-box energy accounting.

Implements the strictly Hamiltonian Lorentzian stiffness-modulated polarization oscillator on
staggered 3D Yee electric edges ``c in {x, y, z}`` inside a tight active bounding box:

    (J_p^{n+1} - J_p^n)/dt + gamma_L*(J_p^{n+1} + J_p^n)/2
        + w_res^{2, n+1/2} * (P^{n+1} + P^n)/2 = wp0^2 * (E^{n+1} + E^n)/2
    (P^{n+1} - P^n)/dt = (J_p^{n+1} + J_p^n)/2

coupled implicitly with Ampère's law:

    eps_inf * (E^{n+1} - E^n)/dt + (P^{n+1} - P^n)/dt + sigma_e * (E^{n+1} + E^n)/2
        = (curl_tilde H^{n+1/2})_c - J_{src, c}^{n+1/2}

where:

    w_res^2(r, t) = omega_res_sq - pump_scale * [cos(Omega*t)*dw_cos(r) + sin(Omega*t)*dw_sin(r)]
    w_res^{2, n+1/2} = 0.5 * (w_res^{2, n} + w_res^{2, n+1}).

By exact algebraic elimination per edge, the oscillator is 100% unconditionally implicit (zero
oscillator CFL restriction) and satisfies the exact discrete 3D Poynting + oscillator + pump-work
energy balance to machine precision (< 1e-13 in float64) on any enclosed Yee control volume.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Tuple

import numpy as np

if TYPE_CHECKING:
    from src.fdtd3d.solver import FDTD3DSolver


BBox3D = Tuple[int, int, int, int, int, int]


def _coerce_bbox(bbox: BBox3D, grid_shape: Optional[Tuple[int, int, int]] = None) -> BBox3D:
    if len(bbox) != 6:
        raise ValueError(f"Expected 6-tuple (x0, x1, y0, y1, z0, z1), got {bbox!r}")
    x0, x1, y0, y1, z0, z1 = (int(v) for v in bbox)
    if not (x0 < x1 and y0 < y1 and z0 < z1):
        raise ValueError(f"Invalid empty/inverted bbox {bbox!r}")
    if grid_shape is not None:
        nx, ny, nz = grid_shape
        if not (0 <= x0 < x1 <= nx and 0 <= y0 < y1 <= ny and 0 <= z0 < z1 <= nz):
            raise ValueError(f"bbox {bbox!r} out of bounds for grid shape {grid_shape}")
    return (x0, x1, y0, y1, z0, z1)


class EnergyBox3D:
    """Exact Yee-aligned 3D closed-box energy, dissipation, and pump-work accumulator (float64).

    Control volume is the geometric box ``[(x0-0.5)*dx, (x1-0.5)*dx] x [(y0-0.5)*dy, (y1-0.5)*dy]
    x [(z0-0.5)*dz, (z1-0.5)*dz]`` bounded by the 6 dual H-planes ``x0-1, x1-1, y0-1, y1-1, z0-1, z1-1``.
    Uses exact half-cell boundary weights (1.0 interior, 0.5 on boundary faces, 0.25 on boundary edges)
    so the discrete 3D Yee divergence theorem holds to machine precision (~1e-15 in float64).
    """

    def __init__(self, solver: "FDTD3DSolver", box: BBox3D) -> None:
        x0, x1, y0, y1, z0, z1 = _coerce_bbox(box, solver.grid.shape)
        nx, ny, nz = solver.grid.shape
        if not (1 <= x0 < x1 < nx and 1 <= y0 < y1 < ny and 1 <= z0 < z1 < nz):
            raise ValueError(
                f"EnergyBox3D bounds {box} must leave at least 1 cell margin inside grid {solver.grid.shape}"
            )
        self.box: BBox3D = (x0, x1, y0, y1, z0, z1)
        self.dx = float(solver.grid.dx)
        self.dy = float(solver.grid.dy)
        self.dz = float(solver.grid.dz)
        self.dv = float(solver.grid.dv)

        # Exact 1D primal/dual box weights
        self._wx_h = np.ones(x1 - x0 + 1, dtype=np.float64)
        self._wx_h[0] = 0.5
        self._wx_h[-1] = 0.5
        self._wy_h = np.ones(y1 - y0 + 1, dtype=np.float64)
        self._wy_h[0] = 0.5
        self._wy_h[-1] = 0.5
        self._wz_h = np.ones(z1 - z0 + 1, dtype=np.float64)
        self._wz_h[0] = 0.5
        self._wz_h[-1] = 0.5

        # Slice tuples for each staggered component in the control volume
        self._sl_ex = (slice(x0 - 1, x1), slice(y0, y1), slice(z0, z1))
        self._sl_ey = (slice(x0, x1), slice(y0 - 1, y1), slice(z0, z1))
        self._sl_ez = (slice(x0, x1), slice(y0, y1), slice(z0 - 1, z1))
        self._sl_hx = (slice(x0, x1), slice(y0 - 1, y1), slice(z0 - 1, z1))
        self._sl_hy = (slice(x0 - 1, x1), slice(y0, y1), slice(z0 - 1, z1))
        self._sl_hz = (slice(x0 - 1, x1), slice(y0 - 1, y1), slice(z0, z1))

        # 3D broadcast weight views
        self._w_ex = self._wx_h[:, None, None]
        self._w_ey = self._wy_h[None, :, None]
        self._w_ez = self._wz_h[None, None, :]
        self._w_hx = self._wy_h[None, :, None] * self._wz_h[None, None, :]
        self._w_hy = self._wx_h[:, None, None] * self._wz_h[None, None, :]
        self._w_hz = self._wx_h[:, None, None] * self._wy_h[None, :, None]

        # Precompute E_box-to-ADE intersection slices if an ADE is attached
        self._ade_ov_slices: Optional[Tuple[Tuple[Tuple[slice, slice, slice], Tuple[slice, slice, slice], np.ndarray], ...]] = None
        if solver.stiffness_ade is not None:
            self._bind_ade_overlap(solver.stiffness_ade)

        self.reset(solver)

    def _bind_ade_overlap(self, ade: "StiffnessADE3D") -> None:
        ax0, ax1, ay0, ay1, az0, az1 = ade.bbox
        x0, x1, y0, y1, z0, z1 = self.box
        specs = (
            ((x0 - 1, x1, y0, y1, z0, z1), (self._wx_h, None, None)),
            ((x0, x1, y0 - 1, y1, z0, z1), (None, self._wy_h, None)),
            ((x0, x1, y0, y1, z0 - 1, z1), (None, None, self._wz_h)),
        )
        overlaps = []
        for (bx0, bx1, by0, by1, bz0, bz1), (wx, wy, wz) in specs:
            ix0, ix1 = max(ax0, bx0), min(ax1, bx1)
            iy0, iy1 = max(ay0, by0), min(ay1, by1)
            iz0, iz1 = max(az0, bz0), min(az1, bz1)
            if ix0 < ix1 and iy0 < iy1 and iz0 < iz1:
                ade_sl = (slice(ix0 - ax0, ix1 - ax0), slice(iy0 - ay0, iy1 - ay0), slice(iz0 - az0, iz1 - az0))
                box_sl = (slice(ix0, ix1), slice(iy0, iy1), slice(iz0, iz1))
                w_arr = np.ones((ix1 - ix0, iy1 - iy0, iz1 - iz0), dtype=np.float64)
                if wx is not None:
                    w_arr *= wx[ix0 - bx0 : ix1 - bx0, None, None]
                if wy is not None:
                    w_arr *= wy[None, iy0 - by0 : iy1 - by0, None]
                if wz is not None:
                    w_arr *= wz[None, None, iz0 - bz0 : iz1 - bz0]
                overlaps.append((ade_sl, box_sl, w_arr))
            else:
                overlaps.append((
                    (slice(0, 0), slice(0, 0), slice(0, 0)),
                    (slice(0, 0), slice(0, 0), slice(0, 0)),
                    np.zeros((0, 0, 0), dtype=np.float64),
                ))
        self._ade_ov_slices = tuple(overlaps)

    def reset(self, solver: "FDTD3DSolver") -> None:
        self.e_out: float = 0.0
        self.e_ohm: float = 0.0
        self.e_lor: float = 0.0
        self.e_src: float = 0.0
        self.e_pump: float = 0.0
        self.e_pump_midpoint_quad: float = 0.0
        self._u_vac_init: float = self.vac_energy(solver, exact_collocated=False)
        self._u_vac_exact_init: float = self.vac_energy(solver, exact_collocated=True)
        self._u_pol_init: float = self.pol_energy(solver)

    def vac_energy(self, solver: "FDTD3DSolver", *, exact_collocated: bool = False) -> float:
        """Instantaneous 3D Yee-weighted EM energy (``E`` at ``t_n``, ``H`` collocated via non-mutating half-step)."""
        ex = solver.Ex[self._sl_ex].astype(np.float64)
        ey = solver.Ey[self._sl_ey].astype(np.float64)
        ez = solver.Ez[self._sl_ez].astype(np.float64)
        u_e = (
            float(np.sum(self._w_ex * solver.eps_x[self._sl_ex].astype(np.float64) * (ex * ex)))
            + float(np.sum(self._w_ey * solver.eps_y[self._sl_ey].astype(np.float64) * (ey * ey)))
            + float(np.sum(self._w_ez * solver.eps_z[self._sl_ez].astype(np.float64) * (ez * ez)))
        )

        # Non-mutating Faraday step H^{n+1/2} from H^{n-1/2} strictly inside the non-PML box
        x0, x1, y0, y1, z0, z1 = self.box
        dt = float(solver.dt)
        inv_dx = 1.0 / self.dx
        inv_dy = 1.0 / self.dy
        inv_dz = 1.0 / self.dz

        # Hx on [x0:x1, y0-1:y1, z0-1:z1]
        dez_dy = (
            solver.Ez[x0:x1, y0 : y1 + 1, z0 - 1 : z1].astype(np.float64)
            - solver.Ez[x0:x1, y0 - 1 : y1, z0 - 1 : z1].astype(np.float64)
        ) * inv_dy
        dey_dz = (
            solver.Ey[x0:x1, y0 - 1 : y1, z0 : z1 + 1].astype(np.float64)
            - solver.Ey[x0:x1, y0 - 1 : y1, z0 - 1 : z1].astype(np.float64)
        ) * inv_dz
        hx0 = solver.Hx[self._sl_hx].astype(np.float64)
        mu_x = solver.mu_x[self._sl_hx].astype(np.float64)
        hx1 = hx0 - (dt / mu_x) * (dez_dy - dey_dz)

        # Hy on [x0-1:x1, y0:y1, z0-1:z1]
        dex_dz = (
            solver.Ex[x0 - 1 : x1, y0:y1, z0 : z1 + 1].astype(np.float64)
            - solver.Ex[x0 - 1 : x1, y0:y1, z0 - 1 : z1].astype(np.float64)
        ) * inv_dz
        dez_dx = (
            solver.Ez[x0 : x1 + 1, y0:y1, z0 - 1 : z1].astype(np.float64)
            - solver.Ez[x0 - 1 : x1, y0:y1, z0 - 1 : z1].astype(np.float64)
        ) * inv_dx
        hy0 = solver.Hy[self._sl_hy].astype(np.float64)
        mu_y = solver.mu_y[self._sl_hy].astype(np.float64)
        hy1 = hy0 - (dt / mu_y) * (dex_dz - dez_dx)

        # Hz on [x0-1:x1, y0-1:y1, z0:z1]
        dey_dx = (
            solver.Ey[x0 : x1 + 1, y0 - 1 : y1, z0:z1].astype(np.float64)
            - solver.Ey[x0 - 1 : x1, y0 - 1 : y1, z0:z1].astype(np.float64)
        ) * inv_dx
        dex_dy = (
            solver.Ex[x0 - 1 : x1, y0 : y1 + 1, z0:z1].astype(np.float64)
            - solver.Ex[x0 - 1 : x1, y0 - 1 : y1, z0:z1].astype(np.float64)
        ) * inv_dy
        hz0 = solver.Hz[self._sl_hz].astype(np.float64)
        mu_z = solver.mu_z[self._sl_hz].astype(np.float64)
        hz1 = hz0 - (dt / mu_z) * (dey_dx - dex_dy)

        if exact_collocated:
            hx_sq = hx1 * hx0
            hy_sq = hy1 * hy0
            hz_sq = hz1 * hz0
        else:
            hx_m = 0.5 * (hx1 + hx0)
            hy_m = 0.5 * (hy1 + hy0)
            hz_m = 0.5 * (hz1 + hz0)
            hx_sq = hx_m * hx_m
            hy_sq = hy_m * hy_m
            hz_sq = hz_m * hz_m

        u_h = (
            float(np.sum(self._w_hx * mu_x * hx_sq))
            + float(np.sum(self._w_hy * mu_y * hy_sq))
            + float(np.sum(self._w_hz * mu_z * hz_sq))
        )
        return float(0.5 * (u_e + u_h) * self.dv)

    def pol_energy(self, solver: "FDTD3DSolver") -> float:
        """Exact float64 stored Lorentz stiffness-oscillator energy inside this box."""
        ade = solver.stiffness_ade
        if ade is None or self._ade_ov_slices is None:
            return 0.0
        t_now = float(solver.step_index) * float(solver.dt)
        om_t = ade.Omega * t_now
        c_t = math.cos(om_t)
        s_t = math.sin(om_t)
        total = 0.0
        for axis_i in range(3):
            ade_sl, _, w_arr = self._ade_ov_slices[axis_i]
            if w_arr.size == 0:
                continue
            wp2 = ade._wp2_0[axis_i][ade_sl].astype(np.float64)
            nz = wp2 > 1e-12
            if not np.any(nz):
                continue
            p_arr = ade._P[axis_i][ade_sl][nz].astype(np.float64)
            jp_arr = ade._Jp[axis_i][ade_sl][nz].astype(np.float64)
            wr2 = (
                ade.omega_res_sq
                - ade.pump_scale
                * (
                    c_t * ade._dw_cos[axis_i][ade_sl][nz].astype(np.float64)
                    + s_t * ade._dw_sin[axis_i][ade_sl][nz].astype(np.float64)
                )
            )
            total += float(np.sum(w_arr[nz] * (jp_arr * jp_arr + wr2 * (p_arr * p_arr)) / wp2[nz]))
        return float(0.5 * total * self.dv)

    def snapshot_e(self, solver: "FDTD3DSolver") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Snapshot E^n on the box + 1-cell face halo needed for exact midpoint Poynting flux."""
        x0, x1, y0, y1, z0, z1 = self.box
        # Need [x0-1:x1+1, y0-1:y1+1, z0-1:z1+1] halo for face averages on all 6 faces
        sl_halo = (slice(x0 - 1, x1 + 1), slice(y0 - 1, y1 + 1), slice(z0 - 1, z1 + 1))
        return (
            solver.Ex[sl_halo].astype(np.float64, copy=True),
            solver.Ey[sl_halo].astype(np.float64, copy=True),
            solver.Ez[sl_halo].astype(np.float64, copy=True),
        )

    def accumulate_step(
        self,
        solver: "FDTD3DSolver",
        e_prev_halo: Tuple[np.ndarray, np.ndarray, np.ndarray],
        p_prev_ade: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]],
        jp_prev_ade: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]],
        step: int,
        sources: Sequence[Any],
    ) -> None:
        """Accumulate exact float64 Poynting flux, ohmic/Lorentz loss, source work, and pump work."""
        x0, x1, y0, y1, z0, z1 = self.box
        dt = float(solver.dt)
        sl_halo = (slice(x0 - 1, x1 + 1), slice(y0 - 1, y1 + 1), slice(z0 - 1, z1 + 1))

        ex_mid_h = 0.5 * (e_prev_halo[0] + solver.Ex[sl_halo].astype(np.float64))
        ey_mid_h = 0.5 * (e_prev_halo[1] + solver.Ey[sl_halo].astype(np.float64))
        ez_mid_h = 0.5 * (e_prev_halo[2] + solver.Ez[sl_halo].astype(np.float64))

        # Local halo index mapping: global index g -> local index (g - (u0 - 1))
        nx_b = x1 - x0
        ny_b = y1 - y0
        nz_b = z1 - z0

        # 1) Exact 6-face outward Yee Poynting flux at t_{n+1/2}
        # +x face at i = x1 - 1 (local ix = nx_b) and -x face at i = x0 - 1 (local ix = 0)
        wy_h = self._wy_h[:, None]
        wz_h = self._wz_h[None, :]
        # Right face (+x): Ey_avg on y in [y0-1..y1-1] (local 0..ny_b), z in [z0..z1-1] (local 1..nz_b)
        ey_r = 0.5 * (ey_mid_h[nx_b, 0 : ny_b + 1, 1 : nz_b + 1] + ey_mid_h[nx_b + 1, 0 : ny_b + 1, 1 : nz_b + 1])
        ez_r = 0.5 * (ez_mid_h[nx_b, 1 : ny_b + 1, 0 : nz_b + 1] + ez_mid_h[nx_b + 1, 1 : ny_b + 1, 0 : nz_b + 1])
        hz_r = solver.Hz[x1 - 1, y0 - 1 : y1, z0:z1].astype(np.float64)
        hy_r = solver.Hy[x1 - 1, y0:y1, z0 - 1 : z1].astype(np.float64)
        fx_r = (float(np.sum(wy_h * ey_r * hz_r)) - float(np.sum(wz_h * ez_r * hy_r))) * (self.dy * self.dz)

        # Left face (-x)
        ey_l = 0.5 * (ey_mid_h[0, 0 : ny_b + 1, 1 : nz_b + 1] + ey_mid_h[1, 0 : ny_b + 1, 1 : nz_b + 1])
        ez_l = 0.5 * (ez_mid_h[0, 1 : ny_b + 1, 0 : nz_b + 1] + ez_mid_h[1, 1 : ny_b + 1, 0 : nz_b + 1])
        hz_l = solver.Hz[x0 - 1, y0 - 1 : y1, z0:z1].astype(np.float64)
        hy_l = solver.Hy[x0 - 1, y0:y1, z0 - 1 : z1].astype(np.float64)
        fx_l = (float(np.sum(wy_h * ey_l * hz_l)) - float(np.sum(wz_h * ez_l * hy_l))) * (self.dy * self.dz)

        # Top face (+y) at j = y1 - 1 (local iy = ny_b) and Bottom face (-y) at j = y0 - 1 (local iy = 0)
        wx_h_z = self._wx_h[:, None]
        ez_t = 0.5 * (ez_mid_h[1 : nx_b + 1, ny_b, 0 : nz_b + 1] + ez_mid_h[1 : nx_b + 1, ny_b + 1, 0 : nz_b + 1])
        ex_t = 0.5 * (ex_mid_h[0 : nx_b + 1, ny_b, 1 : nz_b + 1] + ex_mid_h[0 : nx_b + 1, ny_b + 1, 1 : nz_b + 1])
        hx_t = solver.Hx[x0:x1, y1 - 1, z0 - 1 : z1].astype(np.float64)
        hz_t = solver.Hz[x0 - 1 : x1, y1 - 1, z0:z1].astype(np.float64)
        fy_t = (float(np.sum(wz_h * ez_t * hx_t)) - float(np.sum(wx_h_z * ex_t * hz_t))) * (self.dx * self.dz)

        ez_b = 0.5 * (ez_mid_h[1 : nx_b + 1, 0, 0 : nz_b + 1] + ez_mid_h[1 : nx_b + 1, 1, 0 : nz_b + 1])
        ex_b = 0.5 * (ex_mid_h[0 : nx_b + 1, 0, 1 : nz_b + 1] + ex_mid_h[0 : nx_b + 1, 1, 1 : nz_b + 1])
        hx_b = solver.Hx[x0:x1, y0 - 1, z0 - 1 : z1].astype(np.float64)
        hz_b = solver.Hz[x0 - 1 : x1, y0 - 1, z0:z1].astype(np.float64)
        fy_b = (float(np.sum(wz_h * ez_b * hx_b)) - float(np.sum(wx_h_z * ex_b * hz_b))) * (self.dx * self.dz)

        # Front face (+z) at k = z1 - 1 (local iz = nz_b) and Back face (-z) at k = z0 - 1 (local iz = 0)
        wx_h_y = self._wx_h[:, None]
        wy_h_x = self._wy_h[None, :]
        ex_f = 0.5 * (ex_mid_h[0 : nx_b + 1, 1 : ny_b + 1, nz_b] + ex_mid_h[0 : nx_b + 1, 1 : ny_b + 1, nz_b + 1])
        ey_f = 0.5 * (ey_mid_h[1 : nx_b + 1, 0 : ny_b + 1, nz_b] + ey_mid_h[1 : nx_b + 1, 0 : ny_b + 1, nz_b + 1])
        hy_f = solver.Hy[x0 - 1 : x1, y0:y1, z1 - 1].astype(np.float64)
        hx_f = solver.Hx[x0:x1, y0 - 1 : y1, z1 - 1].astype(np.float64)
        fz_f = (float(np.sum(wx_h_y * ex_f * hy_f)) - float(np.sum(wy_h_x * ey_f * hx_f))) * (self.dx * self.dy)

        ex_k = 0.5 * (ex_mid_h[0 : nx_b + 1, 1 : ny_b + 1, 0] + ex_mid_h[0 : nx_b + 1, 1 : ny_b + 1, 1])
        ey_k = 0.5 * (ey_mid_h[1 : nx_b + 1, 0 : ny_b + 1, 0] + ey_mid_h[1 : nx_b + 1, 0 : ny_b + 1, 1])
        hy_k = solver.Hy[x0 - 1 : x1, y0:y1, z0 - 1].astype(np.float64)
        hx_k = solver.Hx[x0:x1, y0 - 1 : y1, z0 - 1].astype(np.float64)
        fz_k = (float(np.sum(wx_h_y * ex_k * hy_k)) - float(np.sum(wy_h_x * ey_k * hx_k))) * (self.dx * self.dy)

        self.e_out += ((fx_r - fx_l) + (fy_t - fy_b) + (fz_f - fz_k)) * dt

        # 2) Static Ohmic loss inside box
        if solver._has_sigma_e:
            ex_m = ex_mid_h[0 : nx_b + 1, 1 : ny_b + 1, 1 : nz_b + 1]
            ey_m = ey_mid_h[1 : nx_b + 1, 0 : ny_b + 1, 1 : nz_b + 1]
            ez_m = ez_mid_h[1 : nx_b + 1, 1 : ny_b + 1, 0 : nz_b + 1]
            ohm_s = 0.0
            if solver.sigma_ex is not None:
                ohm_s += float(np.sum(self._w_ex * solver.sigma_ex[self._sl_ex].astype(np.float64) * (ex_m * ex_m)))
            if solver.sigma_ey is not None:
                ohm_s += float(np.sum(self._w_ey * solver.sigma_ey[self._sl_ey].astype(np.float64) * (ey_m * ey_m)))
            if solver.sigma_ez is not None:
                ohm_s += float(np.sum(self._w_ez * solver.sigma_ez[self._sl_ez].astype(np.float64) * (ez_m * ez_m)))
            self.e_ohm += ohm_s * self.dv * dt

        # 3) Internal electric point-dipole source work E_src = -sum(w * E_mid * J_src) * dV * dt
        if sources:
            t_h = (float(step) + 0.5) * dt
            for src in sources:
                if hasattr(src, "is_magnetic") and (not src.is_magnetic) and hasattr(src, "ix"):
                    ix, iy, iz = int(src.ix), int(src.iy), int(src.iz)
                    comp = str(src.component)
                    val_j = float(src.waveform(t_h))
                    if getattr(src, "scale_by_dv", True):
                        val_j /= self.dv
                    if comp == "Ex" and (x0 - 1 <= ix < x1) and (y0 <= iy < y1) and (z0 <= iz < z1):
                        w = float(self._wx_h[ix - (x0 - 1)])
                        e_m = float(ex_mid_h[ix - (x0 - 1), iy - (y0 - 1), iz - (z0 - 1)])
                        self.e_src += -w * e_m * val_j * self.dv * dt
                    elif comp == "Ey" and (x0 <= ix < x1) and (y0 - 1 <= iy < y1) and (z0 <= iz < z1):
                        w = float(self._wy_h[iy - (y0 - 1)])
                        e_m = float(ey_mid_h[ix - (x0 - 1), iy - (y0 - 1), iz - (z0 - 1)])
                        self.e_src += -w * e_m * val_j * self.dv * dt
                    elif comp == "Ez" and (x0 <= ix < x1) and (y0 <= iy < y1) and (z0 - 1 <= iz < z1):
                        w = float(self._wz_h[iz - (z0 - 1)])
                        e_m = float(ez_mid_h[ix - (x0 - 1), iy - (y0 - 1), iz - (z0 - 1)])
                        self.e_src += -w * e_m * val_j * self.dv * dt

        # 4) Lorentz damping & exact discrete stiffness pump work inside box
        ade = solver.stiffness_ade
        if ade is not None and self._ade_ov_slices is not None and p_prev_ade is not None and jp_prev_ade is not None:
            t_n = float(step) * dt
            t_next = float(step + 1) * dt
            dc = math.cos(ade.Omega * t_next) - math.cos(ade.Omega * t_n)
            ds = math.sin(ade.Omega * t_next) - math.sin(ade.Omega * t_n)
            lor_acc = 0.0
            pump_acc = 0.0
            pump_mid_acc = 0.0
            for axis_i in range(3):
                ade_sl, _, w_arr = self._ade_ov_slices[axis_i]
                if w_arr.size == 0:
                    continue
                wp2 = ade._wp2_0[axis_i][ade_sl].astype(np.float64)
                nz = wp2 > 1e-12
                if not np.any(nz):
                    continue
                inv_wp2 = 1.0 / wp2[nz]
                w_nz = w_arr[nz]
                p0 = p_prev_ade[axis_i][ade_sl][nz].astype(np.float64)
                p1 = ade._P[axis_i][ade_sl][nz].astype(np.float64)
                jp0 = jp_prev_ade[axis_i][ade_sl][nz].astype(np.float64)
                jp1 = ade._Jp[axis_i][ade_sl][nz].astype(np.float64)
                if ade.gamma_L > 0.0:
                    jp_m = 0.5 * (jp0 + jp1)
                    lor_acc += float(np.sum(w_nz * ade.gamma_L * (jp_m * jp_m) * inv_wp2))
                if ade.pump_scale != 0.0:
                    dw = -ade.pump_scale * (
                        dc * ade._dw_cos[axis_i][ade_sl][nz].astype(np.float64)
                        + ds * ade._dw_sin[axis_i][ade_sl][nz].astype(np.float64)
                    )
                    pump_acc += 0.5 * float(np.sum(w_nz * dw * inv_wp2 * 0.5 * (p0 * p0 + p1 * p1)))
                    pm = 0.5 * (p0 + p1)
                    pump_mid_acc += 0.5 * float(np.sum(w_nz * dw * inv_wp2 * (pm * pm)))
            self.e_lor += lor_acc * self.dv * dt
            self.e_pump += pump_acc * self.dv
            self.e_pump_midpoint_quad += pump_mid_acc * self.dv

    def summary(self, solver: "FDTD3DSolver", e_in_ref: Optional[float] = None) -> Dict[str, float]:
        """Return exact float64 energy & pump-work conservation summary."""
        u_vac_mid = self.vac_energy(solver, exact_collocated=False)
        u_vac_ex = self.vac_energy(solver, exact_collocated=True)
        u_pol = self.pol_energy(solver)

        du_vac_mid = u_vac_mid - self._u_vac_init
        du_vac_ex = u_vac_ex - self._u_vac_exact_init
        du_pol = u_pol - self._u_pol_init

        e_diss = self.e_ohm + self.e_lor
        res_mid = (du_vac_mid + du_pol) + self.e_out + e_diss - self.e_src - self.e_pump
        res_ex = (du_vac_ex + du_pol) + self.e_out + e_diss - self.e_src - self.e_pump

        ref_auto = max(
            abs(self.e_src),
            abs(self.e_out),
            abs(self.e_pump),
            abs(du_vac_ex + du_pol),
            abs(e_diss),
            1e-30,
        )
        denom = max(float(e_in_ref), 1e-30) if e_in_ref is not None else ref_auto

        return {
            "Delta_U_vac": float(du_vac_mid),
            "Delta_U_vac_exact": float(du_vac_ex),
            "Delta_U_pol": float(du_pol),
            "U_pol_final": float(u_pol),
            "E_out": float(self.e_out),
            "E_ohm": float(self.e_ohm),
            "E_lor": float(self.e_lor),
            "E_diss": float(e_diss),
            "E_src": float(self.e_src),
            "E_pump": float(self.e_pump),
            "E_pump_midpoint_quad": float(self.e_pump_midpoint_quad),
            "E_in_ref": float(denom),
            "residual_mid": float(res_mid),
            "residual_exact": float(res_ex),
            "energy_balance_rel_err": float(abs(res_mid) / denom),
            "energy_balance_exact_rel_err": float(abs(res_ex) / denom),
        }


class StiffnessADE3D:
    """Bounding-box-allocated 3D vector conservative trapezoidal Hamiltonian stiffness-ADE."""

    def __init__(
        self,
        bbox: BBox3D,
        wp2_0_xyz: Tuple[np.ndarray, np.ndarray, np.ndarray],
        dwres2_cos_xyz: Tuple[np.ndarray, np.ndarray, np.ndarray],
        dwres2_sin_xyz: Tuple[np.ndarray, np.ndarray, np.ndarray],
        *,
        omega_res_sq: float,
        gamma_L: float,
        Omega: float,
        dtype: Any = np.float32,
        pump_scale: float = 1.0,
    ) -> None:
        self.bbox: BBox3D = _coerce_bbox(bbox)
        x0, x1, y0, y1, z0, z1 = self.bbox
        self.box_shape: Tuple[int, int, int] = (x1 - x0, y1 - y0, z1 - z0)
        self.slices: Tuple[slice, slice, slice] = (slice(x0, x1), slice(y0, y1), slice(z0, z1))
        self.dtype = np.dtype(dtype)
        if self.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError(f"dtype must be float32 or float64, got {dtype!r}")

        self.omega_res_sq = float(omega_res_sq)
        self.gamma_L = float(gamma_L)
        self.Omega = float(Omega)
        self.pump_scale = float(pump_scale)
        if self.omega_res_sq <= 0.0:
            raise ValueError(f"omega_res_sq must be > 0, got {omega_res_sq}")
        if self.gamma_L < 0.0:
            raise ValueError(f"gamma_L must be >= 0, got {gamma_L}")

        wp2_list = []
        dwc_list = []
        dws_list = []
        for idx, (wp, dc, ds) in enumerate(zip(wp2_0_xyz, dwres2_cos_xyz, dwres2_sin_xyz)):
            wp_a = np.asarray(wp, dtype=np.float64)
            dc_a = np.asarray(dc, dtype=np.float64)
            ds_a = np.asarray(ds, dtype=np.float64)
            for name, arr in (("wp2_0", wp_a), ("dwres2_cos", dc_a), ("dwres2_sin", ds_a)):
                if arr.shape != self.box_shape:
                    raise ValueError(f"{name}[{idx}] shape {arr.shape} != bbox shape {self.box_shape}")
                if not np.all(np.isfinite(arr)):
                    raise ValueError(f"{name}[{idx}] contains non-finite values")
            if float(np.min(wp_a)) < -1e-12:
                raise ValueError(f"wp2_0[{idx}] must be >= 0, got min={float(np.min(wp_a))}")
            wp_a = np.maximum(wp_a, 0.0)
            min_wr2 = float(np.min(self.omega_res_sq - abs(self.pump_scale) * np.hypot(dc_a, ds_a)))
            if min_wr2 <= 0.0:
                raise ValueError(
                    f"Component {idx} violates strictly positive restoring stiffness omega_res^2(t) > 0: min={min_wr2:.6g}"
                )
            wp2_list.append(wp_a.astype(self.dtype, copy=True))
            dwc_list.append(dc_a.astype(self.dtype, copy=True))
            dws_list.append(ds_a.astype(self.dtype, copy=True))

        self._wp2_0: Tuple[np.ndarray, np.ndarray, np.ndarray] = tuple(wp2_list)  # type: ignore[assignment]
        self._dw_cos: Tuple[np.ndarray, np.ndarray, np.ndarray] = tuple(dwc_list)  # type: ignore[assignment]
        self._dw_sin: Tuple[np.ndarray, np.ndarray, np.ndarray] = tuple(dws_list)  # type: ignore[assignment]

        # Bounding-box-only polarization state arrays (P_x, P_y, P_z) & (J_px, J_py, J_pz)
        self.Px = np.zeros(self.box_shape, dtype=self.dtype)
        self.Py = np.zeros(self.box_shape, dtype=self.dtype)
        self.Pz = np.zeros(self.box_shape, dtype=self.dtype)
        self.Jpx = np.zeros(self.box_shape, dtype=self.dtype)
        self.Jpy = np.zeros(self.box_shape, dtype=self.dtype)
        self.Jpz = np.zeros(self.box_shape, dtype=self.dtype)
        self._P = (self.Px, self.Py, self.Pz)
        self._Jp = (self.Jpx, self.Jpy, self.Jpz)

        # Reusable bounding-box scratch buffers (zero per-step large allocations!)
        self._buf_wmid = np.empty(self.box_shape, dtype=self.dtype)
        self._buf_inv_ap = np.empty(self.box_shape, dtype=self.dtype)
        self._buf_chi = np.empty(self.box_shape, dtype=self.dtype)
        self._buf_pfree = np.empty(self.box_shape, dtype=self.dtype)
        self._buf_tmp = np.empty(self.box_shape, dtype=self.dtype)

        self.energy_box: Optional[EnergyBox3D] = None

    def reset(self) -> None:
        """Zero all polarization state arrays inside the active bounding box."""
        for arr in (*self._P, *self._Jp):
            arr.fill(0.0)

    def attach_energy_box(self, solver: "FDTD3DSolver", box: BBox3D) -> EnergyBox3D:
        """Attach an exact float64 closed-box energy/pump-work monitor to this ADE."""
        self.energy_box = EnergyBox3D(solver, box)
        return self.energy_box

    def snapshot_e(self, solver: "FDTD3DSolver") -> Dict[str, Any]:
        """Snapshot E^n on bbox (and energy box halo if attached) before Ampère runs."""
        sl = self.slices
        out: Dict[str, Any] = {
            "e_prev_bbox": (
                solver.Ex[sl].copy(),
                solver.Ey[sl].copy(),
                solver.Ez[sl].copy(),
            ),
            "e_prev_halo": None,
        }
        if self.energy_box is not None:
            out["e_prev_halo"] = self.energy_box.snapshot_e(solver)
        return out

    def finish_step(
        self,
        solver: "FDTD3DSolver",
        snap: Dict[str, Any],
        step: int,
        sources: Sequence[Any],
    ) -> None:
        """Apply exact conservative trapezoidal stiffness-ADE update on bbox and accumulate energy."""
        dt = float(solver.dt)
        t_n = float(step) * dt
        t_next = float(step + 1) * dt
        dtype_t = self.dtype.type

        a_base = dtype_t(2.0 / (dt * dt) + self.gamma_L / dt)
        two_over_dt = dtype_t(2.0 / dt)
        half = dtype_t(0.5)
        half_dt = dtype_t(0.5 * dt)
        wr2_0 = dtype_t(self.omega_res_sq)

        # w_mid = 0.5*(w_n + w_{n+1}) = wr2_0 - c_mid * dw_cos - s_mid * dw_sin
        c_mid = dtype_t(0.5 * self.pump_scale * (math.cos(self.Omega * t_n) + math.cos(self.Omega * t_next)))
        s_mid = dtype_t(0.5 * self.pump_scale * (math.sin(self.Omega * t_n) + math.sin(self.Omega * t_next)))

        sl = self.slices
        e_prev_bbox = snap["e_prev_bbox"]
        e_fields = (solver.Ex, solver.Ey, solver.Ez)
        eps_fields = (solver.eps_x, solver.eps_y, solver.eps_z)
        sig_fields = (solver.sigma_ex, solver.sigma_ey, solver.sigma_ez) if solver._has_sigma_e else (None, None, None)

        p_prev_copy = None
        jp_prev_copy = None
        if self.energy_box is not None:
            p_prev_copy = (self.Px.copy(), self.Py.copy(), self.Pz.copy())
            jp_prev_copy = (self.Jpx.copy(), self.Jpy.copy(), self.Jpz.copy())

        w_mid = self._buf_wmid
        inv_ap = self._buf_inv_ap
        chi = self._buf_chi
        p_free = self._buf_pfree
        tmp = self._buf_tmp

        for axis_i in range(3):
            e_full = e_fields[axis_i]
            e_std = e_full[sl]
            e_prev = e_prev_bbox[axis_i]
            eps_sub = eps_fields[axis_i][sl]
            sig_sub = sig_fields[axis_i][sl] if sig_fields[axis_i] is not None else None

            p_arr = self._P[axis_i]
            jp_arr = self._Jp[axis_i]
            wp2 = self._wp2_0[axis_i]
            dwc = self._dw_cos[axis_i]
            dws = self._dw_sin[axis_i]

            # w_mid = wr2_0 - c_mid * dwc - s_mid * dws
            if self.pump_scale != 0.0:
                np.multiply(dwc, c_mid, out=w_mid)
                np.multiply(dws, s_mid, out=tmp)
                w_mid += tmp
                np.subtract(wr2_0, w_mid, out=w_mid)
            else:
                w_mid.fill(wr2_0)

            # inv_ap = 1 / (a_base + 0.5 * w_mid)
            np.multiply(w_mid, half, out=tmp)
            np.add(a_base, tmp, out=inv_ap)
            np.reciprocal(inv_ap, out=inv_ap)

            # chi = 0.5 * wp2 * inv_ap
            np.multiply(wp2, half, out=chi)
            chi *= inv_ap

            # p_free = ((a_base - 0.5*w_mid)*P + (2/dt)*Jp)*inv_ap + chi*E_prev
            np.subtract(a_base, tmp, out=p_free)
            p_free *= p_arr
            np.multiply(jp_arr, two_over_dt, out=tmp)
            p_free += tmp
            p_free *= inv_ap
            np.multiply(chi, e_prev, out=tmp)
            p_free += tmp

            # rhs_num = (eps_inf + 0.5*sigma*dt) * E_std + P - p_free
            # denom   = eps_inf + 0.5*sigma*dt + chi
            if sig_sub is not None:
                np.multiply(sig_sub, half_dt, out=tmp)
                tmp += eps_sub
                # tmp now holds (eps_inf + 0.5*sigma*dt)
                np.multiply(tmp, e_std, out=w_mid)  # reuse w_mid as rhs_num
                w_mid += p_arr
                w_mid -= p_free
                tmp += chi  # tmp now holds denom
                np.divide(w_mid, tmp, out=e_std)
            else:
                np.multiply(eps_sub, e_std, out=w_mid)
                w_mid += p_arr
                w_mid -= p_free
                np.add(eps_sub, chi, out=tmp)
                np.divide(w_mid, tmp, out=e_std)

            # p_next = p_free + chi * e_next; jp_next = (2/dt)*(p_next - p_prev) - jp_prev
            np.multiply(chi, e_std, out=tmp)
            tmp += p_free
            # tmp holds p_next; compute (p_next - p_prev) into w_mid
            np.subtract(tmp, p_arr, out=w_mid)
            w_mid *= two_over_dt
            w_mid -= jp_arr
            np.copyto(p_arr, tmp)
            np.copyto(jp_arr, w_mid)

        if self.energy_box is not None:
            self.energy_box.accumulate_step(
                solver,
                snap["e_prev_halo"],
                p_prev_copy,
                jp_prev_copy,
                step,
                sources,
            )


__all__ = [
    "BBox3D",
    "EnergyBox3D",
    "StiffnessADE3D",
]
