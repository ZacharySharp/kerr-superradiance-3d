"""Core 3D Vector Yee FDTD engine verification tests (Gates 1-6, zero external viz deps)."""

from __future__ import annotations

import numpy as np
import pytest

from src.fdtd3d import (
    DFTMonitor3D,
    FDTD3DSolver,
    GaussianPulse,
    PhasedGaussianPulse,
    PlaneWaveTFSF3D,
    PointDipole3D,
    YeeGrid3D,
    avg_x_3d_vjp,
    avg_y_3d_vjp,
    avg_z_3d_vjp,
    average_staggered_3d,
    box_flux_3d,
    dipole_power_3d,
    plane_flux_3d,
)


# ---------------------------------------------------------------------------
# Gate 1: 3D CFL Stability Guard, Staggered VJPs & Backend Hook
# ---------------------------------------------------------------------------


def test_gate1_3d_cfl_guard_and_vjp_identities():
    grid = YeeGrid3D(nx=24, ny=24, nz=24, dx=0.05, npml=6)
    dt_cfl = grid.dt_cfl(eps_min=1.0, mu_min=1.0)
    assert np.isclose(dt_cfl, 0.05 / np.sqrt(3.0), rtol=1e-12)

    with pytest.raises(ValueError, match="CFL"):
        FDTD3DSolver(grid, dt=1.01 * dt_cfl)
    with pytest.raises(ValueError, match="CFL"):
        FDTD3DSolver(grid, eps=2.25, dt=1.55 * grid.dt_cfl(eps_min=2.25))
    with pytest.raises(ImportError):
        FDTD3DSolver(grid, backend="numba")
    with pytest.raises(ImportError):
        FDTD3DSolver(grid, backend="torch")

    # Staggered averaging VJP dot-product identity <A x, y> == <x, A^T y>
    rng = np.random.default_rng(901)
    eps = 1.0 + 4.0 * rng.random(grid.shape)
    gx, gy, gz = (rng.standard_normal(grid.shape) for _ in range(3))
    ex, ey, ez = average_staggered_3d(eps)
    assert np.isclose(np.sum(ex * gx), np.sum(eps * avg_x_3d_vjp(gx)), rtol=1e-13)
    assert np.isclose(np.sum(ey * gy), np.sum(eps * avg_y_3d_vjp(gy)), rtol=1e-13)
    assert np.isclose(np.sum(ez * gz), np.sum(eps * avg_z_3d_vjp(gz)), rtol=1e-13)

    solver = FDTD3DSolver(grid, courant=0.95, dtype=np.float32)
    dip = PointDipole3D(12, 12, 12, component="Ez", waveform=GaussianPulse(2.0 * np.pi, fwidth=0.25 * 2.0 * np.pi))
    solver.run(60, sources=[dip])
    assert np.all(np.isfinite(solver.Ex)) and np.all(np.isfinite(solver.Ez))
    assert float(np.max(np.abs(solver.Ez))) > 0.0


# ---------------------------------------------------------------------------
# Gate 2: 3D Hertzian Electric Dipole Green's Function (float64 & float32)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_gate2_3d_hertzian_dipole_greens_function(dtype):
    dx = 0.06
    nx = 90  # interior half-width = 35 * 0.06 = 2.10 lambda0 (covers r in [1.0, 2.0])
    npml = 10
    grid = YeeGrid3D(nx=nx, ny=nx, nz=nx, dx=dx, npml=npml)
    omega0 = 2.0 * np.pi
    wf = GaussianPulse(omega0=omega0, fwidth=0.22 * omega0)

    ix0, iy0, iz0 = nx // 2, nx // 2, nx // 2
    dip = PointDipole3D(ix0, iy0, iz0, component="Ez", waveform=wf, scale_by_dv=True)
    mon = DFTMonitor3D(freqs=[1.0], components=("Ex", "Ey", "Ez"))

    solver = FDTD3DSolver(grid, courant=0.92, dtype=dtype)
    n_steps = int(np.ceil((wf.t0 + 4.0 * wf.tau + 3.0) / solver.dt))
    solver.run(n_steps, sources=[dip], monitors=[mon])

    fields = mon.get_fields(freq=1.0)
    i0 = complex(dip.source_spectrum(freqs=[1.0], dt=solver.dt, n_steps=n_steps)[0])
    k0 = omega0

    xs_0 = float(grid.x_int[ix0])
    ys_0 = float(grid.y_int[iy0])
    zs_0 = float(grid.z_half[iz0])

    def _analytical_e(x_c: np.ndarray, y_c: np.ndarray, z_c: np.ndarray, comp_idx: int) -> np.ndarray:
        dx_r = x_c - xs_0
        dy_r = y_c - ys_0
        dz_r = z_c - zs_0
        r = np.sqrt(dx_r**2 + dy_r**2 + dz_r**2)
        kr = np.maximum(k0 * r, 1e-12)
        inv_kr = 1.0 / kr
        inv_kr2 = inv_kr**2
        pref = (-1j * omega0 * i0) * np.exp(-1j * kr) / (4.0 * np.pi * np.maximum(r, 1e-12))
        term_par = 1.0 - 1j * inv_kr - inv_kr2
        term_rad = -1.0 + 3.0j * inv_kr + 3.0 * inv_kr2
        cos_theta = dz_r / np.maximum(r, 1e-12)
        if comp_idx == 2:  # Ez
            return pref * (term_par + term_rad * (cos_theta**2))
        if comp_idx == 0:  # Ex
            return pref * (term_rad * cos_theta * (dx_r / np.maximum(r, 1e-12)))
        return pref * (term_rad * cos_theta * (dy_r / np.maximum(r, 1e-12)))

    xg_ez, yg_ez = np.meshgrid(grid.x_int, grid.y_int, indexing="ij")
    r_eq = np.hypot(xg_ez - xs_0, yg_ez - ys_0)
    mask_eq = (r_eq >= 1.0) & (r_eq <= 1.85)
    ez_num_eq = fields["Ez"][:, :, iz0][mask_eq]
    ez_ana_eq = _analytical_e(xg_ez[mask_eq], yg_ez[mask_eq], np.full(np.sum(mask_eq), zs_0), 2)
    rel_ez_eq = float(np.linalg.norm(ez_num_eq - ez_ana_eq) / np.linalg.norm(ez_ana_eq))
    assert rel_ez_eq < 0.05, f"dtype={dtype} equatorial Ez rel_L2={rel_ez_eq:.4%}"

    k_off = iz0 + 10
    xg_ex, yg_ex = np.meshgrid(grid.x_half, grid.y_int, indexing="ij")
    r_ex = np.sqrt((xg_ex - xs_0) ** 2 + (yg_ex - ys_0) ** 2 + (float(grid.z_int[k_off]) - zs_0) ** 2)
    mask_ex = (r_ex >= 1.0) & (r_ex <= 1.85) & (np.abs(xg_ex - xs_0) > 0.20)
    ex_num = fields["Ex"][:, :, k_off][mask_ex]
    ex_ana = _analytical_e(xg_ex[mask_ex], yg_ex[mask_ex], np.full(np.sum(mask_ex), float(grid.z_int[k_off])), 0)
    rel_ex = float(np.linalg.norm(ex_num - ex_ana) / np.linalg.norm(ex_ana))
    assert rel_ex < 0.05, f"dtype={dtype} off-axis Ex rel_L2={rel_ex:.4%}"

    xg_ey, yg_ey = np.meshgrid(grid.x_int, grid.y_half, indexing="ij")
    r_ey = np.sqrt((xg_ey - xs_0) ** 2 + (yg_ey - ys_0) ** 2 + (float(grid.z_int[k_off]) - zs_0) ** 2)
    mask_ey = (r_ey >= 1.0) & (r_ey <= 1.85) & (np.abs(yg_ey - ys_0) > 0.20)
    ey_num = fields["Ey"][:, :, k_off][mask_ey]
    ey_ana = _analytical_e(xg_ey[mask_ey], yg_ey[mask_ey], np.full(np.sum(mask_ey), float(grid.z_int[k_off])), 1)
    rel_ey = float(np.linalg.norm(ey_num - ey_ana) / np.linalg.norm(ey_ana))
    assert rel_ey < 0.05, f"dtype={dtype} off-axis Ey rel_L2={rel_ey:.4%}"


# ---------------------------------------------------------------------------
# Gate 3: 3D CPML Absorption < -40 dB Across All 6 Faces
# ---------------------------------------------------------------------------


def test_gate3_3d_cpml_absorption_below_minus_40db():
    dx = 0.05
    npml = 10
    n_test = 44
    pad = 22
    n_ref = n_test + 2 * pad

    g_test = YeeGrid3D(nx=n_test, ny=n_test, nz=n_test, dx=dx, npml=npml)
    g_ref = YeeGrid3D(nx=n_ref, ny=n_ref, nz=n_ref, dx=dx, npml=npml)

    omega0 = 2.0 * np.pi
    wf = GaussianPulse(omega0=omega0, fwidth=0.25 * omega0)

    c_t = n_test // 2
    c_r = c_t + pad
    dip_t = PointDipole3D(c_t, c_t, c_t, component="Ez", waveform=wf)
    dip_r = PointDipole3D(c_r, c_r, c_r, component="Ez", waveform=wf)

    mon_t = DFTMonitor3D(freqs=[1.0], components=("Ex", "Ey", "Ez"))
    mon_r = DFTMonitor3D(
        freqs=[1.0],
        region=(pad, pad + n_test, pad, pad + n_test, pad, pad + n_test),
        components=("Ex", "Ey", "Ez"),
    )

    s_test = FDTD3DSolver(g_test, courant=0.92, dtype=np.float64)
    s_ref = FDTD3DSolver(g_ref, courant=0.92, dtype=np.float64)
    n_steps = 450

    s_test.run(n_steps, sources=[dip_t], monitors=[mon_t])
    s_ref.run(n_steps, sources=[dip_r], monitors=[mon_r])

    f_t = mon_t.get_fields(freq=1.0)
    f_r = mon_r.get_fields(freq=1.0)

    probe_faces = (
        (slice(npml + 1, npml + 2), slice(npml + 2, n_test - npml - 2), slice(npml + 2, n_test - npml - 2)),
        (slice(n_test - npml - 2, n_test - npml - 1), slice(npml + 2, n_test - npml - 2), slice(npml + 2, n_test - npml - 2)),
        (slice(npml + 2, n_test - npml - 2), slice(npml + 1, npml + 2), slice(npml + 2, n_test - npml - 2)),
        (slice(npml + 2, n_test - npml - 2), slice(n_test - npml - 2, n_test - npml - 1), slice(npml + 2, n_test - npml - 2)),
        (slice(npml + 2, n_test - npml - 2), slice(npml + 2, n_test - npml - 2), slice(npml + 1, npml + 2)),
        (slice(npml + 2, n_test - npml - 2), slice(npml + 2, n_test - npml - 2), slice(n_test - npml - 2, n_test - npml - 1)),
    )
    for idx_f, sl in enumerate(probe_faces):
        diff2 = sum(float(np.sum(np.abs(f_t[c][sl] - f_r[c][sl]) ** 2)) for c in ("Ex", "Ey", "Ez"))
        ref2 = sum(float(np.sum(np.abs(f_r[c][sl]) ** 2)) for c in ("Ex", "Ey", "Ez"))
        r_sq = diff2 / ref2
        r_db = 10.0 * np.log10(max(r_sq, 1e-30))
        assert r_sq < 1e-4, f"Face {idx_f} CPML reflection {r_db:.2f} dB >= -40 dB"


# ---------------------------------------------------------------------------
# Gate 4: 3D PlaneWaveTFSF3D (Ex/Ey) & Stratified Glass-Air Fresnel Check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pol", ["Ex", "Ey"])
def test_gate4_tfsf_and_stratified_glass_air_fresnel(pol: str):
    dx = 0.04
    npml = 8
    nx, ny, nz = 30, 30, 66
    grid = YeeGrid3D(nx=nx, ny=ny, nz=nz, dx=dx, npml=npml)
    omega0 = 2.0 * np.pi
    wf = GaussianPulse(omega0=omega0, fwidth=0.22 * omega0)
    tfsf_bounds = (11, 19, 11, 19, 16, 52)
    x0, x1, y0, y1, z0, z1 = tfsf_bounds

    src_vac = PlaneWaveTFSF3D(tfsf_bounds, wf, axis="z", direction=1, pol=pol, eps_bg=1.0)
    s_vac = FDTD3DSolver(grid, eps=1.0, courant=0.90, dtype=np.float64)
    n_steps = int(np.ceil((wf.t0 + 4.0 * wf.tau + 5.0) / s_vac.dt))
    s_vac.run(n_steps, sources=[src_vac])

    sf_mask = np.zeros(grid.shape, dtype=bool)
    sf_mask[npml : nx - npml, npml : ny - npml, npml : nz - npml] = True
    sf_mask[x0 - 1 : x1 + 1, y0 - 1 : y1 + 1, z0 - 1 : z1 + 1] = False
    max_leak_vac = max(
        float(np.max(np.abs(s_vac.Ex[sf_mask]))),
        float(np.max(np.abs(s_vac.Ey[sf_mask]))),
        float(np.max(np.abs(s_vac.Ez[sf_mask]))),
    )
    assert max_leak_vac < 1e-12, f"Vacuum TFSF ({pol}) SF leakage={max_leak_vac:.3e}"

    eps1 = 2.1025
    z_split = 34
    eps_profile = np.ones(nz, dtype=np.float64)
    eps_profile[:z_split] = eps1
    eps_3d = np.broadcast_to(eps_profile[None, None, :], grid.shape).copy()

    src_strat = PlaneWaveTFSF3D(tfsf_bounds, wf, axis="z", direction=1, pol=pol, eps_profile=eps_profile)
    mon_strat = DFTMonitor3D(freqs=[1.0])
    s_strat = FDTD3DSolver(grid, eps=eps_3d, courant=0.90, dtype=np.float64)
    n_steps_st = int(np.ceil((wf.t0 + 4.0 * wf.tau + 7.0) / s_strat.dt))
    s_strat.run(n_steps_st, sources=[src_strat], monitors=[mon_strat])

    max_leak_strat = max(
        float(np.max(np.abs(s_strat.Ex[sf_mask]))),
        float(np.max(np.abs(s_strat.Ey[sf_mask]))),
        float(np.max(np.abs(s_strat.Ez[sf_mask]))),
    )
    assert max_leak_strat < 1e-12, f"Stratified TFSF ({pol}) SF leakage={max_leak_strat:.3e}"

    src_glass = PlaneWaveTFSF3D(tfsf_bounds, wf, axis="z", direction=1, pol=pol, eps_bg=eps1)
    mon_glass = DFTMonitor3D(freqs=[1.0])
    s_glass = FDTD3DSolver(grid, eps=eps1, courant=0.90, dtype=np.float64)
    s_glass.run(n_steps_st, sources=[src_glass], monitors=[mon_glass])

    e_st, h_st = mon_strat.get_e_h(freq=1.0)
    e_gl, h_gl = mon_glass.get_e_h(freq=1.0)

    p_inc = plane_flux_3d(e_gl, h_gl, "z", 44, dx, dx, dx, x_slice=(x0 + 1, x1 - 1), y_slice=(y0 + 1, y1 - 1))
    p_trn = plane_flux_3d(e_st, h_st, "z", 44, dx, dx, dx, x_slice=(x0 + 1, x1 - 1), y_slice=(y0 + 1, y1 - 1))
    e_ref = {c: e_st[c] - e_gl[c] for c in ("Ex", "Ey", "Ez")}
    h_ref = {c: h_st[c] - h_gl[c] for c in ("Hx", "Hy", "Hz")}
    p_ref = -plane_flux_3d(e_ref, h_ref, "z", 22, dx, dx, dx, x_slice=(x0 + 1, x1 - 1), y_slice=(y0 + 1, y1 - 1))

    t_meas = p_trn / p_inc
    r_meas = p_ref / p_inc
    n1 = np.sqrt(eps1)
    r_exact = float(((n1 - 1.0) / (n1 + 1.0)) ** 2)
    t_exact = 1.0 - r_exact
    assert abs(t_meas - t_exact) < 0.015, f"Fresnel T ({pol}): meas={t_meas:.5f} vs exact={t_exact:.5f}"
    assert abs(r_meas - r_exact) < 0.015, f"Fresnel R ({pol}): meas={r_meas:.5f} vs exact={r_exact:.5f}"


# ---------------------------------------------------------------------------
# Gate 5 & Gate 6: 3D Yee-Face Energy Conservation & Vector Lorentz Reciprocity
# ---------------------------------------------------------------------------


def test_gate5_3d_yee_box_energy_conservation():
    dx = 0.05
    grid = YeeGrid3D(nx=36, ny=36, nz=36, dx=dx, npml=8)
    eps = np.ones(grid.shape, dtype=np.float64)
    eps[13:18, 19:24, 14:21] = 3.5

    omega0 = 2.0 * np.pi
    wf = PhasedGaussianPulse(omega0=omega0, fwidth=0.22 * omega0, phase=0.35)
    dip = PointDipole3D(18, 17, 18, component="Ez", waveform=wf, scale_by_dv=True)
    mon = DFTMonitor3D(freqs=[1.0])

    solver = FDTD3DSolver(grid, eps=eps, courant=0.92, dtype=np.float64)
    n_steps = int(np.ceil((wf.t0 + 4.5 * wf.tau + 5.0) / solver.dt))
    solver.run(n_steps, sources=[dip], monitors=[mon])

    e_dft, h_dft = mon.get_e_h(freq=1.0)
    j_dft = dip.j_dft_dict(grid.shape, freq=1.0, dt=solver.dt, n_steps=n_steps, dv=grid.dv)
    p_in = dipole_power_3d(e_dft, j_dft, dx, dx, dx)
    p_out = box_flux_3d(e_dft, h_dft, 10, 26, 10, 26, 10, 26, dx, dx, dx)
    ratio = p_out / p_in
    assert 0.98 <= ratio <= 1.02, f"3D energy balance violated: P_out/P_in = {ratio:.6f}"


def test_gate6_3d_vector_lorentz_reciprocity():
    dx = 0.05
    grid = YeeGrid3D(nx=34, ny=34, nz=34, dx=dx, npml=8)
    eps = np.ones(grid.shape, dtype=np.float64)
    eps[13:20, 15:23, 12:20] = 4.0

    omega0 = 2.0 * np.pi
    wf = GaussianPulse(omega0=omega0, fwidth=0.22 * omega0)
    r1 = (11, 14, 16)
    r2 = (22, 20, 18)

    dip1 = PointDipole3D(*r1, component="Ex", waveform=wf, scale_by_dv=True)
    mon1 = DFTMonitor3D(freqs=[1.0], components=("Ex", "Ey", "Ez"))
    s1 = FDTD3DSolver(grid, eps=eps, courant=0.92, dtype=np.float64)
    n_steps = int(np.ceil((wf.t0 + 4.5 * wf.tau + 5.0) / s1.dt))
    s1.run(n_steps, sources=[dip1], monitors=[mon1])
    ey_at_r2 = complex(mon1.get_fields(freq=1.0)["Ey"][r2])

    dip2 = PointDipole3D(*r2, component="Ey", waveform=wf, scale_by_dv=True)
    mon2 = DFTMonitor3D(freqs=[1.0], components=("Ex", "Ey", "Ez"))
    s2 = FDTD3DSolver(grid, eps=eps, courant=0.92, dtype=np.float64)
    s2.run(n_steps, sources=[dip2], monitors=[mon2])
    ex_at_r1 = complex(mon2.get_fields(freq=1.0)["Ex"][r1])

    rel_rec = abs(ey_at_r2 - ex_at_r1) / max(abs(ey_at_r2), 1e-30)
    assert abs(ey_at_r2) > 1e-6
    assert rel_rec < 1e-4, f"3D vector reciprocity rel_err={rel_rec:.3e}"
