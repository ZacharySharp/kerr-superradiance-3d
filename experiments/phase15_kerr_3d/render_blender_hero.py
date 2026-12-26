"""Headless Blender 5.3 Cycles Hero Render Pipeline for the Phase 15 3D Kerr Ergosphere.

Usage (directly via Blender 5.3+):
    blender --background --python experiments/phase15_kerr_3d/render_blender_hero.py

Usage (via Python — automatically locates Blender via BLENDER_EXE / PATH):
    python experiments/phase15_kerr_3d/render_blender_hero.py

Optional arguments (pass after `--` when invoking Blender directly):
    --width 1920 --height 1080 --samples 192 --device AUTO|HIP|CPU
    --cutaway-deg 95.0 --dry-run-synthetic
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
PHASE15_DIR = ROOT_DIR / "experiments" / "phase15_kerr_3d"
RELEASE_ASSETS_DIR = ROOT_DIR / "release_assets"
DEFAULT_OPT_NPZ = PHASE15_DIR / "kerr_3d_ergosphere_opt.npz"
DEFAULT_HERO_NPZ = PHASE15_DIR / "hero_rebound_snapshot_3d.npz"
FALLBACK_HERO_NPZ = RELEASE_ASSETS_DIR / "hero_rebound_snapshot_3d.npz"
DEFAULT_BLEND_OUT = PHASE15_DIR / "kerr_3d_hero.blend"
DEFAULT_PNG_OUT = PHASE15_DIR / "kerr_3d_cycles_hero.png"


def _find_blender_executable() -> str | None:
    """Locate Blender 5.3+ (or newest installed Blender) portably across OSes."""
    env_bin = os.environ.get("BLENDER_EXE")
    if env_bin and os.path.isfile(env_bin):
        return env_bin

    candidates: list[str] = []
    which_bin = shutil.which("blender")
    if which_bin:
        candidates.append(which_bin)

    # Check sibling of current Python's base_prefix (Blender ships bundled Python)
    exe_names = ("blender.exe", "blender")
    for base in (Path(sys.base_prefix), Path(sys.executable).resolve().parent):
        for anc in [base, *base.parents[:4]]:
            for exe_name in exe_names:
                cand = anc / exe_name
                if cand.is_file():
                    candidates.append(str(cand))

    # Dynamic platform-standard install directories (no hardcoded drive/user paths)
    for env_key in ("PROGRAMFILES", "PROGRAMFILES(X86)"):
        pf = os.environ.get(env_key)
        if pf:
            bf_dir = Path(pf) / "Blender Foundation"
            if bf_dir.is_dir():
                for match in sorted(bf_dir.glob("Blender */blender.exe"), reverse=True):
                    candidates.append(str(match))

    mac_app = Path("/Applications/Blender.app/Contents/MacOS/Blender")
    if mac_app.is_file():
        candidates.append(str(mac_app))

    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None


def _relaunch_inside_blender() -> int:
    blender_exe = _find_blender_executable()
    if not blender_exe:
        raise FileNotFoundError(
            "Could not locate Blender executable. Set BLENDER_EXE, add blender to PATH, or invoke via:\n"
            "  blender --background --python experiments/phase15_kerr_3d/render_blender_hero.py"
        )
    cmd = [
        blender_exe,
        "--background",
        "--python",
        str(Path(__file__).resolve()),
        "--",
        *sys.argv[1:],
    ]
    print(f"[render_blender_hero] Relaunching via Blender: {blender_exe}", flush=True)
    return subprocess.call(cmd)


try:
    import bpy  # type: ignore
    import bmesh  # type: ignore
    from mathutils import Euler, Matrix, Vector  # type: ignore

    IN_BLENDER = True
except ImportError:
    IN_BLENDER = False


if not IN_BLENDER:
    if __name__ == "__main__":
        sys.exit(_relaunch_inside_blender())


import numpy as np  # noqa: E402

try:
    import openvdb  # type: ignore

    HAS_OPENVDB = True
except ImportError:
    HAS_OPENVDB = False


# ---------------------------------------------------------------------------
# Argument Parsing & Data Loading
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []

    p = argparse.ArgumentParser(description="Blender 5.3 Cycles Hero Render for Phase 15 3D Kerr Ergosphere")
    p.add_argument("--opt-npz", type=str, default=str(DEFAULT_OPT_NPZ))
    p.add_argument("--hero-npz", type=str, default=str(DEFAULT_HERO_NPZ))
    p.add_argument("--blend-out", type=str, default=str(DEFAULT_BLEND_OUT))
    p.add_argument("--png-out", type=str, default=str(DEFAULT_PNG_OUT))
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--device", type=str, default="AUTO", choices=["AUTO", "HIP", "CPU"])
    p.add_argument("--cutaway-deg", type=float, default=95.0)
    p.add_argument("--exposure", type=float, default=0.15)
    p.add_argument("--dry-run-synthetic", action="store_true")
    p.add_argument("--skip-blend-save", action="store_true")
    return p.parse_args(argv)


def _normalize_r_edges(raw_edges: np.ndarray) -> np.ndarray:
    """Return length-7 array [0.0, r1, r2, r3, r4, r5, r6] from length-6 or length-7 input."""
    arr = np.asarray(raw_edges, dtype=np.float64).ravel()
    if arr.size == 7:
        return arr
    if arr.size == 6:
        return np.concatenate([[0.0], arr])
    raise ValueError(f"Expected 6 or 7 radial shell edges, got shape {raw_edges.shape}")


def _build_synthetic_snapshot(design: dict) -> dict:
    """Generate a physically realistic synthetic m=+1 chiral vortex + l=2,m=-1 quadrupole field for dry runs."""
    n = 96
    b = 2.30
    bounds = np.array([-b, b, -b, b, -b, b], dtype=np.float64)
    lin = np.linspace(-b, b, n, dtype=np.float32)
    X, Y, Z = np.meshgrid(lin, lin, lin, indexing="ij")
    R_sph = np.sqrt(X * X + Y * Y + Z * Z) + 1e-6
    rho = np.sqrt(X * X + Y * Y) + 1e-6
    phi = np.arctan2(Y, X)
    cos_th = Z / R_sph
    sin_th = rho / R_sph

    R_outer = float(design["r_edges"][-1])
    k0 = 2.0 * math.pi
    t_cycles = 72.7

    # Outgoing m=+1 chiral spiral rebound shell centered near r ~ 1.45*R_outer
    env_rebound = np.exp(-0.5 * ((R_sph - 1.38 * R_outer) / (0.48 * R_outer)) ** 2)
    env_core = 0.65 * np.exp(-0.5 * ((R_sph - 0.58 * R_outer) / (0.26 * R_outer)) ** 2)
    env_outer = np.exp(-0.5 * ((R_sph - 1.75 * R_outer) / (0.55 * R_outer)) ** 2)

    # Spiral wave cos(k*r - m*phi) with dipole polar profile
    spiral_phase = k0 * R_sph - 1.0 * phi - 0.75
    E_te = (
        (1.0 * env_rebound + 0.7 * env_core)
        * (0.35 + 0.65 * sin_th ** 2)
        * np.cos(spiral_phase)
    ).astype(np.float32)

    # Cross-polarized (l=2, m=-1, TM) electric quadrupole lobes peaking at theta = 45°, 135°
    quad_phase = k0 * 0.85 * R_sph + 1.0 * phi + 0.4
    E_tm = (
        0.58
        * (env_rebound + 0.6 * env_outer)
        * (2.0 * sin_th * cos_th)
        * np.cos(quad_phase)
    ).astype(np.float32)

    E_mag = np.sqrt(E_te * E_te + E_tm * E_tm + (0.28 * env_core * sin_th) ** 2).astype(np.float32)

    return {
        "E_mag": E_mag,
        "E_te": E_te,
        "E_tm": E_tm,
        "bounds_lam0": bounds,
        "t_cycles": t_cycles,
        "is_synthetic": True,
    }


def load_scene_data(args: argparse.Namespace) -> tuple[dict, dict]:
    """Load exact 6-shell ergosphere geometry and 3D FDTD rebound snapshot."""
    opt_path = Path(args.opt_npz)
    hero_path = Path(args.hero_npz)

    if not opt_path.is_file():
        raise FileNotFoundError(f"Missing ergosphere design file: {opt_path}")

    opt = np.load(opt_path, allow_pickle=True)
    r_edges_7 = _normalize_r_edges(opt["r_edges"])
    design = {
        "r_edges": r_edges_7,
        "R_over_lam0": float(r_edges_7[-1]),
        "eps0_layers": np.asarray(opt["eps0_layers"], dtype=np.float64).ravel(),
        "tan_delta_layers": np.asarray(opt["tan_delta_layers"], dtype=np.float64).ravel(),
        "dwres2_over_wres02_layers": np.asarray(opt["dwres2_over_wres02_layers"], dtype=np.float64).ravel(),
        "Omega_over_omega0": float(opt["Omega_over_omega0"]),
        "p": int(opt["p"]),
        "polar_profile": str(opt["polar_profile"].item() if np.ndim(opt["polar_profile"]) == 0 else opt["polar_profile"]),
    }

    if args.dry_run_synthetic:
        print("[render_blender_hero] Using synthetic 3D vortex field (--dry-run-synthetic).", flush=True)
        wave = _build_synthetic_snapshot(design)
        return design, wave

    if not hero_path.is_file() and hero_path.resolve() == DEFAULT_HERO_NPZ.resolve() and FALLBACK_HERO_NPZ.is_file():
        hero_path = FALLBACK_HERO_NPZ

    if not hero_path.is_file():
        raise FileNotFoundError(
            f"Missing hero rebound snapshot: {hero_path} (also checked {FALLBACK_HERO_NPZ}). "
            "Download hero_rebound_snapshot_3d.npz from the GitHub Release v1.0.0 assets "
            "(into experiments/phase15_kerr_3d/ or release_assets/), "
            "or pass --dry-run-synthetic for geometry/shader testing."
        )

    hero = np.load(hero_path, allow_pickle=True)
    # Cross-check & sync design metadata from hero snapshot if present
    if "r_edges" in hero:
        design["r_edges"] = _normalize_r_edges(hero["r_edges"])
        design["R_over_lam0"] = float(design["r_edges"][-1])
    for key in ("eps0_layers", "tan_delta_layers", "dwres2_over_wres02_layers"):
        if key in hero:
            design[key] = np.asarray(hero[key], dtype=np.float64).ravel()
    if "Omega_over_omega0" in hero:
        design["Omega_over_omega0"] = float(hero["Omega_over_omega0"])
    if "p" in hero:
        design["p"] = int(hero["p"])
    if "polar_profile" in hero:
        pp = hero["polar_profile"]
        design["polar_profile"] = str(pp.item() if np.ndim(pp) == 0 else pp)

    wave = {
        "E_mag": np.asarray(hero["E_mag"], dtype=np.float32),
        "E_te": np.asarray(hero["E_te"], dtype=np.float32),
        "E_tm": np.asarray(hero["E_tm"], dtype=np.float32),
        "bounds_lam0": np.asarray(hero["bounds_lam0"], dtype=np.float64).ravel(),
        "t_cycles": float(hero["t_cycles"]),
        "is_synthetic": False,
    }
    print(
        f"[render_blender_hero] Loaded real hero snapshot: shape={wave['E_mag'].shape}, "
        f"bounds={np.round(wave['bounds_lam0'], 3).tolist()}, t_cycles={wave['t_cycles']:.3f}",
        flush=True,
    )
    return design, wave


# ---------------------------------------------------------------------------
# Watertight 6-Shell Cutaway Geometry (Pure bmesh, Exact 2-Manifold)
# ---------------------------------------------------------------------------


def _build_cutaway_solid_core_mesh(
    name: str,
    r_out: float,
    phi_start: float,
    phi_end: float,
    n_theta: int = 56,
    n_phi: int = 112,
    bevel_offset: float = 0.0032,
) -> bpy.types.Mesh:
    """Build a strictly watertight solid spherical core [0, r_out] spanning phi in [phi_start, phi_end]."""
    bm = bmesh.new()

    thetas = np.linspace(0.0, math.pi, n_theta + 1)
    phis = np.linspace(phi_start, phi_end, n_phi + 1)

    # North & south pole vertices on surface (also endpoints of z-axis spine)
    v_north = bm.verts.new((0.0, 0.0, r_out))
    v_south = bm.verts.new((0.0, 0.0, -r_out))

    # Interior z-axis spine vertices matching each interior latitude ring
    spine = [v_north]
    for it in range(1, n_theta):
        z = r_out * math.cos(float(thetas[it]))
        spine.append(bm.verts.new((0.0, 0.0, z)))
    spine.append(v_south)

    # Outer spherical rings (it = 1 .. n_theta - 1)
    rings: list[list[bmesh.types.BMVert]] = []
    for it in range(1, n_theta):
        st = math.sin(float(thetas[it]))
        ct = math.cos(float(thetas[it]))
        row = []
        for ip in range(n_phi + 1):
            ph = float(phis[ip])
            row.append(bm.verts.new((r_out * st * math.cos(ph), r_out * st * math.sin(ph), r_out * ct)))
        rings.append(row)

    # Outer spherical surface (material_index = 0, smooth = True)
    # North cap fan
    for ip in range(n_phi):
        f = bm.faces.new((v_north, rings[0][ip], rings[0][ip + 1]))
        f.material_index = 0
        f.smooth = True

    # Mid quads
    for it in range(len(rings) - 1):
        r0 = rings[it]
        r1 = rings[it + 1]
        for ip in range(n_phi):
            f = bm.faces.new((r0[ip], r1[ip], r1[ip + 1], r0[ip + 1]))
            f.material_index = 0
            f.smooth = True

    # South cap fan
    for ip in range(n_phi):
        f = bm.faces.new((rings[-1][ip], v_south, rings[-1][ip + 1]))
        f.material_index = 0
        f.smooth = True

    # Cutaway wall 1 at phi = phi_start (ip = 0), material_index = 1, flat
    f_n0 = bm.faces.new((v_north, spine[1], rings[0][0]))
    f_n0.material_index = 1
    f_n0.smooth = False
    for it in range(len(rings) - 1):
        f = bm.faces.new((spine[it + 1], spine[it + 2], rings[it + 1][0], rings[it][0]))
        f.material_index = 1
        f.smooth = False
    f_s0 = bm.faces.new((spine[-2], v_south, rings[-1][0]))
    f_s0.material_index = 1
    f_s0.smooth = False

    # Cutaway wall 2 at phi = phi_end (ip = n_phi), material_index = 1, flat
    f_n1 = bm.faces.new((v_north, rings[0][-1], spine[1]))
    f_n1.material_index = 1
    f_n1.smooth = False
    for it in range(len(rings) - 1):
        f = bm.faces.new((rings[it][-1], rings[it + 1][-1], spine[it + 2], spine[it + 1]))
        f.material_index = 1
        f.smooth = False
    f_s1 = bm.faces.new((rings[-1][-1], v_south, spine[-2]))
    f_s1.material_index = 1
    f_s1.smooth = False

    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))

    # Verify strict 2-manifold watertightness BEFORE bevel
    bm.edges.ensure_lookup_table()
    bad_edges = [e for e in bm.edges if len(e.link_faces) != 2]
    if bad_edges:
        raise RuntimeError(f"Core mesh '{name}' is not watertight: {len(bad_edges)} non-manifold edges")

    # Mark & gently bevel cutaway boundary edges (excluding poles to keep pole topology clean)
    cut_edges = [
        e
        for e in bm.edges
        if len(e.link_faces) == 2
        and e.link_faces[0].material_index != e.link_faces[1].material_index
        and v_north not in e.verts
        and v_south not in e.verts
    ]
    if cut_edges and bevel_offset > 0.0:
        res = bmesh.ops.bevel(
            bm,
            geom=cut_edges,
            offset=min(bevel_offset, 0.12 * r_out),
            offset_type="OFFSET",
            segments=2,
            profile=0.5,
            affect="EDGES",
            clamp_overlap=True,
        )
        for bf in res.get("faces", []):
            bf.material_index = 1
            bf.smooth = True

    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bad_after = [e for e in bm.edges if len(e.link_faces) != 2]
    if bad_after:
        raise RuntimeError(f"Core mesh '{name}' non-manifold after bevel: {len(bad_after)}")

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    return mesh


def _build_cutaway_hollow_shell_mesh(
    name: str,
    r_in: float,
    r_out: float,
    phi_start: float,
    phi_end: float,
    n_theta: int = 64,
    n_phi: int = 128,
    bevel_offset: float = 0.0036,
) -> bpy.types.Mesh:
    """Build a strictly watertight hollow spherical shell [r_in, r_out] spanning phi in [phi_start, phi_end]."""
    bm = bmesh.new()

    thetas = np.linspace(0.0, math.pi, n_theta + 1)
    phis = np.linspace(phi_start, phi_end, n_phi + 1)

    v_n_out = bm.verts.new((0.0, 0.0, r_out))
    v_s_out = bm.verts.new((0.0, 0.0, -r_out))
    v_n_in = bm.verts.new((0.0, 0.0, r_in))
    v_s_in = bm.verts.new((0.0, 0.0, -r_in))

    out_rings: list[list[bmesh.types.BMVert]] = []
    in_rings: list[list[bmesh.types.BMVert]] = []
    for it in range(1, n_theta):
        st = math.sin(float(thetas[it]))
        ct = math.cos(float(thetas[it]))
        o_row = []
        i_row = []
        for ip in range(n_phi + 1):
            ph = float(phis[ip])
            cp = math.cos(ph)
            sp = math.sin(ph)
            o_row.append(bm.verts.new((r_out * st * cp, r_out * st * sp, r_out * ct)))
            i_row.append(bm.verts.new((r_in * st * cp, r_in * st * sp, r_in * ct)))
        out_rings.append(o_row)
        in_rings.append(i_row)

    # 1. Outer spherical surface (outward normals, material 0, smooth)
    for ip in range(n_phi):
        f = bm.faces.new((v_n_out, out_rings[0][ip], out_rings[0][ip + 1]))
        f.material_index = 0
        f.smooth = True
    for it in range(len(out_rings) - 1):
        r0, r1 = out_rings[it], out_rings[it + 1]
        for ip in range(n_phi):
            f = bm.faces.new((r0[ip], r1[ip], r1[ip + 1], r0[ip + 1]))
            f.material_index = 0
            f.smooth = True
    for ip in range(n_phi):
        f = bm.faces.new((out_rings[-1][ip], v_s_out, out_rings[-1][ip + 1]))
        f.material_index = 0
        f.smooth = True

    # 2. Inner spherical surface (inward normals, material 0, smooth)
    for ip in range(n_phi):
        f = bm.faces.new((v_n_in, in_rings[0][ip + 1], in_rings[0][ip]))
        f.material_index = 0
        f.smooth = True
    for it in range(len(in_rings) - 1):
        r0, r1 = in_rings[it], in_rings[it + 1]
        for ip in range(n_phi):
            f = bm.faces.new((r0[ip + 1], r1[ip + 1], r1[ip], r0[ip]))
            f.material_index = 0
            f.smooth = True
    for ip in range(n_phi):
        f = bm.faces.new((in_rings[-1][ip + 1], v_s_in, in_rings[-1][ip]))
        f.material_index = 0
        f.smooth = True

    # 3. Cutaway meridional wall at phi = phi_start (ip = 0, material 1, flat)
    f = bm.faces.new((v_n_out, v_n_in, in_rings[0][0], out_rings[0][0]))
    f.material_index = 1
    f.smooth = False
    for it in range(len(out_rings) - 1):
        f = bm.faces.new((out_rings[it][0], in_rings[it][0], in_rings[it + 1][0], out_rings[it + 1][0]))
        f.material_index = 1
        f.smooth = False
    f = bm.faces.new((out_rings[-1][0], in_rings[-1][0], v_s_in, v_s_out))
    f.material_index = 1
    f.smooth = False

    # 4. Cutaway meridional wall at phi = phi_end (ip = n_phi, material 1, flat)
    f = bm.faces.new((v_n_out, out_rings[0][-1], in_rings[0][-1], v_n_in))
    f.material_index = 1
    f.smooth = False
    for it in range(len(out_rings) - 1):
        f = bm.faces.new((out_rings[it][-1], out_rings[it + 1][-1], in_rings[it + 1][-1], in_rings[it][-1]))
        f.material_index = 1
        f.smooth = False
    f = bm.faces.new((out_rings[-1][-1], v_s_out, v_s_in, in_rings[-1][-1]))
    f.material_index = 1
    f.smooth = False

    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))

    bm.edges.ensure_lookup_table()
    bad_edges = [e for e in bm.edges if len(e.link_faces) != 2]
    if bad_edges:
        raise RuntimeError(f"Hollow shell '{name}' is not watertight: {len(bad_edges)} non-manifold edges")

    # Gently bevel cutaway rim edges (skip polar vertices so pole fans stay pristine)
    pole_verts = {v_n_out, v_s_out, v_n_in, v_s_in}
    cut_edges = [
        e
        for e in bm.edges
        if len(e.link_faces) == 2
        and e.link_faces[0].material_index != e.link_faces[1].material_index
        and not any(v in pole_verts for v in e.verts)
    ]
    thickness = r_out - r_in
    if cut_edges and bevel_offset > 0.0:
        res = bmesh.ops.bevel(
            bm,
            geom=cut_edges,
            offset=min(bevel_offset, 0.14 * thickness),
            offset_type="OFFSET",
            segments=2,
            profile=0.5,
            affect="EDGES",
            clamp_overlap=True,
        )
        for bf in res.get("faces", []):
            bf.material_index = 1
            bf.smooth = True

    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bad_after = [e for e in bm.edges if len(e.link_faces) != 2]
    if bad_after:
        raise RuntimeError(f"Hollow shell '{name}' non-manifold after bevel: {len(bad_after)}")

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    return mesh


# ---------------------------------------------------------------------------
# Physically-Based Cycles Shaders
# ---------------------------------------------------------------------------


def _new_material(name: str) -> tuple[bpy.types.Material, bpy.types.NodeTree]:
    mat = bpy.data.materials.new(name=name)
    # In Blender 5.3 materials use nodes by default; ensure node_tree exists
    if mat.node_tree is None:
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    return mat, nt


def _make_dielectric_glass_material(
    name: str,
    eps0: float,
    tan_delta: float,
    is_cutaway: bool = False,
) -> bpy.types.Material:
    """Physically refractive glass shader with IOR = sqrt(eps0) and subtle optical dispersion."""
    mat, nt = _new_material(name)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    ior = max(math.sqrt(max(eps0, 1.0)), 1.008)

    if eps0 > 4.0:
        # High-index crystal core (sapphire / diamond optical glass)
        base_col = (0.58, 0.84, 1.0, 1.0) if not is_cutaway else (0.72, 0.90, 1.0, 1.0)
        rough = 0.032 if not is_cutaway else 0.055
        trans = 0.92 if not is_cutaway else 0.80
        disp = 0.09
    elif eps0 > 1.2:
        # Mid/low-index optical fused silica spacer
        base_col = (0.86, 0.94, 1.0, 1.0) if not is_cutaway else (0.90, 0.96, 1.0, 1.0)
        rough = 0.025 if not is_cutaway else 0.045
        trans = 0.95 if not is_cutaway else 0.84
        disp = 0.04
    else:
        # Air/aerogel Bragg cavity gap (eps0 = 1.0): ultra-clear faint frosted edge glass
        ior = 1.035 if not is_cutaway else 1.12
        base_col = (0.80, 0.92, 1.0, 1.0)
        rough = 0.02 if not is_cutaway else 0.09
        trans = 0.975 if not is_cutaway else 0.86
        disp = 0.01

    bsdf.inputs["Base Color"].default_value = base_col
    bsdf.inputs["IOR"].default_value = ior
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Transmission Weight"].default_value = trans
    bsdf.inputs["Specular IOR Level"].default_value = 0.55 if not is_cutaway else 0.70
    bsdf.inputs["Coat Weight"].default_value = 0.35 if not is_cutaway else 0.50
    bsdf.inputs["Coat Roughness"].default_value = 0.025
    if "Transmission Dispersion Scale" in bsdf.inputs:
        bsdf.inputs["Transmission Dispersion Scale"].default_value = disp

    # Subtle Fresnel glass edge highlight on cutaway cross-section walls for crisp layer readability
    if is_cutaway:
        lw = nt.nodes.new("ShaderNodeLayerWeight")
        lw.inputs["Blend"].default_value = 0.28
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.0
        ramp.color_ramp.elements[0].color = (0.015, 0.04, 0.07, 1.0)
        ramp.color_ramp.elements[1].position = 1.0
        ramp.color_ramp.elements[1].color = (0.18, 0.58, 0.85, 1.0) if eps0 > 1.2 else (0.10, 0.24, 0.36, 1.0)
        nt.links.new(lw.outputs["Fresnel"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = 0.42 if eps0 > 1.2 else 0.22

    # Slight volume absorption for high-index shells (realistic thick glass depth)
    if eps0 > 4.0:
        vol_abs = nt.nodes.new("ShaderNodeVolumeAbsorption")
        vol_abs.inputs["Color"].default_value = (0.52, 0.80, 1.0, 1.0)
        vol_abs.inputs["Density"].default_value = 0.45 + 2.0 * tan_delta
        nt.links.new(vol_abs.outputs["Volume"], out.inputs["Volume"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_helical_modulated_material(
    name: str,
    eps0: float,
    dwres2: float,
    p_harm: int,
    omega_ratio: float,
    t_cycles: float,
    polar_profile: str,
    is_cutaway: bool = False,
) -> bpy.types.Material:
    """Refractive glass shell with glowing cyan/gold procedural helical stiffness bands cos(p*phi - Omega*t)."""
    mat, nt = _new_material(name)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    ior = max(math.sqrt(max(eps0, 1.0)), 1.01)
    phase_offset = 2.0 * math.pi * omega_ratio * t_cycles

    # Procedural coordinates in Object space (sphere centered at origin)
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tex_coord.outputs["Object"], sep.inputs["Vector"])

    # phi = atan2(y, x)
    atan2 = nt.nodes.new("ShaderNodeMath")
    atan2.operation = "ARCTAN2"
    nt.links.new(sep.outputs["Y"], atan2.inputs[0])
    nt.links.new(sep.outputs["X"], atan2.inputs[1])

    # p * phi
    mul_p = nt.nodes.new("ShaderNodeMath")
    mul_p.operation = "MULTIPLY"
    mul_p.inputs[1].default_value = float(p_harm)
    nt.links.new(atan2.outputs["Value"], mul_p.inputs[0])

    # p * phi - Omega * t
    sub_ph = nt.nodes.new("ShaderNodeMath")
    sub_ph.operation = "SUBTRACT"
    sub_ph.inputs[1].default_value = float(phase_offset)
    nt.links.new(mul_p.outputs["Value"], sub_ph.inputs[0])

    # cos(p*phi - Omega*t) in [-1, 1]
    cos_node = nt.nodes.new("ShaderNodeMath")
    cos_node.operation = "COSINE"
    nt.links.new(sub_ph.outputs["Value"], cos_node.inputs[0])

    # Optional polar weighting g(theta)
    signal_out = cos_node.outputs["Value"]
    if polar_profile in ("sin2_theta", "equatorial_belt"):
        # sin^2(theta) = (x^2 + y^2) / (x^2 + y^2 + z^2 + eps)
        x2 = nt.nodes.new("ShaderNodeMath")
        x2.operation = "MULTIPLY"
        nt.links.new(sep.outputs["X"], x2.inputs[0])
        nt.links.new(sep.outputs["X"], x2.inputs[1])
        y2 = nt.nodes.new("ShaderNodeMath")
        y2.operation = "MULTIPLY"
        nt.links.new(sep.outputs["Y"], y2.inputs[0])
        nt.links.new(sep.outputs["Y"], y2.inputs[1])
        z2 = nt.nodes.new("ShaderNodeMath")
        z2.operation = "MULTIPLY"
        nt.links.new(sep.outputs["Z"], z2.inputs[0])
        nt.links.new(sep.outputs["Z"], z2.inputs[1])
        rho2 = nt.nodes.new("ShaderNodeMath")
        rho2.operation = "ADD"
        nt.links.new(x2.outputs["Value"], rho2.inputs[0])
        nt.links.new(y2.outputs["Value"], rho2.inputs[1])
        r2 = nt.nodes.new("ShaderNodeMath")
        r2.operation = "ADD"
        nt.links.new(rho2.outputs["Value"], r2.inputs[0])
        nt.links.new(z2.outputs["Value"], r2.inputs[1])
        r2_safe = nt.nodes.new("ShaderNodeMath")
        r2_safe.operation = "MAXIMUM"
        r2_safe.inputs[1].default_value = 1e-6
        nt.links.new(r2.outputs["Value"], r2_safe.inputs[0])
        sin2 = nt.nodes.new("ShaderNodeMath")
        sin2.operation = "DIVIDE"
        nt.links.new(rho2.outputs["Value"], sin2.inputs[0])
        nt.links.new(r2_safe.outputs["Value"], sin2.inputs[1])

        polar_w = sin2.outputs["Value"]
        if polar_profile == "equatorial_belt":
            sin4 = nt.nodes.new("ShaderNodeMath")
            sin4.operation = "POWER"
            sin4.inputs[1].default_value = 2.0
            nt.links.new(sin2.outputs["Value"], sin4.inputs[0])
            polar_w = sin4.outputs["Value"]

        mod_mul = nt.nodes.new("ShaderNodeMath")
        mod_mul.operation = "MULTIPLY"
        nt.links.new(signal_out, mod_mul.inputs[0])
        nt.links.new(polar_w, mod_mul.inputs[1])
        signal_out = mod_mul.outputs["Value"]

    # Map [-1, 1] -> [0, 1] for color ramp
    map_01 = nt.nodes.new("ShaderNodeMapRange")
    map_01.inputs["From Min"].default_value = -1.0
    map_01.inputs["From Max"].default_value = 1.0
    map_01.inputs["To Min"].default_value = 0.0
    map_01.inputs["To Max"].default_value = 1.0
    nt.links.new(signal_out, map_01.inputs["Value"])

    # Color ramp: Molten Gold (-1) <-> Deep Optical Sapphire (0) <-> Electric Cyan (+1)
    col_ramp = nt.nodes.new("ShaderNodeValToRGB")
    cr = col_ramp.color_ramp
    cr.interpolation = "B_SPLINE"
    cr.elements[0].position = 0.05
    cr.elements[0].color = (1.0, 0.42, 0.02, 1.0)  # Rich molten solar gold
    cr.elements[1].position = 0.95
    cr.elements[1].color = (0.0, 0.80, 1.0, 1.0)  # Vivid electric cyan
    e_mid_l = cr.elements.new(0.30)
    e_mid_l.color = (0.42, 0.14, 0.02, 1.0)
    e_mid = cr.elements.new(0.50)
    e_mid.color = (0.03, 0.08, 0.18, 1.0)
    e_mid_r = cr.elements.new(0.70)
    e_mid_r.color = (0.01, 0.28, 0.46, 1.0)
    nt.links.new(map_01.outputs["Result"], col_ramp.inputs["Fac"])

    # Emission mask = |signal|^2.4 (bright helical ribbons, deep refractive crystal in between)
    abs_sig = nt.nodes.new("ShaderNodeMath")
    abs_sig.operation = "ABSOLUTE"
    nt.links.new(signal_out, abs_sig.inputs[0])

    pow_sig = nt.nodes.new("ShaderNodeMath")
    pow_sig.operation = "POWER"
    pow_sig.inputs[1].default_value = 2.4
    nt.links.new(abs_sig.outputs["Value"], pow_sig.inputs[0])

    em_scale = nt.nodes.new("ShaderNodeMath")
    em_scale.operation = "MULTIPLY"
    # Rich jewel-toned cyan/gold helical emission without AgX white clipping
    gain_mult = (10.5 if is_cutaway else 12.5) * max(dwres2, 0.12)
    em_scale.inputs[1].default_value = gain_mult
    nt.links.new(pow_sig.outputs["Value"], em_scale.inputs[0])

    # Deep optical crystal tint follows helical phase while staying physically refractive
    tint_mix = nt.nodes.new("ShaderNodeMix")
    tint_mix.data_type = "RGBA"
    tint_mix.inputs["Factor"].default_value = 0.55 if not is_cutaway else 0.65
    tint_mix.inputs["A"].default_value = (0.22, 0.44, 0.68, 1.0)
    nt.links.new(col_ramp.outputs["Color"], tint_mix.inputs["B"])

    nt.links.new(tint_mix.outputs["Result"], bsdf.inputs["Base Color"])
    bsdf.inputs["IOR"].default_value = ior
    bsdf.inputs["Roughness"].default_value = 0.032 if not is_cutaway else 0.055
    bsdf.inputs["Transmission Weight"].default_value = 0.86 if not is_cutaway else 0.68
    bsdf.inputs["Coat Weight"].default_value = 0.45
    bsdf.inputs["Coat Roughness"].default_value = 0.02
    if "Transmission Dispersion Scale" in bsdf.inputs:
        bsdf.inputs["Transmission Dispersion Scale"].default_value = 0.10
    nt.links.new(col_ramp.outputs["Color"], bsdf.inputs["Emission Color"])
    nt.links.new(em_scale.outputs["Value"], bsdf.inputs["Emission Strength"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_outer_damping_material(
    name: str,
    tan_delta: float,
    is_cutaway: bool = False,
) -> bpy.types.Material:
    """Dark brushed metallic-dielectric obsidian-graphite armor on outer WGM damping shell."""
    mat, nt = _new_material(name)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    # Stretch fine brushed texture along azimuthal direction
    mapping.inputs["Scale"].default_value = (6.0, 6.0, 58.0) if not is_cutaway else (28.0, 28.0, 28.0)
    nt.links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 18.0
    noise.inputs["Detail"].default_value = 8.0
    noise.inputs["Roughness"].default_value = 0.65
    nt.links.new(mapping.outputs["Vector"], noise.inputs["Vector"])

    rough_map = nt.nodes.new("ShaderNodeMapRange")
    rough_map.inputs["From Min"].default_value = 0.25
    rough_map.inputs["From Max"].default_value = 0.75
    rough_map.inputs["To Min"].default_value = 0.19 if not is_cutaway else 0.14
    rough_map.inputs["To Max"].default_value = 0.34 if not is_cutaway else 0.26
    nt.links.new(noise.outputs["Fac"], rough_map.inputs["Value"])

    # Subtle micro-bump for realistic machined metallic-dielectric surface
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.045 if not is_cutaway else 0.025
    bump.inputs["Distance"].default_value = 0.004
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])

    bsdf.inputs["Base Color"].default_value = (
        (0.032, 0.040, 0.058, 1.0) if not is_cutaway else (0.068, 0.084, 0.118, 1.0)
    )
    bsdf.inputs["Metallic"].default_value = 0.76 if not is_cutaway else 0.84
    bsdf.inputs["IOR"].default_value = 1.52
    bsdf.inputs["Anisotropic"].default_value = 0.72 if not is_cutaway else 0.25
    bsdf.inputs["Coat Weight"].default_value = 0.28
    bsdf.inputs["Coat Roughness"].default_value = 0.14
    # Subtle dark smoked translucency on cutaway outer rim? Keep solid graphite armor for strong silhouette
    nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    # Delicate cool rim sheen on cutaway face so outer armor thickness reads cleanly
    if is_cutaway:
        bsdf.inputs["Emission Color"].default_value = (0.14, 0.26, 0.42, 1.0)
        bsdf.inputs["Emission Strength"].default_value = 0.08 + 0.2 * min(tan_delta, 0.25)

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def build_ergosphere_shells(
    design: dict,
    t_cycles: float,
    cutaway_deg: float = 95.0,
    cutaway_center_deg: float = 36.0,
) -> list[bpy.types.Object]:
    """Construct all 6 concentric watertight cutaway shells with physical shaders."""
    r_edges = design["r_edges"]
    eps0 = design["eps0_layers"]
    tan_d = design["tan_delta_layers"]
    dwres2 = design["dwres2_over_wres02_layers"]
    p_harm = int(design["p"])
    omega_ratio = float(design["Omega_over_omega0"])
    polar_profile = str(design["polar_profile"])

    half_cut = 0.5 * math.radians(cutaway_deg)
    phi_center = math.radians(cutaway_center_deg)
    # Kept solid spans from phi_center + half_cut around to phi_center - half_cut + 2*pi
    phi_start = phi_center + half_cut
    phi_end = phi_center - half_cut + 2.0 * math.pi

    col = bpy.data.collections.new("Kerr_Ergosphere_Shells")
    bpy.context.scene.collection.children.link(col)

    gap = 0.0020  # Tiny optical clearance preventing coplanar Z-fighting in Cycles refraction
    objs: list[bpy.types.Object] = []

    for k in range(6):
        r0 = float(r_edges[k])
        r1 = float(r_edges[k + 1])
        eps_k = float(eps0[k])
        td_k = float(tan_d[k])
        dw_k = float(dwres2[k])

        if k == 0:
            mesh = _build_cutaway_solid_core_mesh(
                name=f"Shell_{k}_Core_Mesh",
                r_out=max(r1 - gap, 0.02),
                phi_start=phi_start,
                phi_end=phi_end,
            )
        else:
            mesh = _build_cutaway_hollow_shell_mesh(
                name=f"Shell_{k}_Mesh",
                r_in=r0 + gap,
                r_out=r1 - gap,
                phi_start=phi_start,
                phi_end=phi_end,
            )

        is_outer_damping = (k == 5 and td_k >= 0.05) or (td_k >= 0.10)
        is_modulated = dw_k > 1e-4

        if is_outer_damping:
            m_surf = _make_outer_damping_material(f"Mat_Shell{k}_Damping_Surf", td_k, is_cutaway=False)
            m_cut = _make_outer_damping_material(f"Mat_Shell{k}_Damping_Cut", td_k, is_cutaway=True)
            role = "outer_damping"
        elif is_modulated:
            m_surf = _make_helical_modulated_material(
                f"Mat_Shell{k}_Helical_Surf", eps_k, dw_k, p_harm, omega_ratio, t_cycles, polar_profile, False
            )
            m_cut = _make_helical_modulated_material(
                f"Mat_Shell{k}_Helical_Cut", eps_k, dw_k, p_harm, omega_ratio, t_cycles, polar_profile, True
            )
            role = "active_helical"
        else:
            m_surf = _make_dielectric_glass_material(f"Mat_Shell{k}_Glass_Surf", eps_k, td_k, is_cutaway=False)
            m_cut = _make_dielectric_glass_material(f"Mat_Shell{k}_Glass_Cut", eps_k, td_k, is_cutaway=True)
            role = "dielectric_glass"

        mesh.materials.append(m_surf)
        mesh.materials.append(m_cut)

        obj = bpy.data.objects.new(f"KerrShell_{k}_{role}", mesh)
        col.objects.link(obj)
        # Edge Split keeps curved surfaces silky smooth and cutaway walls razor-crisp
        es = obj.modifiers.new("EdgeSplit", "EDGE_SPLIT")
        es.use_edge_angle = True
        es.split_angle = math.radians(38.0)

        objs.append(obj)
        print(
            f"[shell {k}] r=[{r0:.3f}, {r1:.3f}] eps0={eps_k:.3f} (IOR={math.sqrt(max(eps_k,1.0)):.3f}) "
            f"tan_d={td_k:.4f} dw2={dw_k:.4f} -> {role}",
            flush=True,
        )

    # Subtle precision spin-axis needle (shows Kerr rotation axis Omega || +z)
    R_out = float(r_edges[-1])
    bm_ax = bmesh.new()
    bmesh.ops.create_cone(
        bm_ax,
        cap_ends=True,
        cap_tris=False,
        segments=24,
        radius1=0.0055,
        radius2=0.0055,
        depth=2.82 * R_out,
    )
    ax_mesh = bpy.data.meshes.new("SpinAxis_Mesh")
    bm_ax.to_mesh(ax_mesh)
    bm_ax.free()
    for p in ax_mesh.polygons:
        p.use_smooth = True
    ax_mat, nt = _new_material("Mat_SpinAxis_Filament")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.35, 0.72, 0.95, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.85
    bsdf.inputs["Roughness"].default_value = 0.18
    bsdf.inputs["Emission Color"].default_value = (0.20, 0.75, 1.0, 1.0)
    bsdf.inputs["Emission Strength"].default_value = 1.6
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    ax_mesh.materials.append(ax_mat)
    ax_obj = bpy.data.objects.new("Kerr_SpinAxis", ax_mesh)
    col.objects.link(ax_obj)

    return objs


# ---------------------------------------------------------------------------
# True Volumetric OpenVDB + Smooth Dual-Layer Translucent Isosurfaces
# ---------------------------------------------------------------------------


def _prepare_wave_grids(
    wave: dict,
    R_outer: float,
    cam_az_deg: float = 48.0,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, float]]:
    """Normalize 3D FDTD channels for crisp high-contrast volumetric & isosurface rendering."""
    E_mag = np.asarray(wave["E_mag"], dtype=np.float32)
    E_te = np.asarray(wave["E_te"], dtype=np.float32)
    E_tm = np.asarray(wave["E_tm"], dtype=np.float32)
    bounds = np.asarray(wave["bounds_lam0"], dtype=np.float64)

    nx, ny, nz = E_mag.shape
    xs = np.linspace(bounds[0], bounds[1], nx, dtype=np.float32)
    ys = np.linspace(bounds[2], bounds[3], ny, dtype=np.float32)
    zs = np.linspace(bounds[4], bounds[5], nz, dtype=np.float32)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    R_grid = np.sqrt(X * X + Y * Y + Z * Z)

    # Smooth spherical edge taper near cube boundary so volume never shows hard box walls
    b_max = min(abs(bounds[0]), abs(bounds[1]), abs(bounds[2]), abs(bounds[3]), abs(bounds[4]), abs(bounds[5]))
    taper = np.clip((b_max * 0.97 - R_grid) / (0.20 * b_max), 0.0, 1.0)
    taper = taper * taper * (3.0 - 2.0 * taper)

    # Spherical radiation amplitude weighting r_eff * E (square ~ dP/dOmega)
    r_eff = np.sqrt(R_grid * R_grid + (0.45 * R_outer) ** 2) / R_outer
    Em_w = E_mag * r_eff
    Ete_w = E_te * r_eff
    Etm_w = E_tm * (r_eff ** 1.22)

    # Calibrate reference levels on the exterior superradiant rebound zone (r >= 1.02 * R)
    ext_zone = (R_grid >= 1.02 * R_outer) & (R_grid <= 0.92 * b_max)
    if not np.any(ext_zone):
        ext_zone = R_grid >= 0.25 * R_outer

    ref_mag = max(float(np.percentile(Em_w[ext_zone], 98.8)), 1e-8)
    ref_te = max(float(np.percentile(np.abs(Ete_w[ext_zone]), 98.8)), 1e-8)
    ref_tm = max(float(np.percentile(np.abs(Etm_w[ext_zone]), 98.8)), 1e-8)

    # Keep cutaway interior crisp: softly attenuate dense volumetric cloud inside r < R_outer
    # and along the narrow camera viewing window directly in front of the cutaway face,
    # while preserving full 3D superradiant spiral arms & quadrupole lobes wrapping around the sphere!
    out_ramp = np.clip((R_grid - 0.94 * R_outer) / (0.16 * R_outer), 0.0, 1.0)
    out_ramp = out_ramp * out_ramp * (3.0 - 2.0 * out_ramp)
    interior_vis = 0.16 + 0.84 * out_ramp

    az = math.radians(cam_az_deg)
    el = math.radians(22.0)
    cam_dir = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=np.float32)
    cos_cam = (X * cam_dir[0] + Y * cam_dir[1] + Z * cam_dir[2]) / np.maximum(R_grid, 1e-5)
    # Gentle viewing corridor directly between camera and cutaway core (keeps 6 shells crystal clear)
    front_cone = np.clip((cos_cam - 0.72) / 0.22, 0.0, 1.0)
    front_cone = front_cone * front_cone * (3.0 - 2.0 * front_cone)
    corridor_vis = 1.0 - 0.72 * front_cone

    vis_mask = (taper * interior_vis * corridor_vis).astype(np.float32)

    def _compress(arr_norm: np.ndarray, floor: float, shoulder: float = 0.55) -> np.ndarray:
        x = np.maximum(arr_norm - floor, 0.0) / (1.0 - floor)
        y = (1.0 + shoulder) * x / (1.0 + shoulder * x)
        return np.clip(y, 0.0, 1.45)

    vol_grids = {
        "e_mag": (_compress(Em_w / ref_mag, floor=0.34, shoulder=0.50) * vis_mask).astype(np.float32),
        "e_te_pos": (_compress(np.maximum(Ete_w, 0.0) / ref_te, floor=0.40, shoulder=0.45) * vis_mask).astype(np.float32),
        "e_te_neg": (_compress(np.maximum(-Ete_w, 0.0) / ref_te, floor=0.40, shoulder=0.45) * vis_mask).astype(np.float32),
        "e_tm_abs": (_compress(np.abs(Etm_w) / ref_tm, floor=0.46, shoulder=0.45) * vis_mask).astype(np.float32),
    }

    # Exterior-only mask for crisp sculpted isosurfaces (prevents mesh clipping through glass cutaway)
    ext_iso_mask = (
        np.clip((R_grid - 1.03 * R_outer) / (0.10 * R_outer), 0.0, 1.0) * taper * (1.0 - 0.85 * front_cone)
    ).astype(np.float32)
    iso_grids = {
        "iso_te_pos": (_compress(np.maximum(Ete_w, 0.0) / ref_te, floor=0.36, shoulder=0.40) * ext_iso_mask).astype(np.float32),
        "iso_te_neg": (_compress(np.maximum(-Ete_w, 0.0) / ref_te, floor=0.36, shoulder=0.40) * ext_iso_mask).astype(np.float32),
        "iso_tm_abs": (_compress(np.abs(Etm_w) / ref_tm, floor=0.42, shoulder=0.40) * ext_iso_mask).astype(np.float32),
    }

    stats = {
        "ref_mag": ref_mag,
        "ref_te": ref_te,
        "ref_tm": ref_tm,
        "tm_to_te_ratio": ref_tm / ref_te,
    }
    print(
        f"[wave_grids] ext-calibrated ref_mag={ref_mag:.4g} ref_te={ref_te:.4g} ref_tm={ref_tm:.4g} "
        f"(tm/te={stats['tm_to_te_ratio']:.3f})",
        flush=True,
    )
    return vol_grids, iso_grids, stats


def _make_wave_volume_material(tm_weight: float = 0.85) -> bpy.types.Material:
    """Multi-channel Cycles Principled Volume shader calibrated for dark obsidian studio HDR."""
    mat, nt = _new_material("Mat_KerrWave_OpenVDB")
    out = nt.nodes.new("ShaderNodeOutputMaterial")

    a_mag = nt.nodes.new("ShaderNodeAttribute")
    a_mag.attribute_name = "e_mag"
    a_tep = nt.nodes.new("ShaderNodeAttribute")
    a_tep.attribute_name = "e_te_pos"
    a_ten = nt.nodes.new("ShaderNodeAttribute")
    a_ten.attribute_name = "e_te_neg"
    a_tm = nt.nodes.new("ShaderNodeAttribute")
    a_tm.attribute_name = "e_tm_abs"

    def _pow_mul(inp_sock, power: float, scale: float):
        p_n = nt.nodes.new("ShaderNodeMath")
        p_n.operation = "POWER"
        p_n.inputs[1].default_value = power
        nt.links.new(inp_sock, p_n.inputs[0])
        m_n = nt.nodes.new("ShaderNodeMath")
        m_n.operation = "MULTIPLY"
        m_n.inputs[1].default_value = scale
        nt.links.new(p_n.outputs["Value"], m_n.inputs[0])
        return m_n.outputs["Value"]

    # 1. Deep royal-indigo translucent plasma aura from |E| (zero light-scattered grey fog)
    pv_aura = nt.nodes.new("ShaderNodeVolumePrincipled")
    pv_aura.inputs["Color"].default_value = (0.04, 0.14, 0.72, 1.0)
    pv_aura.inputs["Anisotropy"].default_value = 0.55
    pv_aura.inputs["Emission Color"].default_value = (0.04, 0.18, 0.85, 1.0)
    pv_aura.inputs["Density"].default_value = 0.0
    nt.links.new(_pow_mul(a_mag.outputs["Fac"], 3.0, 0.16), pv_aura.inputs["Emission Strength"])

    # 2. Positive TE co-pol spiral arm emission (electric bioluminescent cyan)
    em_tep = nt.nodes.new("ShaderNodeEmission")
    em_tep.inputs["Color"].default_value = (0.02, 0.86, 1.0, 1.0)
    nt.links.new(_pow_mul(a_tep.outputs["Fac"], 2.3, 0.92), em_tep.inputs["Strength"])

    # 3. Negative TE co-pol spiral arm emission (incandescent solar gold-amber)
    em_ten = nt.nodes.new("ShaderNodeEmission")
    em_ten.inputs["Color"].default_value = (1.0, 0.44, 0.02, 1.0)
    nt.links.new(_pow_mul(a_ten.outputs["Fac"], 2.3, 0.98), em_ten.inputs["Strength"])

    # 4. Cross-polarized TM (l=2, m=-1) quadrupole lobes (vivid electric magenta-violet)
    em_tm = nt.nodes.new("ShaderNodeEmission")
    em_tm.inputs["Color"].default_value = (0.96, 0.10, 0.88, 1.0)
    nt.links.new(_pow_mul(a_tm.outputs["Fac"], 2.4, 0.78 * tm_weight), em_tm.inputs["Strength"])

    # 5. Deep cobalt-cyan high-order crest sheen (harmonizes with indigo aura — zero complementary white haze)
    em_hot = nt.nodes.new("ShaderNodeEmission")
    em_hot.inputs["Color"].default_value = (0.06, 0.46, 1.0, 1.0)
    nt.links.new(_pow_mul(a_mag.outputs["Fac"], 4.4, 0.22), em_hot.inputs["Strength"])

    add1 = nt.nodes.new("ShaderNodeAddShader")
    nt.links.new(pv_aura.outputs["Volume"], add1.inputs[0])
    nt.links.new(em_tep.outputs["Emission"], add1.inputs[1])

    add2 = nt.nodes.new("ShaderNodeAddShader")
    nt.links.new(add1.outputs["Shader"], add2.inputs[0])
    nt.links.new(em_ten.outputs["Emission"], add2.inputs[1])

    add3 = nt.nodes.new("ShaderNodeAddShader")
    nt.links.new(add2.outputs["Shader"], add3.inputs[0])
    nt.links.new(em_tm.outputs["Emission"], add3.inputs[1])

    add4 = nt.nodes.new("ShaderNodeAddShader")
    nt.links.new(add3.outputs["Shader"], add4.inputs[0])
    nt.links.new(em_hot.outputs["Emission"], add4.inputs[1])

    nt.links.new(add4.outputs["Shader"], out.inputs["Volume"])
    return mat


def _make_fresnel_isosurface_material(
    name: str,
    color_rgba: tuple[float, float, float, float],
    emission_strength: float = 2.6,
    rim_power: float = 2.6,
    max_opacity: float = 0.42,
) -> bpy.types.Material:
    """Ultra-delicate translucent Fresnel-edge glowing filament shader for 3D wave isosurfaces."""
    mat, nt = _new_material(name)
    out = nt.nodes.new("ShaderNodeOutputMaterial")

    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = color_rgba
    em.inputs["Strength"].default_value = emission_strength

    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.38

    pow_f = nt.nodes.new("ShaderNodeMath")
    pow_f.operation = "POWER"
    pow_f.inputs[1].default_value = rim_power
    nt.links.new(lw.outputs["Facing"], pow_f.inputs[0])

    mul_op = nt.nodes.new("ShaderNodeMath")
    mul_op.operation = "MULTIPLY"
    mul_op.inputs[1].default_value = max_opacity
    nt.links.new(pow_f.outputs["Value"], mul_op.inputs[0])

    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(mul_op.outputs["Value"], mix.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix.inputs[1])
    nt.links.new(em.outputs["Emission"], mix.inputs[2])

    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def _bake_iso_from_vdb(
    vobj: bpy.types.Object,
    grid_name: str,
    threshold: float,
    obj_name: str,
    mat: bpy.types.Material,
    col: bpy.types.Collection,
) -> bpy.types.Object | None:
    """Convert an OpenVDB grid isosurface into a baked, smooth translucent mesh inside the .blend."""
    tmp_mesh = bpy.data.meshes.new(f"{obj_name}_Tmp")
    tmp_obj = bpy.data.objects.new(f"{obj_name}_Tmp", tmp_mesh)
    col.objects.link(tmp_obj)

    v2m = tmp_obj.modifiers.new("V2M", "VOLUME_TO_MESH")
    v2m.object = vobj
    v2m.grid_name = grid_name
    v2m.threshold = threshold
    v2m.adaptivity = 0.08

    sm = tmp_obj.modifiers.new("Smooth", "SMOOTH")
    sm.factor = 0.55
    sm.iterations = 4

    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = tmp_obj.evaluated_get(depsgraph)
    baked_mesh = bpy.data.meshes.new_from_object(eval_obj)
    baked_mesh.name = f"{obj_name}_Mesh"

    bpy.data.objects.remove(tmp_obj, do_unlink=True)
    bpy.data.meshes.remove(tmp_mesh)

    if len(baked_mesh.polygons) == 0:
        bpy.data.meshes.remove(baked_mesh)
        return None

    for poly in baked_mesh.polygons:
        poly.use_smooth = True
    baked_mesh.materials.append(mat)

    iso_obj = bpy.data.objects.new(obj_name, baked_mesh)
    col.objects.link(iso_obj)
    # Prevent delicate translucent isosurface shells from casting dark shadows onto the glass ergosphere
    iso_obj.visible_shadow = False
    print(
        f"[isosurface] {obj_name} ({grid_name} >= {threshold:.2f}): "
        f"{len(baked_mesh.vertices)} verts, {len(baked_mesh.polygons)} polys",
        flush=True,
    )
    return iso_obj


def build_wave_volume_and_isosurfaces(
    wave: dict,
    R_outer: float,
    cam_az_deg: float = 48.0,
) -> tuple[list[bpy.types.Object], str | None]:
    """Build true OpenVDB volume + baked smooth translucent Fresnel isosurfaces.

    Returns (created_objects, temp_vdb_path_to_cleanup).
    """
    col = bpy.data.collections.new("Kerr_3D_Superradiant_Wave")
    bpy.context.scene.collection.children.link(col)

    vol_grids, iso_grids, stats = _prepare_wave_grids(wave, R_outer, cam_az_deg=cam_az_deg)
    bounds = np.asarray(wave["bounds_lam0"], dtype=np.float64)
    nx, ny, nz = vol_grids["e_mag"].shape
    dx = float((bounds[1] - bounds[0]) / max(nx - 1, 1))
    dy = float((bounds[3] - bounds[2]) / max(ny - 1, 1))
    dz = float((bounds[5] - bounds[4]) / max(nz - 1, 1))

    created: list[bpy.types.Object] = []
    temp_vdb_path: str | None = None

    if HAS_OPENVDB:
        fd, temp_vdb_path = tempfile.mkstemp(prefix="kerr_3d_hero_", suffix=".vdb")
        os.close(fd)

        tr = openvdb.createLinearTransform(voxelSize=1.0)
        tr.preScale((dx, dy, dz))
        tr.postTranslate((float(bounds[0]), float(bounds[2]), float(bounds[4])))

        vdb_grids = []
        for gname, arr in {**vol_grids, **iso_grids}.items():
            g = openvdb.FloatGrid()
            g.name = gname
            g.copyFromArray(np.ascontiguousarray(arr, dtype=np.float32))
            g.transform = tr.deepCopy()
            vdb_grids.append(g)

        openvdb.write(temp_vdb_path, grids=vdb_grids)
        print(
            f"[openvdb] Wrote {len(vdb_grids)} grids ({nx}x{ny}x{nz}) -> {temp_vdb_path} "
            f"({os.path.getsize(temp_vdb_path) / 1024:.1f} KB)",
            flush=True,
        )

        bpy.ops.object.volume_import(filepath=temp_vdb_path)
        vobj = bpy.context.active_object
        vobj.name = "KerrWave_OpenVDB"
        for c in list(vobj.users_collection):
            c.objects.unlink(vobj)
        col.objects.link(vobj)
        vobj.data.grids.load()
        vobj.data.render.space = "OBJECT"
        vobj.data.render.step_size = 0.0
        vobj.data.render.clipping = 0.004

        vol_mat = _make_wave_volume_material(tm_weight=0.90)
        vobj.data.materials.append(vol_mat)
        created.append(vobj)

        # Bake crisp exterior-only dual-layer translucent Fresnel rim isosurfaces directly into .blend
        iso_specs = [
            ("Iso_TE_Pos_Spiral", "iso_te_pos", 0.68, (0.10, 0.90, 1.0, 1.0), 1.65, 3.2, 0.25),
            ("Iso_TE_Neg_Spiral", "iso_te_neg", 0.68, (1.0, 0.56, 0.08, 1.0), 1.80, 3.2, 0.26),
            ("Iso_TM_Quadrupole", "iso_tm_abs", 0.72, (0.96, 0.18, 0.90, 1.0), 1.85, 3.0, 0.28),
        ]
        for oname, gname, thresh, rgba, em_str, rpow, max_op in iso_specs:
            mat_iso = _make_fresnel_isosurface_material(f"Mat_{oname}", rgba, em_str, rpow, max_op)
            iso_obj = _bake_iso_from_vdb(vobj, gname, thresh, oname, mat_iso, col)
            if iso_obj is not None:
                created.append(iso_obj)
    else:
        print("[wave_grids] openvdb not available; building pure-NumPy smooth contour fallback.", flush=True)
        for oname, gname, thresh, rgba in [
            ("Iso_TE_Pos_Spiral", "iso_te_pos", 0.68, (0.10, 0.90, 1.0, 1.0)),
            ("Iso_TE_Neg_Spiral", "iso_te_neg", 0.68, (1.0, 0.56, 0.08, 1.0)),
            ("Iso_TM_Quadrupole", "iso_tm_abs", 0.72, (0.96, 0.18, 0.90, 1.0)),
        ]:
            arr = iso_grids[gname]
            mask = arr >= thresh
            idx = np.argwhere(mask)
            if idx.size == 0:
                continue
            bm = bmesh.new()
            for ix, iy, iz in idx[::3]:
                cx = float(bounds[0] + ix * dx)
                cy = float(bounds[2] + iy * dy)
                cz = float(bounds[4] + iz * dz)
                bmesh.ops.create_icosphere(
                    bm, subdivisions=1, radius=0.85 * max(dx, dy, dz), matrix=Matrix.Translation((cx, cy, cz))
                )
            m = bpy.data.meshes.new(f"{oname}_Mesh")
            bm.to_mesh(m)
            bm.free()
            for poly in m.polygons:
                poly.use_smooth = True
            m.materials.append(_make_fresnel_isosurface_material(f"Mat_{oname}", rgba, 1.65, 3.2, 0.25))
            obj = bpy.data.objects.new(oname, m)
            obj.visible_shadow = False
            col.objects.link(obj)
            created.append(obj)

    return created, temp_vdb_path


# ---------------------------------------------------------------------------
# Deep Obsidian Studio Cyclorama, 3-Point Softbox Rim Lights & Hero Camera
# ---------------------------------------------------------------------------


def build_studio_environment(R_outer: float, cam_az_deg: float = 36.0) -> bpy.types.Object:
    """Create obsidian studio cyclorama, 3-point softbox lighting, world shader, and 50mm DoF hero camera."""
    col = bpy.data.collections.new("Studio_Stage_And_Lights")
    bpy.context.scene.collection.children.link(col)

    # 1. Near-black obsidian World
    world = bpy.data.worlds.new("Obsidian_Lab_World")
    bpy.context.scene.world = world
    if world.node_tree is None:
        world.use_nodes = True
    wnt = world.node_tree
    wnt.nodes.clear()
    w_out = wnt.nodes.new("ShaderNodeOutputWorld")
    bg = wnt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.008, 0.012, 0.022, 1.0)
    bg.inputs["Strength"].default_value = 0.28
    wnt.links.new(bg.outputs["Background"], w_out.inputs["Surface"])

    # 2. Curved Seamless Obsidian Studio Cyclorama oriented behind the sphere relative to camera
    z_floor = -2.18 * R_outer
    bm_cyc = bmesh.new()
    # Build curved L-sweep profile in local (Y_depth, Z_height), extruded across X_width
    width = 24.0 * R_outer
    profile_pts: list[tuple[float, float]] = []
    # Flat glossy studio floor from front (-7*R) to curve start (+4.5*R)
    for y_val in np.linspace(-7.0 * R_outer, 4.5 * R_outer, 14):
        profile_pts.append((float(y_val), z_floor))
    # Smooth quarter-circle cyclorama cove (radius 4.2*R) rising into dark backdrop wall
    cove_r = 4.2 * R_outer
    for ang in np.linspace(-0.5 * math.pi, 0.0, 20)[1:]:
        py = 4.5 * R_outer + cove_r * math.cos(float(ang))
        pz = z_floor + cove_r + cove_r * math.sin(float(ang))
        profile_pts.append((float(py), float(pz)))
    # Vertical back wall rising up to +13*R
    for z_val in np.linspace(z_floor + cove_r, 13.0 * R_outer, 8)[1:]:
        profile_pts.append((4.5 * R_outer + cove_r, float(z_val)))

    x_cols = np.linspace(-0.5 * width, 0.5 * width, 20)
    grid_v = []
    for xv in x_cols:
        row = [bm_cyc.verts.new((float(xv), py, pz)) for (py, pz) in profile_pts]
        grid_v.append(row)
    for ix in range(len(grid_v) - 1):
        for iy in range(len(profile_pts) - 1):
            f = bm_cyc.faces.new((grid_v[ix][iy], grid_v[ix + 1][iy], grid_v[ix + 1][iy + 1], grid_v[ix][iy + 1]))
            f.smooth = True
    bmesh.ops.recalc_face_normals(bm_cyc, faces=list(bm_cyc.faces))
    cyc_mesh = bpy.data.meshes.new("Obsidian_Cyclorama_Mesh")
    bm_cyc.to_mesh(cyc_mesh)
    bm_cyc.free()

    cyc_mat, nt = _new_material("Mat_Obsidian_Studio_Cyclorama")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tex_c = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 90.0
    noise.inputs["Detail"].default_value = 4.0
    nt.links.new(tex_c.outputs["Object"], noise.inputs["Vector"])
    rmap = nt.nodes.new("ShaderNodeMapRange")
    rmap.inputs["From Min"].default_value = 0.25
    rmap.inputs["From Max"].default_value = 0.75
    rmap.inputs["To Min"].default_value = 0.18
    rmap.inputs["To Max"].default_value = 0.27
    nt.links.new(noise.outputs["Fac"], rmap.inputs["Value"])

    bsdf.inputs["Base Color"].default_value = (0.008, 0.011, 0.018, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.22
    bsdf.inputs["Specular IOR Level"].default_value = 0.50
    bsdf.inputs["Coat Weight"].default_value = 0.18
    bsdf.inputs["Coat Roughness"].default_value = 0.18
    nt.links.new(rmap.outputs["Result"], bsdf.inputs["Roughness"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    cyc_mesh.materials.append(cyc_mat)

    cyc_obj = bpy.data.objects.new("Obsidian_Studio_Cyclorama", cyc_mesh)
    # Rotate cyclorama so its curved wall sits directly behind the sphere from the camera's viewpoint
    # Camera sits at azimuth cam_az_deg; cyclorama +Y is the back wall -> rotate Z by (cam_az_deg + 90°)
    cyc_obj.rotation_euler = Euler((0.0, 0.0, math.radians(cam_az_deg + 90.0)), "XYZ")
    col.objects.link(cyc_obj)

    # 3. 3-Point Softbox Studio Lighting (placed in camera-relative frame)
    az = math.radians(cam_az_deg)
    fwd = Vector((math.cos(az), math.sin(az), 0.0))  # From origin toward camera
    right = Vector((-math.sin(az), math.cos(az), 0.0))  # Camera-right in horizontal plane
    up = Vector((0.0, 0.0, 1.0))

    def _add_softbox(
        name: str,
        pos: Vector,
        target: Vector,
        energy: float,
        color: tuple[float, float, float],
        size_x: float,
        size_y: float,
        spread_deg: float = 85.0,
    ) -> bpy.types.Object:
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.shape = "RECTANGLE"
        ldata.size = size_x
        ldata.size_y = size_y
        ldata.energy = energy
        ldata.color = color
        if hasattr(ldata, "spread"):
            ldata.spread = math.radians(spread_deg)
        lobj = bpy.data.objects.new(name=name, object_data=ldata)
        col.objects.link(lobj)
        lobj.location = pos
        direction = (target - pos).normalized()
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        return lobj

    origin = Vector((0.0, 0.0, 0.0))
    # Key Softbox: front-left-upper cool crisp white (carves speculars & cutaway bevels softly)
    _add_softbox(
        "Light_Key_Softbox",
        pos=fwd * (5.6 * R_outer) - right * (4.8 * R_outer) + up * (4.2 * R_outer),
        target=origin,
        energy=220.0,
        color=(0.86, 0.93, 1.0),
        size_x=4.4 * R_outer,
        size_y=3.0 * R_outer,
        spread_deg=76.0,
    )
    # Rim Softbox: back-right-upper electric cool cyan-blue (silhouettes dark brushed outer shell)
    _add_softbox(
        "Light_Rim_Softbox",
        pos=-fwd * (4.4 * R_outer) + right * (4.8 * R_outer) + up * (3.6 * R_outer),
        target=origin,
        energy=440.0,
        color=(0.52, 0.82, 1.0),
        size_x=4.6 * R_outer,
        size_y=3.2 * R_outer,
        spread_deg=70.0,
    )
    # Warm Accent Fill: soft grazing front-left-low warm amber (kisses cutaway bevels without rectangle glare on right sphere)
    _add_softbox(
        "Light_Warm_Fill_Softbox",
        pos=fwd * (5.2 * R_outer) - right * (3.6 * R_outer) - up * (1.2 * R_outer),
        target=origin,
        energy=85.0,
        color=(1.0, 0.76, 0.46),
        size_x=5.0 * R_outer,
        size_y=3.2 * R_outer,
        spread_deg=95.0,
    )
    # Subtle Top Hair-Rim: highlights north pole concentric rings
    _add_softbox(
        "Light_Top_Crown",
        pos=-fwd * (1.2 * R_outer) + up * (6.4 * R_outer),
        target=origin,
        energy=135.0,
        color=(0.82, 0.90, 1.0),
        size_x=3.2 * R_outer,
        size_y=3.2 * R_outer,
        spread_deg=65.0,
    )

    # 4. Hero Camera (50 mm lens, shallow DoF focused sharply on cutaway ergosphere core)
    cam_elev = math.radians(21.0)
    cam_dist = 9.35 * R_outer
    cam_pos = (
        fwd * (cam_dist * math.cos(cam_elev))
        + right * (0.08 * R_outer)
        + up * (cam_dist * math.sin(cam_elev))
    )
    look_target = Vector((0.0, 0.0, 0.02 * R_outer))

    focus_empty = bpy.data.objects.new("Hero_Focus_Target", None)
    focus_empty.location = fwd * (0.28 * R_outer) + up * (0.02 * R_outer)
    col.objects.link(focus_empty)

    cam_data = bpy.data.cameras.new("Hero_Camera")
    cam_data.lens = 50.0
    cam_data.sensor_width = 36.0
    cam_data.clip_start = 0.05
    cam_data.clip_end = 150.0
    cam_data.dof.use_dof = True
    cam_data.dof.focus_object = focus_empty
    cam_data.dof.aperture_fstop = 5.6
    cam_data.dof.aperture_blades = 7

    cam_obj = bpy.data.objects.new("Hero_Camera", cam_data)
    col.objects.link(cam_obj)
    cam_obj.location = cam_pos
    cam_obj.rotation_euler = (look_target - cam_pos).normalized().to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam_obj

    return cam_obj


# ---------------------------------------------------------------------------
# Cycles Configuration, AgX Color Management & Subtle Compositor Glow
# ---------------------------------------------------------------------------


def configure_cycles_and_color(args: argparse.Namespace) -> dict:
    """Configure Cycles (HIP GPU auto-detect with CPU fallback), OIDN, and AgX color management."""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = int(args.width)
    scene.render.resolution_y = int(args.height)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.render.film_transparent = False

    # Device configuration
    chosen_device = "CPU"
    chosen_device_name = "CPU"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    if args.device in ("AUTO", "HIP"):
        try:
            prefs.compute_device_type = "HIP"
            prefs.refresh_devices()
            hip_devs = [d for d in prefs.devices if d.type == "HIP"]
            if hip_devs:
                for d in prefs.devices:
                    d.use = d.type == "HIP"
                scene.cycles.device = "GPU"
                chosen_device = "HIP"
                chosen_device_name = hip_devs[0].name
            else:
                scene.cycles.device = "CPU"
        except Exception as exc:
            print(f"[cycles] HIP init skipped ({exc}); using CPU.", flush=True)
            scene.cycles.device = "CPU"
    else:
        scene.cycles.device = "CPU"
        prefs.refresh_devices()
        cpu_devs = [d for d in prefs.devices if d.type == "CPU"]
        if cpu_devs:
            chosen_device_name = cpu_devs[0].name

    # Sampling & Denoising
    scene.cycles.samples = int(args.samples)
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.015
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    if hasattr(scene.cycles, "denoising_input_passes"):
        scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"

    # Light paths tuned for 6-layer concentric refractive glass + heterogeneous OpenVDB volumes
    scene.cycles.max_bounces = 12
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 6
    scene.cycles.transmission_bounces = 12
    scene.cycles.transparent_max_bounces = 14
    scene.cycles.volume_bounces = 2
    scene.cycles.volume_step_rate = 0.45
    scene.cycles.volume_max_steps = 512
    scene.cycles.sample_clamp_direct = 18.0
    scene.cycles.sample_clamp_indirect = 10.0
    scene.cycles.caustics_reflective = False
    scene.cycles.caustics_refractive = False

    # Color management: AgX with Filmic fallback
    view_used = "Standard"
    for vt in ("AgX", "Filmic", "Standard"):
        try:
            scene.view_settings.view_transform = vt
            view_used = vt
            break
        except Exception:
            continue

    look_used = "None"
    for lk in ("AgX - Medium High Contrast", "AgX - Punchy", "AgX - High Contrast", "High Contrast", "None"):
        try:
            scene.view_settings.look = lk
            look_used = lk
            break
        except Exception:
            continue

    scene.view_settings.exposure = float(args.exposure)
    scene.view_settings.gamma = 1.0

    info = {
        "blender_version": bpy.app.version_string,
        "engine": scene.render.engine,
        "device": chosen_device,
        "device_name": chosen_device_name,
        "denoiser": getattr(scene.cycles, "denoiser", "NONE"),
        "view_transform": view_used,
        "look": look_used,
        "samples": int(args.samples),
        "resolution": [int(args.width), int(args.height)],
        "openvdb": HAS_OPENVDB,
    }
    print(f"[cycles] Config: {json.dumps(info)}", flush=True)
    return info


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    t_total = time.perf_counter()
    args = parse_args()

    # Fresh clean scene
    bpy.ops.wm.read_factory_settings(use_empty=True)

    design, wave = load_scene_data(args)
    R_outer = float(design["R_over_lam0"])

    # Build scene components (dramatic 3/4 editorial view: cutaway centered at 24°, camera at 62°)
    cutaway_center_deg = 24.0
    cam_az_deg = 62.0
    build_ergosphere_shells(
        design=design,
        t_cycles=float(wave["t_cycles"]),
        cutaway_deg=float(args.cutaway_deg),
        cutaway_center_deg=cutaway_center_deg,
    )
    _, temp_vdb_path = build_wave_volume_and_isosurfaces(
        wave=wave, R_outer=R_outer, cam_az_deg=cam_az_deg
    )
    build_studio_environment(R_outer=R_outer, cam_az_deg=cam_az_deg)
    render_info = configure_cycles_and_color(args)

    blend_out = Path(args.blend_out)
    png_out = Path(args.png_out)
    blend_out.parent.mkdir(parents=True, exist_ok=True)
    png_out.parent.mkdir(parents=True, exist_ok=True)

    try:
        # Pack external resources (including OpenVDB) & save editable .blend
        if not args.skip_blend_save:
            try:
                bpy.ops.file.pack_all()
            except Exception as exc:
                print(f"[blend] pack_all note: {exc}", flush=True)
            bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
            print(
                f"[blend] Saved editable scene: {blend_out} ({blend_out.stat().st_size / 1024:.1f} KB)",
                flush=True,
            )

        # Render final image (with automatic CPU fallback if HIP encounters any driver glitch)
        scene = bpy.context.scene
        scene.render.filepath = str(png_out)
        t_render = time.perf_counter()
        try:
            bpy.ops.render.render(write_still=True)
        except Exception as exc:
            if scene.cycles.device == "GPU":
                print(f"[cycles] GPU render failed ({exc}); retrying cleanly on CPU...", flush=True)
                scene.cycles.device = "CPU"
                render_info["device"] = "CPU"
                t_render = time.perf_counter()
                bpy.ops.render.render(write_still=True)
            else:
                raise
        render_s = time.perf_counter() - t_render

        # Basic non-black image sanity telemetry
        img = bpy.data.images.load(str(png_out))
        px = np.asarray(img.pixels[:], dtype=np.float32).reshape(-1, 4)
        rgb = px[:, :3]
        print(
            f"[render] Saved {png_out} ({png_out.stat().st_size / 1024:.1f} KB) in {render_s:.2f}s | "
            f"RGB mean={rgb.mean():.4f} p99={np.percentile(rgb, 99):.4f} max={rgb.max():.4f} | "
            f"total={time.perf_counter() - t_total:.2f}s",
            flush=True,
        )
    finally:
        if temp_vdb_path and os.path.isfile(temp_vdb_path):
            try:
                os.remove(temp_vdb_path)
            except OSError:
                pass


if __name__ == "__main__":
    main()
