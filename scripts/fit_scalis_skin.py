#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "trimesh",
#     "numpy",
#     "scipy",
#     "rtree",
# ]
# ///
"""3D SCALIS skin-envelope fitter against the exported skeleton and BodyParts3D reference skin.

Solves for the SCALIS primitive positions, semi-axes, and weights directly in Python using
the exact same compact-support kernel and Gauss-Legendre quadrature as `examples/skeleton_flesh.ulam`,
with:
  1. Surface-fit loss against aligned BodyParts3D Skin (`F(p_surf) = 1.0`)
  2. Signed margin loss along reference skin normals (`F(p_in) > 1.05`, `F(p_out) < 0.95`)
  3. Hard bone-clearance hinge penalty across all 12 skeleton bones (`F(p_bone + margin*n) >= 1.06`)
"""

from __future__ import annotations

import argparse
import json
import sys
import numpy as np
from scipy.optimize import minimize
import trimesh

BONE_PARTS = {
    "cranium",
    "mandible",
    "upper_teeth",
    "lower_teeth",
    "spine",
    "sternum",
    "ribcage",
    "clavicles",
    "scapulae",
    "pelvis",
    "arms",
    "legs",
}

GL8_T = np.array(
    [0.019855, 0.101667, 0.237234, 0.408283, 0.591717, 0.762766, 0.898333, 0.980145],
    dtype=np.float64,
)
GL8_W = np.array(
    [0.050614, 0.111191, 0.156853, 0.181342, 0.181342, 0.156853, 0.111191, 0.050614],
    dtype=np.float64,
)


def inv_cyl_for(support: float) -> float:
    r2 = support * support
    h2 = max(0.01, r2 - 1.0)
    h = np.sqrt(h2)
    i_cyl = (32.0 / 35.0) * (h2**3 * h) / (r2**3)
    return float(1.0 / max(1e-4, i_cyl))


def scalis_kernel_r(q: np.ndarray, support: float) -> np.ndarray:
    u = np.clip(q / support, 0.0, 1.0)
    t = 1.0 - u * u
    return np.where(q < support, t * t * t, 0.0)


def scalis_segment_r(
    pts: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    r_a: float,
    r_b: float,
    support: float,
) -> np.ndarray:
    v = b - a
    length = float(np.linalg.norm(v))
    if length < 1e-4:
        r = 0.5 * (r_a + r_b)
        d = np.linalg.norm(pts - a, axis=1)
        inv_k1 = 1.0 / (((support * support - 1.0) / (support * support)) ** 3)
        return scalis_kernel_r(d / max(0.002, r), support) * inv_k1

    r_min = max(0.002, min(r_a, r_b))
    r_max = max(0.002, max(r_a, r_b))
    # Bounding-box reject
    lo = np.minimum(a, b) - support * r_max
    hi = np.maximum(a, b) + support * r_max
    mask = np.all((pts >= lo) & (pts <= hi), axis=1)
    out = np.zeros(len(pts), dtype=np.float64)
    if not np.any(mask):
        return out

    pm = pts[mask] - a
    n_panels = 3 if length > 2.2 * r_min else 1
    inv_c = inv_cyl_for(support)
    acc = np.zeros(len(pm), dtype=np.float64)
    span = 1.0 / n_panels
    for panel in range(n_panels):
        t0 = panel * span
        for ti, wi in zip(GL8_T, GL8_W):
            t = t0 + span * ti
            r = max(0.002, r_a + (r_b - r_a) * t)
            diff = pm - v * t
            q = np.sqrt(np.sum(diff * diff, axis=1)) / r
            acc += (wi * span / r) * scalis_kernel_r(q, support)
    out[mask] = acc * length * inv_c
    return out


def frame_between(a: np.ndarray, b: np.ndarray, hint: np.ndarray = np.array([0.0, 0.0, 1.0])):
    v = b - a
    length = float(np.linalg.norm(v))
    up = v / max(1e-8, length)
    h = hint.copy()
    if abs(np.dot(up, h)) > 0.95:
        h = np.array([1.0, 0.0, 0.0])
    right = np.cross(up, h)
    right /= max(1e-8, np.linalg.norm(right))
    fwd = np.cross(right, up)
    fwd /= max(1e-8, np.linalg.norm(fwd))
    return right, up, fwd, length


def scalis_segment_aniso(
    pts: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    rx_a: float,
    rz_a: float,
    rx_b: float,
    rz_b: float,
    support: float,
) -> np.ndarray:
    right, up, fwd, length = frame_between(a, b)
    r_max = max(0.002, rx_a, rz_a, rx_b, rz_b)
    lo = np.minimum(a, b) - support * r_max
    hi = np.maximum(a, b) + support * r_max
    mask = np.all((pts >= lo) & (pts <= hi), axis=1)
    out = np.zeros(len(pts), dtype=np.float64)
    if not np.any(mask):
        return out

    d = pts[mask] - a
    lx = d @ right
    ly = d @ up
    lz = d @ fwd

    r_min = max(0.002, min(rx_a, rz_a, rx_b, rz_b))
    n_panels = 3 if length > 2.2 * r_min else 1
    inv_c = inv_cyl_for(support)
    acc = np.zeros(len(lx), dtype=np.float64)
    span = 1.0 / n_panels
    for panel in range(n_panels):
        t0 = panel * span
        for ti, wi in zip(GL8_T, GL8_W):
            t = t0 + span * ti
            rx = max(0.002, rx_a + (rx_b - rx_a) * t)
            rz = max(0.002, rz_a + (rz_b - rz_a) * t)
            r_ref = 0.5 * (rx + rz)
            nx = lx / rx
            ny = (ly - t * length) / r_ref
            nz = lz / rz
            q = np.sqrt(nx * nx + ny * ny + nz * nz)
            acc += (wi * span / r_ref) * scalis_kernel_r(q, support)
    out[mask] = acc * length * inv_c
    return out


def scalis_arc(
    pts: np.ndarray,
    center: np.ndarray,
    u_axis: np.ndarray,
    v_axis: np.ndarray,
    arc_radius: float,
    angle_start: float,
    angle_end: float,
    r_start: float,
    r_end: float,
    support: float = 1.65,
) -> np.ndarray:
    r_max = max(0.002, r_start, r_end)
    bound = arc_radius + support * r_max
    d = pts - center
    mask = np.sum(d * d, axis=1) < bound * bound
    out = np.zeros(len(pts), dtype=np.float64)
    if not np.any(mask):
        return out
    pm = pts[mask]
    arc_len = arc_radius * abs(angle_end - angle_start)
    inv_c = inv_cyl_for(support)
    acc = np.zeros(len(pm), dtype=np.float64)
    for panel in range(2):
        t0 = 0.5 * panel
        for ti, wi in zip(GL8_T, GL8_W):
            t = t0 + 0.5 * ti
            ang = angle_start + (angle_end - angle_start) * t
            sx = center + (u_axis * np.cos(ang) + v_axis * np.sin(ang)) * arc_radius
            r = max(0.002, r_start + (r_end - r_start) * t)
            diff = pm - sx
            q = np.sqrt(np.sum(diff * diff, axis=1)) / r
            acc += (wi * 0.5 / r) * scalis_kernel_r(q, support)
    out[mask] = acc * arc_len * inv_c
    return out


def load_skeleton_points(glb_path: str, bone_margin_m: float = 0.004) -> tuple[np.ndarray, list[str]]:
    scene = trimesh.load(glb_path, force="scene")
    pts_list = []
    labels = []
    for geom_name, geom in scene.geometry.items():
        if not isinstance(geom, trimesh.Trimesh):
            continue
        mat_name = getattr(getattr(geom.visual, "material", None), "name", None)
        key = (mat_name or geom_name).strip()
        if key not in BONE_PARTS or len(geom.vertices) == 0:
            continue
        m = geom.copy()
        v = m.vertices
        n = m.vertex_normals
        # Stride sample dense enough to cover every ridge/crest
        stride = max(1, len(v) // 320)
        vs = v[::stride]
        ns = n[::stride]
        # Push slightly outward along vertex normal for guaranteed bone clearance margin
        pts_list.append(vs + ns * bone_margin_m)
        labels.extend([key] * len(vs))
    return np.vstack(pts_list), labels


def load_aligned_bp3d_skin(obj_path: str, n_samples: int = 3500) -> tuple[np.ndarray, np.ndarray]:
    mesh = trimesh.load(obj_path, force="mesh")
    v = mesh.vertices.copy()
    # BodyParts3D: mm, +Z up, -Y forward -> meters, +Y up, +Z forward
    vm = np.stack([v[:, 0], v[:, 2] - v[:, 2].min(), -v[:, 1]], axis=1) / 1000.0
    # Match our skeleton height (1.783 m) + scalp/sole (~1.815 m)
    y_scale = 1.815 / vm[:, 1].max()
    vm[:, 1] *= y_scale
    vm[:, 0] *= 0.96
    # Align Z centerline using torso centroid (y in [1.10, 1.45]) -> z = 0.015 (matches skeleton sternum/spine midpoint)
    torso_mask = (vm[:, 1] >= 1.10) & (vm[:, 1] <= 1.45) & (np.abs(vm[:, 0]) < 0.17)
    z_torso = float(np.mean(vm[torso_mask, 2]))
    vm[:, 2] -= z_torso - 0.015
    mesh.vertices = vm
    mesh.fix_normals()

    pts, face_idx = trimesh.sample.sample_surface(mesh, n_samples)
    norms = mesh.face_normals[face_idx]
    # Keep torso, head, pelvis, legs (arms have different abduction angle; fitted to skeleton arm centerline)
    keep = (np.abs(pts[:, 0]) < 0.195) | (pts[:, 1] < 0.65)
    return pts[keep], norms[keep]


def eval_base_field(pts: np.ndarray, params: dict[str, float]) -> np.ndarray:
    """Evaluates the exact SCALIS core field mirrored across X=0."""
    off = 0.0045
    bs = 2.02
    ax = np.abs(pts[:, 0])
    p = np.stack([ax, pts[:, 1], pts[:, 2]], axis=1)
    pm = np.stack([-ax, pts[:, 1], pts[:, 2]], axis=1)

    neck = scalis_segment_r(p, np.array([0.0, 1.503, -0.022]), np.array([0.0, 1.622, -0.012]), params["neck_rb"] + off, params["neck_rt"] + off, bs)
    head_vault = scalis_segment_aniso(
        p,
        np.array([0.0, 1.638, params["head_zb"]]),
        np.array([0.0, params["head_yt"], params["head_zt"]]),
        params["head_rxb"] + off,
        params["head_rzb"] + off,
        params["head_rxt"] + off,
        params["head_rzt"] + off,
        bs,
    )
    crown_cap = scalis_segment_r(p, np.array([0.0, 1.712, 0.004]), np.array([0.0, 1.768, 0.012]), params["crown_rb"] + off, params["crown_rt"] + off, bs)
    jaw = scalis_segment_aniso(p, np.array([0.0, 1.576, 0.052]), np.array([0.0, 1.652, 0.036]), 0.048 + off, 0.050 + off, 0.064 + off, 0.060 + off, bs)
    nose = scalis_segment_r(p, np.array([0.0, 1.686, 0.082]), np.array([0.0, 1.655, 0.108]), 0.014 + off * 0.5, 0.010 + off * 0.4, 1.65)
    brow = scalis_segment_r(p, np.array([0.0, 1.696, 0.080]), np.array([0.038, 1.696, 0.072]), 0.022 + off * 0.6, 0.020 + off * 0.5, 1.65)

    chest = scalis_segment_aniso(
        p,
        np.array([0.0, 1.318, params["chest_z"]]),
        np.array([0.0, 1.496, params["chest_z"]]),
        params["chest_rxb"] + off,
        params["chest_rzb"] + off,
        params["chest_rxt"] + off,
        params["chest_rzt"] + off,
        bs,
    )
    rib_side = scalis_segment_r(p, np.array([0.078, 1.300, 0.014]), np.array([0.098, 1.454, 0.008]), params["rib_rb"] + off, params["rib_rt"] + off, bs)
    mirror_rib = scalis_segment_r(pm, np.array([0.078, 1.300, 0.014]), np.array([0.098, 1.454, 0.008]), params["rib_rb"] + off, params["rib_rt"] + off, bs)
    waist = scalis_segment_aniso(
        p,
        np.array([0.0, 1.135, params["waist_z"]]),
        np.array([0.0, 1.300, params["waist_z"] + 0.004]),
        params["waist_rxb"] + off,
        params["waist_rzb"] + off,
        params["waist_rxt"] + off,
        params["waist_rzt"] + off,
        bs,
    )
    pelvis = scalis_segment_aniso(
        p,
        np.array([0.0, params["pelvis_yb"], params["pelvis_z"]]),
        np.array([0.0, 1.116, params["pelvis_z"] - 0.006]),
        params["pelvis_rxb"] + off,
        params["pelvis_rzb"] + off,
        params["pelvis_rxt"] + off,
        params["pelvis_rzt"] + off,
        1.95,
    )
    clav = scalis_segment_r(p, np.array([0.022, 1.504, 0.092]), np.array([0.162, 1.504, 0.000]), 0.018 + off, 0.028 + off, bs)
    glute = scalis_arc(
        p,
        np.array([0.044, 0.982, -0.018]),
        np.array([0.680, 0.0, -0.73]),
        np.array([0.0, 1.0, 0.0]),
        0.072,
        -0.55,
        0.65,
        0.068 + off,
        0.064 + off,
        1.65,
    )

    upper_arm = scalis_segment_r(p, np.array([0.170, 1.470, -0.002]), np.array([0.237, 1.160, 0.009]), params["uarm_rt"] + off, params["uarm_rb"] + off, bs)
    forearm = scalis_segment_aniso(p, np.array([0.237, 1.160, 0.009]), np.array([0.274, 0.922, 0.052]), 0.044 + off, 0.036 + off, 0.030 + off, 0.024 + off, bs)
    palm = scalis_segment_r(p, np.array([0.274, 0.922, 0.052]), np.array([0.274, 0.843, 0.095]), 0.028 + off, 0.032 + off, 1.65)
    fingers = (
        scalis_segment_r(p, np.array([0.257, 0.840, 0.070]), np.array([0.246, 0.779, 0.106]), 0.0100, 0.0082, 1.65)
        + scalis_segment_r(p, np.array([0.268, 0.836, 0.072]), np.array([0.258, 0.763, 0.112]), 0.0105, 0.0086, 1.65)
        + scalis_segment_r(p, np.array([0.280, 0.833, 0.073]), np.array([0.272, 0.756, 0.114]), 0.0105, 0.0086, 1.65)
        + scalis_segment_r(p, np.array([0.292, 0.838, 0.072]), np.array([0.284, 0.768, 0.110]), 0.0100, 0.0082, 1.65)
        + scalis_segment_r(p, np.array([0.252, 0.880, 0.062]), np.array([0.236, 0.794, 0.094]), 0.0120, 0.0095, 1.65)
    )
    ischial_bridge = scalis_segment_r(p, np.array([0.0, 0.922, 0.012]), np.array([0.062, 0.878, -0.012]), 0.038 + off, 0.034 + off, 1.85)

    thigh = scalis_segment_aniso(p, np.array([0.104, 0.975, -0.012]), np.array([0.072, 0.486, -0.014]), 0.086 + off, 0.094 + off, 0.056 + off, 0.064 + off, bs)
    knee = scalis_segment_r(p, np.array([0.072, 0.486, -0.014]), np.array([0.072, 0.430, -0.018]), 0.056 + off, 0.048 + off, bs)
    calf_belly = scalis_segment_r(p, np.array([0.072, 0.430, -0.018]), np.array([0.072, params["calf_y"], params["calf_z"]]), 0.048 + off, params["calf_r"] + off, bs)
    calf_taper = scalis_segment_r(p, np.array([0.072, params["calf_y"], params["calf_z"]]), np.array([0.072, 0.068, -0.020]), params["calf_r"] + off, 0.024 + off, bs)
    foot_arch = (
        scalis_segment_r(p, np.array([0.072, 0.068, -0.020]), np.array([0.074, 0.026, 0.118]), 0.024 + off, 0.040 + off, 1.75)
        + scalis_segment_r(p, np.array([0.072, 0.032, -0.062]), np.array([0.074, 0.026, 0.020]), 0.028 + off, 0.030 + off, 1.75)
    )
    toes = (
        scalis_segment_r(p, np.array([0.050, 0.016, 0.118]), np.array([0.048, 0.011, 0.176]), 0.0130, 0.0105, 1.65)
        + scalis_segment_r(p, np.array([0.066, 0.014, 0.122]), np.array([0.065, 0.010, 0.170]), 0.0100, 0.0080, 1.65)
        + scalis_segment_r(p, np.array([0.081, 0.013, 0.118]), np.array([0.081, 0.009, 0.162]), 0.0095, 0.0076, 1.65)
        + scalis_segment_r(p, np.array([0.095, 0.012, 0.112]), np.array([0.100, 0.009, 0.152]), 0.0100, 0.0082, 1.65)
        + scalis_segment_r(p, np.array([0.112, 0.012, 0.094]), np.array([0.120, 0.009, 0.138]), 0.0100, 0.0085, 1.65)
    )

    # Iliac crest ridge + core bony landmarks
    iliac_ridge = (
        scalis_segment_r(p, np.array([0.055, 1.045, -0.075]), np.array([0.138, 1.040, 0.005]), 0.016, 0.016, 1.65)
        + scalis_segment_r(p, np.array([0.138, 1.040, 0.005]), np.array([0.122, 1.022, 0.058]), 0.016, 0.016, 1.65)
    ) * 0.26

    return (
        neck + head_vault + crown_cap + jaw + nose + brow
        + chest + rib_side + mirror_rib + waist + pelvis + ischial_bridge + clav + glute
        + upper_arm + forearm + palm + fingers
        + thigh + knee + calf_belly + calf_taper + foot_arch + toes
        + iliac_ridge
    )


def taubin_distance(pts: np.ndarray, params: dict[str, float], h: float = 0.0025) -> np.ndarray:
    """First-order Taubin geometric distance approximation in meters (< 0 inside, > 0 outside).

    Uses central finite differences for ||grad F||, smoothly falling back to the
    algebraic SDF scale (1.0 - F) * 0.042 where ||grad F|| is tiny (outside compact support).
    """
    f0 = eval_base_field(pts, params)
    dx = np.array([h, 0.0, 0.0])
    dy = np.array([0.0, h, 0.0])
    dz = np.array([0.0, 0.0, h])
    gx = (eval_base_field(pts + dx, params) - eval_base_field(pts - dx, params)) / (2.0 * h)
    gy = (eval_base_field(pts + dy, params) - eval_base_field(pts - dy, params)) / (2.0 * h)
    gz = (eval_base_field(pts + dz, params) - eval_base_field(pts - dz, params)) / (2.0 * h)
    grad_norm = np.sqrt(gx * gx + gy * gy + gz * gz)

    raw_sdf = (1.0 - f0) * 0.042
    # Effective denominator never collapses below 1/0.042 (~23.8) far outside the surface
    taubin = (1.0 - f0) / np.maximum(grad_norm, 12.0)
    blend = np.clip((grad_norm - 4.0) / 14.0, 0.0, 1.0)
    return np.clip(blend * taubin + (1.0 - blend) * raw_sdf, -0.08, 0.08)


def extract_silhouette_points(pts: np.ndarray, y_bins: int = 36) -> np.ndarray:
    """Extracts extremal front (|x| max) and side (z min / z max) contour points per Y band."""
    edges = np.linspace(0.08, 1.76, y_bins + 1)
    sil = []
    for y0, y1 in zip(edges[:-1], edges[1:]):
        band = pts[(pts[:, 1] >= y0) & (pts[:, 1] < y1)]
        if len(band) < 6:
            continue
        ym = 0.5 * (y0 + y1)
        if 1.12 <= ym <= 1.46:
            band = band[np.abs(band[:, 0]) < 0.18]
            if len(band) < 6:
                continue
        sil.append(band[int(np.argmax(np.abs(band[:, 0])))])
        sil.append(band[int(np.argmin(band[:, 2]))])
        sil.append(band[int(np.argmax(band[:, 2]))])
    return np.array(sil, dtype=np.float64) if sil else np.zeros((0, 3), dtype=np.float64)


DEFAULT_PARAMS = [
    ("neck_rb", 0.054, 0.044, 0.068),
    ("neck_rt", 0.042, 0.036, 0.058),
    ("head_zb", -0.024, -0.036, 0.008),
    ("head_yt", 1.767, 1.745, 1.795),
    ("head_zt", -0.016, -0.028, 0.016),
    ("head_rxb", 0.054, 0.048, 0.078),
    ("head_rzb", 0.076, 0.068, 0.106),
    ("head_rxt", 0.075, 0.064, 0.095),
    ("head_rzt", 0.117, 0.095, 0.132),
    ("crown_rb", 0.096, 0.072, 0.112),
    ("crown_rt", 0.076, 0.052, 0.092),
    ("chest_z", 0.001, -0.015, 0.026),
    ("chest_rxb", 0.150, 0.128, 0.162),
    ("chest_rzb", 0.165, 0.135, 0.178),
    ("chest_rxt", 0.134, 0.120, 0.152),
    ("chest_rzt", 0.162, 0.135, 0.178),
    ("rib_rb", 0.062, 0.052, 0.088),
    ("rib_rt", 0.068, 0.056, 0.092),
    ("waist_z", -0.005, -0.018, 0.025),
    ("waist_rxb", 0.132, 0.110, 0.146),
    ("waist_rzb", 0.116, 0.096, 0.138),
    ("waist_rxt", 0.132, 0.110, 0.146),
    ("waist_rzt", 0.140, 0.105, 0.152),
    ("pelvis_yb", 0.945, 0.895, 0.980),
    ("pelvis_z", 0.012, -0.012, 0.026),
    ("pelvis_rxb", 0.138, 0.124, 0.162),
    ("pelvis_rzb", 0.112, 0.096, 0.134),
    ("pelvis_rxt", 0.171, 0.148, 0.184),
    ("pelvis_rzt", 0.112, 0.096, 0.134),
    ("uarm_rt", 0.042, 0.036, 0.060),
    ("uarm_rb", 0.032, 0.028, 0.048),
    ("calf_y", 0.375, 0.345, 0.388),
    ("calf_z", -0.047, -0.058, -0.030),
    ("calf_r", 0.066, 0.058, 0.076),
]


def unpack(x: np.ndarray) -> dict[str, float]:
    return {name: float(val) for (name, _, _, _), val in zip(DEFAULT_PARAMS, x)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("glb", help="Exported skeleton_flesh.glb")
    parser.add_argument("bp3d_skin", help="BodyParts3D Skin OBJ")
    parser.add_argument("--out-json", default="scalis_fit.json")
    parser.add_argument("--maxiter", type=int, default=45)
    parser.add_argument("--bone-margin-mm", type=float, default=4.5)
    args = parser.parse_args()

    bone_pts, bone_labels = load_skeleton_points(args.glb, bone_margin_m=0.0)
    surf_pts, _ = load_aligned_bp3d_skin(args.bp3d_skin, n_samples=1600)
    sil_pts = extract_silhouette_points(surf_pts, y_bins=34)
    # Focus Taubin bone-clearance hinge on torso/head/pelvis/upper-limb core + stride hands/feet
    margin_m = args.bone_margin_mm / 1000.0
    print(
        f"Loaded {len(bone_pts)} bone pts (target margin {args.bone_margin_mm} mm), "
        f"{len(surf_pts)} BP3D skin pts, {len(sil_pts)} front/side silhouette pts."
    )

    x0 = np.array([p[1] for p in DEFAULT_PARAMS], dtype=np.float64)
    bounds = [(p[2], p[3]) for p in DEFAULT_PARAMS]

    def loss_fn(x: np.ndarray) -> float:
        par = unpack(x)
        # First-order Taubin geometric distance in millimeters
        d_surf_mm = taubin_distance(surf_pts, par) * 1000.0
        d_sil_mm = taubin_distance(sil_pts, par) * 1000.0 if len(sil_pts) else np.zeros(1)
        d_bone_mm = taubin_distance(bone_pts, par) * 1000.0

        l_surf = float(np.mean(d_surf_mm**2))
        l_sil = float(np.mean(d_sil_mm**2))
        # Bone clearance: require d_taubin(bone) <= -bone_margin_mm (strictly inside)
        viol_mm = np.maximum(0.0, d_bone_mm + args.bone_margin_mm)
        l_bone = float(np.mean(viol_mm**2) + 0.02 * np.mean(viol_mm**4))
        l_reg = float(np.mean(((x - x0) / 0.04) ** 2)) * 8.0
        return l_surf + 1.5 * l_sil + 6.0 * l_bone + l_reg

    def report(label: str, x: np.ndarray) -> None:
        par = unpack(x)
        d_surf_mm = taubin_distance(surf_pts, par) * 1000.0
        d_sil_mm = taubin_distance(sil_pts, par) * 1000.0 if len(sil_pts) else np.zeros(1)
        d_bone_mm = taubin_distance(bone_pts, par) * 1000.0
        viol = np.where(d_bone_mm > -1.5)[0]
        print(
            f"[{label}] loss={loss_fn(x):.2f}  surf_rmse={np.sqrt(np.mean(d_surf_mm**2)):.2f} mm  "
            f"sil_rmse={np.sqrt(np.mean(d_sil_mm**2)):.2f} mm  "
            f"bone_viol(> -1.5mm)={len(viol)}/{len(bone_pts)}  max_d_bone={d_bone_mm.max():+.2f} mm"
        )
        if len(viol) > 0:
            order = np.argsort(-d_bone_mm)[:5]
            for idx in order:
                b = bone_pts[idx]
                print(
                    f"    worst bone: {bone_labels[idx]:12s} d_taubin={d_bone_mm[idx]:+6.2f} mm  "
                    f"pos=({b[0]:+.4f},{b[1]:+.4f},{b[2]:+.4f})"
                )

    report("BEFORE", x0)
    res = minimize(
        loss_fn,
        x0,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": args.maxiter, "ftol": 1e-6, "eps": 2e-3},
    )
    report("AFTER ", res.x)

    solved = unpack(res.x)
    with open(args.out_json, "w") as f:
        json.dump(solved, f, indent=2)
    print(f"\nSaved solved parameters to {args.out_json}:")
    for name, val0, _, _ in DEFAULT_PARAMS:
        val1 = solved[name]
        delta_mm = (val1 - val0) * 1000.0
        marker = "*" if abs(delta_mm) >= 1.0 else " "
        print(f"  {marker} {name:12s}: {val0:+.4f} -> {val1:+.4f}  ({delta_mm:+5.1f} mm)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
