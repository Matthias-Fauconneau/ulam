#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "trimesh",
#     "numpy",
#     "scipy",
#     "rtree",
#     "networkx",
# ]
# ///
"""Quantitative anatomical audit for exported skeleton_flesh.glb models.

Exits with code 1 if any check fails, printing exact failing coordinates
and millimeter metrics:
  1. Bone-in-skin clearance (>= 1.5 mm inside skin mesh, reports worst 5)
  2. Axial slice ratios at Y = 0.08, 0.35, 0.49, 0.75, 0.97, 1.18, 1.42
  3. Sagittal calf profile (|x - 0.072| < 0.025, y in [0.07, 0.49])
  4. Carver-dent detector (isolated high-concavity spikes + degenerate/non-manifold tris)
"""

from __future__ import annotations

import argparse
import sys
import numpy as np
from scipy.spatial import cKDTree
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


def load_parts(glb_path: str) -> tuple[trimesh.Trimesh, dict[str, trimesh.Trimesh]]:
    scene = trimesh.load(glb_path, force="scene")
    parts: dict[str, trimesh.Trimesh] = {}
    for geom_name, geom in scene.geometry.items():
        if not isinstance(geom, trimesh.Trimesh):
            continue
        mat_name = None
        if getattr(geom.visual, "material", None) is not None:
            mat_name = getattr(geom.visual.material, "name", None)
        key = (mat_name or geom_name).strip()
        if key in parts:
            parts[key] = trimesh.util.concatenate([parts[key], geom])
        else:
            parts[key] = geom.copy()

    if "skin" not in parts:
        raise SystemExit(
            f"ERROR: 'skin' submesh not found in {glb_path}. "
            f"Found parts: {sorted(parts.keys())}"
        )
    skin = parts["skin"]
    skin.merge_vertices(merge_tex=True, merge_norm=True)
    skin.fix_normals()
    return skin, parts


def points_inside_ray_parity(skin: trimesh.Trimesh, query_pts: np.ndarray) -> np.ndarray:
    """Fast, exact +X ray-parity inside/outside test (immune to flipped triangle normals)."""
    tris = skin.triangles  # (F, 3, 3)
    v0, v1, v2 = tris[:, 0, :], tris[:, 1, :], tris[:, 2, :]
    ymin = np.minimum(np.minimum(v0[:, 1], v1[:, 1]), v2[:, 1])
    ymax = np.maximum(np.maximum(v0[:, 1], v1[:, 1]), v2[:, 1])
    zmin = np.minimum(np.minimum(v0[:, 2], v1[:, 2]), v2[:, 2])
    zmax = np.maximum(np.maximum(v0[:, 2], v1[:, 2]), v2[:, 2])

    inside = np.zeros(len(query_pts), dtype=bool)
    # Use tiny irrational offset to avoid grazing triangle edges/vertices exactly
    oy = 1.37e-6
    oz = 2.91e-6
    for i, (qx, qy, qz) in enumerate(query_pts):
        py = qy + oy
        pz = qz + oz
        cand = (ymin <= py) & (ymax >= py) & (zmin <= pz) & (zmax >= pz)
        if not np.any(cand):
            continue
        a, b, c = v0[cand], v1[cand], v2[cand]
        dy1 = b[:, 1] - a[:, 1]
        dz1 = b[:, 2] - a[:, 2]
        dy2 = c[:, 1] - a[:, 1]
        dz2 = c[:, 2] - a[:, 2]
        det = dy1 * dz2 - dy2 * dz1
        valid = np.abs(det) > 1e-12
        if not np.any(valid):
            continue
        inv_det = 1.0 / det[valid]
        ry = py - a[valid, 1]
        rz = pz - a[valid, 2]
        u = (ry * dz2[valid] - dy2[valid] * rz) * inv_det
        v = (dy1[valid] * rz - ry * dz1[valid]) * inv_det
        hit = (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0)
        if not np.any(hit):
            continue
        ax = a[valid, 0][hit]
        bx = b[valid, 0][hit]
        cx = c[valid, 0][hit]
        hx = ax + u[hit] * (bx - ax) + v[hit] * (cx - ax)
        inside[i] = (int(np.sum(hx > qx)) % 2) == 1
    return inside


def signed_distance_fast(skin: trimesh.Trimesh, query_pts: np.ndarray) -> np.ndarray:
    """Exact signed distance (< 0 inside, > 0 outside) via closest point + +X ray parity."""
    _, dists, _ = trimesh.proximity.closest_point(skin, query_pts)
    inside = points_inside_ray_parity(skin, query_pts)
    signs = np.where(inside, -1.0, 1.0)
    return dists * signs


def check_bone_clearance(
    skin: trimesh.Trimesh,
    parts: dict[str, trimesh.Trimesh],
    min_clearance_m: float = 0.0015,
    max_samples: int = 8000,
) -> tuple[bool, list[str]]:
    lines: list[str] = []
    bone_pts_list = []
    bone_labels = []
    for name, mesh in parts.items():
        if name in BONE_PARTS and len(mesh.vertices) > 0:
            bone_pts_list.append(mesh.vertices)
            bone_labels.extend([name] * len(mesh.vertices))
    if not bone_pts_list:
        return False, ["FAIL [1. Bone-in-skin clearance]: no skeleton parts found in GLB."]

    bone_pts = np.vstack(bone_pts_list)
    bone_labels_arr = np.array(bone_labels)

    # Pre-filter with KDTree to focus exact proximity queries on all vertices near/outside the skin
    skin_tree = cKDTree(skin.vertices)
    approx_d, _ = skin_tree.query(bone_pts, k=1)

    if len(bone_pts) > max_samples:
        # Always include the closest/riskiest vertices + uniform sample
        worst_idx = np.argsort(approx_d)[: max_samples // 2]
        stride = max(1, len(bone_pts) // (max_samples // 2))
        unif_idx = np.arange(0, len(bone_pts), stride)
        idx = np.unique(np.concatenate([worst_idx, unif_idx]))
    else:
        idx = np.arange(len(bone_pts))

    pts = bone_pts[idx]
    lbls = bone_labels_arr[idx]
    sdist = signed_distance_fast(skin, pts)

    violations = np.where(sdist >= -min_clearance_m)[0]
    order = np.argsort(-sdist)  # largest (most outside) first
    worst5 = order[:5]

    passed = len(violations) == 0
    status = "PASS" if passed else "FAIL"
    lines.append(
        f"{status} [1. Bone-in-skin clearance]: "
        f"{len(violations)}/{len(pts)} sampled bone verts violate sd < {-min_clearance_m*1000:.1f} mm "
        f"(max sd = {sdist[worst5[0]]*1000:+.2f} mm, min sd = {np.min(sdist)*1000:+.2f} mm)"
    )
    lines.append("  Worst 5 vertices:")
    for wi in worst5:
        x, y, z = pts[wi]
        lines.append(
            f"    - {lbls[wi]:12s} sd={sdist[wi]*1000:+7.2f} mm  "
            f"pos=({x:+.4f}, {y:+.4f}, {z:+.4f})"
        )
    return passed, lines


def slice_metrics(skin: trimesh.Trimesh, y: float) -> dict[str, float] | None:
    segs = trimesh.intersections.mesh_plane(
        skin, plane_normal=[0.0, 1.0, 0.0], plane_origin=[0.0, y, 0.0]
    )
    if segs is None or len(segs) == 0:
        return None
    pts = segs.reshape(-1, 3)

    # Filter torso vs hanging arms when computing chest/waist/hip width
    if y >= 1.12 and y <= 1.46:
        torso = pts[np.abs(pts[:, 0]) < 0.165]
    elif y >= 0.90 and y < 1.12:
        torso = pts[np.abs(pts[:, 0]) < 0.185]
    else:
        torso = pts

    if len(torso) < 4:
        torso = pts

    width = float(np.max(torso[:, 0]) - np.min(torso[:, 0]))
    depth = float(np.max(torso[:, 2]) - np.min(torso[:, 2]))

    # Girth estimate (for single leg on left side x > 0 when y < 0.80)
    if y < 0.80:
        left_segs = [s for s in segs if (s[0, 0] > 0.0 and s[1, 0] > 0.0)]
        girth = float(sum(np.linalg.norm(s[1] - s[0]) for s in left_segs))
    else:
        girth = float(sum(np.linalg.norm(s[1] - s[0]) for s in segs))

    return {
        "y": y,
        "width_mm": width * 1000.0,
        "depth_mm": depth * 1000.0,
        "girth_mm": girth * 1000.0,
    }


def check_axial_ratios(skin: trimesh.Trimesh) -> tuple[bool, list[str]]:
    ys = [0.08, 0.35, 0.49, 0.75, 0.97, 1.18, 1.42]
    data: dict[float, dict[str, float]] = {}
    lines: list[str] = ["Axial slice measurements (torso-isolated width/depth above hip):"]
    for y in ys:
        m = slice_metrics(skin, y)
        if m is None:
            lines.append(f"  Y={y:.2f} m: NO INTERSECTION")
            continue
        data[y] = m
        lines.append(
            f"  Y={y:.2f} m: width={m['width_mm']:6.1f} mm  "
            f"depth={m['depth_mm']:6.1f} mm  girth={m['girth_mm']:6.1f} mm"
        )

    all_ok = True
    checks = []
    if 0.97 in data and 1.18 in data and data[1.18]["width_mm"] > 0:
        ratio = data[0.97]["width_mm"] / data[1.18]["width_mm"]
        ok = 1.15 <= ratio <= 1.38
        all_ok &= ok
        checks.append(
            f"  {'PASS' if ok else 'FAIL'} hip_width/waist_width (Y=0.97/1.18) = {ratio:.3f} (target [1.15, 1.38])"
        )
    else:
        all_ok = False
        checks.append("  FAIL hip_width/waist_width: missing slice")

    if 1.42 in data and data[1.42]["depth_mm"] > 0:
        ratio = data[1.42]["width_mm"] / data[1.42]["depth_mm"]
        ok = 1.20 <= ratio <= 1.48
        all_ok &= ok
        checks.append(
            f"  {'PASS' if ok else 'FAIL'} chest_width/chest_depth (Y=1.42) = {ratio:.3f} (target [1.20, 1.48])"
        )
    else:
        all_ok = False
        checks.append("  FAIL chest_width/chest_depth: missing slice")

    if 0.35 in data and 0.08 in data and data[0.08]["girth_mm"] > 0:
        ratio = data[0.35]["girth_mm"] / data[0.08]["girth_mm"]
        ok = ratio >= 1.45
        all_ok &= ok
        checks.append(
            f"  {'PASS' if ok else 'FAIL'} calf_girth/ankle_girth (Y=0.35/0.08) = {ratio:.3f} (target >= 1.45)"
        )
    else:
        all_ok = False
        checks.append("  FAIL calf_girth/ankle_girth: missing slice")

    header = f"{'PASS' if all_ok else 'FAIL'} [2. Axial slice ratios]:"
    return all_ok, [header] + lines + checks


def check_sagittal_calf(skin: trimesh.Trimesh) -> tuple[bool, list[str]]:
    v = skin.vertices
    mask = (np.abs(v[:, 0] - 0.072) < 0.025) & (v[:, 1] >= 0.07) & (v[:, 1] <= 0.49)
    band = v[mask]
    if len(band) == 0:
        return False, ["FAIL [3. Sagittal calf profile]: no vertices found in |x-0.072|<0.025, y in [0.07, 0.49]."]

    peak_idx = int(np.argmin(band[:, 2]))
    peak = band[peak_idx]
    peak_y, peak_z = float(peak[1]), float(peak[2])

    ankle_mask = (np.abs(v[:, 0] - 0.072) < 0.025) & (np.abs(v[:, 1] - 0.08) < 0.015)
    ankle = v[ankle_mask]
    if len(ankle) == 0:
        return False, ["FAIL [3. Sagittal calf profile]: no vertices found near ankle y=0.08."]
    ankle_z = float(np.min(ankle[:, 2]))

    protrusion_mm = (ankle_z - peak_z) * 1000.0
    ok_y = 0.32 <= peak_y <= 0.38
    ok_prot = protrusion_mm >= 16.0
    passed = ok_y and ok_prot

    lines = [
        f"{'PASS' if passed else 'FAIL'} [3. Sagittal calf profile]:",
        f"  posterior peak min(z)={peak_z*1000:+.1f} mm at y={peak_y:.3f} m "
        f"(pos=({peak[0]:+.4f}, {peak[1]:+.4f}, {peak[2]:+.4f}), target y in [0.32, 0.38]) -> {'PASS' if ok_y else 'FAIL'}",
        f"  ankle min(z) at y=0.08: {ankle_z*1000:+.1f} mm; "
        f"protrusion={protrusion_mm:+.1f} mm (target >= 16.0 mm) -> {'PASS' if ok_prot else 'FAIL'}",
    ]
    return passed, lines


def check_carver_dents_and_topology(skin: trimesh.Trimesh) -> tuple[bool, list[str]]:
    # 1. Degenerate & non-manifold triangles
    areas = skin.area_faces
    degen_count = int(np.sum(areas < 1e-10))

    edges = skin.edges_sorted
    _, counts = np.unique(edges, axis=0, return_counts=True)
    non_manifold_edges = int(np.sum(counts > 2))

    # 2. High-concavity spikes via discrete mean curvature (excluding midline cleft & finger/toe webs)
    v = skin.vertices
    curv = trimesh.curvature.discrete_mean_curvature_measure(skin, v, radius=0.018)

    # Exclude midline cleft (|x| < 0.028) and finger/toe web boxes
    is_midline = np.abs(v[:, 0]) < 0.028
    is_hand_web = (np.abs(v[:, 0]) > 0.23) & (v[:, 1] > 0.72) & (v[:, 1] < 0.86)
    is_foot_web = (v[:, 1] < 0.06) & (v[:, 2] > 0.07)
    check_mask = ~(is_midline | is_hand_web | is_foot_web)

    checked_curv = curv[check_mask]
    checked_verts = v[check_mask]

    # Negative mean curvature indicates concavity; flag extreme outliers beyond p0.5 and absolute threshold
    thresh = min(-0.0045, float(np.percentile(checked_curv, 0.2))) if len(checked_curv) else -0.0045
    spike_mask = checked_curv < thresh
    spike_indices = np.where(spike_mask)[0]
    worst_spikes = spike_indices[np.argsort(checked_curv[spike_indices])][:5]

    ok_topo = (degen_count == 0) and (non_manifold_edges == 0)
    ok_curv = len(spike_indices) <= 12
    passed = ok_topo and ok_curv

    lines = [
        f"{'PASS' if passed else 'FAIL'} [4. Carver-dent & topology detector]:",
        f"  degenerate triangles (area < 1e-10): {degen_count}",
        f"  non-manifold edges (> 2 incident tris): {non_manifold_edges}",
        f"  concavity outliers (curv < {thresh:.5f}, outside midline & finger/toe webs): "
        f"{len(spike_indices)}/{len(checked_curv)} verts",
    ]
    if len(worst_spikes) > 0:
        lines.append("  Worst concavity spikes:")
        for si in worst_spikes:
            x, y, z = checked_verts[si]
            lines.append(
                f"    - curv={checked_curv[si]:+.5f}  pos=({x:+.4f}, {y:+.4f}, {z:+.4f})"
            )
    return passed, lines


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit exported skeleton_flesh.glb anatomy.")
    parser.add_argument("glb", help="Path to exported .glb file (with include_skeleton=true, include_skin=true)")
    parser.add_argument("--min-clearance-mm", type=float, default=1.5, help="Minimum bone-in-skin clearance in mm (default: 1.5)")
    args = parser.parse_args()

    skin, parts = load_parts(args.glb)
    print(f"Loaded {args.glb}: skin={len(skin.vertices)} verts / {len(skin.faces)} tris, parts={sorted(parts.keys())}\n")

    results = [
        check_bone_clearance(skin, parts, min_clearance_m=args.min_clearance_mm / 1000.0),
        check_axial_ratios(skin),
        check_sagittal_calf(skin),
        check_carver_dents_and_topology(skin),
    ]

    all_passed = True
    for ok, lines in results:
        all_passed &= ok
        for line in lines:
            print(line)
        print()

    if all_passed:
        print("RESULT: ALL CHECKS PASSED")
        return 0
    print("RESULT: FAILED (one or more anatomical checks failed)")
    return 1


if __name__ == "__main__":
    sys.exit(main())
