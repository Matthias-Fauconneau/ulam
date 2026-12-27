#!/usr/bin/env python3
"""Static GLB structural audit (stdlib-only): checks materials, textures, PNG dimensions, and mesh attributes."""

import argparse
import json
import math
import struct
import sys
from collections import Counter
from pathlib import Path

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
GLB_MAGIC = b"glTF"
GLB_HEADER_LENGTH = 12
GLB_CHUNK_HEADER_LENGTH = 8
GLB_BIN_CHUNK_TYPE = b"BIN\x00"

COMPONENT_FORMATS = {
    5120: ("b", 1),
    5121: ("B", 1),
    5122: ("h", 2),
    5123: ("H", 2),
    5125: ("I", 4),
    5126: ("f", 4),
}

ACCESSOR_COMPONENT_COUNTS = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
}


def read_png_dimensions(image_bytes: bytes) -> tuple[int, int] | None:
    """Return (width, height) from a PNG IHDR chunk, or None if not a valid PNG."""
    if len(image_bytes) < 24:
        return None
    if image_bytes[:8] != PNG_SIGNATURE or image_bytes[12:16] != b"IHDR":
        return None
    width, height = struct.unpack_from(">II", image_bytes, 16)
    return width, height


def extract_binary_chunk(raw_bytes: bytes, json_chunk_length: int) -> bytes | None:
    """Return the GLB BIN chunk payload if present and structurally valid."""
    binary_header_offset = GLB_HEADER_LENGTH + GLB_CHUNK_HEADER_LENGTH + json_chunk_length
    if binary_header_offset + GLB_CHUNK_HEADER_LENGTH > len(raw_bytes):
        return None
    binary_chunk_length = struct.unpack_from("<I", raw_bytes, binary_header_offset)[0]
    binary_chunk_type = raw_bytes[binary_header_offset + 4 : binary_header_offset + 8]
    if binary_chunk_type != GLB_BIN_CHUNK_TYPE:
        return None
    binary_data_offset = binary_header_offset + GLB_CHUNK_HEADER_LENGTH
    if binary_data_offset + binary_chunk_length > len(raw_bytes):
        return None
    return raw_bytes[binary_data_offset : binary_data_offset + binary_chunk_length]


def get_texture_dimensions(
    texture_info: dict,
    textures: list[dict],
    images: list[dict],
    buffer_views: list[dict],
    binary_chunk: bytes | None,
    dimension_cache: dict[int, tuple[int, int] | None],
) -> tuple[int, int] | None:
    """Resolve PNG (width, height) for a glTF textureInfo object using the GLB BIN chunk."""
    if binary_chunk is None:
        return None
    texture_index = texture_info.get("index")
    if not isinstance(texture_index, int) or not (0 <= texture_index < len(textures)):
        return None
    image_index = textures[texture_index].get("source")
    if not isinstance(image_index, int) or not (0 <= image_index < len(images)):
        return None
    if image_index in dimension_cache:
        return dimension_cache[image_index]

    image = images[image_index]
    buffer_view_index = image.get("bufferView")
    dimensions: tuple[int, int] | None = None
    if isinstance(buffer_view_index, int) and 0 <= buffer_view_index < len(buffer_views):
        buffer_view = buffer_views[buffer_view_index]
        byte_offset = buffer_view.get("byteOffset", 0)
        byte_length = buffer_view.get("byteLength", 0)
        if isinstance(byte_offset, int) and isinstance(byte_length, int) and byte_offset >= 0 and byte_length > 0:
            if byte_offset + byte_length <= len(binary_chunk):
                dimensions = read_png_dimensions(binary_chunk[byte_offset : byte_offset + byte_length])

    dimension_cache[image_index] = dimensions
    return dimensions


def read_accessor(
    accessor_index: int | None,
    accessors: list[dict],
    buffer_views: list[dict],
    binary_chunk: bytes | None,
) -> list[tuple] | None:
    """Decode a glTF accessor from the GLB BIN chunk into a list of component tuples."""
    if binary_chunk is None or not isinstance(accessor_index, int):
        return None
    if not (0 <= accessor_index < len(accessors)):
        return None
    accessor = accessors[accessor_index]
    if "sparse" in accessor:
        return None
    buffer_view_index = accessor.get("bufferView")
    if not isinstance(buffer_view_index, int) or not (0 <= buffer_view_index < len(buffer_views)):
        return None

    component_info = COMPONENT_FORMATS.get(accessor.get("componentType"))
    component_count = ACCESSOR_COMPONENT_COUNTS.get(accessor.get("type"))
    element_count = accessor.get("count")
    if component_info is None or component_count is None or not isinstance(element_count, int) or element_count < 0:
        return None

    format_char, component_size = component_info
    element_size = component_size * component_count
    buffer_view = buffer_views[buffer_view_index]
    view_offset = buffer_view.get("byteOffset", 0)
    view_length = buffer_view.get("byteLength", 0)
    accessor_offset = accessor.get("byteOffset", 0)
    byte_stride = buffer_view.get("byteStride")
    if byte_stride is None:
        byte_stride = element_size

    if (
        not isinstance(view_offset, int)
        or not isinstance(view_length, int)
        or not isinstance(accessor_offset, int)
        or not isinstance(byte_stride, int)
        or view_offset < 0
        or view_length < 0
        or accessor_offset < 0
        or byte_stride < element_size
    ):
        return None

    start_offset = view_offset + accessor_offset
    if element_count == 0:
        return []
    last_element_end = start_offset + (element_count - 1) * byte_stride + element_size
    if last_element_end > view_offset + view_length or last_element_end > len(binary_chunk):
        return None

    element_struct = struct.Struct(f"<{component_count}{format_char}")
    return [
        element_struct.unpack_from(binary_chunk, start_offset + index * byte_stride)
        for index in range(element_count)
    ]


def check_primitive_geometry(
    name: str,
    primitive: dict,
    material: dict,
    alpha_mode: str,
    accessors: list[dict],
    buffer_views: list[dict],
    binary_chunk: bytes | None,
    soft_warnings: list[str],
    info_messages: list[str],
) -> None:
    """Run static normal and winding checks on a triangle primitive."""
    if primitive.get("mode", 4) != 4:
        return
    attributes = primitive.get("attributes", {})
    indices_index = primitive.get("indices")
    position_index = attributes.get("POSITION")
    if not isinstance(indices_index, int) or not isinstance(position_index, int):
        return

    raw_indices = read_accessor(indices_index, accessors, buffer_views, binary_chunk)
    positions = read_accessor(position_index, accessors, buffer_views, binary_chunk)
    if not raw_indices or not positions or len(raw_indices) < 3 or len(raw_indices) % 3 != 0:
        return

    vertex_count = len(positions)
    indices = [entry[0] for entry in raw_indices]
    if any(index < 0 or index >= vertex_count for index in indices):
        return

    normals_index = attributes.get("NORMAL")
    normals = (
        read_accessor(normals_index, accessors, buffer_views, binary_chunk)
        if isinstance(normals_index, int)
        else None
    )
    if normals is not None and len(normals) != vertex_count:
        normals = None

    extras = material.get("extras")
    has_transferred_normals = isinstance(extras, dict) and bool(extras.get("transferred_normals"))
    is_card_or_transferred = alpha_mode == "MASK" or has_transferred_normals
    is_opaque = alpha_mode == "OPAQUE"

    # Mesh centroid (mean of vertex positions)
    sum_x = sum_y = sum_z = 0.0
    for px, py, pz in positions:
        sum_x += px
        sum_y += py
        sum_z += pz
    center_x = sum_x / vertex_count
    center_y = sum_y / vertex_count
    center_z = sum_z / vertex_count

    edge_counts: Counter[tuple[int, int]] = Counter()
    signed_volume_six = 0.0
    valid_face_count = 0
    normal_disagree_count = 0
    outward_face_count = 0

    for tri_offset in range(0, len(indices), 3):
        i0 = indices[tri_offset]
        i1 = indices[tri_offset + 1]
        i2 = indices[tri_offset + 2]

        for first, second in ((i0, i1), (i1, i2), (i2, i0)):
            edge = (first, second) if first < second else (second, first)
            edge_counts[edge] += 1

        ax, ay, az = positions[i0]
        bx, by, bz = positions[i1]
        cx, cy, cz = positions[i2]

        # Signed volume contribution: a · (b × c)
        signed_volume_six += (
            ax * (by * cz - bz * cy)
            + ay * (bz * cx - bx * cz)
            + az * (bx * cy - by * cx)
        )

        # Geometric face normal: (b - a) × (c - a)
        abx, aby, abz = bx - ax, by - ay, bz - az
        acx, acy, acz = cx - ax, cy - ay, cz - az
        face_nx = aby * acz - abz * acy
        face_ny = abz * acx - abx * acz
        face_nz = abx * acy - aby * acx
        face_length = math.sqrt(face_nx * face_nx + face_ny * face_ny + face_nz * face_nz)
        if face_length < 1e-10:
            continue

        valid_face_count += 1

        if normals is not None:
            n0x, n0y, n0z = normals[i0]
            n1x, n1y, n1z = normals[i1]
            n2x, n2y, n2z = normals[i2]
            avg_nx = (n0x + n1x + n2x) / 3.0
            avg_ny = (n0y + n1y + n2y) / 3.0
            avg_nz = (n0z + n1z + n2z) / 3.0
            if avg_nx * face_nx + avg_ny * face_ny + avg_nz * face_nz < 0.0:
                normal_disagree_count += 1

        tri_cx = (ax + bx + cx) / 3.0 - center_x
        tri_cy = (ay + by + cy) / 3.0 - center_y
        tri_cz = (az + bz + cz) / 3.0 - center_z
        if face_nx * tri_cx + face_ny * tri_cy + face_nz * tri_cz > 0.0:
            outward_face_count += 1

    is_closed = bool(edge_counts) and all(count == 2 for count in edge_counts.values())
    signed_volume = signed_volume_six / 6.0

    if is_opaque and is_closed and signed_volume < -1e-6:
        soft_warnings.append(
            f"WARNING: primitive '{name}' is closed opaque mesh with negative signed volume ({signed_volume:.6f})"
            " (inverted winding)"
        )

    if valid_face_count > 0:
        if normals is not None:
            disagree_ratio = normal_disagree_count / valid_face_count
            if disagree_ratio > 0.20:
                percent = disagree_ratio * 100.0
                if is_card_or_transferred:
                    info_messages.append(
                        f"Info: primitive '{name}' has {percent:.1f}% ({normal_disagree_count}/{valid_face_count})"
                        " faces disagreeing with stored NORMAL (card/transferred normals)"
                    )
                else:
                    soft_warnings.append(
                        f"WARNING: primitive '{name}' has {percent:.1f}% ({normal_disagree_count}/{valid_face_count})"
                        " faces disagreeing with stored NORMAL"
                    )

        if is_opaque and not is_card_or_transferred:
            outward_ratio = outward_face_count / valid_face_count
            if outward_ratio < 0.25:
                percent = outward_ratio * 100.0
                soft_warnings.append(
                    f"WARNING: primitive '{name}' has only {percent:.1f}% ({outward_face_count}/{valid_face_count})"
                    " faces pointing outward from mesh centroid"
                )


def _segment_intersects_triangle(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    v0: tuple[float, float, float],
    v1: tuple[float, float, float],
    v2: tuple[float, float, float],
    epsilon: float = 1e-5,
) -> tuple[float, float, float] | None:
    """Return intersection point if open segment (p0, p1) strictly pierces triangle (v0, v1, v2)."""
    dx, dy, dz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    e1x, e1y, e1z = v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]
    e2x, e2y, e2z = v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]

    hx = dy * e2z - dz * e2y
    hy = dz * e2x - dx * e2z
    hz = dx * e2y - dy * e2x
    det = e1x * hx + e1y * hy + e1z * hz
    if -1e-12 < det < 1e-12:
        return None
    inv_det = 1.0 / det

    sx, sy, sz = p0[0] - v0[0], p0[1] - v0[1], p0[2] - v0[2]
    u = (sx * hx + sy * hy + sz * hz) * inv_det
    if u < epsilon or u > 1.0 - epsilon:
        return None

    qx = sy * e1z - sz * e1y
    qy = sz * e1x - sx * e1z
    qz = sx * e1y - sy * e1x
    v = (dx * qx + dy * qy + dz * qz) * inv_det
    if v < epsilon or u + v > 1.0 - epsilon:
        return None

    t = (e2x * qx + e2y * qy + e2z * qz) * inv_det
    if t <= epsilon or t >= 1.0 - epsilon:
        return None
    return (p0[0] + dx * t, p0[1] + dy * t, p0[2] + dz * t)


def _triangle_aabb(
    v0: tuple[float, float, float],
    v1: tuple[float, float, float],
    v2: tuple[float, float, float],
) -> tuple[float, float, float, float, float, float]:
    return (
        min(v0[0], v1[0], v2[0]),
        min(v0[1], v1[1], v2[1]),
        min(v0[2], v1[2], v2[2]),
        max(v0[0], v1[0], v2[0]),
        max(v0[1], v1[1], v2[1]),
        max(v0[2], v1[2], v2[2]),
    )


def _aabbs_overlap(
    a: tuple[float, float, float, float, float, float],
    b: tuple[float, float, float, float, float, float],
) -> bool:
    return (
        a[0] <= b[3] and a[3] >= b[0]
        and a[1] <= b[4] and a[4] >= b[1]
        and a[2] <= b[5] and a[5] >= b[2]
    )


def check_primitive_overlaps(
    overlap_pairs: list[tuple[str, str]],
    triangles_by_name: dict[str, list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], tuple[float, float, float, float, float, float]]]],
    hard_errors: list[str],
    info_messages: list[str],
) -> None:
    """Check named primitive pairs for intersecting triangles (edge-piercing test)."""
    for name_a, name_b in overlap_pairs:
        tris_a = triangles_by_name.get(name_a)
        tris_b = triangles_by_name.get(name_b)
        if not tris_a or not tris_b:
            missing = [n for n, t in ((name_a, tris_a), (name_b, tris_b)) if not t]
            hard_errors.append(
                f"WARNING: --check-overlap {name_a},{name_b} could not find geometry for: {', '.join(missing)}"
            )
            continue

        # Coarse AABB rejection before pairwise triangle tests
        min_ax = min(t[3][0] for t in tris_a)
        min_ay = min(t[3][1] for t in tris_a)
        min_az = min(t[3][2] for t in tris_a)
        max_ax = max(t[3][3] for t in tris_a)
        max_ay = max(t[3][4] for t in tris_a)
        max_az = max(t[3][5] for t in tris_a)
        box_a = (min_ax, min_ay, min_az, max_ax, max_ay, max_az)

        min_bx = min(t[3][0] for t in tris_b)
        min_by = min(t[3][1] for t in tris_b)
        min_bz = min(t[3][2] for t in tris_b)
        max_bx = max(t[3][3] for t in tris_b)
        max_by = max(t[3][4] for t in tris_b)
        max_bz = max(t[3][5] for t in tris_b)
        box_b = (min_bx, min_by, min_bz, max_bx, max_by, max_bz)

        hits = 0
        sample_hit: tuple[float, float, float] | None = None
        if _aabbs_overlap(box_a, box_b):
            filtered_a = [t for t in tris_a if _aabbs_overlap(t[3], box_b)]
            filtered_b = [t for t in tris_b if _aabbs_overlap(t[3], box_a)]
            for a0, a1, a2, ba in filtered_a:
                for b0, b1, b2, bb in filtered_b:
                    if not _aabbs_overlap(ba, bb):
                        continue
                    hit = (
                        _segment_intersects_triangle(a0, a1, b0, b1, b2)
                        or _segment_intersects_triangle(a1, a2, b0, b1, b2)
                        or _segment_intersects_triangle(a2, a0, b0, b1, b2)
                        or _segment_intersects_triangle(b0, b1, a0, a1, a2)
                        or _segment_intersects_triangle(b1, b2, a0, a1, a2)
                        or _segment_intersects_triangle(b2, b0, a0, a1, a2)
                    )
                    if hit is not None:
                        hits += 1
                        if sample_hit is None:
                            sample_hit = hit

        if hits > 0:
            sx, sy, sz = sample_hit if sample_hit is not None else (0.0, 0.0, 0.0)
            hard_errors.append(
                f"WARNING: overlap detected between '{name_a}' and '{name_b}': "
                f"{hits} intersecting triangle pair(s) (sample at {sx:.4f}, {sy:.4f}, {sz:.4f})"
            )
        else:
            info_messages.append(
                f"Info: no triangle overlap between '{name_a}' and '{name_b}'"
            )


def check_component_overlaps(
    component_names: list[str],
    triangles_by_name: dict[str, list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], tuple[float, float, float, float, float, float]]]],
    hard_errors: list[str],
    info_messages: list[str],
) -> None:
    """Split each named merged primitive into connected components and report intersecting pairs."""
    for name in component_names:
        tris = triangles_by_name.get(name)
        if not tris:
            hard_errors.append(
                f"WARNING: --check-self-overlap {name} could not find geometry"
            )
            continue

        parent = list(range(len(tris)))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        vert_owner: dict[tuple[int, int, int], int] = {}
        for ti, (a0, a1, a2, _) in enumerate(tris):
            for p in (a0, a1, a2):
                key = (round(p[0] * 10000), round(p[1] * 10000), round(p[2] * 10000))
                prev = vert_owner.get(key)
                if prev is None:
                    vert_owner[key] = ti
                else:
                    union(prev, ti)

        comps_map: dict[int, list[int]] = {}
        for ti in range(len(tris)):
            comps_map.setdefault(find(ti), []).append(ti)
        comp_lists = [[tris[i] for i in idxs] for idxs in comps_map.values() if len(idxs) >= 4]
        comp_boxes = [
            (
                min(t[3][0] for t in c),
                min(t[3][1] for t in c),
                min(t[3][2] for t in c),
                max(t[3][3] for t in c),
                max(t[3][4] for t in c),
                max(t[3][5] for t in c),
            )
            for c in comp_lists
        ]

        clip_pairs = 0
        for ci in range(len(comp_lists)):
            box_a = comp_boxes[ci]
            for cj in range(ci + 1, len(comp_lists)):
                box_b = comp_boxes[cj]
                if not _aabbs_overlap(box_a, box_b):
                    continue
                filt_a = [t for t in comp_lists[ci] if _aabbs_overlap(t[3], box_b)]
                filt_b = [t for t in comp_lists[cj] if _aabbs_overlap(t[3], box_a)]
                hits = 0
                sample_hit: tuple[float, float, float] | None = None
                for a0, a1, a2, ba in filt_a:
                    for b0, b1, b2, bb in filt_b:
                        if not _aabbs_overlap(ba, bb):
                            continue
                        hit = (
                            _segment_intersects_triangle(a0, a1, b0, b1, b2)
                            or _segment_intersects_triangle(a1, a2, b0, b1, b2)
                            or _segment_intersects_triangle(a2, a0, b0, b1, b2)
                            or _segment_intersects_triangle(b0, b1, a0, a1, a2)
                            or _segment_intersects_triangle(b1, b2, a0, a1, a2)
                            or _segment_intersects_triangle(b2, b0, a0, a1, a2)
                        )
                        if hit is not None:
                            hits += 1
                            if sample_hit is None:
                                sample_hit = hit
                if hits > 0:
                    clip_pairs += 1
                    sx, sy, sz = sample_hit if sample_hit is not None else (0.0, 0.0, 0.0)
                    hard_errors.append(
                        f"WARNING: self-overlap detected in '{name}' between component {ci} and component {cj}: "
                        f"{hits} intersecting triangle pair(s) (sample at {sx:.4f}, {sy:.4f}, {sz:.4f})"
                    )
        if clip_pairs == 0:
            info_messages.append(
                f"Info: no self-overlap among {len(comp_lists)} component(s) in '{name}'"
            )


def _weight_total_variation(weights_a: dict[int, float], weights_b: dict[int, float]) -> float:
    """Total-variation distance in [0, 1] between two normalized joint weight maps."""
    keys = set(weights_a) | set(weights_b)
    return 0.5 * sum(abs(weights_a.get(k, 0.0) - weights_b.get(k, 0.0)) for k in keys)


def _format_joint(joint_index: int, joint_names: list[str]) -> str:
    if 0 <= joint_index < len(joint_names) and joint_names[joint_index]:
        return f"{joint_names[joint_index]}({joint_index})"
    return str(joint_index)


def check_skin_binding_consistency(
    skinned_samples: list[tuple[str, tuple[float, float, float], dict[int, float], int]],
    joint_names: list[str],
    soft_warnings: list[str],
    cell_size: float = 0.025,
    tv_threshold: float = 0.70,
) -> None:
    """Flag spatially close vertices whose skinning bindings disagree radically."""
    if not skinned_samples or cell_size <= 0.0:
        return
    inv_cell = 1.0 / cell_size
    # Deduplicate per (cell, primitive, dominant_joint) so even 500k-vertex models audit quickly.
    cells: dict[tuple[int, int, int], dict[tuple[str, int], tuple[tuple[float, float, float], dict[int, float]]]] = {}
    for prim_name, pos, weights, dominant_joint in skinned_samples:
        key = (
            math.floor(pos[0] * inv_cell),
            math.floor(pos[1] * inv_cell),
            math.floor(pos[2] * inv_cell),
        )
        bucket = cells.setdefault(key, {})
        entry_key = (prim_name, dominant_joint)
        if entry_key not in bucket:
            bucket[entry_key] = (pos, weights)

    max_dist_sq = cell_size * cell_size
    # Aggregate by unordered (prim_a, joint_a, prim_b, joint_b) pair.
    mismatches: dict[tuple[tuple[str, int], tuple[str, int]], tuple[int, float, float, tuple[float, float, float]]] = {}
    for bucket in cells.values():
        if len(bucket) < 2:
            continue
        items = list(bucket.items())
        for idx_a in range(len(items)):
            (prim_a, joint_a), (pos_a, weights_a) = items[idx_a]
            for idx_b in range(idx_a + 1, len(items)):
                (prim_b, joint_b), (pos_b, weights_b) = items[idx_b]
                if joint_a == joint_b:
                    continue
                dx = pos_a[0] - pos_b[0]
                dy = pos_a[1] - pos_b[1]
                dz = pos_a[2] - pos_b[2]
                dist_sq = dx * dx + dy * dy + dz * dz
                if dist_sq > max_dist_sq:
                    continue
                tv = _weight_total_variation(weights_a, weights_b)
                if tv < tv_threshold:
                    continue
                pair_a = (prim_a, joint_a)
                pair_b = (prim_b, joint_b)
                pair_key = (pair_a, pair_b) if pair_a <= pair_b else (pair_b, pair_a)
                dist = math.sqrt(dist_sq)
                prev = mismatches.get(pair_key)
                if prev is None:
                    mid = (
                        0.5 * (pos_a[0] + pos_b[0]),
                        0.5 * (pos_a[1] + pos_b[1]),
                        0.5 * (pos_a[2] + pos_b[2]),
                    )
                    mismatches[pair_key] = (1, dist, tv, mid)
                else:
                    count, min_dist, max_tv, mid = prev
                    if dist < min_dist:
                        mid = (
                            0.5 * (pos_a[0] + pos_b[0]),
                            0.5 * (pos_a[1] + pos_b[1]),
                            0.5 * (pos_a[2] + pos_b[2]),
                        )
                        min_dist = dist
                    mismatches[pair_key] = (count + 1, min_dist, max(max_tv, tv), mid)

    for ((prim_a, joint_a), (prim_b, joint_b)), (count, min_dist, max_tv, mid) in sorted(
        mismatches.items(), key=lambda item: -item[1][0]
    ):
        ja = _format_joint(joint_a, joint_names)
        jb = _format_joint(joint_b, joint_names)
        soft_warnings.append(
            f"WARNING: skin binding mismatch: '{prim_a}' [{ja}] vs '{prim_b}' [{jb}]"
            f" ({count} close cell(s), min_dist={min_dist:.4f}, tv={max_tv:.2f},"
            f" sample at {mid[0]:.3f}, {mid[1]:.3f}, {mid[2]:.3f})"
        )


def audit_glb(
    model_path: Path,
    quiet: bool = False,
    strict: bool = False,
    overlap_pairs: list[tuple[str, str]] | None = None,
    self_overlap_names: list[str] | None = None,
    skin_radius: float = 0.025,
) -> int:
    """Inspect a GLB file; return 1 on hard errors (or soft warnings when strict=True)."""
    if not model_path.is_file():
        print(f"Error: file not found: {model_path}", file=sys.stderr)
        return 2
    raw_bytes = model_path.read_bytes()
    if len(raw_bytes) < GLB_HEADER_LENGTH + GLB_CHUNK_HEADER_LENGTH or raw_bytes[0:4] != GLB_MAGIC:
        print(f"Error: not a valid binary .glb file: {model_path}", file=sys.stderr)
        return 2
    json_chunk_length = struct.unpack_from("<I", raw_bytes, GLB_HEADER_LENGTH)[0]
    json_data_offset = GLB_HEADER_LENGTH + GLB_CHUNK_HEADER_LENGTH
    if json_data_offset + json_chunk_length > len(raw_bytes):
        print(f"Error: truncated GLB JSON chunk: {model_path}", file=sys.stderr)
        return 2

    gltf = json.loads(raw_bytes[json_data_offset : json_data_offset + json_chunk_length])
    binary_chunk = extract_binary_chunk(raw_bytes, json_chunk_length)

    materials = gltf.get("materials", [])
    meshes = gltf.get("meshes", [])
    nodes = gltf.get("nodes", [])
    skins = gltf.get("skins", [])
    textures = gltf.get("textures", [])
    images = gltf.get("images", [])
    accessors = gltf.get("accessors", [])
    buffer_views = gltf.get("bufferViews", [])
    dimension_cache: dict[int, tuple[int, int] | None] = {}

    hard_errors: list[str] = []
    soft_warnings: list[str] = []
    info_messages: list[str] = []
    unused_uv_primitives: list[str] = []

    has_skins = bool(skins)
    mesh_skin_joint_counts: dict[int, int] = {}
    joint_names: list[str] = []
    if has_skins:
        primary_joints = skins[0].get("joints", [])
        for j_node_idx in primary_joints:
            if isinstance(j_node_idx, int) and 0 <= j_node_idx < len(nodes):
                joint_names.append(nodes[j_node_idx].get("name", f"joint_{j_node_idx}"))
            else:
                joint_names.append("")
        for node_index, node in enumerate(nodes):
            mesh_index = node.get("mesh")
            if not isinstance(mesh_index, int):
                continue
            skin_index = node.get("skin")
            node_name = node.get("name", f"node{node_index}")
            if not isinstance(skin_index, int) or not (0 <= skin_index < len(skins)):
                hard_errors.append(
                    f"WARNING: mesh node '{node_name}' (mesh {mesh_index}) is NOT bound to a valid skin"
                )
            else:
                joints = skins[skin_index].get("joints", [])
                mesh_skin_joint_counts[mesh_index] = len(joints)

    skinned_samples: list[tuple[str, tuple[float, float, float], dict[int, float], int]] = []

    if not quiet:
        skin_summary = f", {len(skins)} skins" if has_skins else ""
        print(f"GLB audit: {model_path} ({len(materials)} materials, {len(meshes)} meshes{skin_summary})")

    checked_material_indices: set[int] = set()
    requested_overlap_names: set[str] = {
        name for pair in (overlap_pairs or []) for name in pair
    } | set(self_overlap_names or [])
    triangles_by_name: dict[str, list] = {}

    for mesh_index, mesh in enumerate(meshes):
        for primitive_index, primitive in enumerate(mesh.get("primitives", [])):
            attributes = primitive.get("attributes", {})
            has_texcoord = "TEXCOORD_0" in attributes
            has_normal = "NORMAL" in attributes
            has_tangent = "TANGENT" in attributes
            has_joints = "JOINTS_0" in attributes
            has_weights = "WEIGHTS_0" in attributes
            material_index = primitive.get("material")
            has_valid_material = isinstance(material_index, int) and 0 <= material_index < len(materials)
            material = materials[material_index] if has_valid_material else {}
            name = material.get("name", f"mesh{mesh_index}_prim{primitive_index}")
            alpha_mode = material.get("alphaMode", "OPAQUE")
            alpha_cutoff = material.get("alphaCutoff")
            pbr = material.get("pbrMetallicRoughness", {})

            slot_entries = [
                ("base", pbr.get("baseColorTexture")),
                ("mr", pbr.get("metallicRoughnessTexture")),
                ("normal", material.get("normalTexture")),
                ("occ", material.get("occlusionTexture")),
                ("emissive", material.get("emissiveTexture")),
            ]
            bound_slots = [(label, info) for label, info in slot_entries if isinstance(info, dict)]
            slot_labels = [label for label, _ in bound_slots]

            slot_dimensions: dict[str, tuple[int, int]] = {}
            texture_descriptions: list[str] = []
            for label, texture_info in bound_slots:
                dimensions = get_texture_dimensions(
                    texture_info,
                    textures,
                    images,
                    buffer_views,
                    binary_chunk,
                    dimension_cache,
                )
                if dimensions is not None:
                    slot_dimensions[label] = dimensions
                    texture_descriptions.append(f"{label}({dimensions[0]}x{dimensions[1]})")
                else:
                    texture_descriptions.append(label)

            if not quiet:
                cutoff_text = f" cutoff={alpha_cutoff:.3f}" if isinstance(alpha_cutoff, (int, float)) else ""
                textures_text = ",".join(texture_descriptions) if texture_descriptions else "none"
                skin_text = ""
                if has_skins:
                    skin_text = f" skin={'yes' if (has_joints and has_weights) else 'NO'}"
                print(
                    f"  - {name}: alpha={alpha_mode}{cutoff_text}"
                    f" uv={'yes' if has_texcoord else 'NO'}{skin_text}"
                    f" textures=[{textures_text}]"
                )

            if has_skins:
                if not has_joints or not has_weights:
                    missing = [
                        attr for attr, present in (("JOINTS_0", has_joints), ("WEIGHTS_0", has_weights)) if not present
                    ]
                    hard_errors.append(
                        f"WARNING: primitive '{name}' is unskinned (missing {', '.join(missing)})"
                    )
                else:
                    joint_rows = read_accessor(attributes.get("JOINTS_0"), accessors, buffer_views, binary_chunk)
                    weight_rows = read_accessor(attributes.get("WEIGHTS_0"), accessors, buffer_views, binary_chunk)
                    positions = read_accessor(attributes.get("POSITION"), accessors, buffer_views, binary_chunk)
                    expected_count = len(positions) if positions is not None else None
                    max_joints = mesh_skin_joint_counts.get(mesh_index)
                    if joint_rows is None or weight_rows is None:
                        hard_errors.append(
                            f"WARNING: primitive '{name}' has unreadable JOINTS_0/WEIGHTS_0 accessors"
                        )
                    elif expected_count is not None and (
                        len(joint_rows) != expected_count or len(weight_rows) != expected_count
                    ):
                        hard_errors.append(
                            f"WARNING: primitive '{name}' JOINTS_0/WEIGHTS_0 count mismatch"
                            f" (joints={len(joint_rows)}, weights={len(weight_rows)}, positions={expected_count})"
                        )
                    else:
                        zero_weight_verts = 0
                        bad_sum_verts = 0
                        oob_joint_verts = 0
                        used_joints: set[int] = set()
                        for v_idx, (jrow, wrow) in enumerate(zip(joint_rows, weight_rows)):
                            weight_sum = sum(wrow)
                            if weight_sum <= 1e-6:
                                zero_weight_verts += 1
                            elif abs(weight_sum - 1.0) > 0.02:
                                bad_sum_verts += 1
                            weight_map: dict[int, float] = {}
                            dom_joint = 0
                            dom_weight = -1.0
                            for j_idx, w_val in zip(jrow, wrow):
                                if w_val > 1e-6:
                                    ji = int(j_idx)
                                    used_joints.add(ji)
                                    weight_map[ji] = weight_map.get(ji, 0.0) + w_val
                                    if weight_map[ji] > dom_weight:
                                        dom_weight = weight_map[ji]
                                        dom_joint = ji
                                    if max_joints is not None and not (0 <= j_idx < max_joints):
                                        oob_joint_verts += 1
                            if positions is not None and weight_map and weight_sum > 1e-6:
                                inv_sum = 1.0 / weight_sum
                                norm_map = {k: v * inv_sum for k, v in weight_map.items()}
                                skinned_samples.append((name, positions[v_idx], norm_map, dom_joint))
                        if zero_weight_verts > 0:
                            hard_errors.append(
                                f"WARNING: primitive '{name}' has {zero_weight_verts} unskinned vertex/vertices (weight sum = 0)"
                            )
                        if bad_sum_verts > 0:
                            soft_warnings.append(
                                f"WARNING: primitive '{name}' has {bad_sum_verts} vertex/vertices with weight sum != 1.0"
                            )
                        if oob_joint_verts > 0:
                            hard_errors.append(
                                f"WARNING: primitive '{name}' has {oob_joint_verts} out-of-range joint reference(s)"
                                f" (skin has {max_joints} joints)"
                            )
                        if not quiet and used_joints:
                            joints_str = ",".join(str(j) for j in sorted(used_joints))
                            info_messages.append(
                                f"Info: primitive '{name}' skinned to joint(s) [{joints_str}]"
                            )

            if not has_texcoord and (slot_labels or alpha_mode in ("MASK", "BLEND")):
                hard_errors.append(
                    f"WARNING: primitive '{name}' has alphaMode={alpha_mode} textures={slot_labels} but NO TEXCOORD_0"
                )

            if "normalTexture" in material:
                if not has_normal:
                    soft_warnings.append(
                        f"WARNING: primitive '{name}' binds normalTexture but has NO NORMAL attribute"
                    )
                if not has_tangent:
                    soft_warnings.append(
                        f"WARNING: primitive '{name}' binds normalTexture but has NO TANGENT attribute"
                        " (viewers may compute screen-space derivatives)"
                    )

            if has_texcoord and not slot_labels and alpha_mode == "OPAQUE":
                unused_uv_primitives.append(name)

            if has_valid_material and material_index not in checked_material_indices:
                checked_material_indices.add(material_index)
                if len(set(slot_dimensions.values())) > 1:
                    formatted_dimensions = ", ".join(
                        f"{label}={width}x{height}" for label, (width, height) in slot_dimensions.items()
                    )
                    soft_warnings.append(
                        f"WARNING: material '{name}' has mismatched texture dimensions: {formatted_dimensions}"
                    )

            check_primitive_geometry(
                name,
                primitive,
                material,
                alpha_mode,
                accessors,
                buffer_views,
                binary_chunk,
                soft_warnings,
                info_messages,
            )

            if name in requested_overlap_names and primitive.get("mode", 4) == 4:
                raw_indices = read_accessor(primitive.get("indices"), accessors, buffer_views, binary_chunk)
                positions = read_accessor(attributes.get("POSITION"), accessors, buffer_views, binary_chunk)
                if raw_indices and positions and len(raw_indices) >= 3 and len(raw_indices) % 3 == 0:
                    indices = [entry[0] for entry in raw_indices]
                    bucket = triangles_by_name.setdefault(name, [])
                    for tri_offset in range(0, len(indices), 3):
                        a0 = positions[indices[tri_offset]]
                        a1 = positions[indices[tri_offset + 1]]
                        a2 = positions[indices[tri_offset + 2]]
                        bucket.append((a0, a1, a2, _triangle_aabb(a0, a1, a2)))

    if has_skins and skinned_samples:
        check_skin_binding_consistency(
            skinned_samples,
            joint_names,
            soft_warnings,
            cell_size=skin_radius,
        )

    if overlap_pairs:
        check_primitive_overlaps(overlap_pairs, triangles_by_name, hard_errors, info_messages)

    if self_overlap_names:
        check_component_overlaps(self_overlap_names, triangles_by_name, hard_errors, info_messages)

    if unused_uv_primitives:
        names_preview = ", ".join(unused_uv_primitives)
        if strict:
            soft_warnings.append(
                f"WARNING: unused TEXCOORD_0 on {len(unused_uv_primitives)} opaque untextured primitive(s): {names_preview}"
            )
        elif not quiet:
            info_messages.append(
                f"Info: unused TEXCOORD_0 on {len(unused_uv_primitives)} opaque untextured primitive(s): {names_preview}"
            )

    if not quiet:
        for message in info_messages:
            print(message)

    for message in hard_errors:
        print(message, file=sys.stderr)
    for message in soft_warnings:
        print(message, file=sys.stderr)

    if hard_errors or (strict and soft_warnings):
        return 1
    return 0


def _load_glb(glb_path: Path) -> tuple[dict, bytes]:
    raw_bytes = glb_path.read_bytes()
    if len(raw_bytes) < GLB_HEADER_LENGTH + GLB_CHUNK_HEADER_LENGTH:
        raise ValueError(f"{glb_path}: file too small to be a valid GLB")
    magic, _version, _length = struct.unpack_from("<4sII", raw_bytes, 0)
    if magic != GLB_MAGIC:
        raise ValueError(f"{glb_path}: invalid GLB magic")
    json_len, _json_type = struct.unpack_from("<II", raw_bytes, GLB_HEADER_LENGTH)
    json_start = GLB_HEADER_LENGTH + GLB_CHUNK_HEADER_LENGTH
    gltf = json.loads(raw_bytes[json_start : json_start + json_len].decode("utf-8"))
    binary = extract_binary_chunk(raw_bytes, json_len)
    if binary is None:
        raise ValueError(f"{glb_path}: missing BIN chunk")
    return gltf, binary


def _collect_primitives(gltf: dict, binary: bytes, part_filter: str | None = None) -> list[dict]:
    accessors = gltf.get("accessors", [])
    buffer_views = gltf.get("bufferViews", [])
    materials = gltf.get("materials", [])
    out: list[dict] = []
    for mi, mesh in enumerate(gltf.get("meshes", [])):
        mesh_name = mesh.get("name", "")
        for pi, prim in enumerate(mesh.get("primitives", [])):
            mat_idx = prim.get("material")
            mat_name = materials[mat_idx].get("name", "") if isinstance(mat_idx, int) and 0 <= mat_idx < len(materials) else ""
            label = mat_name or mesh_name or f"mesh{mi}_prim{pi}"
            if part_filter is not None and label != part_filter and mesh_name != part_filter:
                continue
            attrs = prim.get("attributes", {})
            positions = read_accessor(attrs.get("POSITION"), accessors, buffer_views, binary) or []
            normals = read_accessor(attrs.get("NORMAL"), accessors, buffer_views, binary) or []
            idx_rows = read_accessor(prim.get("indices"), accessors, buffer_views, binary) or []
            tri_count = (len(idx_rows) // 3) if idx_rows else (len(positions) // 3)
            out.append({
                "name": label,
                "mesh_index": mi,
                "prim_index": pi,
                "positions": positions,
                "normals": normals,
                "tri_count": tri_count,
            })
    return out


def _parse_slice(spec: str) -> tuple[int, float]:
    axis_map = {"x": 0, "y": 1, "z": 2}
    if "=" not in spec:
        raise ValueError(f"--slice expects AXIS=VALUE (e.g. y=1.608), got: {spec!r}")
    axis_raw, val_raw = spec.split("=", 1)
    axis_key = axis_raw.strip().lower()
    if axis_key not in axis_map:
        raise ValueError(f"--slice axis must be x, y, or z, got: {axis_raw!r}")
    return axis_map[axis_key], float(val_raw.strip())


def inspect_glb(
    glb_path: Path,
    part_filter: str | None,
    slice_spec: str | None,
    slice_tol: float,
    max_rows: int,
    diff_path: Path | None,
) -> int:
    try:
        gltf, binary = _load_glb(glb_path)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    prims = _collect_primitives(gltf, binary, part_filter)
    if not prims:
        available = [p["name"] for p in _collect_primitives(gltf, binary, None)]
        print(f"ERROR: part {part_filter!r} not found. Available: {', '.join(available)}", file=sys.stderr)
        return 1

    if diff_path is not None:
        try:
            other_gltf, other_binary = _load_glb(diff_path)
        except Exception as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        other_prims = {p["name"]: p for p in _collect_primitives(other_gltf, other_binary, part_filter)}
        for prim in prims:
            name = prim["name"]
            if name not in other_prims:
                print(f"[{name}] missing in {diff_path}")
                continue
            pos_a = prim["positions"]
            pos_b = other_prims[name]["positions"]
            if len(pos_a) != len(pos_b):
                print(f"[{name}] vertex count mismatch: {len(pos_a)} vs {len(pos_b)}")
                continue
            if not pos_a:
                print(f"[{name}] empty")
                continue
            dists = []
            for i, (a, b) in enumerate(zip(pos_a, pos_b)):
                dx, dy, dz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
                d = math.sqrt(dx * dx + dy * dy + dz * dz)
                dists.append((d, i, a, b, (dx, dy, dz)))
            dists_sorted = sorted(dists, key=lambda item: item[0])
            n = len(dists_sorted)
            mean_d = sum(item[0] for item in dists_sorted) / n
            p95_d = dists_sorted[min(n - 1, int(0.95 * (n - 1)))][0]
            max_d = dists_sorted[-1][0]
            moved = sum(1 for item in dists_sorted if item[0] > 1e-6)
            print(
                f"[{name}] diff {glb_path.name} -> {diff_path.name}: "
                f"verts={n}, moved={moved}, mean={mean_d*1000:.3f} mm, p95={p95_d*1000:.3f} mm, max={max_d*1000:.3f} mm"
            )
            limit = n if max_rows <= 0 else min(max_rows, n)
            worst = list(reversed(dists_sorted[-limit:]))
            for d, i, a, b, delta in worst:
                if d <= 1e-6:
                    break
                print(
                    f"  [{i:6d}] dist={d*1000:7.3f} mm  "
                    f"a=({a[0]:+.4f}, {a[1]:+.4f}, {a[2]:+.4f}) -> "
                    f"b=({b[0]:+.4f}, {b[1]:+.4f}, {b[2]:+.4f})  "
                    f"d=({delta[0]:+.4f}, {delta[1]:+.4f}, {delta[2]:+.4f})"
                )
        return 0

    slice_axis: int | None = None
    slice_value: float = 0.0
    if slice_spec is not None:
        try:
            slice_axis, slice_value = _parse_slice(slice_spec)
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

    axis_names = ("x", "y", "z")
    for prim in prims:
        pos = prim["positions"]
        nrm = prim["normals"]
        if not pos:
            print(f"[{prim['name']}] verts=0 tris={prim['tri_count']}")
            continue
        xs = [p[0] for p in pos]
        ys = [p[1] for p in pos]
        zs = [p[2] for p in pos]
        cx, cy, cz = sum(xs) / len(xs), sum(ys) / len(ys), sum(zs) / len(zs)
        print(
            f"[{prim['name']}] verts={len(pos)} tris={prim['tri_count']} "
            f"x=[{min(xs):.4f}, {max(xs):.4f}] y=[{min(ys):.4f}, {max(ys):.4f}] z=[{min(zs):.4f}, {max(zs):.4f}] "
            f"centroid=({cx:+.4f}, {cy:+.4f}, {cz:+.4f})"
        )
        if slice_axis is not None:
            plane_axes = [a for a in (0, 1, 2) if a != slice_axis]
            hits = [
                (i, p, nrm[i] if i < len(nrm) else None)
                for i, p in enumerate(pos)
                if abs(p[slice_axis] - slice_value) <= slice_tol
            ]
            if not hits:
                print(f"  slice {axis_names[slice_axis]}={slice_value:.4f} ± {slice_tol:.4f}: 0 vertices")
                continue
            ca = sum(p[plane_axes[0]] for _, p, _ in hits) / len(hits)
            cb = sum(p[plane_axes[1]] for _, p, _ in hits) / len(hits)
            hits_sorted = sorted(
                hits,
                key=lambda item: math.atan2(item[1][plane_axes[1]] - cb, item[1][plane_axes[0]] - ca),
            )
            print(
                f"  slice {axis_names[slice_axis]}={slice_value:.4f} ± {slice_tol:.4f}: "
                f"{len(hits_sorted)} vertices (sorted by angle around {axis_names[plane_axes[0]]}={ca:+.4f}, {axis_names[plane_axes[1]]}={cb:+.4f})"
            )
            limit = len(hits_sorted) if max_rows <= 0 else min(max_rows, len(hits_sorted))
            for i, p, n in hits_sorted[:limit]:
                ang = math.degrees(math.atan2(p[plane_axes[1]] - cb, p[plane_axes[0]] - ca))
                rad = math.hypot(p[plane_axes[0]] - ca, p[plane_axes[1]] - cb)
                n_str = f" n=({n[0]:+.3f}, {n[1]:+.3f}, {n[2]:+.3f})" if n is not None else ""
                print(f"    [{i:6d}] ang={ang:+7.2f}° r={rad:.4f} p=({p[0]:+.4f}, {p[1]:+.4f}, {p[2]:+.4f}){n_str}")
        elif part_filter is not None and max_rows != 0:
            limit = len(pos) if max_rows < 0 else min(max_rows, len(pos))
            for i in range(limit):
                p = pos[i]
                n_str = f" n=({nrm[i][0]:+.3f}, {nrm[i][1]:+.3f}, {nrm[i][2]:+.3f})" if i < len(nrm) else ""
                print(f"    [{i:6d}] p=({p[0]:+.4f}, {p[1]:+.4f}, {p[2]:+.4f}){n_str}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Path to .glb model")
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress the material table and print warnings only",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero on soft warnings (missing TANGENT/NORMAL, texture dimension mismatch, unused TEXCOORD_0)",
    )
    parser.add_argument(
        "--part",
        type=str,
        default=None,
        metavar="NAME",
        help="Inspect a single named primitive/material (bounds, centroid, optional vertex dump)",
    )
    parser.add_argument(
        "--slice",
        type=str,
        default=None,
        metavar="AXIS=VALUE",
        help="Dump vertices near an axis-aligned plane (e.g. y=1.608), sorted by angle around centroid",
    )
    parser.add_argument(
        "--slice-tol",
        type=float,
        default=0.002,
        metavar="EPS",
        help="Half-thickness tolerance for --slice (default: 0.002)",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=32,
        metavar="N",
        help="Maximum rows to print for --part/--slice/--diff (0 = all for --slice/--diff; -1 = all for --part)",
    )
    parser.add_argument(
        "--diff",
        type=Path,
        default=None,
        metavar="OTHER.GLB",
        help="Compare vertex positions against OTHER.GLB (mean/p95/max displacement and worst-moved vertices)",
    )
    parser.add_argument(
        "--check-overlap",
        action="append",
        default=[],
        metavar="PART_A,PART_B",
        help="Check two named primitives for intersecting triangles (repeatable; exits non-zero on overlap)",
    )
    parser.add_argument(
        "--check-self-overlap",
        action="append",
        default=[],
        metavar="PART",
        help="Check disconnected components inside a merged primitive for intersecting triangles (repeatable; exits non-zero on overlap)",
    )
    parser.add_argument(
        "--skin-radius",
        type=float,
        default=0.025,
        metavar="DIST",
        help="Cell radius for detecting radically different skin bindings on nearby vertices (default: 0.025)",
    )
    args = parser.parse_args()
    if args.part is not None or args.slice is not None or args.diff is not None:
        return inspect_glb(
            args.model,
            part_filter=args.part,
            slice_spec=args.slice,
            slice_tol=args.slice_tol,
            max_rows=args.max_rows,
            diff_path=args.diff,
        )
    overlap_pairs: list[tuple[str, str]] = []
    for raw_pair in args.check_overlap:
        parts = [part.strip() for part in raw_pair.split(",")]
        if len(parts) != 2 or not parts[0] or not parts[1]:
            parser.error(f"--check-overlap expects PART_A,PART_B, got: {raw_pair!r}")
        overlap_pairs.append((parts[0], parts[1]))
    return audit_glb(
        args.model,
        quiet=args.quiet,
        strict=args.strict,
        overlap_pairs=overlap_pairs,
        self_overlap_names=args.check_self_overlap,
        skin_radius=args.skin_radius,
    )


if __name__ == "__main__":
    sys.exit(main())
