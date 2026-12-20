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


def audit_glb(model_path: Path, quiet: bool = False, strict: bool = False) -> int:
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
    textures = gltf.get("textures", [])
    images = gltf.get("images", [])
    accessors = gltf.get("accessors", [])
    buffer_views = gltf.get("bufferViews", [])
    dimension_cache: dict[int, tuple[int, int] | None] = {}

    hard_errors: list[str] = []
    soft_warnings: list[str] = []
    info_messages: list[str] = []
    unused_uv_primitives: list[str] = []

    if not quiet:
        print(f"GLB audit: {model_path} ({len(materials)} materials, {len(meshes)} meshes)")

    checked_material_indices: set[int] = set()

    for mesh_index, mesh in enumerate(meshes):
        for primitive_index, primitive in enumerate(mesh.get("primitives", [])):
            attributes = primitive.get("attributes", {})
            has_texcoord = "TEXCOORD_0" in attributes
            has_normal = "NORMAL" in attributes
            has_tangent = "TANGENT" in attributes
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
                print(
                    f"  - {name}: alpha={alpha_mode}{cutoff_text}"
                    f" uv={'yes' if has_texcoord else 'NO'}"
                    f" textures=[{textures_text}]"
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
    args = parser.parse_args()
    return audit_glb(args.model, quiet=args.quiet, strict=args.strict)


if __name__ == "__main__":
    sys.exit(main())
