#!/usr/bin/env python3
"""Static GLB structural audit (stdlib-only): checks materials, textures, PNG dimensions, and mesh attributes."""

import argparse
import json
import struct
import sys
from pathlib import Path

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
GLB_MAGIC = b"glTF"
GLB_HEADER_LENGTH = 12
GLB_CHUNK_HEADER_LENGTH = 8
GLB_BIN_CHUNK_TYPE = b"BIN\x00"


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
    buffer_views = gltf.get("bufferViews", [])
    dimension_cache: dict[int, tuple[int, int] | None] = {}

    hard_errors: list[str] = []
    soft_warnings: list[str] = []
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

    if unused_uv_primitives:
        names_preview = ", ".join(unused_uv_primitives)
        if strict:
            soft_warnings.append(
                f"WARNING: unused TEXCOORD_0 on {len(unused_uv_primitives)} opaque untextured primitive(s): {names_preview}"
            )
        elif not quiet:
            print(
                f"Info: unused TEXCOORD_0 on {len(unused_uv_primitives)} opaque untextured primitive(s): {names_preview}"
            )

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
