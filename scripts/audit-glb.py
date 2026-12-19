#!/usr/bin/env python3
"""Static GLB structural audit (stdlib-only): prints materials, alpha settings, TEXCOORD_0, and bound textures."""

import argparse
import json
import struct
import sys
from pathlib import Path


def audit_glb(model_path: Path, quiet: bool = False) -> int:
    """Inspect a GLB JSON chunk; return non-zero if any textured/masked primitive lacks TEXCOORD_0."""
    if not model_path.is_file():
        print(f"Error: file not found: {model_path}", file=sys.stderr)
        return 2
    raw = model_path.read_bytes()
    if len(raw) < 20 or raw[0:4] != b"glTF":
        print(f"Error: not a valid binary .glb file: {model_path}", file=sys.stderr)
        return 2
    json_len = struct.unpack_from("<I", raw, 12)[0]
    if 20 + json_len > len(raw):
        print(f"Error: truncated GLB JSON chunk: {model_path}", file=sys.stderr)
        return 2

    gltf = json.loads(raw[20 : 20 + json_len])
    materials = gltf.get("materials", [])
    meshes = gltf.get("meshes", [])
    warnings: list[str] = []

    if not quiet:
        print(f"GLB audit: {model_path} ({len(materials)} materials, {len(meshes)} meshes)")

    for mesh_idx, mesh in enumerate(meshes):
        for prim_idx, prim in enumerate(mesh.get("primitives", [])):
            attrs = prim.get("attributes", {})
            has_uv = "TEXCOORD_0" in attrs
            mat_idx = prim.get("material")
            mat = materials[mat_idx] if isinstance(mat_idx, int) and mat_idx < len(materials) else {}
            name = mat.get("name", f"mesh{mesh_idx}_prim{prim_idx}")
            alpha_mode = mat.get("alphaMode", "OPAQUE")
            alpha_cutoff = mat.get("alphaCutoff")
            pbr = mat.get("pbrMetallicRoughness", {})
            tex_slots = [
                label
                for label, present in [
                    ("base", "baseColorTexture" in pbr),
                    ("mr", "metallicRoughnessTexture" in pbr),
                    ("normal", "normalTexture" in mat),
                    ("occ", "occlusionTexture" in mat),
                    ("emissive", "emissiveTexture" in mat),
                ]
                if present
            ]
            if not quiet:
                cutoff_str = f" cutoff={alpha_cutoff:.3f}" if isinstance(alpha_cutoff, (int, float)) else ""
                tex_str = ",".join(tex_slots) if tex_slots else "none"
                print(
                    f"  - {name}: alpha={alpha_mode}{cutoff_str} uv={'yes' if has_uv else 'NO'} textures=[{tex_str}]"
                )
            if not has_uv and (tex_slots or alpha_mode in ("MASK", "BLEND")):
                warnings.append(
                    f"WARNING: primitive '{name}' has alphaMode={alpha_mode} textures={tex_slots} but NO TEXCOORD_0"
                )

    for warning in warnings:
        print(warning, file=sys.stderr)
    return 1 if warnings else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Path to .glb model")
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress the material table and print warnings only",
    )
    args = parser.parse_args()
    return audit_glb(args.model, quiet=args.quiet)


if __name__ == "__main__":
    sys.exit(main())
