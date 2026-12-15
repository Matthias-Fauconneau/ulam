#!/usr/bin/env python3
"""Dump glTF geometry info (bounds, counts, materials) and embedded ulam metadata from a .glb file."""

import argparse
import json
import math
import struct
import sys
from pathlib import Path


def read_glb_json(path: Path) -> dict:
    with path.open("rb") as f:
        header = f.read(12)
        if len(header) < 12:
            raise ValueError(f"{path}: file too short for GLB header")
        magic, version, _total_len = struct.unpack("<4sII", header)
        if magic != b"glTF" or version != 2:
            raise ValueError(f"{path}: not a glTF 2.0 binary (magic={magic!r}, version={version})")

        while True:
            chunk_hdr = f.read(8)
            if len(chunk_hdr) < 8:
                break
            chunk_len, chunk_type = struct.unpack("<I4s", chunk_hdr)
            if chunk_type == b"JSON":
                return json.loads(f.read(chunk_len).decode("utf-8"))
            f.seek(chunk_len, 1)

    raise ValueError(f"{path}: no JSON chunk found")


def fmt_vec3(v) -> str:
    return f"({v[0]:.3f}, {v[1]:.3f}, {v[2]:.3f})"


def compute_gltf_geometry_info(doc: dict) -> dict:
    accessors = doc.get("accessors", [])
    materials = doc.get("materials", [])
    meshes = doc.get("meshes", [])

    overall_min = [math.inf, math.inf, math.inf]
    overall_max = [-math.inf, -math.inf, -math.inf]
    any_bounds = False
    total_verts = 0
    total_tris = 0
    primitives_info = []

    for mesh_idx, mesh in enumerate(meshes):
        mesh_name = mesh.get("name")
        for prim_idx, prim in enumerate(mesh.get("primitives", [])):
            attrs = prim.get("attributes", {})
            pos_idx = attrs.get("POSITION")
            idx_idx = prim.get("indices")
            mat_idx = prim.get("material")

            verts = accessors[pos_idx].get("count", 0) if pos_idx is not None else 0
            if idx_idx is not None:
                tris = accessors[idx_idx].get("count", 0) // 3
            else:
                tris = verts // 3

            p_min = accessors[pos_idx].get("min") if pos_idx is not None else None
            p_max = accessors[pos_idx].get("max") if pos_idx is not None else None
            if p_min and p_max and len(p_min) == 3 and len(p_max) == 3:
                any_bounds = True
                for k in range(3):
                    overall_min[k] = min(overall_min[k], p_min[k])
                    overall_max[k] = max(overall_max[k], p_max[k])

            mat_name = None
            if mat_idx is not None and mat_idx < len(materials):
                mat_name = materials[mat_idx].get("name")

            total_verts += verts
            total_tris += tris
            primitives_info.append({
                "mesh": mesh_idx,
                "primitive": prim_idx,
                "name": mat_name or mesh_name,
                "vertices": verts,
                "triangles": tris,
                "min": p_min,
                "max": p_max,
            })

    if not any_bounds:
        overall_min = [0.0, 0.0, 0.0]
        overall_max = [0.0, 0.0, 0.0]

    size = [overall_max[k] - overall_min[k] for k in range(3)]
    center = [(overall_min[k] + overall_max[k]) * 0.5 for k in range(3)]

    return {
        "meshes": len(meshes),
        "primitives": len(primitives_info),
        "materials": len(materials),
        "vertices": total_verts,
        "triangles": total_tris,
        "bounds": {
            "min": overall_min,
            "max": overall_max,
            "center": center,
            "size": size,
        },
        "items": primitives_info,
    }


def find_ulam_metadata(doc: dict):
    for node in doc.get("nodes", []):
        ulam = node.get("extras", {}).get("ulam")
        if ulam is not None:
            return node.get("name"), ulam
    return None, None


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Dump geometry info and embedded ulam metadata from a .glb file."
    )
    parser.add_argument("glb", type=Path, help="Path to the .glb file")
    parser.add_argument("--json", action="store_true", help="Output raw JSON summary")
    args = parser.parse_args()

    doc = read_glb_json(args.glb)
    geom = compute_gltf_geometry_info(doc)
    node_name, ulam = find_ulam_metadata(doc)

    if args.json:
        print(json.dumps({"geometry": geom, "node": node_name, "ulam": ulam}, indent=2))
        return 0

    b = geom["bounds"]
    print(f"GLB: {args.glb}")
    print(
        f"Geometry: {geom['primitives']} primitives, {geom['materials']} materials, "
        f"{geom['vertices']} vertices, {geom['triangles']} triangles"
    )
    print(
        f"  AABB min={fmt_vec3(b['min'])} max={fmt_vec3(b['max'])} "
        f"size={fmt_vec3(b['size'])} center={fmt_vec3(b['center'])}"
    )

    if ulam is None:
        print("Ulam metadata: none")
        for i, item in enumerate(geom["items"]):
            name = item["name"] or "-"
            bbox = ""
            if item["min"] and item["max"]:
                sz = [item["max"][k] - item["min"][k] for k in range(3)]
                bbox = f" min={fmt_vec3(item['min'])} max={fmt_vec3(item['max'])} size={fmt_vec3(sz)}"
            print(f"  [{i}] name={name} verts={item['vertices']} tris={item['triangles']}{bbox}")
        return 0

    print(f"Ulam metadata (node={node_name or '-'}, version={ulam.get('version')}):")
    print(f"  inputs: {', '.join(ulam.get('inputs', []))}")
    print(f"  entry: {ulam.get('entry')}")
    cs = ulam.get("coordinate_system")
    if cs:
        print(f"  coordinate_system: up={cs.get('up')} forward={cs.get('forward')} handedness={cs.get('handedness')}")
    params = ulam.get("parameters", [])
    if params:
        param_strs = [f"{p['name']}: {p['type']} = {p['value']!r} ({p['source']})" for p in params]
        print(f"  parameters: {', '.join(param_strs)}")
    else:
        print("  parameters: none")

    for sm in ulam.get("submeshes", []):
        name = sm.get("name") or "-"
        mat = sm.get("material", {})
        sb = sm.get("bounds", {})
        tex = sm.get("texture")
        tex_str = f"{tex['width']}x{tex['height']}" if tex else "none"
        sdf = sm.get("sdf_grid")
        sdf_str = ""
        if sdf:
            r = sdf["res"]
            sdf_str = f" sdf={r[0]}x{r[1]}x{r[2]}"
        print(
            f"  [{sm['index']}] name={name} verts={sm['vertices']} tris={sm['triangles']} "
            f"rough={mat.get('roughness', 0):.2f} metal={mat.get('metallic', 0):.2f} tex={tex_str} "
            f"min={fmt_vec3(sb['min'])} max={fmt_vec3(sb['max'])} size={fmt_vec3(sb['size'])}{sdf_str}"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
