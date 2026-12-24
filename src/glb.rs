use std::fs::File;
use std::io::{self, Write};
use std::path::Path;
use image::{ColorType, ImageEncoder, codecs::png::PngEncoder};
use crate::surface::{AlphaMode, JointDef, PbrMaterial, SubMesh, Surface};
#[cfg(test)]
use crate::surface::TextureData;

#[cfg(test)]
pub struct MeshData {
    pub positions: Vec<[f32; 3]>,
    pub colors: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
}

pub(crate) fn encode_png_rgb_bytes(rgb: &[u8], width: u32, height: u32) -> io::Result<Vec<u8>> {
    let mut png_bytes = Vec::new();
    PngEncoder::new(&mut png_bytes)
        .write_image(rgb, width, height, ColorType::Rgb8.into())
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    Ok(png_bytes)
}

pub(crate) fn encode_png_rgba_bytes(rgb: &[u8], alpha: &[u8], width: u32, height: u32) -> io::Result<Vec<u8>> {
    let mut rgba = Vec::with_capacity(rgb.len() / 3 * 4);
    for (c, &a) in rgb.chunks_exact(3).zip(alpha.iter()) {
        rgba.push(c[0]);
        rgba.push(c[1]);
        rgba.push(c[2]);
        rgba.push(a);
    }
    let mut png_bytes = Vec::new();
    PngEncoder::new(&mut png_bytes)
        .write_image(&rgba, width, height, ColorType::Rgba8.into())
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    Ok(png_bytes)
}

pub(crate) fn encode_png_l8(mask: &[u8], width: u32, height: u32) -> io::Result<Vec<u8>> {
    let mut png_bytes = Vec::new();
    PngEncoder::new(&mut png_bytes)
        .write_image(mask, width, height, ColorType::L8.into())
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    Ok(png_bytes)
}

fn embed_png_texture(
    png_bytes: &[u8],
    bin_data: &mut Vec<u8>,
    buffer_views_json: &mut Vec<String>,
    images_json: &mut Vec<String>,
    textures_json: &mut Vec<String>,
) -> usize {
    while bin_data.len() % 4 != 0 {
        bin_data.push(0x00);
    }
    let bv = buffer_views_json.len();
    let offset = bin_data.len();
    bin_data.extend_from_slice(png_bytes);
    let len = bin_data.len() - offset;
    while bin_data.len() % 4 != 0 {
        bin_data.push(0x00);
    }
    buffer_views_json.push(format!(
        r#"{{"buffer":0,"byteOffset":{},"byteLength":{}}}"#,
        offset, len
    ));
    let img_idx = images_json.len();
    images_json.push(format!(r#"{{"bufferView":{},"mimeType":"image/png"}}"#, bv));
    let tex_idx = textures_json.len();
    textures_json.push(format!(r#"{{"sampler":0,"source":{}}}"#, img_idx));
    tex_idx
}

fn compute_smooth_normals(positions: &[[f32; 3]], indices: &[u32]) -> Vec<[f32; 3]> {
    let mut normals = vec![[0.0f32; 3]; positions.len()];
    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 < positions.len() && i1 < positions.len() && i2 < positions.len() {
            let p0 = positions[i0];
            let p1 = positions[i1];
            let p2 = positions[i2];
            let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
            let fn_vec = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            for idx in [i0, i1, i2] {
                normals[idx][0] += fn_vec[0];
                normals[idx][1] += fn_vec[1];
                normals[idx][2] += fn_vec[2];
            }
        }
    }
    for n in &mut normals {
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if len > 1e-8 {
            n[0] /= len;
            n[1] /= len;
            n[2] /= len;
        } else {
            *n = [0.0, 1.0, 0.0];
        }
    }
    normals
}

/// Computes per-vertex orthogonalized tangents (`[tx, ty, tz, handedness]`) from triangle
/// positions, vertex normals, UVs, and indices for normal-mapped glTF primitives.
fn compute_tangents(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    uvs: &[[f32; 2]],
    indices: &[u32],
) -> Vec<[f32; 4]> {
    let count = positions.len();
    let mut tan1 = vec![[0.0f32; 3]; count];
    let mut tan2 = vec![[0.0f32; 3]; count];

    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= count || i1 >= count || i2 >= count {
            continue;
        }
        let (p0, p1, p2) = (positions[i0], positions[i1], positions[i2]);
        let (uv0, uv1, uv2) = (uvs[i0], uvs[i1], uvs[i2]);

        let dx1 = p1[0] - p0[0];
        let dy1 = p1[1] - p0[1];
        let dz1 = p1[2] - p0[2];
        let dx2 = p2[0] - p0[0];
        let dy2 = p2[1] - p0[1];
        let dz2 = p2[2] - p0[2];

        let du1 = uv1[0] - uv0[0];
        let dv1 = uv1[1] - uv0[1];
        let du2 = uv2[0] - uv0[0];
        let dv2 = uv2[1] - uv0[1];

        let det = du1 * dv2 - du2 * dv1;
        if det.abs() <= 1e-10 {
            continue;
        }
        let r = 1.0 / det;
        let sdir = [
            (dv2 * dx1 - dv1 * dx2) * r,
            (dv2 * dy1 - dv1 * dy2) * r,
            (dv2 * dz1 - dv1 * dz2) * r,
        ];
        let tdir = [
            (du1 * dx2 - du2 * dx1) * r,
            (du1 * dy2 - du2 * dy1) * r,
            (du1 * dz2 - du2 * dz1) * r,
        ];
        for idx in [i0, i1, i2] {
            tan1[idx][0] += sdir[0];
            tan1[idx][1] += sdir[1];
            tan1[idx][2] += sdir[2];
            tan2[idx][0] += tdir[0];
            tan2[idx][1] += tdir[1];
            tan2[idx][2] += tdir[2];
        }
    }

    let mut tangents = Vec::with_capacity(count);
    for i in 0..count {
        let n = normals[i];
        let t = tan1[i];
        let b = tan2[i];
        let ndott = n[0] * t[0] + n[1] * t[1] + n[2] * t[2];
        let mut ortho = [t[0] - n[0] * ndott, t[1] - n[1] * ndott, t[2] - n[2] * ndott];
        let len = (ortho[0] * ortho[0] + ortho[1] * ortho[1] + ortho[2] * ortho[2]).sqrt();
        let w = if len > 1e-8 {
            ortho[0] /= len;
            ortho[1] /= len;
            ortho[2] /= len;
            let cross = [
                n[1] * ortho[2] - n[2] * ortho[1],
                n[2] * ortho[0] - n[0] * ortho[2],
                n[0] * ortho[1] - n[1] * ortho[0],
            ];
            let handed = cross[0] * b[0] + cross[1] * b[1] + cross[2] * b[2];
            if handed < 0.0 { -1.0 } else { 1.0 }
        } else {
            // Degenerate UV fallback: pick a stable axis orthogonal to normal.
            let ref_axis = if n[1].abs() < 0.9 { [0.0f32, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
            let c = [
                ref_axis[1] * n[2] - ref_axis[2] * n[1],
                ref_axis[2] * n[0] - ref_axis[0] * n[2],
                ref_axis[0] * n[1] - ref_axis[1] * n[0],
            ];
            let clen = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt().max(1e-8);
            ortho = [c[0] / clen, c[1] / clen, c[2] / clen];
            1.0
        };
        tangents.push([ortho[0], ortho[1], ortho[2], w]);
    }
    tangents
}

#[derive(Debug, Clone, PartialEq)]
pub enum GlbParamValue {
    Integer(i64),
    Float(f32),
    Bool(bool),
    String(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct GlbParamMetadata {
    pub name: String,
    pub ty: String,
    pub value: Option<GlbParamValue>,
    pub source: &'static str,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GlbMetadata {
    pub name: Option<String>,
    pub inputs: Vec<String>,
    pub entry: String,
    pub parameters: Vec<GlbParamMetadata>,
}

fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

fn json_f32(v: f32) -> String {
    if v.is_finite() {
        format!("{}", v)
    } else {
        "null".to_string()
    }
}

fn bounds_json(min: [f32; 3], max: [f32; 3]) -> String {
    let center = [
        (min[0] + max[0]) * 0.5,
        (min[1] + max[1]) * 0.5,
        (min[2] + max[2]) * 0.5,
    ];
    let size = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
    format!(
        r#"{{"min":[{},{},{}],"max":[{},{},{}],"center":[{},{},{}],"size":[{},{},{}]}}"#,
        json_f32(min[0]), json_f32(min[1]), json_f32(min[2]),
        json_f32(max[0]), json_f32(max[1]), json_f32(max[2]),
        json_f32(center[0]), json_f32(center[1]), json_f32(center[2]),
        json_f32(size[0]), json_f32(size[1]), json_f32(size[2]),
    )
}

fn root_extras_json(
    meta: &GlbMetadata,
    submeshes: &[SubMesh],
    submesh_metas_json: &[String],
    overall_min: [f32; 3],
    overall_max: [f32; 3],
) -> String {
    let inputs_json: Vec<String> = meta
        .inputs
        .iter()
        .map(|p| format!(r#""{}""#, escape_json_str(p)))
        .collect();
    let params_json: Vec<String> = meta
        .parameters
        .iter()
        .map(|p| {
            let val_json = match &p.value {
                Some(GlbParamValue::Integer(n)) => n.to_string(),
                Some(GlbParamValue::Float(f)) => json_f32(*f),
                Some(GlbParamValue::Bool(b)) => b.to_string(),
                Some(GlbParamValue::String(s)) => format!(r#""{}""#, escape_json_str(s)),
                None => "null".to_string(),
            };
            format!(
                r#"{{"name":"{}","type":"{}","value":{},"source":"{}"}}"#,
                escape_json_str(&p.name),
                escape_json_str(&p.ty),
                val_json,
                escape_json_str(p.source),
            )
        })
        .collect();
    let total_verts: usize = submeshes.iter().map(|sm| sm.positions.len()).sum();
    let total_tris: usize = submeshes.iter().map(|sm| sm.indices.len()).sum();
    format!(
        r#"{{"ulam":{{"version":1,"inputs":[{}],"entry":"{}","coordinate_system":{{"up":[0,1,0],"forward":[0,0,1],"handedness":"right"}},"bounds":{},"stats":{{"submeshes":{},"vertices":{},"triangles":{}}},"parameters":[{}],"submeshes":[{}]}}}}"#,
        inputs_json.join(","),
        escape_json_str(&meta.entry),
        bounds_json(overall_min, overall_max),
        submeshes.len(),
        total_verts,
        total_tris,
        params_json.join(","),
        submesh_metas_json.join(","),
    )
}

fn submesh_meta_json(
    index: usize,
    sm: &SubMesh,
    min: [f32; 3],
    max: [f32; 3],
    has_alpha: bool,
) -> String {
    let mut fields = vec![format!(r#""index":{}"#, index)];
    if let Some(ref name) = sm.material.name {
        fields.push(format!(r#""name":"{}""#, escape_json_str(name)));
    }
    fields.push(format!(r#""vertices":{}"#, sm.positions.len()));
    fields.push(format!(r#""triangles":{}"#, sm.indices.len()));
    fields.push(format!(r#""bounds":{}"#, bounds_json(min, max)));

    let alpha_mode_str = match sm.material.alpha_mode {
        Some(AlphaMode::Opaque) => r#""OPAQUE""#,
        Some(AlphaMode::Mask) => r#""MASK""#,
        Some(AlphaMode::Blend) => r#""BLEND""#,
        None if sm.material.alpha_cutoff.is_some() || has_alpha => r#""MASK""#,
        None => "null",
    };
    let alpha_cutoff_str = match sm.material.alpha_cutoff {
        Some(c) => json_f32(c),
        None if has_alpha && sm.material.alpha_mode.is_none() => "0.5".to_string(),
        None => "null".to_string(),
    };
    fields.push(format!(
        r#""material":{{"roughness":{},"metallic":{},"alpha_mode":{},"alpha_cutoff":{}}}"#,
        json_f32(sm.material.roughness),
        json_f32(sm.material.metallic),
        alpha_mode_str,
        alpha_cutoff_str,
    ));

    if let Some(ref tex) = sm.texture {
        fields.push(format!(
            r#""texture":{{"width":{},"height":{},"has_alpha":{},"has_normal":{},"has_metallic_roughness":{},"has_biome_mask":{}}}"#,
            tex.width,
            tex.height,
            tex.alpha.is_some(),
            tex.normal_rgb.is_some(),
            tex.metallic_roughness_rgb.is_some(),
            tex.biome_mask.is_some(),
        ));
    }

    if let Some(info) = sm.sdf_info {
        fields.push(format!(
            r#""sdf_grid":{{"res":[{},{},{}],"voxel_min":[{},{},{}],"voxel_max":[{},{},{}]}}"#,
            info.res[0], info.res[1], info.res[2],
            json_f32(info.min_voxel[0]), json_f32(info.min_voxel[1]), json_f32(info.min_voxel[2]),
            json_f32(info.max_voxel[0]), json_f32(info.max_voxel[1]), json_f32(info.max_voxel[2]),
        ));
    }

    if !sm.zones.is_empty() {
        let zones_json: Vec<String> = sm
            .zones
            .iter()
            .map(|zone| {
                let ranges_json: Vec<String> = zone
                    .ranges
                    .iter()
                    .map(|[start, end]| format!("[{},{}]", start, end))
                    .collect();
                format!(
                    r#"{{"name":"{}","ranges":[{}]}}"#,
                    escape_json_str(&zone.name),
                    ranges_json.join(","),
                )
            })
            .collect();
        fields.push(format!(r#""zones":[{}]"#, zones_json.join(",")));
    }

    format!("{{{}}}", fields.join(","))
}

#[cfg(test)]
pub fn export_glb<P: AsRef<Path>>(path: P, mesh: &MeshData) -> io::Result<()> {
    let indices = mesh
        .indices
        .chunks_exact(3)
        .map(|c| [c[0], c[1], c[2]])
        .collect::<Vec<_>>();
    let submesh = SubMesh {
        positions: mesh.positions.clone(),
        normals: Vec::new(),
        tangents: Vec::new(),
        colors: mesh.colors.clone(),
        uvs: Vec::new(),
        biome_weights: Vec::new(),
        joints: Vec::new(),
        weights: Vec::new(),
        skin_index: None,
        indices,
        material: PbrMaterial::default(),
        texture: None,
        sdf_info: None,
        instance_transforms: Vec::new(),
        instance_colors: Vec::new(),
        instance_normals: Vec::new(),
        instance_joints: Vec::new(),
        instance_weights: Vec::new(),
        zones: Vec::new(),
    };
    export_submeshes_glb(path, &[submesh], &[], None)
}

pub fn export_surface_glb<P: AsRef<Path>>(path: P, surface: &Surface) -> io::Result<()> {
    export_surface_glb_with_metadata(path, surface, None)
}

pub fn export_surface_glb_with_metadata<P: AsRef<Path>>(
    path: P,
    surface: &Surface,
    metadata: Option<&GlbMetadata>,
) -> io::Result<()> {
    if surface.submeshes.is_empty() {
        let empty = SubMesh {
            positions: Vec::new(),
            normals: Vec::new(),
            tangents: Vec::new(),
            colors: Vec::new(),
            uvs: Vec::new(),
            biome_weights: Vec::new(),
            joints: Vec::new(),
            weights: Vec::new(),
            skin_index: None,
            indices: Vec::new(),
            material: PbrMaterial::default(),
            texture: None,
            sdf_info: None,
            instance_transforms: Vec::new(),
            instance_colors: Vec::new(),
            instance_normals: Vec::new(),
            instance_joints: Vec::new(),
            instance_weights: Vec::new(),
            zones: Vec::new(),
        };
        return export_submeshes_glb_with_skins(path, &[empty], &[], metadata);
    }
    if !surface.skins.is_empty() {
        export_submeshes_glb_with_skins(path, &surface.submeshes, &surface.skins, metadata)
    } else if !surface.joints.is_empty() {
        let skin = crate::surface::SkinDef {
            name: None,
            joints: surface.joints.clone(),
            poses: Vec::new(),
            bind_transform: crate::mat4::Mat4::identity(),
        };
        export_submeshes_glb_with_skins(path, &surface.submeshes, &[skin], metadata)
    } else {
        export_submeshes_glb_with_skins(path, &surface.submeshes, &[], metadata)
    }
}

/// Converts intrinsic YXZ Euler angles (yaw Y, pitch X, roll Z in degrees) to a glTF `[x, y, z, w]` quaternion,
/// matching `glam::Quat::from_euler(EulerRot::YXZ, yaw, pitch, roll)`.
fn quat_from_yxz_deg(yaw_deg: f32, pitch_deg: f32, roll_deg: f32) -> [f32; 4] {
    let (sy, cy) = (yaw_deg.to_radians() * 0.5).sin_cos();
    let (sp, cp) = (pitch_deg.to_radians() * 0.5).sin_cos();
    let (sr, cr) = (roll_deg.to_radians() * 0.5).sin_cos();
    let qy = [0.0, sy, 0.0, cy];
    let qx = [sp, 0.0, 0.0, cp];
    let qz = [0.0, 0.0, sr, cr];
    quat_mul(quat_mul(qy, qx), qz)
}

fn quat_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

fn quat_conj(q: [f32; 4]) -> [f32; 4] {
    [-q[0], -q[1], -q[2], q[3]]
}

fn compute_joint_pose_rotation(
    poses: &[crate::surface::JointPoseOverride],
    joint_name: &str,
    bind_rotation: [f32; 4],
) -> Option<[f32; 4]> {
    let target = joint_name.to_ascii_lowercase();
    let mut acc: Option<[f32; 4]> = None;
    for pose in poses {
        if pose.joint.to_ascii_lowercase() == target {
            let q = quat_from_yxz_deg(pose.yaw_deg, pose.pitch_deg, pose.roll_deg);
            acc = Some(match acc {
                Some(prev) => quat_mul(prev, q),
                None => q,
            });
        }
    }
    acc.map(|q_local| {
        // Conjugate frog-local pose rotation into world-aligned joint space: R * q_local * R^-1.
        quat_mul(quat_mul(bind_rotation, q_local), quat_conj(bind_rotation))
    })
}

/// Decomposes a row-major `Mat4` into glTF `(translation, rotation_quat_xyzw, scale)`.
fn decompose_mat4_trs(row_major: &[f32; 16]) -> ([f32; 3], [f32; 4], [f32; 3]) {
    let translation = [row_major[3], row_major[7], row_major[11]];
    let mut c0 = [row_major[0], row_major[4], row_major[8]];
    let mut c1 = [row_major[1], row_major[5], row_major[9]];
    let mut c2 = [row_major[2], row_major[6], row_major[10]];
    let len = |v: [f32; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let sx = len(c0).max(1e-8);
    let sy = len(c1).max(1e-8);
    let sz = len(c2).max(1e-8);
    for k in 0..3 {
        c0[k] /= sx;
        c1[k] /= sy;
        c2[k] /= sz;
    }
    let (m00, m01, m02) = (c0[0], c1[0], c2[0]);
    let (m10, m11, m12) = (c0[1], c1[1], c2[1]);
    let (m20, m21, m22) = (c0[2], c1[2], c2[2]);
    let trace = m00 + m11 + m22;
    let quat = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        [(m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s]
    } else if m00 > m11 && m00 > m22 {
        let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
        [0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s]
    } else if m11 > m22 {
        let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
        [(m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s]
    } else {
        let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
        [(m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s]
    };
    let qlen = (quat[0] * quat[0] + quat[1] * quat[1] + quat[2] * quat[2] + quat[3] * quat[3])
        .sqrt()
        .max(1e-8);
    (
        translation,
        [quat[0] / qlen, quat[1] / qlen, quat[2] / qlen, quat[3] / qlen],
        [sx, sy, sz],
    )
}

fn mat4_to_gltf_column_major(matrix: &[f32; 16]) -> [f32; 16] {
    [
        matrix[0], matrix[4], matrix[8], matrix[12],
        matrix[1], matrix[5], matrix[9], matrix[13],
        matrix[2], matrix[6], matrix[10], matrix[14],
        matrix[3], matrix[7], matrix[11], matrix[15],
    ]
}

#[allow(dead_code)]
fn export_submeshes_glb<P: AsRef<Path>>(
    path: P,
    submeshes: &[SubMesh],
    joints: &[JointDef],
    metadata: Option<&GlbMetadata>,
) -> io::Result<()> {
    if joints.is_empty() {
        export_submeshes_glb_with_skins(path, submeshes, &[], metadata)
    } else {
        let skin = crate::surface::SkinDef {
            name: None,
            joints: joints.to_vec(),
            poses: Vec::new(),
            bind_transform: crate::mat4::Mat4::identity(),
        };
        export_submeshes_glb_with_skins(path, submeshes, &[skin], metadata)
    }
}

fn export_submeshes_glb_with_skins<P: AsRef<Path>>(
    path: P,
    submeshes: &[SubMesh],
    skins: &[crate::surface::SkinDef],
    metadata: Option<&GlbMetadata>,
) -> io::Result<()> {
    let mut bin_data = Vec::new();
    let mut materials_json = Vec::with_capacity(submeshes.len());
    let mut uninstanced_primitives_json: Vec<(Option<usize>, String)> =
        Vec::with_capacity(submeshes.len());
    let mut instanced_submeshes: Vec<(
        String,
        &[crate::mat4::Mat4],
        &[[f32; 3]],
        &[[f32; 3]],
        &[[u16; 4]],
        &[[f32; 4]],
    )> = Vec::new();
    let mut submesh_metas_json = Vec::with_capacity(submeshes.len());
    let mut uses_sheen_ext = false;
    let mut uses_anisotropy_ext = false;
    let mut uses_clearcoat_ext = false;
    let mut uses_emissive_strength_ext = false;
    let mut uses_transmission_ext = false;
    let mut uses_ior_ext = false;
    let mut uses_volume_ext = false;
    let mut uses_iridescence_ext = false;
    let mut accessors_json = Vec::new();
    let mut buffer_views_json = Vec::new();
    let mut images_json = Vec::new();
    let mut textures_json = Vec::new();
    #[derive(Clone, Copy)]
    struct EmbeddedTexIndices {
        base: Option<usize>,
        has_alpha: bool,
        mr: Option<usize>,
        normal: Option<usize>,
        occ: Option<usize>,
        emissive: Option<usize>,
    }
    let mut tex_cache: std::collections::HashMap<*const crate::surface::TextureData, EmbeddedTexIndices> =
        std::collections::HashMap::new();
    let mut overall_min = [f32::INFINITY; 3];
    let mut overall_max = [f32::NEG_INFINITY; 3];
    let mut any_verts = false;

    for (mat_idx, sm) in submeshes.iter().enumerate() {
        let has_colors = if sm.colors.is_empty() {
            false
        } else if sm.colors.len() == sm.positions.len() {
            true
        } else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "Vertex colors length ({}) does not match positions length ({})",
                    sm.colors.len(),
                    sm.positions.len()
                ),
            ));
        };

        let has_uvs = !sm.uvs.is_empty() && sm.uvs.len() == sm.positions.len();
        let has_tangents = !sm.tangents.is_empty() && sm.tangents.len() == sm.positions.len();
        let has_biome_weights =
            !sm.biome_weights.is_empty() && sm.biome_weights.len() == sm.positions.len();
        let has_skin_attrs = !skins.is_empty()
            && sm.joints.len() == sm.positions.len()
            && sm.weights.len() == sm.positions.len();

        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for p in &sm.positions {
            min[0] = min[0].min(p[0]);
            min[1] = min[1].min(p[1]);
            min[2] = min[2].min(p[2]);
            max[0] = max[0].max(p[0]);
            max[1] = max[1].max(p[1]);
            max[2] = max[2].max(p[2]);
        }
        if sm.positions.is_empty() {
            min = [0.0, 0.0, 0.0];
            max = [0.0, 0.0, 0.0];
        } else {
            any_verts = true;
            for k in 0..3 {
                overall_min[k] = overall_min[k].min(min[k]);
                overall_max[k] = overall_max[k].max(max[k]);
            }
        }

        let flat_indices: Vec<u32> = sm.indices.iter().flat_map(|tri| tri.iter().copied()).collect();
        let normals = if sm.normals.len() == sm.positions.len() {
            sm.normals
                .iter()
                .map(|&n| {
                    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                    if len > 1e-8 {
                        [n[0] / len, n[1] / len, n[2] / len]
                    } else {
                        [0.0, 1.0, 0.0]
                    }
                })
                .collect()
        } else {
            compute_smooth_normals(&sm.positions, &flat_indices)
        };

        // Indices
        let idx_bv = buffer_views_json.len();
        let idx_acc = accessors_json.len();
        let indices_offset = bin_data.len();
        for &idx in &flat_indices {
            bin_data.extend_from_slice(&idx.to_le_bytes());
        }
        let indices_length = bin_data.len() - indices_offset;
        buffer_views_json.push(format!(
            r#"{{"buffer":0,"byteOffset":{},"byteLength":{},"target":34963}}"#,
            indices_offset, indices_length
        ));
        accessors_json.push(format!(
            r#"{{"bufferView":{},"byteOffset":0,"componentType":5125,"count":{},"type":"SCALAR"}}"#,
            idx_bv,
            flat_indices.len()
        ));

        // Positions
        let pos_bv = buffer_views_json.len();
        let pos_acc = accessors_json.len();
        let positions_offset = bin_data.len();
        for p in &sm.positions {
            bin_data.extend_from_slice(&p[0].to_le_bytes());
            bin_data.extend_from_slice(&p[1].to_le_bytes());
            bin_data.extend_from_slice(&p[2].to_le_bytes());
        }
        let positions_length = bin_data.len() - positions_offset;
        buffer_views_json.push(format!(
            r#"{{"buffer":0,"byteOffset":{},"byteLength":{},"target":34962}}"#,
            positions_offset, positions_length
        ));
        accessors_json.push(format!(
            r#"{{"bufferView":{},"byteOffset":0,"componentType":5126,"count":{},"type":"VEC3","min":[{},{},{}],"max":[{},{},{}]}}"#,
            pos_bv,
            sm.positions.len(),
            min[0], min[1], min[2],
            max[0], max[1], max[2]
        ));

        // Normals
        let norm_bv = buffer_views_json.len();
        let norm_acc = accessors_json.len();
        let normals_offset = bin_data.len();
        for n in &normals {
            bin_data.extend_from_slice(&n[0].to_le_bytes());
            bin_data.extend_from_slice(&n[1].to_le_bytes());
            bin_data.extend_from_slice(&n[2].to_le_bytes());
        }
        let normals_length = bin_data.len() - normals_offset;
        buffer_views_json.push(format!(
            r#"{{"buffer":0,"byteOffset":{},"byteLength":{},"target":34962}}"#,
            normals_offset, normals_length
        ));
        accessors_json.push(format!(
            r#"{{"bufferView":{},"byteOffset":0,"componentType":5126,"count":{},"type":"VEC3"}}"#,
            norm_bv,
            normals.len()
        ));

        let mut attr_fields = vec![
            format!(r#""POSITION":{}"#, pos_acc),
            format!(r#""NORMAL":{}"#, norm_acc),
        ];

        // Optional Tangents (VEC4: xyz + w handedness); auto-computed when binding a normal map.
        let has_normal_tex = sm.texture.as_ref().is_some_and(|t| t.normal_rgb.is_some());
        let computed_tangents;
        let export_tangents: &[[f32; 4]] = if has_tangents {
            &sm.tangents
        } else if has_normal_tex && has_uvs && !flat_indices.is_empty() {
            computed_tangents = compute_tangents(&sm.positions, &normals, &sm.uvs, &flat_indices);
            &computed_tangents
        } else {
            &[]
        };
        if !export_tangents.is_empty() {
            let tangent_bv = buffer_views_json.len();
            let tangent_acc = accessors_json.len();
            let tangents_offset = bin_data.len();
            for tangent in export_tangents {
                for &component in tangent {
                    bin_data.extend_from_slice(&component.to_le_bytes());
                }
            }
            let tangents_length = bin_data.len() - tangents_offset;
            buffer_views_json.push(format!(
                r#"{{"buffer":0,"byteOffset":{},"byteLength":{},"target":34962}}"#,
                tangents_offset, tangents_length
            ));
            accessors_json.push(format!(
                r#"{{"bufferView":{},"byteOffset":0,"componentType":5126,"count":{},"type":"VEC4"}}"#,
                tangent_bv,
                export_tangents.len()
            ));
            attr_fields.push(format!(r#""TANGENT":{}"#, tangent_acc));
        }

        // Optional UVs
        if has_uvs {
            let uv_bv = buffer_views_json.len();
            let uv_acc = accessors_json.len();
            let uvs_offset = bin_data.len();
            for uv in &sm.uvs {
                bin_data.extend_from_slice(&uv[0].to_le_bytes());
                bin_data.extend_from_slice(&uv[1].to_le_bytes());
            }
            let uvs_length = bin_data.len() - uvs_offset;
            buffer_views_json.push(format!(
                r#"{{"buffer":0,"byteOffset":{},"byteLength":{},"target":34962}}"#,
                uvs_offset, uvs_length
            ));
            accessors_json.push(format!(
                r#"{{"bufferView":{},"byteOffset":0,"componentType":5126,"count":{},"type":"VEC2"}}"#,
                uv_bv,
                sm.uvs.len()
            ));
            attr_fields.push(format!(r#""TEXCOORD_0":{}"#, uv_acc));
        } else if sm.texture.is_some()
            || matches!(
                sm.material.alpha_mode,
                Some(AlphaMode::Mask) | Some(AlphaMode::Blend)
            )
        {
            let label = sm.material.name.as_deref().unwrap_or("<unnamed>");
            eprintln!(
                "warning: submesh '{}' has texture or alpha_mode {:?} but no TEXCOORD_0 (UVs); shader will sample (0, 0)",
                label, sm.material.alpha_mode
            );
        }

        // Optional Vertex Colors
        if has_colors {
            let col_bv = buffer_views_json.len();
            let col_acc = accessors_json.len();
            let colors_offset = bin_data.len();
            for c in &sm.colors {
                bin_data.extend_from_slice(&c[0].to_le_bytes());
                bin_data.extend_from_slice(&c[1].to_le_bytes());
                bin_data.extend_from_slice(&c[2].to_le_bytes());
            }
            let colors_length = bin_data.len() - colors_offset;
            buffer_views_json.push(format!(
                r#"{{"buffer":0,"byteOffset":{},"byteLength":{},"target":34962}}"#,
                colors_offset, colors_length
            ));
            accessors_json.push(format!(
                r#"{{"bufferView":{},"byteOffset":0,"componentType":5126,"count":{},"type":"VEC3"}}"#,
                col_bv,
                sm.colors.len()
            ));
            attr_fields.push(format!(r#""COLOR_0":{}"#, col_acc));
        }

        // Optional Skinning Attributes (JOINTS_0 + WEIGHTS_0)
        if has_skin_attrs {
            while bin_data.len() % 4 != 0 {
                bin_data.push(0x00);
            }
            let j_bv = buffer_views_json.len();
            let j_acc = accessors_json.len();
            let j_offset = bin_data.len();
            for js in &sm.joints {
                for &j in js {
                    bin_data.extend_from_slice(&j.to_le_bytes());
                }
            }
            let j_length = bin_data.len() - j_offset;
            buffer_views_json.push(format!(
                r#"{{"buffer":0,"byteOffset":{},"byteLength":{},"target":34962}}"#,
                j_offset, j_length
            ));
            accessors_json.push(format!(
                r#"{{"bufferView":{},"byteOffset":0,"componentType":5123,"count":{},"type":"VEC4"}}"#,
                j_bv,
                sm.joints.len()
            ));
            attr_fields.push(format!(r#""JOINTS_0":{}"#, j_acc));

            while bin_data.len() % 4 != 0 {
                bin_data.push(0x00);
            }
            let w_bv = buffer_views_json.len();
            let w_acc = accessors_json.len();
            let w_offset = bin_data.len();
            for ws in &sm.weights {
                for &w in ws {
                    bin_data.extend_from_slice(&w.to_le_bytes());
                }
            }
            let w_length = bin_data.len() - w_offset;
            buffer_views_json.push(format!(
                r#"{{"buffer":0,"byteOffset":{},"byteLength":{},"target":34962}}"#,
                w_offset, w_length
            ));
            accessors_json.push(format!(
                r#"{{"bufferView":{},"byteOffset":0,"componentType":5126,"count":{},"type":"VEC4"}}"#,
                w_bv,
                sm.weights.len()
            ));
            attr_fields.push(format!(r#""WEIGHTS_0":{}"#, w_acc));
        }

        // Optional Biome Weights (exported as TEXCOORD_1.x so glTF validators & glb-opt preserve it)
        if has_biome_weights {
            let bw_bv = buffer_views_json.len();
            let bw_acc = accessors_json.len();
            let bw_offset = bin_data.len();
            for &w in &sm.biome_weights {
                bin_data.extend_from_slice(&w.to_le_bytes());
                bin_data.extend_from_slice(&0.0f32.to_le_bytes());
            }
            let bw_length = bin_data.len() - bw_offset;
            buffer_views_json.push(format!(
                r#"{{"buffer":0,"byteOffset":{},"byteLength":{},"target":34962}}"#,
                bw_offset, bw_length
            ));
            accessors_json.push(format!(
                r#"{{"bufferView":{},"byteOffset":0,"componentType":5126,"count":{},"type":"VEC2"}}"#,
                bw_bv,
                sm.biome_weights.len()
            ));
            attr_fields.push(format!(r#""TEXCOORD_1":{}"#, bw_acc));
        }

        // Optional Embedded PNG Textures (baseColor, metallicRoughness, normal, occlusion)
        let mut pbr_tex_json = String::new();
        let mut mat_extra_json = String::new();
        let mut has_alpha = false;
        let mut has_mr_tex = false;

        if let Some(ref tex) = sm.texture {
            let tex_key = std::rc::Rc::as_ptr(tex);
            let cached = if let Some(&entry) = tex_cache.get(&tex_key) {
                entry
            } else {
                let mut entry = EmbeddedTexIndices {
                    base: None,
                    has_alpha: false,
                    mr: None,
                    normal: None,
                    occ: None,
                    emissive: None,
                };
                match (&tex.rgb, &tex.alpha) {
                    (Some(rgb), Some(alpha)) => {
                        entry.has_alpha = true;
                        let base_png = encode_png_rgba_bytes(rgb, alpha, tex.width, tex.height)?;
                        entry.base = Some(embed_png_texture(
                            &base_png,
                            &mut bin_data,
                            &mut buffer_views_json,
                            &mut images_json,
                            &mut textures_json,
                        ));
                    },
                    (Some(rgb), None) => {
                        let base_png = encode_png_rgb_bytes(rgb, tex.width, tex.height)?;
                        entry.base = Some(embed_png_texture(
                            &base_png,
                            &mut bin_data,
                            &mut buffer_views_json,
                            &mut images_json,
                            &mut textures_json,
                        ));
                    },
                    (None, Some(alpha)) => {
                        entry.has_alpha = true;
                        let white = vec![255u8; (tex.width as usize) * (tex.height as usize) * 3];
                        let base_png = encode_png_rgba_bytes(&white, alpha, tex.width, tex.height)?;
                        entry.base = Some(embed_png_texture(
                            &base_png,
                            &mut bin_data,
                            &mut buffer_views_json,
                            &mut images_json,
                            &mut textures_json,
                        ));
                    },
                    (None, None) => {},
                }
                if let Some(ref mr_rgb) = tex.metallic_roughness_rgb {
                    let mr_png = encode_png_rgb_bytes(mr_rgb, tex.width, tex.height)?;
                    entry.mr = Some(embed_png_texture(
                        &mr_png,
                        &mut bin_data,
                        &mut buffer_views_json,
                        &mut images_json,
                        &mut textures_json,
                    ));
                }
                if let Some(ref normal_rgb) = tex.normal_rgb {
                    let n_png = encode_png_rgb_bytes(normal_rgb, tex.width, tex.height)?;
                    entry.normal = Some(embed_png_texture(
                        &n_png,
                        &mut bin_data,
                        &mut buffer_views_json,
                        &mut images_json,
                        &mut textures_json,
                    ));
                }
                if let Some(ref occlusion) = tex.occlusion {
                    let occlusion_png = encode_png_l8(occlusion, tex.width, tex.height)?;
                    entry.occ = Some(embed_png_texture(
                        &occlusion_png,
                        &mut bin_data,
                        &mut buffer_views_json,
                        &mut images_json,
                        &mut textures_json,
                    ));
                } else if let Some(ref mask) = tex.biome_mask {
                    let mask_png = encode_png_l8(mask, tex.width, tex.height)?;
                    entry.occ = Some(embed_png_texture(
                        &mask_png,
                        &mut bin_data,
                        &mut buffer_views_json,
                        &mut images_json,
                        &mut textures_json,
                    ));
                }
                if let Some(ref emissive_rgb) = tex.emissive_rgb {
                    let em_png = encode_png_rgb_bytes(emissive_rgb, tex.width, tex.height)?;
                    entry.emissive = Some(embed_png_texture(
                        &em_png,
                        &mut bin_data,
                        &mut buffer_views_json,
                        &mut images_json,
                        &mut textures_json,
                    ));
                }
                tex_cache.insert(tex_key, entry);
                entry
            };

            if let Some(base_idx) = cached.base {
                has_alpha = cached.has_alpha;
                pbr_tex_json.push_str(&format!(r#","baseColorTexture":{{"index":{}}}"#, base_idx));
            }
            if let Some(mr_idx) = cached.mr {
                has_mr_tex = true;
                pbr_tex_json.push_str(&format!(r#","metallicRoughnessTexture":{{"index":{}}}"#, mr_idx));
            }
            if let Some(n_idx) = cached.normal {
                if let Some(scale) = sm.material.normal_scale {
                    mat_extra_json.push_str(&format!(
                        r#","normalTexture":{{"index":{},"scale":{}}}"#,
                        n_idx,
                        json_f32(scale)
                    ));
                } else {
                    mat_extra_json.push_str(&format!(r#","normalTexture":{{"index":{}}}"#, n_idx));
                }
            }
            if let Some(m_idx) = cached.occ {
                mat_extra_json.push_str(&format!(r#","occlusionTexture":{{"index":{}}}"#, m_idx));
            }
            if let Some(em_idx) = cached.emissive {
                mat_extra_json.push_str(&format!(r#","emissiveTexture":{{"index":{}}}"#, em_idx));
            }
        }

        match sm.material.alpha_mode {
            Some(AlphaMode::Opaque) => {},
            Some(AlphaMode::Mask) => {
                let cutoff = sm.material.alpha_cutoff.unwrap_or(0.5);
                mat_extra_json.push_str(&format!(r#","alphaMode":"MASK","alphaCutoff":{}"#, cutoff));
            },
            Some(AlphaMode::Blend) => {
                mat_extra_json.push_str(r#","alphaMode":"BLEND""#);
            },
            None => {
                if let Some(cutoff) = sm.material.alpha_cutoff {
                    mat_extra_json.push_str(&format!(r#","alphaMode":"MASK","alphaCutoff":{}"#, cutoff));
                } else if has_alpha {
                    mat_extra_json.push_str(r#","alphaMode":"MASK","alphaCutoff":0.5"#);
                }
            },
        }

        if let Some(em) = sm.material.emissive {
            mat_extra_json.push_str(&format!(
                r#","emissiveFactor":[{},{},{}]"#,
                json_f32(em[0]),
                json_f32(em[1]),
                json_f32(em[2])
            ));
        } else if sm
            .texture
            .as_ref()
            .is_some_and(|t| t.emissive_rgb.is_some())
        {
            mat_extra_json.push_str(r#","emissiveFactor":[1,1,1]"#);
        }

        let mut mat_extensions_json = Vec::new();
        if let Some(strength) = sm.material.emissive_strength {
            uses_emissive_strength_ext = true;
            mat_extensions_json.push(format!(
                r#""KHR_materials_emissive_strength":{{"emissiveStrength":{}}}"#,
                json_f32(strength)
            ));
        }
        if sm.material.sheen_color.is_some() || sm.material.sheen_roughness.is_some() {
            uses_sheen_ext = true;
            let mut sheen_fields = Vec::new();
            if let Some(sc) = sm.material.sheen_color {
                sheen_fields.push(format!(
                    r#""sheenColorFactor":[{},{},{}]"#,
                    json_f32(sc[0]),
                    json_f32(sc[1]),
                    json_f32(sc[2])
                ));
            }
            if let Some(sr) = sm.material.sheen_roughness {
                sheen_fields.push(format!(r#""sheenRoughnessFactor":{}"#, json_f32(sr)));
            }
            mat_extensions_json.push(format!(
                r#""KHR_materials_sheen":{{{}}}"#,
                sheen_fields.join(",")
            ));
        }
        if sm.material.anisotropy_strength.is_some() || sm.material.anisotropy_rotation.is_some() {
            uses_anisotropy_ext = true;
            let mut anisotropy_fields = Vec::new();
            if let Some(strength) = sm.material.anisotropy_strength {
                anisotropy_fields.push(format!(r#""anisotropyStrength":{}"#, json_f32(strength)));
            }
            if let Some(rotation) = sm.material.anisotropy_rotation {
                anisotropy_fields.push(format!(r#""anisotropyRotation":{}"#, json_f32(rotation)));
            }
            mat_extensions_json.push(format!(
                r#""KHR_materials_anisotropy":{{{}}}"#,
                anisotropy_fields.join(",")
            ));
        }
        if sm.material.clearcoat.is_some() || sm.material.clearcoat_roughness.is_some() {
            uses_clearcoat_ext = true;
            let mut clearcoat_fields = Vec::new();
            if let Some(factor) = sm.material.clearcoat {
                clearcoat_fields.push(format!(r#""clearcoatFactor":{}"#, json_f32(factor)));
            }
            if let Some(roughness) = sm.material.clearcoat_roughness {
                clearcoat_fields.push(format!(
                    r#""clearcoatRoughnessFactor":{}"#,
                    json_f32(roughness)
                ));
            }
            mat_extensions_json.push(format!(
                r#""KHR_materials_clearcoat":{{{}}}"#,
                clearcoat_fields.join(",")
            ));
        }
        if let Some(transmission) = sm.material.transmission {
            uses_transmission_ext = true;
            mat_extensions_json.push(format!(
                r#""KHR_materials_transmission":{{"transmissionFactor":{}}}"#,
                json_f32(transmission)
            ));
        }
        if let Some(ior) = sm.material.ior {
            uses_ior_ext = true;
            mat_extensions_json.push(format!(
                r#""KHR_materials_ior":{{"ior":{}}}"#,
                json_f32(ior)
            ));
        }
        if sm.material.thickness.is_some()
            || sm.material.attenuation_color.is_some()
            || sm.material.attenuation_distance.is_some()
        {
            uses_volume_ext = true;
            let mut volume_fields = Vec::new();
            if let Some(thickness) = sm.material.thickness {
                volume_fields.push(format!(r#""thicknessFactor":{}"#, json_f32(thickness)));
            }
            if let Some(color) = sm.material.attenuation_color {
                volume_fields.push(format!(
                    r#""attenuationColor":[{},{},{}]"#,
                    json_f32(color[0]),
                    json_f32(color[1]),
                    json_f32(color[2])
                ));
            }
            if let Some(dist) = sm.material.attenuation_distance {
                volume_fields.push(format!(r#""attenuationDistance":{}"#, json_f32(dist)));
            }
            mat_extensions_json.push(format!(
                r#""KHR_materials_volume":{{{}}}"#,
                volume_fields.join(",")
            ));
        }
        if sm.material.iridescence.is_some() || sm.material.iridescence_ior.is_some() {
            uses_iridescence_ext = true;
            let mut iridescence_fields = Vec::new();
            if let Some(factor) = sm.material.iridescence {
                iridescence_fields.push(format!(r#""iridescenceFactor":{}"#, json_f32(factor)));
            }
            if let Some(ior) = sm.material.iridescence_ior {
                iridescence_fields.push(format!(r#""iridescenceIor":{}"#, json_f32(ior)));
            }
            mat_extensions_json.push(format!(
                r#""KHR_materials_iridescence":{{{}}}"#,
                iridescence_fields.join(",")
            ));
        }
        if !mat_extensions_json.is_empty() {
            mat_extra_json.push_str(&format!(
                r#","extensions":{{{}}}"#,
                mat_extensions_json.join(",")
            ));
        }
        let mut mat_extras_fields: Vec<String> = Vec::new();
        if sm.material.transferred_normals {
            mat_extras_fields.push(r#""transferred_normals":true"#.to_string());
        }
        if !sm.material.allowed_contacts.is_empty() {
            let entries: Vec<String> = sm
                .material
                .allowed_contacts
                .iter()
                .map(|c| {
                    let mut fields = vec![format!(r#""partner":"{}""#, escape_json_str(&c.partner))];
                    if let Some(d) = c.max_depth {
                        fields.push(format!(r#""max_depth":{}"#, json_f32(d)));
                    }
                    if let Some(r) = &c.reason {
                        fields.push(format!(r#""reason":"{}""#, escape_json_str(r)));
                    }
                    format!("{{{}}}", fields.join(","))
                })
                .collect();
            mat_extras_fields.push(format!(r#""allowed_contacts":[{}]"#, entries.join(",")));
        }
        if !mat_extras_fields.is_empty() {
            mat_extra_json.push_str(&format!(r#","extras":{{{}}}"#, mat_extras_fields.join(",")));
        }

        let base_color_factor = if has_colors || sm.texture.is_some() {
            "[1.0,1.0,1.0,1.0]"
        } else {
            "[0.3,0.7,0.3,1.0]"
        };
        let (roughness_factor, metallic_factor) = if has_mr_tex {
            (1.0, 1.0)
        } else {
            (sm.material.roughness, sm.material.metallic)
        };

        let mat_name = match &sm.material.name {
            Some(n) => escape_json_str(n),
            None => format!("Material_{}", mat_idx),
        };
        materials_json.push(format!(
            r#"{{"name":"{}","doubleSided":true,"pbrMetallicRoughness":{{"baseColorFactor":{},"roughnessFactor":{},"metallicFactor":{}{}}}{}}}"#,
            mat_name,
            base_color_factor,
            roughness_factor,
            metallic_factor,
            pbr_tex_json,
            mat_extra_json
        ));

        let primitive_json = format!(
            r#"{{"attributes":{{{}}},"indices":{},"material":{},"mode":4}}"#,
            attr_fields.join(","),
            idx_acc,
            mat_idx
        );
        if sm.instance_transforms.is_empty() {
            let effective_skin = if skins.is_empty() {
                None
            } else {
                sm.skin_index.or_else(|| has_skin_attrs.then_some(0))
            };
            uninstanced_primitives_json.push((effective_skin, primitive_json));
        } else {
            instanced_submeshes.push((
                primitive_json,
                sm.instance_transforms.as_slice(),
                sm.instance_colors.as_slice(),
                sm.instance_normals.as_slice(),
                sm.instance_joints.as_slice(),
                sm.instance_weights.as_slice(),
            ));
        }
        if metadata.is_some() {
            submesh_metas_json.push(submesh_meta_json(mat_idx, sm, min, max, has_alpha));
        }
    }

    if !any_verts {
        overall_min = [0.0, 0.0, 0.0];
        overall_max = [0.0, 0.0, 0.0];
    }

    let mut meshes_json = Vec::new();
    let mut root_node_fields = Vec::new();
    if let Some(meta) = metadata {
        if let Some(ref name) = meta.name {
            root_node_fields.push(format!(r#""name":"{}""#, escape_json_str(name)));
        }
    }
    let multi_skin = skins.len() > 1;
    let static_primitives: Vec<String> = uninstanced_primitives_json
        .iter()
        .filter_map(|(si, p)| {
            if multi_skin {
                si.is_none().then(|| p.clone())
            } else {
                Some(p.clone())
            }
        })
        .collect();
    if !static_primitives.is_empty() {
        meshes_json.push(format!(
            r#"{{"primitives":[{}]}}"#,
            static_primitives.join(",")
        ));
        root_node_fields.push(r#""mesh":0"#.to_string());
        if !multi_skin && !skins.is_empty() {
            root_node_fields.push(r#""skin":0"#.to_string());
        }
    }
    if let Some(meta) = metadata {
        root_node_fields.push(format!(
            r#""extras":{}"#,
            root_extras_json(meta, submeshes, &submesh_metas_json, overall_min, overall_max)
        ));
    }
    let mut nodes_json = vec![format!("{{{}}}", root_node_fields.join(","))];
    let mut scene_nodes = vec!["0".to_string()];
    let mut skins_json_list = Vec::with_capacity(skins.len());

    for (skin_idx, skin) in skins.iter().enumerate() {
        if skin.joints.is_empty() {
            continue;
        }
        while bin_data.len() % 4 != 0 {
            bin_data.push(0x00);
        }
        let ibm_bv = buffer_views_json.len();
        let ibm_acc = accessors_json.len();
        let ibm_offset = bin_data.len();
        for j in &skin.joints {
            let [px, py, pz] = j.position;
            let mat = [
                1.0f32, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
                -px, -py, -pz, 1.0,
            ];
            for v in mat {
                bin_data.extend_from_slice(&v.to_le_bytes());
            }
        }
        let ibm_length = bin_data.len() - ibm_offset;
        buffer_views_json.push(format!(
            r#"{{"buffer":0,"byteOffset":{},"byteLength":{}}}"#,
            ibm_offset, ibm_length
        ));
        accessors_json.push(format!(
            r#"{{"bufferView":{},"byteOffset":0,"componentType":5126,"count":{},"type":"MAT4"}}"#,
            ibm_bv,
            skin.joints.len()
        ));

        let (_, bind_rotation, _) = decompose_mat4_trs(&skin.bind_transform.0);
        let joint_node_base = nodes_json.len();
        let mut joint_node_indices = Vec::with_capacity(skin.joints.len());
        for (ji, j) in skin.joints.iter().enumerate() {
            let node_idx = joint_node_base + ji;
            joint_node_indices.push(node_idx.to_string());
            let mut j_fields = vec![format!(r#""name":"{}""#, escape_json_str(&j.name))];
            let local_t = if j.parent >= 0 && (j.parent as usize) < skin.joints.len() {
                let p = skin.joints[j.parent as usize].position;
                [j.position[0] - p[0], j.position[1] - p[1], j.position[2] - p[2]]
            } else {
                scene_nodes.push(node_idx.to_string());
                j.position
            };
            j_fields.push(format!(
                r#""translation":[{},{},{}]"#,
                local_t[0], local_t[1], local_t[2]
            ));
            if let Some(rot) = compute_joint_pose_rotation(&skin.poses, &j.name, bind_rotation) {
                j_fields.push(format!(
                    r#""rotation":[{},{},{},{}]"#,
                    rot[0], rot[1], rot[2], rot[3]
                ));
            }
            let children: Vec<String> = skin
                .joints
                .iter()
                .enumerate()
                .filter_map(|(ci, cj)| (cj.parent == ji as i32).then(|| (joint_node_base + ci).to_string()))
                .collect();
            if !children.is_empty() {
                j_fields.push(format!(r#""children":[{}]"#, children.join(",")));
            }
            nodes_json.push(format!("{{{}}}", j_fields.join(",")));
        }

        let gltf_skin_idx = skins_json_list.len();
        let skin_name_field = skin
            .name
            .as_deref()
            .map(|n| format!(r#""name":"{}","#, escape_json_str(n)))
            .unwrap_or_default();
        skins_json_list.push(format!(
            r#"{{{}"inverseBindMatrices":{},"joints":[{}]}}"#,
            skin_name_field,
            ibm_acc,
            joint_node_indices.join(",")
        ));

        if multi_skin {
            let skin_prims: Vec<String> = uninstanced_primitives_json
                .iter()
                .filter_map(|(si, p)| (*si == Some(skin_idx)).then(|| p.clone()))
                .collect();
            if !skin_prims.is_empty() {
                let mesh_idx = meshes_json.len();
                meshes_json.push(format!(r#"{{"primitives":[{}]}}"#, skin_prims.join(",")));
                let skin_node_idx = nodes_json.len();
                let node_name = skin
                    .name
                    .clone()
                    .unwrap_or_else(|| format!("skin_{skin_idx}"));
                nodes_json.push(format!(
                    r#"{{"name":"{}","mesh":{},"skin":{}}}"#,
                    escape_json_str(&node_name),
                    mesh_idx,
                    gltf_skin_idx
                ));
                scene_nodes.push(skin_node_idx.to_string());
            }
        }
    }

    let skins_chunk = if skins_json_list.is_empty() {
        String::new()
    } else {
        format!(r#","skins":[{}]"#, skins_json_list.join(","))
    };

    // Emit instanced submeshes once each:
    // - with any per-instance attribute (`colors`, `normals`, `joints`, `weights`), emit a single node using `EXT_mesh_gpu_instancing`
    // - otherwise, emit one node per transform matrix referencing the shared mesh.
    let mut uses_gpu_instancing_ext = false;
    for (primitive_json, transforms, inst_colors, inst_normals, inst_joints, inst_weights) in instanced_submeshes {
        let inst_mesh_idx = meshes_json.len();
        meshes_json.push(format!(r#"{{"primitives":[{}]}}"#, primitive_json));
        let has_colors = inst_colors.len() == transforms.len() && !inst_colors.is_empty();
        let has_normals = inst_normals.len() == transforms.len() && !inst_normals.is_empty();
        let has_joints = inst_joints.len() == transforms.len() && !inst_joints.is_empty();
        let has_weights = inst_weights.len() == transforms.len() && !inst_weights.is_empty();
        if has_colors || has_normals || has_joints || has_weights {
            uses_gpu_instancing_ext = true;
            let count = transforms.len();
            let mut translations = Vec::with_capacity(count);
            let mut rotations = Vec::with_capacity(count);
            let mut scales = Vec::with_capacity(count);
            for t in transforms {
                let (tr, rot, sc) = decompose_mat4_trs(&t.0);
                translations.push(tr);
                rotations.push(rot);
                scales.push(sc);
            }
            let append_vec3_acc = |bin: &mut Vec<u8>,
                                   bvs: &mut Vec<String>,
                                   accs: &mut Vec<String>,
                                   data: &[[f32; 3]]|
             -> usize {
                while bin.len() % 4 != 0 {
                    bin.push(0x00);
                }
                let bv_idx = bvs.len();
                let acc_idx = accs.len();
                let offset = bin.len();
                for v in data {
                    for c in v {
                        bin.extend_from_slice(&c.to_le_bytes());
                    }
                }
                let len = bin.len() - offset;
                bvs.push(format!(r#"{{"buffer":0,"byteOffset":{},"byteLength":{}}}"#, offset, len));
                accs.push(format!(
                    r#"{{"bufferView":{},"byteOffset":0,"componentType":5126,"count":{},"type":"VEC3"}}"#,
                    bv_idx,
                    data.len()
                ));
                acc_idx
            };
            let append_vec4_acc = |bin: &mut Vec<u8>,
                                   bvs: &mut Vec<String>,
                                   accs: &mut Vec<String>,
                                   data: &[[f32; 4]]|
             -> usize {
                while bin.len() % 4 != 0 {
                    bin.push(0x00);
                }
                let bv_idx = bvs.len();
                let acc_idx = accs.len();
                let offset = bin.len();
                for v in data {
                    for c in v {
                        bin.extend_from_slice(&c.to_le_bytes());
                    }
                }
                let len = bin.len() - offset;
                bvs.push(format!(r#"{{"buffer":0,"byteOffset":{},"byteLength":{}}}"#, offset, len));
                accs.push(format!(
                    r#"{{"bufferView":{},"byteOffset":0,"componentType":5126,"count":{},"type":"VEC4"}}"#,
                    bv_idx,
                    data.len()
                ));
                acc_idx
            };
            let append_u16_vec4_acc = |bin: &mut Vec<u8>,
                                       bvs: &mut Vec<String>,
                                       accs: &mut Vec<String>,
                                       data: &[[u16; 4]]|
             -> usize {
                while bin.len() % 4 != 0 {
                    bin.push(0x00);
                }
                let bv_idx = bvs.len();
                let acc_idx = accs.len();
                let offset = bin.len();
                for v in data {
                    for c in v {
                        bin.extend_from_slice(&c.to_le_bytes());
                    }
                }
                let len = bin.len() - offset;
                bvs.push(format!(r#"{{"buffer":0,"byteOffset":{},"byteLength":{}}}"#, offset, len));
                accs.push(format!(
                    r#"{{"bufferView":{},"byteOffset":0,"componentType":5123,"count":{},"type":"VEC4"}}"#,
                    bv_idx,
                    data.len()
                ));
                acc_idx
            };
            let tr_acc = append_vec3_acc(&mut bin_data, &mut buffer_views_json, &mut accessors_json, &translations);
            let rot_acc = append_vec4_acc(&mut bin_data, &mut buffer_views_json, &mut accessors_json, &rotations);
            let sc_acc = append_vec3_acc(&mut bin_data, &mut buffer_views_json, &mut accessors_json, &scales);
            let mut ext_attrs = vec![
                format!(r#""TRANSLATION":{}"#, tr_acc),
                format!(r#""ROTATION":{}"#, rot_acc),
                format!(r#""SCALE":{}"#, sc_acc),
            ];
            if has_colors {
                let col_acc = append_vec3_acc(&mut bin_data, &mut buffer_views_json, &mut accessors_json, inst_colors);
                ext_attrs.push(format!(r#""_COLOR_0":{}"#, col_acc));
            }
            if has_normals {
                let norm_acc = append_vec3_acc(&mut bin_data, &mut buffer_views_json, &mut accessors_json, inst_normals);
                ext_attrs.push(format!(r#""_NORMAL_0":{}"#, norm_acc));
            }
            if has_joints {
                let j_acc = append_u16_vec4_acc(&mut bin_data, &mut buffer_views_json, &mut accessors_json, inst_joints);
                ext_attrs.push(format!(r#""_JOINTS_0":{}"#, j_acc));
            }
            if has_weights {
                let w_acc = append_vec4_acc(&mut bin_data, &mut buffer_views_json, &mut accessors_json, inst_weights);
                ext_attrs.push(format!(r#""_WEIGHTS_0":{}"#, w_acc));
            }
            let skin_field = if !skins.is_empty() && (has_joints || has_weights) {
                r#","skin":0"#
            } else {
                ""
            };
            let node_idx = nodes_json.len();
            nodes_json.push(format!(
                r#"{{"mesh":{}{},"extensions":{{"EXT_mesh_gpu_instancing":{{"attributes":{{{}}}}}}}}}"#,
                inst_mesh_idx,
                skin_field,
                ext_attrs.join(",")
            ));
            scene_nodes.push(node_idx.to_string());
        } else {
            for transform in transforms {
                let col_major = mat4_to_gltf_column_major(&transform.0);
                let matrix_json: Vec<String> = col_major.iter().map(|&v| json_f32(v)).collect();
                let node_idx = nodes_json.len();
                nodes_json.push(format!(
                    r#"{{"mesh":{},"matrix":[{}]}}"#,
                    inst_mesh_idx,
                    matrix_json.join(",")
                ));
                scene_nodes.push(node_idx.to_string());
            }
        }
    }

    // Align binary buffer to 4 bytes with zero-padding (GLB requirement)
    while bin_data.len() % 4 != 0 {
        bin_data.push(0x00);
    }
    let total_bin_len = bin_data.len() as u32;

    let tex_chunks = if images_json.is_empty() {
        String::new()
    } else {
        format!(
            r#","samplers":[{{"magFilter":9729,"minFilter":9987,"wrapS":33071,"wrapT":33071}}],"images":[{}],"textures":[{}]"#,
            images_json.join(","),
            textures_json.join(",")
        )
    };

    let mut extensions_used = Vec::new();
    if uses_sheen_ext {
        extensions_used.push(r#""KHR_materials_sheen""#);
    }
    if uses_anisotropy_ext {
        extensions_used.push(r#""KHR_materials_anisotropy""#);
    }
    if uses_clearcoat_ext {
        extensions_used.push(r#""KHR_materials_clearcoat""#);
    }
    if uses_emissive_strength_ext {
        extensions_used.push(r#""KHR_materials_emissive_strength""#);
    }
    if uses_transmission_ext {
        extensions_used.push(r#""KHR_materials_transmission""#);
    }
    if uses_ior_ext {
        extensions_used.push(r#""KHR_materials_ior""#);
    }
    if uses_volume_ext {
        extensions_used.push(r#""KHR_materials_volume""#);
    }
    if uses_iridescence_ext {
        extensions_used.push(r#""KHR_materials_iridescence""#);
    }
    if uses_gpu_instancing_ext {
        extensions_used.push(r#""EXT_mesh_gpu_instancing""#);
    }
    let extensions_used_chunk = if extensions_used.is_empty() {
        String::new()
    } else {
        format!(r#","extensionsUsed":[{}]"#, extensions_used.join(","))
    };

    let json_text = format!(
        r#"{{"asset":{{"version":"2.0","generator":"ucad-engine"}},"scene":0,"scenes":[{{"nodes":[{}]}}],"nodes":[{}],"materials":[{}],"meshes":[{}],"accessors":[{}],"bufferViews":[{}],"buffers":[{{"byteLength":{}}}]{}{}{}}}"#,
        scene_nodes.join(","),
        nodes_json.join(","),
        materials_json.join(","),
        meshes_json.join(","),
        accessors_json.join(","),
        buffer_views_json.join(","),
        total_bin_len,
        skins_chunk,
        tex_chunks,
        extensions_used_chunk,
    );

    let mut json_bytes = json_text.into_bytes();
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    let json_len = json_bytes.len() as u32;
    let total_file_length = 12 + 8 + json_len + 8 + total_bin_len;

    let mut file = File::create(path)?;
    file.write_all(b"glTF")?;
    file.write_all(&2u32.to_le_bytes())?;
    file.write_all(&total_file_length.to_le_bytes())?;
    file.write_all(&json_len.to_le_bytes())?;
    file.write_all(&0x4E4F534Au32.to_le_bytes())?;
    file.write_all(&json_bytes)?;
    file.write_all(&total_bin_len.to_le_bytes())?;
    file.write_all(&0x004E4942u32.to_le_bytes())?;
    file.write_all(&bin_data)?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::rc::Rc;

    #[test]
    fn test_export_glb_with_and_without_vertex_colors() {
        let dir = std::env::temp_dir();

        // With vertex colors
        let color_path = dir.join("test_vertex_colors.glb");
        let mesh = MeshData {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            colors: vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            indices: vec![0, 1, 2],
        };
        export_glb(&color_path, &mesh).expect("export with colors should succeed");

        let bytes = fs::read(&color_path).unwrap();
        assert_eq!(&bytes[0..4], b"glTF");
        let total_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        assert_eq!(total_len, bytes.len());

        let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        assert_eq!(&bytes[16..20], b"JSON");
        let json_str = std::str::from_utf8(&bytes[20..20 + json_len]).unwrap().trim();
        assert!(json_str.contains(r#""NORMAL":2"#));
        assert!(json_str.contains(r#""COLOR_0":3"#));
        assert!(json_str.contains(r#""baseColorFactor":[1.0,1.0,1.0,1.0]"#));

        let bin_header_off = 20 + json_len;
        let bin_len = u32::from_le_bytes(bytes[bin_header_off..bin_header_off + 4].try_into().unwrap()) as usize;
        assert_eq!(&bytes[bin_header_off + 4..bin_header_off + 8], b"BIN\0");
        assert_eq!(bin_len, 120);
        assert_eq!(bin_header_off + 8 + bin_len, bytes.len());

        let bin_slice = &bytes[bin_header_off + 8..];
        let nz0 = f32::from_le_bytes(bin_slice[56..60].try_into().unwrap());
        assert!((nz0 - 1.0).abs() < 1e-6);
        let r0 = f32::from_le_bytes(bin_slice[84..88].try_into().unwrap());
        let g1 = f32::from_le_bytes(bin_slice[100..104].try_into().unwrap());
        let b2 = f32::from_le_bytes(bin_slice[116..120].try_into().unwrap());
        assert_eq!(r0, 1.0);
        assert_eq!(g1, 1.0);
        assert_eq!(b2, 1.0);

        let _ = fs::remove_file(&color_path);

        // Without vertex colors
        let no_color_path = dir.join("test_no_colors.glb");
        let mesh_no_color = MeshData {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            colors: vec![],
            indices: vec![0, 1, 2],
        };
        export_glb(&no_color_path, &mesh_no_color).expect("export without colors should succeed");
        let bytes2 = fs::read(&no_color_path).unwrap();
        let json_len2 = u32::from_le_bytes(bytes2[12..16].try_into().unwrap()) as usize;
        let json_str2 = std::str::from_utf8(&bytes2[20..20 + json_len2]).unwrap().trim();
        assert!(json_str2.contains(r#""NORMAL":2"#));
        assert!(!json_str2.contains("COLOR_0"));
        assert!(json_str2.contains(r#""baseColorFactor":[0.3,0.7,0.3,1.0]"#));

        let _ = fs::remove_file(&no_color_path);
    }

    #[test]
    fn test_export_glb_mismatched_colors_error() {
        let path = std::env::temp_dir().join("test_bad_colors.glb");
        let mesh = MeshData {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            colors: vec![[1.0, 0.0, 0.0]],
            indices: vec![0, 1, 2],
        };
        let err = export_glb(&path, &mesh).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn test_export_surface_glb_multi_material() {
        let path = std::env::temp_dir().join("test_multi_material.glb");
        let s1 = Surface::from_mesh(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![[1.0, 0.0, 0.0]; 3],
            vec![[0, 1, 2]],
        )
        .with_material(0.15, 0.0, None, None, None);
        let s2 = Surface::from_mesh(
            vec![[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]],
            vec![[0.0, 1.0, 0.0]; 3],
            vec![[0, 1, 2]],
        )
        .with_material(0.85, 0.9, None, None, None);
        let combined = Surface::combine([&s1, &s2]);
        export_surface_glb(&path, &combined).expect("multi-material export should succeed");

        let bytes = fs::read(&path).unwrap();
        let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let json_str = std::str::from_utf8(&bytes[20..20 + json_len]).unwrap().trim();
        assert!(json_str.contains(r#""roughnessFactor":0.15,"metallicFactor":0"#));
        assert!(json_str.contains(r#""roughnessFactor":0.85,"metallicFactor":0.9"#));
        assert!(json_str.contains(r#""material":0"#));
        assert!(json_str.contains(r#""material":1"#));

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn test_export_surface_glb_with_texture() {
        let path = std::env::temp_dir().join("test_textured.glb");
        let tex = Rc::new(TextureData {
            width: 2,
            height: 2,
            rgb: Some(vec![255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255]),
            alpha: None,
            normal_rgb: None,
            metallic_roughness_rgb: None,
            biome_mask: None,
            occlusion: None,
            emissive_rgb: None,
        });
        let s = Surface::from_textured_mesh(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            vec![[0, 1, 2]],
            tex,
        );
        export_surface_glb(&path, &s).expect("textured export should succeed");

        let bytes = fs::read(&path).unwrap();
        let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let json_str = std::str::from_utf8(&bytes[20..20 + json_len]).unwrap().trim();
        assert!(json_str.contains(r#""TEXCOORD_0":3"#));
        assert!(json_str.contains(r#""mimeType":"image/png""#));
        assert!(json_str.contains(r#""baseColorTexture":{"index":0}"#));

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn test_export_surface_glb_with_pbr_maps_and_alpha_mask() {
        let path = std::env::temp_dir().join("test_pbr_maps_alpha.glb");
        let tex = Rc::new(TextureData {
            width: 2,
            height: 2,
            rgb: Some(vec![[200, 150, 100]; 4].into_iter().flatten().collect()),
            alpha: Some(vec![255, 0, 255, 0]),
            normal_rgb: Some(vec![[128, 128, 255]; 4].into_iter().flatten().collect()),
            metallic_roughness_rgb: Some(vec![[0, 200, 0]; 4].into_iter().flatten().collect()),
            biome_mask: None,
            occlusion: None,
            emissive_rgb: None,
        });
        let s = Surface::from_textured_mesh(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            vec![[0, 1, 2]],
            tex,
        )
        .with_material(0.6, 0.0, Some("FurCard".into()), Some(0.45), None);
        export_surface_glb(&path, &s).expect("pbr maps export should succeed");

        let bytes = fs::read(&path).unwrap();
        let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let json_str = std::str::from_utf8(&bytes[20..20 + json_len]).unwrap().trim();
        assert!(json_str.contains(r#""baseColorTexture":{"index":0}"#));
        assert!(json_str.contains(r#""metallicRoughnessTexture":{"index":1}"#));
        assert!(json_str.contains(r#""normalTexture":{"index":2}"#));
        assert!(json_str.contains(r#""alphaMode":"MASK","alphaCutoff":0.45"#));

        let s_blend = s.with_material(0.8, 0.0, Some("FurBlend".into()), None, Some(AlphaMode::Blend));
        let blend_path = std::env::temp_dir().join("test_pbr_blend.glb");
        export_surface_glb(&blend_path, &s_blend).expect("blend export should succeed");
        let b2 = fs::read(&blend_path).unwrap();
        let jlen2 = u32::from_le_bytes(b2[12..16].try_into().unwrap()) as usize;
        let jstr2 = std::str::from_utf8(&b2[20..20 + jlen2]).unwrap().trim();
        assert!(jstr2.contains(r#""alphaMode":"BLEND""#));
        assert!(!jstr2.contains("alphaCutoff"));

        let _ = fs::remove_file(&blend_path);

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn test_export_surface_glb_with_metadata() {
        let dir = std::env::temp_dir();
        let plain_path = dir.join("test_meta_plain.glb");
        let meta_path = dir.join("test_meta_with.glb");

        let s = Surface::from_mesh(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
            vec![[1.0, 0.5, 0.0]; 3],
            vec![[0, 1, 2]],
        )
        .with_material(0.4, 0.1, Some("body".into()), None, None);

        let meta = GlbMetadata {
            name: Some("lion".into()),
            inputs: vec!["examples/lion.ulam".into()],
            entry: "main".into(),
            parameters: vec![GlbParamMetadata {
                name: "seed".into(),
                ty: "int".into(),
                value: Some(GlbParamValue::Integer(47)),
                source: "auto",
            }],
        };

        export_surface_glb(&plain_path, &s).expect("plain export should succeed");
        export_surface_glb_with_metadata(&meta_path, &s, Some(&meta))
            .expect("metadata export should succeed");

        let plain_bytes = fs::read(&plain_path).unwrap();
        let meta_bytes = fs::read(&meta_path).unwrap();

        let plain_json_len = u32::from_le_bytes(plain_bytes[12..16].try_into().unwrap()) as usize;
        let meta_json_len = u32::from_le_bytes(meta_bytes[12..16].try_into().unwrap()) as usize;

        // Binary chunk must be identical regardless of metadata.
        let plain_bin = &plain_bytes[20 + plain_json_len..];
        let meta_bin = &meta_bytes[20 + meta_json_len..];
        assert_eq!(plain_bin, meta_bin);

        let json_str = std::str::from_utf8(&meta_bytes[20..20 + meta_json_len])
            .unwrap()
            .trim();
        assert!(json_str.contains(r#""name":"lion""#));
        assert!(json_str.contains(r#""extras":{"ulam":{"#));
        assert!(json_str.contains(r#""inputs":["examples/lion.ulam"]"#));
        assert!(json_str.contains(r#""entry":"main""#));
        assert!(json_str.contains(r#""parameters":[{"name":"seed","type":"int","value":47,"source":"auto"}]"#));
        assert!(json_str.contains(r#""submeshes":[{"index":0,"name":"body","vertices":3,"triangles":1"#));

        let _ = fs::remove_file(&plain_path);
        let _ = fs::remove_file(&meta_path);
    }

    #[test]
    fn test_export_surface_glb_allowed_contacts() {
        let path = std::env::temp_dir().join("test_allowed_contacts.glb");
        let s = Surface::from_mesh(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![[1.0, 1.0, 1.0]; 3],
            vec![[0, 1, 2]],
        )
        .with_material_ext(0.5, 0.2, Some("Collar".to_string()), None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None)
        .with_allowed_contact("Back".to_string(), Some(0.015), Some("shingled overlap".to_string()))
        .with_allowed_contact("Trim".to_string(), None, None);
        export_surface_glb(&path, &s).expect("export should succeed");
        let bytes = fs::read(&path).unwrap();
        let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let json_str = std::str::from_utf8(&bytes[20..20 + json_len]).unwrap().trim();
        assert!(json_str.contains(
            r#""extras":{"allowed_contacts":[{"partner":"Back","max_depth":0.015,"reason":"shingled overlap"},{"partner":"Trim"}]}"#
        ));
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn test_export_surface_glb_tangents_and_occlusion() {
        let path = std::env::temp_dir().join("test_tangents_occlusion.glb");
        let tex = Rc::new(TextureData {
            width: 2,
            height: 2,
            rgb: Some(vec![200, 150, 100, 200, 150, 100, 200, 150, 100, 200, 150, 100]),
            alpha: None,
            normal_rgb: None,
            metallic_roughness_rgb: None,
            biome_mask: None,
            occlusion: Some(vec![255, 180, 120, 60]),
            emissive_rgb: None,
        });
        let surface = Surface {
            submeshes: vec![SubMesh {
                positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                normals: vec![[0.0, 0.0, 1.0]; 3],
                tangents: vec![[1.0, 0.0, 0.0, 1.0]; 3],
                colors: Vec::new(),
                uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
                biome_weights: Vec::new(),
                joints: Vec::new(),
                weights: Vec::new(),
                skin_index: None,
                indices: vec![[0, 1, 2]],
                material: PbrMaterial::default(),
                texture: Some(tex),
                sdf_info: None,
                instance_transforms: Vec::new(),
                instance_colors: Vec::new(),
                instance_normals: Vec::new(),
                instance_joints: Vec::new(),
                instance_weights: Vec::new(),
                zones: Vec::new(),
            }],
            joints: Vec::new(),
            skins: Vec::new(),
            placements: Vec::new(),
        };
        export_surface_glb(&path, &surface).expect("tangent+occlusion export should succeed");

        let bytes = fs::read(&path).unwrap();
        let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let json_str = std::str::from_utf8(&bytes[20..20 + json_len]).unwrap().trim();
        assert!(json_str.contains(r#""TANGENT":3"#));
        assert!(json_str.contains(r#""componentType":5126,"count":3,"type":"VEC4""#));
        assert!(json_str.contains(r#""occlusionTexture":{"index":1}"#));

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn test_export_surface_glb_pbr_extensions() {
        let path = std::env::temp_dir().join("test_pbr_extensions.glb");
        let surface = Surface::from_mesh(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![[0.8, 0.6, 0.4]; 3],
            vec![[0, 1, 2]],
        )
        .with_material_ext(
            0.5,
            0.2,
            Some("ExtendedMat".into()),
            None,
            None,
            Some([0.9, 0.8, 0.7]),
            Some(0.4),
            Some(0.6),
            Some(0.25),
            Some(0.8),
            Some(0.1),
            Some([0.5, 0.75, 0.9]),
            Some(2.5),
            Some(1.4),
            Some(0.35),
            Some(1.31),
            Some(0.08),
            Some([0.2, 0.65, 1.0]),
            Some(0.15),
            Some(0.55),
            Some(1.5),
        );
        export_surface_glb(&path, &surface).expect("pbr extensions export should succeed");

        let bytes = fs::read(&path).unwrap();
        let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let json_str = std::str::from_utf8(&bytes[20..20 + json_len]).unwrap().trim();
        assert!(json_str.contains(r#""emissiveFactor":[0.5,0.75,0.9]"#));
        assert!(json_str.contains(r#""KHR_materials_emissive_strength":{"emissiveStrength":2.5}"#));
        assert!(json_str.contains(r#""KHR_materials_sheen":{"sheenColorFactor":[0.9,0.8,0.7],"sheenRoughnessFactor":0.4}"#));
        assert!(json_str.contains(r#""KHR_materials_anisotropy":{"anisotropyStrength":0.6,"anisotropyRotation":0.25}"#));
        assert!(json_str.contains(r#""KHR_materials_clearcoat":{"clearcoatFactor":0.8,"clearcoatRoughnessFactor":0.1}"#));
        assert!(json_str.contains(r#""KHR_materials_transmission":{"transmissionFactor":0.35}"#));
        assert!(json_str.contains(r#""KHR_materials_ior":{"ior":1.31}"#));
        assert!(json_str.contains(r#""KHR_materials_volume":{"thicknessFactor":0.08,"attenuationColor":[0.2,0.65,1],"attenuationDistance":0.15}"#));
        assert!(json_str.contains(r#""KHR_materials_iridescence":{"iridescenceFactor":0.55,"iridescenceIor":1.5}"#));
        assert!(json_str.contains(r#""extensionsUsed":["KHR_materials_sheen","KHR_materials_anisotropy","KHR_materials_clearcoat","KHR_materials_emissive_strength","KHR_materials_transmission","KHR_materials_ior","KHR_materials_volume","KHR_materials_iridescence"]"#));

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn test_export_surface_glb_instanced_nodes_reuse_mesh() {
        use crate::mat4::Mat4;
        let path_single = std::env::temp_dir().join("test_instanced_single.glb");
        let path_instanced = std::env::temp_dir().join("test_instanced_multi.glb");

        let base_submesh = SubMesh {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            tangents: Vec::new(),
            colors: vec![[1.0, 1.0, 1.0]; 3],
            uvs: Vec::new(),
            biome_weights: Vec::new(),
            joints: Vec::new(),
            weights: Vec::new(),
            skin_index: None,
            indices: vec![[0, 1, 2]],
            material: PbrMaterial::default(),
            texture: None,
            sdf_info: None,
            instance_transforms: Vec::new(),
            instance_colors: Vec::new(),
            instance_normals: Vec::new(),
            instance_joints: Vec::new(),
            instance_weights: Vec::new(),
            zones: Vec::new(),
        };

        let single_surface = Surface {
            submeshes: vec![base_submesh.clone()],
            joints: Vec::new(),
            skins: Vec::new(),
            placements: Vec::new(),
        };
        export_surface_glb(&path_single, &single_surface).expect("single export should succeed");

        let mut instanced_submesh = base_submesh;
        instanced_submesh.instance_transforms = vec![
            Mat4::from_frame([1.0, 2.0, 3.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
            Mat4::from_frame([4.0, 5.0, 6.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
            Mat4::from_frame([7.0, 8.0, 9.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        ];
        let instanced_surface = Surface {
            submeshes: vec![instanced_submesh.clone()],
            joints: Vec::new(),
            skins: Vec::new(),
            placements: Vec::new(),
        };
        export_surface_glb(&path_instanced, &instanced_surface)
            .expect("instanced export should succeed");

        let bytes_single = fs::read(&path_single).unwrap();
        let bytes_instanced = fs::read(&path_instanced).unwrap();
        let jlen_single = u32::from_le_bytes(bytes_single[12..16].try_into().unwrap()) as usize;
        let jlen_instanced = u32::from_le_bytes(bytes_instanced[12..16].try_into().unwrap()) as usize;

        // Zero vertex buffer duplication: binary chunk is identical to a single copy!
        assert_eq!(
            &bytes_single[20 + jlen_single..],
            &bytes_instanced[20 + jlen_instanced..]
        );

        let json_str = std::str::from_utf8(&bytes_instanced[20..20 + jlen_instanced])
            .unwrap()
            .trim();
        assert!(json_str.contains(r#""matrix":[1,0,0,0,0,1,0,0,0,0,1,0,1,2,3,1]"#));
        assert!(json_str.contains(r#""matrix":[1,0,0,0,0,1,0,0,0,0,1,0,4,5,6,1]"#));
        assert!(json_str.contains(r#""matrix":[1,0,0,0,0,1,0,0,0,0,1,0,7,8,9,1]"#));
        assert_eq!(json_str.matches(r#""mesh":0"#).count(), 3);

        // With per-instance colors and normals, exports `EXT_mesh_gpu_instancing` with `_COLOR_0` and `_NORMAL_0`.
        let path_gpu = std::env::temp_dir().join("test_gpu_instancing_colors.glb");
        let mut gpu_submesh = instanced_submesh;
        gpu_submesh.instance_colors = vec![[1.0, 0.2, 0.1], [0.2, 1.0, 0.3], [0.1, 0.3, 1.0]];
        gpu_submesh.instance_normals = vec![[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        export_surface_glb(
            &path_gpu,
            &Surface {
                submeshes: vec![gpu_submesh],
                joints: Vec::new(),
                skins: Vec::new(),
                placements: Vec::new(),
            },
        )
        .expect("GPU instanced export should succeed");
        let gpu_bytes = fs::read(&path_gpu).unwrap();
        let jlen_gpu = u32::from_le_bytes(gpu_bytes[12..16].try_into().unwrap()) as usize;
        let gpu_json = std::str::from_utf8(&gpu_bytes[20..20 + jlen_gpu]).unwrap().trim();
        assert!(gpu_json.contains(r#""EXT_mesh_gpu_instancing""#));
        assert!(gpu_json.contains(r#""TRANSLATION""#));
        assert!(gpu_json.contains(r#""ROTATION""#));
        assert!(gpu_json.contains(r#""SCALE""#));
        assert!(gpu_json.contains(r#""_COLOR_0""#));
        assert!(gpu_json.contains(r#""_NORMAL_0""#));
        assert!(gpu_json.contains(r#""extensionsUsed":["EXT_mesh_gpu_instancing"]"#));

        let _ = fs::remove_file(&path_single);
        let _ = fs::remove_file(&path_instanced);
        let _ = fs::remove_file(&path_gpu);
    }
}
