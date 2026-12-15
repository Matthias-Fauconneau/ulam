use std::fs::File;
use std::io::{self, Write};
use std::path::Path;
use image::{ColorType, ImageEncoder, codecs::png::PngEncoder};
use crate::surface::{AlphaMode, PbrMaterial, SubMesh, Surface};
#[cfg(test)]
use crate::surface::TextureData;

#[cfg(test)]
pub struct MeshData {
    pub positions: Vec<[f32; 3]>,
    pub colors: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
}

fn encode_png_rgb_bytes(rgb: &[u8], width: u32, height: u32) -> io::Result<Vec<u8>> {
    let mut png_bytes = Vec::new();
    PngEncoder::new(&mut png_bytes)
        .write_image(rgb, width, height, ColorType::Rgb8.into())
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    Ok(png_bytes)
}

fn encode_png_rgba_bytes(rgb: &[u8], alpha: &[u8], width: u32, height: u32) -> io::Result<Vec<u8>> {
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

fn encode_png_l8(mask: &[u8], width: u32, height: u32) -> io::Result<Vec<u8>> {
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

#[cfg(test)]
pub fn export_glb<P: AsRef<Path>>(path: P, mesh: &MeshData) -> io::Result<()> {
    let indices = mesh
        .indices
        .chunks_exact(3)
        .map(|c| [c[0], c[1], c[2]])
        .collect::<Vec<_>>();
    let submesh = SubMesh {
        positions: mesh.positions.clone(),
        colors: mesh.colors.clone(),
        uvs: Vec::new(),
        biome_weights: Vec::new(),
        indices,
        material: PbrMaterial::default(),
        texture: None,
        sdf_info: None,
    };
    export_submeshes_glb(path, &[submesh])
}

pub fn export_surface_glb<P: AsRef<Path>>(path: P, surface: &Surface) -> io::Result<()> {
    if surface.submeshes.is_empty() {
        let empty = SubMesh {
            positions: Vec::new(),
            colors: Vec::new(),
            uvs: Vec::new(),
            biome_weights: Vec::new(),
            indices: Vec::new(),
            material: PbrMaterial::default(),
            texture: None,
            sdf_info: None,
        };
        return export_submeshes_glb(path, &[empty]);
    }
    export_submeshes_glb(path, &surface.submeshes)
}

fn export_submeshes_glb<P: AsRef<Path>>(path: P, submeshes: &[SubMesh]) -> io::Result<()> {
    let mut bin_data = Vec::new();
    let mut materials_json = Vec::with_capacity(submeshes.len());
    let mut primitives_json = Vec::with_capacity(submeshes.len());
    let mut accessors_json = Vec::new();
    let mut buffer_views_json = Vec::new();
    let mut images_json = Vec::new();
    let mut textures_json = Vec::new();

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
        let has_biome_weights =
            !sm.biome_weights.is_empty() && sm.biome_weights.len() == sm.positions.len();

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
        }

        let flat_indices: Vec<u32> = sm.indices.iter().flat_map(|tri| tri.iter().copied()).collect();
        let normals = compute_smooth_normals(&sm.positions, &flat_indices);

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
            if !tex.rgb.is_empty() {
                let base_png = if let Some(ref alpha) = tex.alpha {
                    has_alpha = true;
                    encode_png_rgba_bytes(&tex.rgb, alpha, tex.width, tex.height)?
                } else {
                    encode_png_rgb_bytes(&tex.rgb, tex.width, tex.height)?
                };
                let base_idx = embed_png_texture(
                    &base_png,
                    &mut bin_data,
                    &mut buffer_views_json,
                    &mut images_json,
                    &mut textures_json,
                );
                pbr_tex_json.push_str(&format!(r#","baseColorTexture":{{"index":{}}}"#, base_idx));
            }

            if let Some(ref mr_rgb) = tex.metallic_roughness_rgb {
                has_mr_tex = true;
                let mr_png = encode_png_rgb_bytes(mr_rgb, tex.width, tex.height)?;
                let mr_idx = embed_png_texture(
                    &mr_png,
                    &mut bin_data,
                    &mut buffer_views_json,
                    &mut images_json,
                    &mut textures_json,
                );
                pbr_tex_json.push_str(&format!(r#","metallicRoughnessTexture":{{"index":{}}}"#, mr_idx));
            }

            if let Some(ref normal_rgb) = tex.normal_rgb {
                let n_png = encode_png_rgb_bytes(normal_rgb, tex.width, tex.height)?;
                let n_idx = embed_png_texture(
                    &n_png,
                    &mut bin_data,
                    &mut buffer_views_json,
                    &mut images_json,
                    &mut textures_json,
                );
                mat_extra_json.push_str(&format!(r#","normalTexture":{{"index":{}}}"#, n_idx));
            }

            if let Some(ref mask) = tex.biome_mask {
                let mask_png = encode_png_l8(mask, tex.width, tex.height)?;
                let m_idx = embed_png_texture(
                    &mask_png,
                    &mut bin_data,
                    &mut buffer_views_json,
                    &mut images_json,
                    &mut textures_json,
                );
                mat_extra_json.push_str(&format!(r#","occlusionTexture":{{"index":{}}}"#, m_idx));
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
            Some(n) => n.replace('\\', "\\\\").replace('"', "\\\""),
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

        primitives_json.push(format!(
            r#"{{"attributes":{{{}}},"indices":{},"material":{},"mode":4}}"#,
            attr_fields.join(","),
            idx_acc,
            mat_idx
        ));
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

    let json_text = format!(
        r#"{{"asset":{{"version":"2.0","generator":"ucad-engine"}},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],"materials":[{}],"meshes":[{{"primitives":[{}]}}],"accessors":[{}],"bufferViews":[{}],"buffers":[{{"byteLength":{}}}]{}}}"#,
        materials_json.join(","),
        primitives_json.join(","),
        accessors_json.join(","),
        buffer_views_json.join(","),
        total_bin_len,
        tex_chunks,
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
            rgb: vec![255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255],
            alpha: None,
            normal_rgb: None,
            metallic_roughness_rgb: None,
            biome_mask: None,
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
            rgb: vec![[200, 150, 100]; 4].into_iter().flatten().collect(),
            alpha: Some(vec![255, 0, 255, 0]),
            normal_rgb: Some(vec![[128, 128, 255]; 4].into_iter().flatten().collect()),
            metallic_roughness_rgb: Some(vec![[0, 200, 0]; 4].into_iter().flatten().collect()),
            biome_mask: None,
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
}
