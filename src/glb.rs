use std::fs::File;
use std::io::{self, Write};
use std::path::Path;
use image::{ColorType, ImageEncoder, codecs::png::PngEncoder};
use crate::surface::{PbrMaterial, SubMesh, Surface, TextureData};

#[cfg(test)]
pub struct MeshData {
    pub positions: Vec<[f32; 3]>,
    pub colors: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
}

fn encode_png_rgb(tex: &TextureData) -> io::Result<Vec<u8>> {
    let mut png_bytes = Vec::new();
    PngEncoder::new(&mut png_bytes)
        .write_image(&tex.rgb, tex.width, tex.height, ColorType::Rgb8.into())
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

        // Optional Embedded PNG Texture (+ optional biome mask in occlusionTexture)
        let (tex_json, occ_json) = if let Some(ref tex) = sm.texture {
            while bin_data.len() % 4 != 0 {
                bin_data.push(0x00);
            }
            let png_bytes = encode_png_rgb(tex)?;
            let img_bv = buffer_views_json.len();
            let img_offset = bin_data.len();
            bin_data.extend_from_slice(&png_bytes);
            let img_length = bin_data.len() - img_offset;
            while bin_data.len() % 4 != 0 {
                bin_data.push(0x00);
            }
            buffer_views_json.push(format!(
                r#"{{"buffer":0,"byteOffset":{},"byteLength":{}}}"#,
                img_offset, img_length
            ));
            let img_idx = images_json.len();
            images_json.push(format!(
                r#"{{"bufferView":{},"mimeType":"image/png"}}"#,
                img_bv
            ));
            let tex_idx = textures_json.len();
            textures_json.push(format!(
                r#"{{"sampler":0,"source":{}}}"#,
                img_idx
            ));
            let base_tex = format!(r#","baseColorTexture":{{"index":{}}}"#, tex_idx);

            let occ_tex = if let Some(ref mask) = tex.biome_mask {
                let mask_png = encode_png_l8(mask, tex.width, tex.height)?;
                let m_bv = buffer_views_json.len();
                let m_offset = bin_data.len();
                bin_data.extend_from_slice(&mask_png);
                let m_len = bin_data.len() - m_offset;
                while bin_data.len() % 4 != 0 {
                    bin_data.push(0x00);
                }
                buffer_views_json.push(format!(
                    r#"{{"buffer":0,"byteOffset":{},"byteLength":{}}}"#,
                    m_offset, m_len
                ));
                let m_img_idx = images_json.len();
                images_json.push(format!(
                    r#"{{"bufferView":{},"mimeType":"image/png"}}"#,
                    m_bv
                ));
                let m_tex_idx = textures_json.len();
                textures_json.push(format!(
                    r#"{{"sampler":0,"source":{}}}"#,
                    m_img_idx
                ));
                format!(r#","occlusionTexture":{{"index":{}}}"#, m_tex_idx)
            } else {
                String::new()
            };
            (base_tex, occ_tex)
        } else {
            (String::new(), String::new())
        };

        let base_color_factor = if has_colors || sm.texture.is_some() {
            "[1.0,1.0,1.0,1.0]"
        } else {
            "[0.3,0.7,0.3,1.0]"
        };

        let mat_name = match &sm.material.name {
            Some(n) => n.replace('\\', "\\\\").replace('"', "\\\""),
            None => format!("Material_{}", mat_idx),
        };
        materials_json.push(format!(
            r#"{{"name":"{}","doubleSided":true,"pbrMetallicRoughness":{{"baseColorFactor":{},"roughnessFactor":{},"metallicFactor":{}{}}}{}}}"#,
            mat_name,
            base_color_factor,
            sm.material.roughness,
            sm.material.metallic,
            tex_json,
            occ_json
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
        .with_material(0.15, 0.0, None);
        let s2 = Surface::from_mesh(
            vec![[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]],
            vec![[0.0, 1.0, 0.0]; 3],
            vec![[0, 1, 2]],
        )
        .with_material(0.85, 0.9, None);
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
}
