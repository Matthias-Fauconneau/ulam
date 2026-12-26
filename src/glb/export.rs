use super::*;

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
