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
            command_line: Some("ulam examples/lion.ulam -o 'out file.glb' --seed 47".into()),
            args: vec![
                "ulam".into(),
                "examples/lion.ulam".into(),
                "-o".into(),
                "out file.glb".into(),
                "--seed".into(),
                "47".into(),
            ],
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
        assert!(json_str.contains(r#""command_line":"ulam examples/lion.ulam -o 'out file.glb' --seed 47""#));
        assert!(json_str.contains(r#""args":["ulam","examples/lion.ulam","-o","out file.glb","--seed","47"]"#));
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
