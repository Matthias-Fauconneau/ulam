use std::rc::Rc;
use super::*;
use crate::{parser::parser, surface::Surface};
use chumsky::Parser;

	fn eval_surface_vertex_count(src: &str) -> Result<'_, usize> {
		let program = parser().parse(src).into_result().expect("parse");
		let program = Box::leak(Box::new(program));
		let mut env = Environment::new_root();
		register_std_builtins(&mut env);
		env.load_program(program)?;
		let val = env.invoke_entry("main", program.span, &[])?;
		let surf = Rc::<Surface>::from_value(&val, program.span)?;
		Ok(surf.vertex_count())
	}

	fn eval_surface(src: &str) -> Rc<Surface> {
		let program = parser().parse(src).into_result().expect("parse");
		let program = Box::leak(Box::new(program));
		let mut env = Environment::new_root();
		register_std_builtins(&mut env);
		env.load_program(program).expect("load_program");
		let val = env.invoke_entry("main", program.span, &[]).expect("invoke_entry");
		Rc::<Surface>::from_value(&val, program.span).expect("from_value")
	}

	#[test]
	fn test_sdf_mesh_resolution_variants() {
		let base = |res_expr: &str| {
			format!(
				r#"
				fn main() -> Surface {{
					sdf_mesh(
						min: (x: -1.0, y: -1.0, z: -1.0),
						max: (x: 1.0, y: 1.0, z: 1.0),
						{res_expr},
						eval_sdf: fn(p: (x: float, y: float, z: float)) -> float {{
							sqrt(p.x * p.x + p.y * p.y + p.z * p.z) - 0.65
						}},
						shade: fn(p: (x: float, y: float, z: float), n: (x: float, y: float, z: float)) -> (r: float, g: float, b: float) {{
							(r: 1.0, g: 0.5, b: 0.25)
						}},
					)
				}}
				"#
			)
		};

		let v_iso = eval_surface_vertex_count(&base("res: 8")).expect("isotropic");
		let v_rec_int = eval_surface_vertex_count(&base("res: (x: 8, y: 12, z: 16)")).expect("record int");
		let v_rec_float = eval_surface_vertex_count(&base("res: (x: 8.0, y: 12.0, z: 16.0)")).expect("record float");
		let v_axes = eval_surface_vertex_count(&base("res_x: 8, res_y: 12, res_z: 16")).expect("res_x/y/z");
		let v_mixed = eval_surface_vertex_count(&base("res: 8, res_z: 20")).expect("mixed override");

		assert!(v_iso > 0);
		assert_eq!(v_rec_int, v_rec_float);
		assert_eq!(v_rec_int, v_axes);
		assert!(v_rec_int > v_iso);
		assert!(v_mixed > v_iso);

		assert!(eval_surface_vertex_count(&base("res: -4")).is_err());
		assert!(eval_surface_vertex_count(&base("res: \"bad\"")).is_err());
		assert!(eval_surface_vertex_count(&base("res: (x: 8, y: -1, z: 12)")).is_err());
	}

	#[test]
	fn test_sdf_mesh_pbr_and_refine() {
		let src = r#"
			fn main() -> Surface {
				sdf_mesh(
					min: (x: -1.0, y: -1.0, z: -1.0),
					max: (x: 1.0, y: 1.0, z: 1.0),
					res: 10,
					refine: [(min: (x: -0.3, y: -0.3, z: 0.4), max: (x: 0.3, y: 0.3, z: 0.8), scale: 3)],
					eval_sdf: fn(p: (x: float, y: float, z: float)) -> float {
						sqrt(p.x * p.x + p.y * p.y + p.z * p.z) - 0.65
					},
					shade: fn(p: (x: float, y: float, z: float), n: (x: float, y: float, z: float)) -> (color: (r: float, g: float, b: float), roughness: float, metallic: float) {
						(color: (r: 0.8, g: 0.4, b: 0.2), roughness: if p.z > 0.0 { 0.1 } else { 0.9 }, metallic: 0.0)
					},
				)
			}
		"#;
		let program = parser().parse(src).into_result().expect("parse");
		let program = Box::leak(Box::new(program));
		let mut env = Environment::new_root();
		register_std_builtins(&mut env);
		env.load_program(program).expect("load");
		let val = env.invoke_entry("main", program.span, &[]).expect("eval");
		let surf = Rc::<Surface>::from_value(&val, program.span).expect("surface");
		let sm = &surf.submeshes[0];
		assert!(!sm.uvs.is_empty());
		assert!(sm.texture.as_ref().and_then(|t| t.metallic_roughness_rgb.as_ref()).is_some());
		let info = sm.sdf_info.expect("sdf_info");
		assert!(info.min_voxel[2] < info.max_voxel[2]);
	}

	#[test]
	fn test_vertex_normal_and_transfer_attributes() {
		let src = r#"
			fn main() -> Surface {
				base = bandmesh(res_u: 4, bands: [(res_v: 4, v0: 0.0, v1: 1.0, crease: false, u_closed: false, field: fn(u: float, t: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float), normal: (x: float, y: float, z: float)) {
					(
						position: (x: u, y: 0.0, z: t),
						color: (r: 1.0, g: 1.0, b: 1.0),
						normal: (x: 0.0, y: 1.0, z: 0.0),
					)
				})]).surface;
				card = bandmesh(res_u: 2, bands: [(res_v: 2, v0: 0.0, v1: 1.0, crease: false, u_closed: false, field: fn(u: float, t: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float)) {
					(
						position: (x: u, y: t, z: 0.5),
						color: (r: 1.0, g: 0.0, b: 0.0),
					)
				})]).surface;
				transferred = transfer_attributes(card, base, 1.0);
				sdf_custom = sdf_mesh(
					min: (x: -1.0, y: -1.0, z: -1.0),
					max: (x: 1.0, y: 1.0, z: 1.0),
					res: 8,
					eval_sdf: fn(p: (x: float, y: float, z: float)) -> float {
						sqrt(p.x * p.x + p.y * p.y + p.z * p.z) - 0.6
					},
					shade: fn(p: (x: float, y: float, z: float), n: (x: float, y: float, z: float)) -> (color: (r: float, g: float, b: float), normal: (x: float, y: float, z: float)) {
						(color: (r: 0.5, g: 0.5, b: 0.5), normal: (x: 0.0, y: 0.0, z: 1.0))
					},
				);
				combine([transferred, sdf_custom])
			}
		"#;
		let program = parser().parse(src).into_result().expect("parse");
		let program = Box::leak(Box::new(program));
		let mut env = Environment::new_root();
		register_std_builtins(&mut env);
		env.load_program(program).expect("load");
		let val = env.invoke_entry("main", program.span, &[]).expect("eval");
		let surf = Rc::<Surface>::from_value(&val, program.span).expect("surface");
		assert_eq!(surf.submeshes.len(), 2);
		let sm_tx = &surf.submeshes[0];
		assert!(sm_tx.material.transferred_normals);
		assert_eq!(sm_tx.normals.len(), sm_tx.positions.len());
		// First submesh (`transferred`) should point +Y (0, 1, 0)
		assert!((sm_tx.normals[0][1] - 1.0).abs() < 1e-4);
		let sm_sdf = &surf.submeshes[1];
		assert!(!sm_sdf.material.transferred_normals);
		// Second submesh (`sdf_custom`) should point +Z (0, 0, 1)
		let last = sm_sdf.normals.last().expect("last normal");
		assert!((last[2] - 1.0).abs() < 1e-4);
	}

	#[test]
	fn test_skin_and_explicit_vertex_weights() {
		let src = r#"
			fn main() -> Surface {
				joints = [
					(name: "root", parent: -1, position: (x: 0.0, y: 0.0, z: 0.0), radius: 0.5),
					(name: "head", parent: 0, position: (x: 0.0, y: 1.0, z: 0.0), radius: 0.5),
				];
				rigid = bandmesh(res_u: 2, bands: [(res_v: 2, v0: 0.0, v1: 1.0, crease: false, u_closed: false, field: fn(u: float, t: float) -> (
					position: (x: float, y: float, z: float),
					color: (r: float, g: float, b: float),
					joint: int,
				) {
					(position: (x: u, y: 1.0, z: t), color: (r: 1.0, g: 1.0, b: 1.0), joint: 1)
				})]).surface;
				blended = sdf_mesh(
					min: (x: -0.6, y: -0.6, z: -0.6),
					max: (x: 0.6, y: 1.6, z: 0.6),
					res: 6,
					eval_sdf: fn(p: (x: float, y: float, z: float)) -> float {
						sqrt(p.x * p.x + (p.y - 0.5) * (p.y - 0.5) + p.z * p.z) - 0.45
					},
					shade: fn(p: (x: float, y: float, z: float), n: (x: float, y: float, z: float)) -> (
						color: (r: float, g: float, b: float),
						joints: (j0: int, j1: int, j2: int, j3: int),
						weights: (w0: float, w1: float, w2: float, w3: float),
					) {
						t = if p.y > 0.5 { 0.8 } else { 0.2 };
						(
							color: (r: 0.5, g: 0.5, b: 0.5),
							joints: (j0: 0, j1: 1, j2: 0, j3: 0),
							weights: (w0: 1.0 - t, w1: t, w2: 0.0, w3: 0.0),
						)
					},
				);
				skin(combine([rigid, blended]), joints)
			}
		"#;
		let program = parser().parse(src).into_result().expect("parse");
		let program = Box::leak(Box::new(program));
		let mut env = Environment::new_root();
		register_std_builtins(&mut env);
		env.load_program(program).expect("load");
		let val = env.invoke_entry("main", program.span, &[]).expect("eval");
		let surf = Rc::<Surface>::from_value(&val, program.span).expect("surface");
		assert_eq!(surf.joints.len(), 2);
		let sm = &surf.submeshes[0];
		assert_eq!(sm.joints.len(), sm.positions.len());
		assert_eq!(sm.weights.len(), sm.positions.len());
		assert_eq!(sm.joints[0], [1, 0, 0, 0]);
		assert!((sm.weights[0][0] - 1.0).abs() < 1e-5);
	}

	#[test]
	fn test_sdf_mesh_part_splitting() {
		let src = r#"
			fn main() -> Surface {
				sdf_mesh(
					min: (x: -1.0, y: -1.0, z: -1.0),
					max: (x: 1.0, y: 1.0, z: 1.0),
					res: 10,
					eval_sdf: fn(p: (x: float, y: float, z: float)) -> float {
						sqrt(p.x * p.x + p.y * p.y + p.z * p.z) - 0.6
					},
					shade: fn(p: (x: float, y: float, z: float), n: (x: float, y: float, z: float)) -> (color: (r: float, g: float, b: float), part: string) {
						(
							color: (r: 0.5, g: 0.5, b: 0.5),
							part: if p.x > 0.0 { "right_half" } else { "left_half" },
						)
					},
				)
			}
		"#;
		let program = parser().parse(src).into_result().expect("parse");
		let program = Box::leak(Box::new(program));
		let mut env = Environment::new_root();
		register_std_builtins(&mut env);
		env.load_program(program).expect("load");
		let val = env.invoke_entry("main", program.span, &[]).expect("eval");
		let surf = Rc::<Surface>::from_value(&val, program.span).expect("surface");
		assert_eq!(surf.submeshes.len(), 2);
		let names: Vec<_> = surf
			.submeshes
			.iter()
			.filter_map(|sm| sm.material.name.as_deref())
			.collect();
		assert!(names.contains(&"right_half"));
		assert!(names.contains(&"left_half"));
	}

	#[test]
	fn test_docs_builtins_up_to_date() {
		let actual = std::fs::read_to_string("docs/builtins.md").expect("read docs/builtins.md");
		let expected = format_builtins_markdown();
		assert_eq!(
			actual, expected,
			"docs/builtins.md is out of date; regenerate with: cargo run -- --builtins > docs/builtins.md"
		);
	}

	#[test]
	fn test_docs_common_helpers_up_to_date() {
		let status = std::process::Command::new("python3")
			.args(["scripts/gen_common_docs.py", "--check"])
			.status()
			.expect("run scripts/gen_common_docs.py --check");
		assert!(
			status.success(),
			"docs/common_helpers.md is out of date; regenerate with: python3 scripts/gen_common_docs.py"
		);
	}

	#[test]
	fn test_bandmesh_auto_and_explicit_tangents() {
		let auto_src = r#"
fn main() -> Surface {
    bandmesh(
        res_u: 4,
        bands: [(
            res_v: 4,
            v0: 0.0,
            v1: 1.0,
            crease: false,
            u_closed: false,
            field: fn(u: float, t: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float)) {
                (position: (x: u, y: 0.0, z: t), color: (r: 1.0, g: 1.0, b: 1.0))
            }
        )]
    ).surface
}
"#;
		let surf = eval_surface(auto_src);
		let sm = &surf.submeshes[0];
		assert_eq!(sm.tangents.len(), sm.positions.len());
		for t in &sm.tangents {
			let len = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
			assert!((len - 1.0).abs() < 1e-4);
			assert!(t[0].abs() > 0.99);
		}

		let explicit_src = r#"
fn main() -> Surface {
    bandmesh(
        res_u: 2,
        bands: [(
            res_v: 2,
            v0: 0.0,
            v1: 1.0,
            crease: false,
            u_closed: false,
            field: fn(u: float, t: float) -> (
                position: (x: float, y: float, z: float),
                color: (r: float, g: float, b: float),
                normal: (x: float, y: float, z: float),
                tangent: (x: float, y: float, z: float),
            ) {
                (
                    position: (x: u, y: 0.0, z: t),
                    color: (r: 1.0, g: 1.0, b: 1.0),
                    normal: (x: 0.0, y: 1.0, z: 0.0),
                    tangent: (x: 0.0, y: 0.5, z: 1.0),
                )
            }
        )]
    ).surface
}
"#;
		let surf_exp = eval_surface(explicit_src);
		let sm_exp = &surf_exp.submeshes[0];
		assert_eq!(sm_exp.tangents.len(), sm_exp.positions.len());
		for t in &sm_exp.tangents {
			assert!(t[1].abs() < 1e-4);
			assert!(t[2].abs() > 0.99);
		}
	}

	#[test]
	fn test_sdf_mesh_tangent_ao_and_box_unwrap() {
		let src = r#"
fn main() -> Surface {
    sdf_mesh(
        min: (x: -1.0, y: -1.0, z: -1.0),
        max: (x: 1.0, y: 1.0, z: 1.0),
        res: 12,
        eval_sdf: fn(p: (x: float, y: float, z: float)) -> float {
            sqrt(p.x * p.x + p.y * p.y + p.z * p.z) - 0.6
        },
        shade: fn(p: (x: float, y: float, z: float), n: (x: float, y: float, z: float)) -> (
            color: (r: float, g: float, b: float),
            tangent: (x: float, y: float, z: float),
        ) {
            (color: (r: 1.0, g: 0.8, b: 0.6), tangent: (x: 1.0, y: 0.0, z: 0.0))
        },
        ao_steps: 4,
        ao_radius: 0.12,
        ao_strength: 0.8,
        unwrap: "box",
    )
}
"#;
		let surf = eval_surface(src);
		let sm = &surf.submeshes[0];
		assert!(!sm.positions.is_empty());
		assert_eq!(sm.tangents.len(), sm.positions.len());
		assert_eq!(sm.uvs.len(), sm.positions.len());
		for (t, n) in sm.tangents.iter().zip(sm.normals.iter()) {
			let dot = t[0] * n[0] + t[1] * n[1] + t[2] * n[2];
			assert!(dot.abs() < 1e-3 || n.iter().all(|c| c.abs() < 1e-6));
		}
		for uv in &sm.uvs {
			assert!(uv[0] >= 0.0 && uv[0] <= 1.0);
			assert!(uv[1] >= 0.0 && uv[1] <= 1.0);
		}
	}

	#[test]
	fn test_sample_surface_enriched_density_and_flow() {
		let src = r#"
fn main() -> Surface {
    plane = bandmesh(
        res_u: 4,
        tex_res: 4,
        bands: [(
            res_v: 4,
            v0: 0.0,
            v1: 1.0,
            crease: false,
            u_closed: false,
            field: fn(u: float, t: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float)) {
                (position: (x: u, y: 0.0, z: t), color: (r: u, g: t, b: 0.5))
            }
        )]
    ).surface;
    samples = sample_surface(
        plane,
        count: 16,
        seed: 7,
        density: fn(p: (x: float, y: float, z: float), n: (x: float, y: float, z: float)) -> float {
            if p.x > 0.5 { 1.0 } else { 0.0 }
        },
        flow: fn(p: (x: float, y: float, z: float), n: (x: float, y: float, z: float)) -> (x: float, y: float, z: float) {
            (x: 0.0, y: 1.0, z: 1.0)
        },
    );
    instance(plane, samples)
}
"#;
		let surf = eval_surface(src);
		let sm = &surf.submeshes[0];
		assert_eq!(sm.instance_transforms.len(), 16);
	}

	#[test]
	fn test_unified_bake_vertex_and_texture() {
		let src = r#"
fn main() -> Surface {
    plane = bandmesh(
        res_u: 4,
        tex_res: 16,
        bands: [(
            res_v: 4,
            v0: 0.0,
            v1: 1.0,
            crease: false,
            u_closed: false,
            field: fn(u: float, t: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float)) {
                (position: (x: t, y: 0.0, z: u), color: (r: 1.0, g: 1.0, b: 1.0))
            }
        )]
    ).surface;
    blocker = bandmesh(
        res_u: 2,
        bands: [(
            res_v: 2,
            v0: 0.0,
            v1: 1.0,
            crease: false,
            u_closed: false,
            field: fn(u: float, t: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float)) {
                (position: (x: u, y: 0.1, z: t), color: (r: 1.0, g: 1.0, b: 1.0))
            }
        )]
    ).surface;
    bake(
        plane,
        against: [blocker],
        self_occlude: false,
        rays: 8,
        radius: 0.5,
        strength: 1.0,
        bias: 0.002,
        target: "texture",
    )
}
"#;
		let surf = eval_surface(src);
		let tex = surf.submeshes[0].texture.as_ref().expect("texture present");
		let occ = tex.occlusion.as_ref().expect("occlusion baked");
		assert_eq!(occ.len(), 16 * 16);
		assert!(occ.iter().any(|&v| v < 255));
	}

	#[test]
	fn test_bake_shade_texture_and_resolution() {
		let src = r#"
fn main() -> Surface {
    plane = bandmesh(
        res_u: 4,
        bands: [(
            res_v: 4,
            v0: 0.0,
            v1: 1.0,
            crease: false,
            u_closed: false,
            field: fn(u: float, t: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float)) {
                (position: (x: t, y: 0.0, z: u), color: (r: 1.0, g: 1.0, b: 1.0))
            }
        )]
    ).surface;
    blocker = bandmesh(
        res_u: 2,
        bands: [(
            res_v: 2,
            v0: 0.0,
            v1: 1.0,
            crease: false,
            u_closed: false,
            field: fn(u: float, t: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float)) {
                (position: (x: u, y: 0.1, z: t), color: (r: 1.0, g: 1.0, b: 1.0))
            }
        )]
    ).surface;
    bake(
        plane,
        against: [blocker],
        self_occlude: false,
        rays: 4,
        radius: 0.5,
        target: "texture",
        resolution: 16,
        shade: fn(p: (x: float, y: float, z: float), n: (x: float, y: float, z: float)) -> (
            color: (r: float, g: float, b: float),
            roughness: float,
            metallic: float,
            normal: (x: float, y: float, z: float),
            tangent: (x: float, y: float, z: float),
        ) {
            (
                color: (r: 0.8, g: 0.4, b: 0.2),
                roughness: 0.75,
                metallic: 0.25,
                normal: n,
                tangent: (x: 1.0, y: 0.0, z: 0.0),
            )
        },
    )
}
"#;
		let surf = eval_surface(src);
		let tex = surf.submeshes[0].texture.as_ref().expect("texture present");
		assert_eq!(tex.width, 16);
		assert_eq!(tex.height, 16);
		let rgb = tex.rgb.as_ref().expect("rgb baked");
		assert_eq!(rgb.len(), 16 * 16 * 3);
		let mr = tex.metallic_roughness_rgb.as_ref().expect("metallic_roughness_rgb baked");
		assert_eq!(mr.len(), 16 * 16 * 3);
		assert_eq!(mr[1], 191);
		assert_eq!(mr[2], 64);
		let nrm = tex.normal_rgb.as_ref().expect("normal_rgb baked");
		assert_eq!(nrm.len(), 16 * 16 * 3);
		let occ = tex.occlusion.as_ref().expect("occlusion baked");
		assert_eq!(occ.len(), 16 * 16);
		assert!(occ.iter().any(|&v| v < 255));
	}

	#[test]
	fn test_sdf_mesh_uvunwrap() {
		let src = r#"
fn main() -> Surface {
    sdf_mesh(
        min: (x: -1.0, y: -1.0, z: -1.0),
        max: (x:  1.0, y:  1.0, z:  1.0),
        res: 12,
        unwrap: "uvunwrap",
        eval_sdf: fn(p: (x: float, y: float, z: float)) -> float {
            sqrt(p.x * p.x + p.y * p.y + p.z * p.z) - 0.65
        },
        shade: fn(p: (x: float, y: float, z: float), n: (x: float, y: float, z: float)) -> (r: float, g: float, b: float) {
            (r: 0.7, g: 0.5, b: 0.3)
        },
    )
}
"#;
		let surf = eval_surface(src);
		let sm = &surf.submeshes[0];
		assert!(!sm.positions.is_empty());
		assert_eq!(sm.uvs.len(), sm.positions.len());
		assert_eq!(sm.colors.len(), sm.positions.len());
		for uv in &sm.uvs {
			assert!(uv[0] >= 0.0 && uv[0] <= 1.0 && uv[1] >= 0.0 && uv[1] <= 1.0, "uv out of range: {uv:?}");
		}
	}

	#[test]
	fn test_simplify_preserves_attributes() {
		let src = r#"
fn main() -> Surface {
    mesh = bandmesh(
        res_u: 16,
        tex_res: 8,
        bands: [(
            res_v: 16,
            v0: 0.0,
            v1: 1.0,
            crease: false,
            u_closed: false,
            field: fn(u: float, t: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float)) {
                h = sin(u * 6.2831853) * cos(t * 6.2831853) * 0.15;
                (position: (x: u, y: h, z: t), color: (r: u, g: t, b: 0.5))
            }
        )]
    ).surface;
    simplify(mesh, target_ratio: 0.35, max_error: 0.2)
}
"#;
		let surf = eval_surface(src);
		let sm = &surf.submeshes[0];
		assert!(!sm.indices.is_empty());
		assert!(sm.indices.len() < 16 * 16 * 2, "expected fewer triangles, got {}", sm.indices.len());
		assert_eq!(sm.uvs.len(), sm.positions.len());
		assert_eq!(sm.tangents.len(), sm.positions.len());
		assert!(sm.texture.is_some());
	}

	#[test]
	fn test_instance_normals_and_transfer_attributes() {
		let src = r#"
fn main() -> Surface {
    base = bandmesh(
        res_u: 4,
        bands: [(
            res_v: 4,
            v0: 0.0,
            v1: 1.0,
            crease: false,
            u_closed: false,
            field: fn(u: float, t: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float), normal: (x: float, y: float, z: float)) {
                (
                    position: (x: u, y: 0.0, z: t),
                    color: (r: 1.0, g: 1.0, b: 1.0),
                    normal: (x: 0.0, y: 1.0, z: 0.0),
                )
            }
        )]
    ).surface;
    card = bandmesh(
        res_u: 2,
        bands: [(
            res_v: 2,
            v0: 0.0,
            v1: 1.0,
            crease: false,
            u_closed: false,
            field: fn(u: float, t: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float)) {
                (position: (x: u * 0.1, y: t * 0.1, z: 0.0), color: (r: 1.0, g: 0.5, b: 0.2))
            }
        )]
    ).surface;
    frames = sample_surface(base, count: 2, seed: 7);
    explicit = instance(
        card,
        transforms: frames,
        normals: [(x: 3.0, y: 0.0, z: 4.0), (x: 3.0, y: 0.0, z: 4.0)],
    );
    transfer_attributes(explicit, base, 1.0)
}
"#;
		let explicit_src = r#"
fn main() -> Surface {
    base = bandmesh(
        res_u: 4,
        bands: [(
            res_v: 4,
            v0: 0.0,
            v1: 1.0,
            crease: false,
            u_closed: false,
            field: fn(u: float, t: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float), normal: (x: float, y: float, z: float)) {
                (
                    position: (x: u, y: 0.0, z: t),
                    color: (r: 1.0, g: 1.0, b: 1.0),
                    normal: (x: 0.0, y: 1.0, z: 0.0),
                )
            }
        )]
    ).surface;
    card = bandmesh(
        res_u: 2,
        bands: [(
            res_v: 2,
            v0: 0.0,
            v1: 1.0,
            crease: false,
            u_closed: false,
            field: fn(u: float, t: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float)) {
                (position: (x: u * 0.1, y: t * 0.1, z: 0.0), color: (r: 1.0, g: 0.5, b: 0.2))
            }
        )]
    ).surface;
    frames = sample_surface(base, count: 2, seed: 7);
    instance(
        card,
        transforms: frames,
        normals: [(x: 3.0, y: 0.0, z: 4.0), (x: 3.0, y: 0.0, z: 4.0)],
    )
}
"#;
		let explicit_surf = eval_surface(explicit_src);
		let esm = &explicit_surf.submeshes[0];
		assert_eq!(esm.instance_normals.len(), esm.instance_transforms.len());
		assert!(!esm.instance_normals.is_empty());
		assert!((esm.instance_normals[0][0] - 0.6).abs() < 1e-4);
		assert!(esm.instance_normals[0][1].abs() < 1e-4);
		assert!((esm.instance_normals[0][2] - 0.8).abs() < 1e-4);

		let transferred_surf = eval_surface(src);
		let tsm = &transferred_surf.submeshes[0];
		assert_eq!(tsm.instance_normals.len(), tsm.instance_transforms.len());
		for n in &tsm.instance_normals {
			assert!(n[0].abs() < 1e-4, "expected +Y normal, got {n:?}");
			assert!((n[1] - 1.0).abs() < 1e-4, "expected +Y normal, got {n:?}");
			assert!(n[2].abs() < 1e-4, "expected +Y normal, got {n:?}");
		}
	}

	#[test]
	fn test_texture_pbr_channels_and_with_texture_merge() {
		let src = r#"
fn main() -> Surface {
    base = bandmesh(
        res_u: 2,
        tex_res: 4,
        bands: [(
            res_v: 2,
            v0: 0.0,
            v1: 1.0,
            crease: false,
            u_closed: false,
            field: fn(u: float, t: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float)) {
                (position: (x: u, y: 0.0, z: t), color: (r: 0.8, g: 0.6, b: 0.4))
            }
        )]
    ).surface;
    occluded = bake(base, rays: 4, radius: 0.5, target: "texture");
    pbr_tex = texture(
        width: 4,
        height: 4,
        eval: fn(u: float, v: float) -> (normal: (x: float, y: float, z: float), roughness: float, metallic: float) {
            n = if u < 0.5 { (x: 0.0, y: 0.0, z: 0.0) } else { (x: 0.0, y: 0.0, z: 1.0) };
            (
                normal: n,
                roughness: 0.75,
                metallic: 0.25,
            )
        }
    );
    with_texture(occluded, pbr_tex)
}
"#;
		let base_rgb_before = {
			let base_only = eval_surface(
				r#"
fn main() -> Surface {
    bandmesh(
        res_u: 2,
        tex_res: 4,
        bands: [(
            res_v: 2,
            v0: 0.0,
            v1: 1.0,
            crease: false,
            u_closed: false,
            field: fn(u: float, t: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float)) {
                (position: (x: u, y: 0.0, z: t), color: (r: 0.8, g: 0.6, b: 0.4))
            }
        )]
    ).surface
}
"#,
			);
			base_only.submeshes[0]
				.texture
				.as_ref()
				.unwrap()
				.rgb
				.clone()
				.expect("base rgb channel")
		};
		let surf = eval_surface(src);
		let tex = surf.submeshes[0].texture.as_ref().expect("merged texture");
		assert_eq!(tex.width, 4);
		assert_eq!(tex.height, 4);
		assert_eq!(
			tex.rgb.as_deref(),
			Some(base_rgb_before.as_slice()),
			"omitting color in texture() should preserve existing rgb on merge"
		);
		let nrm = tex.normal_rgb.as_ref().expect("normal_rgb channel");
		assert_eq!(&nrm[0..3], &[128, 128, 255]);
		let mr = tex.metallic_roughness_rgb.as_ref().expect("metallic_roughness_rgb channel");
		assert_eq!(mr[0], 0);
		assert_eq!(mr[1], 191);
		assert_eq!(mr[2], 64);
		assert!(tex.occlusion.is_some(), "existing occlusion channel should be preserved on merge");
	}

	#[test]
	fn test_split_by_region_and_unwrap_seam_and_with_texture_modes() {
		let src = r#"
fn main() -> Surface {
    mesh = bandmesh(
        res_u: 4,
        tex_res: 4,
        bands: [(
            res_v: 4,
            v0: 0.0,
            v1: 1.0,
            crease: false,
            u_closed: false,
            field: fn(u: float, t: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float)) {
                (position: (x: u - 0.5, y: 0.0, z: t - 0.5), color: (r: 0.8, g: 0.6, b: 0.4))
            }
        )]
    ).surface;
    parts = split_by_region(mesh, region: fn(p: (x: float, y: float, z: float)) -> string {
        if p.z >= 0.0 { "front" } else { "back" }
    });
    unwrapped = unwrap(parts, mode: "uvunwrap", seam: fn(a: (x: float, y: float, z: float), b: (x: float, y: float, z: float)) -> bool {
        (a.x <= 0.0 && b.x >= 0.0) || (b.x <= 0.0 && a.x >= 0.0)
    });
    base = texture(width: 4, height: 4, eval: fn(u: float, v: float) -> (color: (r: float, g: float, b: float)) {
        (color: (r: 0.8, g: 0.6, b: 0.4))
    });
    with_base = with_texture(unwrapped, base, mode: "replace");
    incoming = texture(width: 4, height: 4, eval: fn(u: float, v: float) -> (color: (r: float, g: float, b: float), roughness: float) {
        (color: (r: 0.1, g: 0.2, b: 0.3), roughness: 0.5)
    });
    with_texture(with_base, incoming, mode: "keep", channels: ["metallic_roughness"])
}
"#;
		let surf = eval_surface(src);
		assert_eq!(surf.submeshes.len(), 2, "expected two split region submeshes");
		let mut names: Vec<&str> = surf
			.submeshes
			.iter()
			.filter_map(|sm| sm.material.name.as_deref())
			.collect();
		names.sort();
		assert_eq!(names, vec!["back", "front"]);
		for sm in &surf.submeshes {
			assert_eq!(sm.uvs.len(), sm.positions.len(), "each region submesh must have UVs");
			let tex = sm.texture.as_ref().expect("region texture");
			assert!(tex.rgb.is_some(), "original rgb must remain intact");
			assert!(tex.metallic_roughness_rgb.is_some(), "filtered metallic_roughness channel should be added");
		}
	}

	#[test]
	fn test_composable_region_faceting_builtins() {
		let src = r#"
fn main() -> Surface {
    sheet = bandmesh(
        res_u: 6,
        tex_res: 4,
        bands: [(
            res_v: 6,
            v0: 0.0,
            v1: 1.0,
            crease: false,
            u_closed: false,
            field: fn(u: float, t: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float)) {
                x = u - 0.5;
                z = t - 0.5;
                y = 0.25 * (x * x + z * z);
                (position: (x: x, y: y, z: z), color: (r: 0.2, g: 0.5, b: 0.9))
            }
        )]
    ).surface;
    region_id = fn(p: (x: float, y: float, z: float)) -> string {
        if p.x < -0.15 { "left" }
        else if p.x > 0.15 { "right" }
        else if p.z >= 0.0 { "center_front" }
        else { "center_back" }
    };
    cut = cut_by_region(sheet, region: region_id, iterations: 6);
    split = split_by_region(cut, region: region_id);
    faceted = parts(split) |>> fn(part: Surface) -> Surface {
        st = surface_stats(part);
        shrunk = inset_surface(part, distance: 0.01);
        map_vertices(shrunk, field: fn(p: (x: float, y: float, z: float), n: (x: float, y: float, z: float), uv: (u: float, v: float), c: (r: float, g: float, b: float)) -> (position: (x: float, y: float, z: float), normal: (x: float, y: float, z: float)) {
            dx = p.x - st.center.x;
            dy = p.y - st.center.y;
            dz = p.z - st.center.z;
            d = dx * st.normal.x + dy * st.normal.y + dz * st.normal.z;
            flat_p = (x: p.x - st.normal.x * d, y: p.y - st.normal.y * d, z: p.z - st.normal.z * d);
            (position: flat_p, normal: st.normal)
        })
    };
    merged = merge_submeshes(combine(faceted), name: "FacetedSheet");
    st_all = surface_stats(merged);
    if st_all.area > 0.0 && st_all.triangles > 0 { merged } else { sheet }
}
"#;
		let surf = eval_surface(src);
		assert_eq!(surf.submeshes.len(), 1, "merge_submeshes should collapse into 1 submesh");
		let sm = &surf.submeshes[0];
		assert_eq!(sm.material.name.as_deref(), Some("FacetedSheet"));
		assert!(sm.zones.len() == 4, "expected 4 preserved zones, got {}", sm.zones.len());
		assert_eq!(sm.normals.len(), sm.positions.len(), "normals must remain aligned");
		assert!(!sm.indices.is_empty(), "merged surface should have triangles");
	}

	#[test]
	fn test_region_int_uv_triple_junction_and_map_vertices_border_distance() {
		let src = r#"
fn main() -> Surface {
    sheet = bandmesh(
        res_u: 1,
        bands: [(
            field: fn(u: float, t: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float)) {
                (position: (x: u * 2.0 - 1.0, y: 0.0, z: t * 2.0 - 1.0), color: (r: 1.0, g: 1.0, b: 1.0))
            },
            res_v: 1,
            v0: 0.0,
            v1: 1.0,
            crease: false,
            u_closed: false,
        )]
    ).surface;
    // 3 distinct integer regions meeting inside a single triangle via UV coordinates.
    region_uv = fn(p: (x: float, y: float, z: float), n: (x: float, y: float, z: float), uv: (u: float, v: float)) -> int {
        if uv.u < 0.35 && uv.v < 0.5 { 0 }
        else if uv.u >= 0.35 && uv.v < 0.5 { 1 }
        else { 2 }
    };
    cut = cut_by_region(sheet, region: region_uv, iterations: 6);
    split = split_by_region(cut, region: region_uv);
    // Verify border_distance 5th arg on an open 4x4 grid (center > 0, edges == 0).
    grid = bandmesh(
        res_u: 4,
        bands: [(
            field: fn(u: float, t: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float)) {
                (position: (x: u * 2.0 - 1.0, y: 0.0, z: t * 2.0 - 1.0), color: (r: 1.0, g: 1.0, b: 1.0))
            },
            res_v: 4,
            v0: 0.0,
            v1: 1.0,
            crease: false,
            u_closed: false,
        )]
    ).surface;
    crowned = map_vertices(grid, field: fn(p: (x: float, y: float, z: float), n: (x: float, y: float, z: float), uv: (u: float, v: float), c: (r: float, g: float, b: float), border_distance: float) -> (x: float, y: float, z: float) {
        (x: p.x, y: border_distance, z: p.z)
    });
    combine([split, crowned])
}
"#;
		let surf = eval_surface(src);
		assert!(surf.submeshes.len() >= 4, "expected 3 int-split submeshes + crowned grid, got {}", surf.submeshes.len());
		let crowned = surf.submeshes.last().unwrap();
		let max_y = crowned.positions.iter().map(|p| p[1]).fold(0.0f32, f32::max);
		let min_y = crowned.positions.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
		assert!(min_y.abs() < 1e-4, "boundary vertex border_distance should be 0.0, got {min_y}");
		assert!(max_y > 0.5, "interior vertex border_distance should exceed 0.5, got {max_y}");
	}

	#[test]
	fn test_trailing_comma_fn_params_and_ensure_clearance_front_only() {
		let src = r#"
fn make_plate(
    y_offset: float,
    half_size: float = 0.5,
) -> Surface {
    bandmesh(
        res_u: 2,
        bands: [(
            field: fn(u: float, t: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float)) {
                (position: (x: (u * 2.0 - 1.0) * half_size, y: y_offset, z: ((1.0 - t) * 2.0 - 1.0) * half_size), color: (r: 1.0, g: 1.0, b: 1.0))
            },
            res_v: 2,
            v0: 0.0,
            v1: 1.0,
            crease: false,
            u_closed: false,
        )]
    ).surface
}

fn main() -> Surface {
    // Solidify a wider base so it has opposing back-faces below y=0.0; front_only should ignore them.
    base = solidify(make_plate(0.0, half_size: 1.0), thickness: 0.05, center: 0.0);
    top = make_plate(0.01, half_size: 0.5);
    cleared_front = ensure_clearance(top, base, clearance: 0.02, max_dist: 0.1, front_only: true);
    cleared_front
}
"#;
		let surf = eval_surface(src);
		let min_y = surf.submeshes[0].positions.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
		assert!(min_y >= 0.019, "expected front_only clearance to lift plate to >= 0.02, got {min_y}");
	}

	#[test]
	fn test_bake_border_distance_and_ensure_clearance_thickness_margin() {
		let src = r#"
fn main() -> Surface {
    base = bandmesh(
        res_u: 4,
        tex_res: 4,
        bands: [(
            res_v: 4,
            v0: 0.0,
            v1: 1.0,
            crease: false,
            u_closed: false,
            field: fn(u: float, t: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float)) {
                (position: (x: u - 0.5, y: 0.0, z: t - 0.5), color: (r: 0.5, g: 0.5, b: 0.5))
            }
        )]
    ).surface;
    sheet = bandmesh(
        res_u: 4,
        tex_res: 4,
        bands: [(
            res_v: 4,
            v0: 0.0,
            v1: 1.0,
            crease: false,
            u_closed: false,
            field: fn(u: float, t: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float)) {
                (position: (x: u - 0.5, y: 0.001, z: t - 0.5), color: (r: 0.2, g: 0.5, b: 0.9))
            }
        )]
    ).surface;
    cleared = ensure_clearance(sheet, base, clearance: 0.005, thickness_margin: 0.010, max_dist: 0.05);
    baked = bake(
        cleared,
        rays: 0,
        target: "texture",
        resolution: 16,
        shade: fn(p: (x: float, y: float, z: float), n: (x: float, y: float, z: float), uv: (u: float, v: float), c: (r: float, g: float, b: float), zone: string, border_distance: float) -> (color: (r: float, g: float, b: float)) {
            raw = border_distance / 0.15;
            t = if raw < 0.0 { 0.0 } else if raw > 1.0 { 1.0 } else { raw };
            (color: (r: t, g: t, b: 1.0))
        }
    );
    baked
}
"#;
		let surf = eval_surface(src);
		let sm = &surf.submeshes[0];
		let max_abs_y = sm.positions.iter().map(|p| p[1].abs()).fold(0.0f32, f32::max);
		assert!(max_abs_y >= 0.0149, "expected thickness_margin + clearance push >= 0.0149, got {max_abs_y}");
		let tex = sm.texture.as_ref().expect("baked texture");
		assert!(tex.rgb.is_some(), "expected baked rgb texture");
	}

	#[test]
	fn test_sdf_mesh_uvunwrap_refine_boosts_texel_density() {
		let src = r#"
fn main() -> Surface {
    sdf_mesh(
        min: (x: -1.0, y: -1.0, z: -1.0),
        max: (x:  1.0, y:  1.0, z:  1.0),
        res: 12,
        refine: [(min: (x: -0.35, y: -0.35, z: 0.3), max: (x: 0.35, y: 0.35, z: 0.85), scale: 3)],
        unwrap: "uvunwrap",
        eval_sdf: fn(p: (x: float, y: float, z: float)) -> float {
            sqrt(p.x * p.x + p.y * p.y + p.z * p.z) - 0.65
        },
        shade: fn(p: (x: float, y: float, z: float), n: (x: float, y: float, z: float)) -> (r: float, g: float, b: float) {
            (r: 0.7, g: 0.5, b: 0.3)
        },
    )
}
"#;
		let surf = eval_surface(src);
		let sm = &surf.submeshes[0];
		assert!(!sm.indices.is_empty());
		for uv in &sm.uvs {
			assert!(uv[0] >= 0.0 && uv[0] <= 1.0 && uv[1] >= 0.0 && uv[1] <= 1.0, "uv out of range: {uv:?}");
		}

		let mut refined_area_3d = 0.0f64;
		let mut refined_area_uv = 0.0f64;
		let mut base_area_3d = 0.0f64;
		let mut base_area_uv = 0.0f64;
		for tri in &sm.indices {
			let a = sm.positions[tri[0] as usize];
			let b = sm.positions[tri[1] as usize];
			let c = sm.positions[tri[2] as usize];
			let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
			let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
			let cross = [
				ab[1] * ac[2] - ab[2] * ac[1],
				ab[2] * ac[0] - ab[0] * ac[2],
				ab[0] * ac[1] - ab[1] * ac[0],
			];
			let area_3d = 0.5 * ((cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]) as f64).sqrt();

			let uva = sm.uvs[tri[0] as usize];
			let uvb = sm.uvs[tri[1] as usize];
			let uvc = sm.uvs[tri[2] as usize];
			let area_uv = 0.5 * (((uvb[0] - uva[0]) * (uvc[1] - uva[1]) - (uvc[0] - uva[0]) * (uvb[1] - uva[1])).abs() as f64);

			let cx = (a[0] + b[0] + c[0]) / 3.0;
			let cy = (a[1] + b[1] + c[1]) / 3.0;
			let cz = (a[2] + b[2] + c[2]) / 3.0;
			let in_refine = (-0.35..=0.35).contains(&cx) && (-0.35..=0.35).contains(&cy) && (0.3..=0.85).contains(&cz);
			if in_refine {
				refined_area_3d += area_3d;
				refined_area_uv += area_uv;
			} else {
				base_area_3d += area_3d;
				base_area_uv += area_uv;
			}
		}

		assert!(refined_area_3d > 0.0 && base_area_3d > 0.0);
		let refined_density = refined_area_uv / refined_area_3d;
		let base_density = base_area_uv / base_area_3d;
		let ratio = refined_density / base_density;
		assert!(ratio > 4.0, "expected refined UV area density ratio > 4.0 for scale 3, got {ratio:.2}");
	}

	#[test]
	fn test_sdf_slice_planes_and_validation() {
		let unique_id = std::process::id();
		let temp_dir = std::env::temp_dir().join(format!("ulam_sdf_slice_test_{unique_id}"));
		let _ = std::fs::remove_dir_all(&temp_dir);
		std::fs::create_dir_all(&temp_dir).expect("create temp dir");

		for plane in ["yz", "xz", "xy"] {
			let out_path = temp_dir.join(format!("slice_{plane}.png"));
			let out_path_str = out_path.to_string_lossy().replace('\\', "/");
			let src = format!(
				r#"
fn main() -> string {{
    sdf_slice(
        eval_sdf: fn(p: (x: float, y: float, z: float)) -> float {{
            sqrt(p.x * p.x + p.y * p.y + p.z * p.z) - 0.5
        }},
        plane: "{plane}",
        offset: 0.0,
        min: (x: -1.0, y: -1.0, z: -1.0),
        max: (x:  1.0, y:  1.0, z:  1.0),
        res: 64,
        path: "{out_path_str}",
    )
}}
"#
			);
			let program = parser().parse(&src).into_result().expect("parse");
			let program = Box::leak(Box::new(program));
			let mut env = Environment::new_root();
			register_std_builtins(&mut env);
			env.load_program(program).expect("load");
			let val = env.invoke_entry("main", program.span, &[]).expect("eval");
			let returned_path = String::from_value(&val, program.span).expect("string");
			assert_eq!(returned_path, out_path_str);

			let img = image::open(&out_path).expect("open slice png").to_rgb8();
			assert_eq!(img.dimensions(), (64, 64));

			// Center pixel is strictly inside the sphere (d = -0.5) -> dark blue-gray
			let center = img.get_pixel(32, 32);
			assert!(center[2] > center[0], "expected blue-gray interior, got {:?}", center.0);
			assert!(center[0] < 100 && center[1] < 120, "expected dark interior, got {:?}", center.0);

			// Corner pixel is strictly outside the sphere (d > 0) -> warm light gray
			let corner = img.get_pixel(0, 0);
			assert!(corner[0] > 150 && corner[1] > 150 && corner[2] > 140, "expected light exterior, got {:?}", corner.0);

			// Zero-isosurface highlight exists (bright yellow/white)
			let has_iso_highlight = img.pixels().any(|p| p[0] >= 250 && p[1] >= 235 && p[2] >= 100);
			assert!(has_iso_highlight, "expected bright zero-isosurface ring for plane {plane}");
		}

		// Invalid plane returns an error
		let bad_src = r#"
fn main() -> string {
    sdf_slice(
        eval_sdf: fn(p: (x: float, y: float, z: float)) -> float { 1.0 },
        plane: "ab",
        offset: 0.0,
        min: (x: -1.0, y: -1.0, z: -1.0),
        max: (x:  1.0, y:  1.0, z:  1.0),
    )
}
"#;
		let bad_program = parser().parse(bad_src).into_result().expect("parse bad");
		let bad_program = Box::leak(Box::new(bad_program));
		let mut env = Environment::new_root();
		register_std_builtins(&mut env);
		env.load_program(bad_program).expect("load bad");
		assert!(env.invoke_entry("main", bad_program.span, &[]).is_err());

		let _ = std::fs::remove_dir_all(&temp_dir);
	}

	#[test]
	fn test_bandmesh_crease_and_smooth_seams() {
		let make_src = |crease: bool| {
			format!(
				r#"
fn main() -> Surface {{
    bandmesh(
        res_u: 4,
        bands: [
            (
                res_v: 2,
                v0: 0.0,
                v1: 0.5,
                crease: false,
                u_closed: false,
                field: fn(u: float, t: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float)) {{
                    (position: (x: u, y: t * 0.5, z: 0.0), color: (r: 1.0, g: 0.0, b: 0.0))
                }}
            ),
            (
                res_v: 2,
                v0: 0.5,
                v1: 1.0,
                crease: {crease},
                u_closed: false,
                field: fn(u: float, t: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float)) {{
                    (position: (x: u, y: 0.5 + t * 0.5, z: 0.0), color: (r: 0.0, g: 0.0, b: 1.0))
                }}
            ),
        ]
    ).surface
}}
"#
			)
		};
		let smooth = eval_surface(&make_src(false));
		let creased = eval_surface(&make_src(true));
		// Smooth shares the seam row (5 * 3 + 5 * 2 = 25 vertices); creased splits it (5 * 3 + 5 * 3 = 30).
		assert_eq!(smooth.submeshes[0].positions.len(), 25);
		assert_eq!(creased.submeshes[0].positions.len(), 30);
		assert_eq!(smooth.submeshes[0].indices.len(), creased.submeshes[0].indices.len());
	}

	#[test]
	fn test_bandmesh_u_closed_wraps_when_untextured() {
		let make_src = |tex_res: usize| {
			format!(
				r#"
fn main() -> Surface {{
    bandmesh(
        res_u: 4,
        tex_res: {tex_res},
        bands: [(
            res_v: 2,
            v0: 0.0,
            v1: 1.0,
            crease: false,
            u_closed: true,
            field: fn(u: float, t: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float)) {{
                a = u * 6.2831853;
                (position: (x: cos(a), y: t, z: sin(a)), color: (r: 1.0, g: 1.0, b: 1.0))
            }}
        )]
    ).surface
}}
"#
			)
		};
		let untextured = eval_surface(&make_src(0));
		let textured = eval_surface(&make_src(4));
		assert_eq!(untextured.submeshes[0].positions.len(), 12);
		assert_eq!(textured.submeshes[0].positions.len(), 15);
	}

	#[test]
	fn test_bandmesh_multiband_texture_baking() {
		let src = r#"
fn main() -> Surface {
    bandmesh(
        res_u: 2,
        tex_res: 8,
        bands: [
            (
                res_v: 2,
                v0: 0.0,
                v1: 0.5,
                crease: false,
                u_closed: false,
                field: fn(u: float, t: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float)) {{
                    (position: (x: u, y: t * 0.5, z: 0.0), color: (r: 1.0, g: 0.0, b: 0.0))
                }}
            ),
            (
                res_v: 2,
                v0: 0.5,
                v1: 1.0,
                crease: false,
                u_closed: false,
                field: fn(u: float, t: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float)) {{
                    (position: (x: u, y: 0.5 + t * 0.5, z: 0.0), color: (r: 0.0, g: 0.0, b: 1.0))
                }}
            ),
        ]
    ).surface
}
"#;
		let surf = eval_surface(src);
		let tex = surf.submeshes[0].texture.as_ref().expect("baked texture");
		let rgb = tex.rgb.as_ref().expect("rgb channel");
		assert_eq!((tex.width, tex.height), (8, 8));
		// Top row (v in [0, 0.5]) -> red; bottom row (v in [0.5, 1.0]) -> blue.
		assert_eq!(&rgb[0..3], &[255, 0, 0]);
		let last_row = (7 * 8) * 3;
		assert_eq!(&rgb[last_row..last_row + 3], &[0, 0, 255]);
	}

	#[test]
	fn test_bandmesh_hole_sdf_clipping_and_field_eval() {
		// Single quad over u in [0, 1], t in [0, 1].
		// z = u * (1 - u) is 0 at corners u=0 and u=1, and 0.25 at u=0.5.
		// hole_sdf = 0.5 - u cuts the right half at u = 0.5 exactly.
		let src = r#"
fn main() -> Surface {
    bandmesh(
        res_u: 1,
        bands: [(
            res_v: 1,
            v0: 0.0,
            v1: 1.0,
            crease: false,
            u_closed: false,
            field: fn(u: float, t: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float), hole_sdf: float) {
                (
                    position: (x: u, y: t, z: u * (1.0 - u)),
                    color: (r: u, g: t, b: 0.0),
                    hole_sdf: 0.5 - u,
                )
            }
        )]
    ).surface
}
"#;
		let surf = eval_surface(src);
		let sub = &surf.submeshes[0];
		// Two triangles share the diagonal edge (0,0)-(1,1), both clipped at u=0.5.
		// Resulting clipped half-quad should have 3 triangles:
		// 2 original kept corners (u=0, t=0/1) + 3 deduplicated cut vertices (or 2 edge + 1 diag).
		assert_eq!(sub.indices.len(), 3);
		for tri in &sub.indices {
			for &vi in tri {
				let p = sub.positions[vi as usize];
				assert!(p[0] <= 0.5 + 1e-5, "kept vertex x={} should be <= 0.5", p[0]);
			}
		}
		// Cut vertices at u=0.5 must have z = 0.25 (from field(u_cut, t_cut)), not 0.0 (linear chord).
		let cut_verts: Vec<[f32; 3]> = sub
			.positions
			.iter()
			.copied()
			.filter(|p| (p[0] - 0.5).abs() < 1e-4)
			.collect();
		assert_eq!(cut_verts.len(), 3, "expected 3 deduplicated cut vertices");
		for p in cut_verts {
			assert!((p[2] - 0.25).abs() < 1e-4, "expected z=0.25 from field re-eval, got {}", p[2]);
		}
	}

	#[test]
	fn test_bandmesh_hole_sdf_all_cut_and_all_kept() {
		let make_src = |sdf: &str| {
			format!(
				r#"
fn main() -> Surface {{
    bandmesh(
        res_u: 2,
        bands: [(
            res_v: 2,
            v0: 0.0,
            v1: 1.0,
            crease: false,
            u_closed: false,
            field: fn(u: float, t: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float), hole_sdf: float) {{
                (position: (x: u, y: t, z: 0.0), color: (r: 1.0, g: 1.0, b: 1.0), hole_sdf: {sdf})
            }}
        )]
    ).surface
}}
"#
			)
		};
		let all_cut = eval_surface(&make_src("-1.0"));
		assert_eq!(all_cut.submeshes[0].indices.len(), 0);
		let all_kept = eval_surface(&make_src("1.0"));
		assert_eq!(all_kept.submeshes[0].indices.len(), 8);
	}

	#[test]
	fn test_bandmesh_hole_sdf_shared_across_uncreased_band_seam() {
		// Band 0 outputs hole_sdf = 0.5 - u at seam v=0.5.
		// Band 1 outputs a disagreeing hole_sdf = 1.0 everywhere.
		// Because the seam is uncreased, band 0's vertices and hole_sdf win at the seam,
		// and cut vertices along the seam are deduplicated across both bands.
		let src = r#"
fn main() -> Surface {
    bandmesh(
        res_u: 1,
        bands: [
            (
                res_v: 1,
                v0: 0.0,
                v1: 0.5,
                crease: false,
                u_closed: false,
                field: fn(u: float, t: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float), hole_sdf: float) {
                    (position: (x: u, y: t * 0.5, z: 0.0), color: (r: 1.0, g: 0.0, b: 0.0), hole_sdf: 0.5 - u)
                }
            ),
            (
                res_v: 1,
                v0: 0.5,
                v1: 1.0,
                crease: false,
                u_closed: false,
                field: fn(u: float, t: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float), hole_sdf: float) {
                    (position: (x: u, y: 0.5 + t * 0.5, z: 0.0), color: (r: 0.0, g: 0.0, b: 1.0), hole_sdf: 1.0)
                }
            ),
        ]
    ).surface
}
"#;
		let surf = eval_surface(src);
		let sub = &surf.submeshes[0];
		let seam_cuts: Vec<[f32; 3]> = sub
			.positions
			.iter()
			.copied()
			.filter(|p| (p[0] - 0.5).abs() < 1e-4 && (p[1] - 0.5).abs() < 1e-4)
			.collect();
		assert_eq!(seam_cuts.len(), 1, "seam cut vertex must be shared across bands");
	}

	#[test]
	fn test_bandmesh_hole_sdf_ignored_during_tex_res_baking() {
		let src = r#"
fn main() -> Surface {
    bandmesh(
        res_u: 1,
        tex_res: 4,
        bands: [(
            res_v: 1,
            v0: 0.0,
            v1: 1.0,
            crease: false,
            u_closed: false,
            field: fn(u: float, t: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float), hole_sdf: float) {
                (position: (x: u, y: t, z: 0.0), color: (r: 1.0, g: 0.0, b: 0.0), hole_sdf: -1.0)
            }
        )]
    ).surface
}
"#;
		let surf = eval_surface(src);
		let sub = &surf.submeshes[0];
		assert_eq!(sub.indices.len(), 0);
		let tex = sub.texture.as_ref().expect("baked texture");
		assert!(tex.alpha.is_none(), "hole_sdf must not populate texture alpha");
	}

	#[test]
	fn test_bandmesh_clipped_loops_open_closed_and_cross_band() {
		let eval_loops = |src: &str| -> Vec<(bool, Vec<([f32; 3], [f32; 3], [f32; 2])>)> {
			let program = parser().parse(src).into_result().expect("parse");
			let program = Box::leak(Box::new(program));
			let mut env = Environment::new_root();
			register_std_builtins(&mut env);
			env.load_program(program).expect("load");
			let val = env.invoke_entry("main", program.span, &[]).expect("eval");
			let Value::Record(fields) = &val else {
				panic!("expected record");
			};
			let (_, loops_val) = fields.iter().find(|(k, _)| *k == "loops").expect("loops field");
			let Value::List(loop_list) = loops_val else {
				panic!("expected list");
			};
			loop_list
				.iter()
				.map(|item| {
					let Value::Record(lf) = item else {
						panic!("expected loop record");
					};
					let (_, closed_val) = lf.iter().find(|(k, _)| *k == "closed").expect("closed");
					let Value::Bool(closed) = *closed_val else {
						panic!("expected bool");
					};
					let (_, pts_val) = lf.iter().find(|(k, _)| *k == "points").expect("points");
					let Value::List(pts_list) = pts_val else {
						panic!("expected points list");
					};
					let pts = pts_list
						.iter()
						.map(|pt| {
							let Value::Record(pf) = pt else {
								panic!("expected point record");
							};
							let read_vec3 = |name: &str| -> [f32; 3] {
								let (_, v) = pf.iter().find(|(k, _)| *k == name).expect(name);
								let Value::Record(vf) = v else { panic!("expected vec3") };
								let f = |k: &str| {
									let (_, fv) = vf.iter().find(|(fk, _)| *fk == k).expect(k);
									match *fv { Value::Float(x) => x, _ => panic!("expected float") }
								};
								[f("x"), f("y"), f("z")]
							};
							let (_, uv_v) = pf.iter().find(|(k, _)| *k == "uv").expect("uv");
							let Value::Record(uvf) = uv_v else { panic!("expected uv") };
							let uf = |k: &str| {
								let (_, fv) = uvf.iter().find(|(fk, _)| *fk == k).expect(k);
								match *fv { Value::Float(x) => x, _ => panic!("expected float") }
							};
							(read_vec3("position"), read_vec3("normal"), [uf("u"), uf("v")])
						})
						.collect();
					(closed, pts)
				})
				.collect()
		};

		// 1. No hole_sdf -> empty loops list.
		let no_hole_loops = eval_loops(
			r#"
fn main() -> (surface: Surface, loops: [(points: [(position: (x: float, y: float, z: float), normal: (x: float, y: float, z: float), uv: (u: float, v: float))], closed: bool)]) {
    bandmesh(
        res_u: 2,
        bands: [(
            res_v: 2,
            v0: 0.0,
            v1: 1.0,
            crease: false,
            u_closed: false,
            field: fn(u: float, t: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float)) {
                (position: (x: u, y: t, z: 0.0), color: (r: 1.0, g: 1.0, b: 1.0))
            }
        )]
    )
}
"#,
		);
		assert!(no_hole_loops.is_empty());

		// 2. Open line cut at u = 0.5 -> single open chain with x == 0.5 and +Z normal.
		let open_loops = eval_loops(
			r#"
fn main() -> (surface: Surface, loops: [(points: [(position: (x: float, y: float, z: float), normal: (x: float, y: float, z: float), uv: (u: float, v: float))], closed: bool)]) {
    bandmesh(
        res_u: 1,
        bands: [(
            res_v: 2,
            v0: 0.0,
            v1: 1.0,
            crease: false,
            u_closed: false,
            field: fn(u: float, t: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float), hole_sdf: float) {
                (position: (x: u, y: t, z: 0.0), color: (r: 1.0, g: 1.0, b: 1.0), hole_sdf: 0.5 - u)
            }
        )]
    )
}
"#,
		);
		assert_eq!(open_loops.len(), 1, "expected 1 open chain");
		assert!(!open_loops[0].0, "line cut across open band must be closed=false");
		assert!(open_loops[0].1.len() >= 3);
		for (pos, nrm, uv) in &open_loops[0].1 {
			assert!((pos[0] - 0.5).abs() < 1e-4, "cut x should be 0.5, got {}", pos[0]);
			assert!((nrm[2] - 1.0).abs() < 1e-4, "expected +Z normal, got {nrm:?}");
			assert!((uv[0] - 0.5).abs() < 1e-4, "expected u=0.5, got {}", uv[0]);
		}

		// 3. Closed circular hole spanning two uncreased bands -> single closed loop.
		let closed_loops = eval_loops(
			r#"
fn main() -> (surface: Surface, loops: [(points: [(position: (x: float, y: float, z: float), normal: (x: float, y: float, z: float), uv: (u: float, v: float))], closed: bool)]) {
    bandmesh(
        res_u: 8,
        bands: [
            (
                res_v: 4,
                v0: 0.0,
                v1: 0.5,
                crease: false,
                u_closed: false,
                field: fn(u: float, t: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float), hole_sdf: float) {
                    y = t * 0.5;
                    dx = u - 0.5;
                    dy = y - 0.5;
                    (position: (x: u, y: y, z: 0.0), color: (r: 1.0, g: 1.0, b: 1.0), hole_sdf: sqrt(dx * dx + dy * dy) - 0.22)
                }
            ),
            (
                res_v: 4,
                v0: 0.5,
                v1: 1.0,
                crease: false,
                u_closed: false,
                field: fn(u: float, t: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float), hole_sdf: float) {
                    y = 0.5 + t * 0.5;
                    dx = u - 0.5;
                    dy = y - 0.5;
                    (position: (x: u, y: y, z: 0.0), color: (r: 1.0, g: 1.0, b: 1.0), hole_sdf: sqrt(dx * dx + dy * dy) - 0.22)
                }
            ),
        ]
    )
}
"#,
		);
		assert_eq!(closed_loops.len(), 1, "expected 1 closed loop across seam");
		assert!(closed_loops[0].0, "interior circular hole must be closed=true");
		assert!(closed_loops[0].1.len() >= 8);
		// Every point sits near radius 0.22 around (0.5, 0.5).
		for (pos, _nrm, _uv) in &closed_loops[0].1 {
			let r = ((pos[0] - 0.5).powi(2) + (pos[1] - 0.5).powi(2)).sqrt();
			assert!((r - 0.22).abs() < 0.03, "expected point near r=0.22, got {r}");
		}
		// Consistent triangle-induced winding: kept surface is outside the hole with +Z normal,
		// so signed area around the hole loop is negative (clockwise in XY).
		let pts = &closed_loops[0].1;
		let mut signed_area = 0.0f32;
		for i in 0..pts.len() {
			let a = pts[i].0;
			let b = pts[(i + 1) % pts.len()].0;
			signed_area += a[0] * b[1] - b[0] * a[1];
		}
		assert!(signed_area < 0.0, "expected clockwise winding around hole for +Z outer surface, got signed_area={signed_area}");
	}

	#[test]
	fn test_surface_type_aliases_match_examples() {
		let common_src = std::fs::read_to_string("examples/common.ulam").expect("read common.ulam");
		let loft_src = std::fs::read_to_string("examples/loft.ulam").expect("read loft.ulam");
		let common_prog = parser().parse(&common_src).into_result().expect("parse common.ulam");
		let loft_prog = parser().parse(&loft_src).into_result().expect("parse loft.ulam");

		fn find_alias<'a, 't>(prog: &'a crate::ast::Program<'t>, name: &str) -> Option<&'a crate::ast::Type<'t>> {
			prog.items.iter().find_map(|decl| match &decl.inner {
				crate::ast::Item::TypeAlias { name: n, target } if n.inner == name => Some(&target.inner),
				_ => None,
			})
		}

		let uv_decl = find_alias(&common_prog, "uv").expect("examples/common.ulam must declare type uv");
		match &uv_decl.kind {
			crate::ast::TypeKind::Record(fields) => {
				let names: Vec<&str> = fields.iter().map(|(k, _)| *k).collect();
				assert_eq!(names, vec!["u", "v"], "type uv fields drifted from compiler uv_type()");
			},
			other => panic!("expected record for type uv, got {other:?}"),
		}
		assert_eq!(super::bandmesh::uv_type().alias, Some("uv"));

		let loop_decl = find_alias(&loft_prog, "Loop").expect("examples/loft.ulam must declare type Loop");
		match &loop_decl.kind {
			crate::ast::TypeKind::Record(fields) => {
				let names: Vec<&str> = fields.iter().map(|(k, _)| *k).collect();
				assert_eq!(names, vec!["points", "closed"], "type Loop fields drifted from compiler loop_type()");
				let (_, pts_ty) = fields.iter().find(|(k, _)| *k == "points").unwrap();
				match &pts_ty.inner.kind {
					crate::ast::TypeKind::List(elem) => match &elem.inner.kind {
						crate::ast::TypeKind::Record(pt_fields) => {
							let pt_names: Vec<&str> = pt_fields.iter().map(|(k, _)| *k).collect();
							assert_eq!(
								pt_names,
								vec!["position", "normal", "uv"],
								"Loop point fields drifted from compiler loop_point_type()"
							);
						},
						other => panic!("expected record for Loop point, got {other:?}"),
					},
					other => panic!("expected list for Loop.points, got {other:?}"),
				}
			},
			other => panic!("expected record for type Loop, got {other:?}"),
		}
		assert_eq!(super::bandmesh::loop_type().alias, Some("Loop"));
	}

	#[test]
	fn test_sweep_rail_single_two_rail_and_creases() {
		// Single-rail open loop: solid=true caps ends, solid=false does not.
		let make_single = |solid: bool| {
			format!(
				r#"
fn main() -> Surface {{
    rail = (
        points: [
            (position: (x: 0.0, y: 0.0, z: 0.0), normal: (x: 0.0, y: 0.0, z: 1.0), uv: (u: 0.0, v: 0.0)),
            (position: (x: 0.0, y: 0.5, z: 0.0), normal: (x: 0.0, y: 0.0, z: 1.0), uv: (u: 0.0, v: 0.5)),
            (position: (x: 0.0, y: 1.0, z: 0.0), normal: (x: 0.0, y: 0.0, z: 1.0), uv: (u: 0.0, v: 1.0)),
        ],
        closed: false,
    );
    profile = [
        (x: -0.1, y: 0.0, crease: true),
        (x:  0.1, y: 0.0, crease: true),
        (x:  0.1, y: 0.05, crease: true),
        (x: -0.1, y: 0.05, crease: true),
    ];
    sweep_rail(rail, profile, solid: {solid})
}}
"#
			)
		};
		let open_sheet = eval_surface(&make_single(false));
		let solid_bar = eval_surface(&make_single(true));
		assert!(solid_bar.submeshes[0].indices.len() > open_sheet.submeshes[0].indices.len());
		// All 4 creased corners split -> 4 segments * 2 verts = 8 cols * 3 rings = 24 wall verts.
		assert_eq!(solid_bar.submeshes[0].positions.len(), 24 + 2 * (1 + 4));

		// Single-rail closed loop from bandmesh hole clipping.
		let closed_trim_src = r#"
fn main() -> Surface {
    res = bandmesh(
        res_u: 8,
        bands: [(
            res_v: 8,
            v0: 0.0,
            v1: 1.0,
            crease: false,
            u_closed: false,
            field: fn(u: float, t: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float), hole_sdf: float) {
                dx = u - 0.5;
                dy = t - 0.5;
                (position: (x: u, y: t, z: 0.0), color: (r: 1.0, g: 1.0, b: 1.0), hole_sdf: sqrt(dx * dx + dy * dy) - 0.22)
            }
        )]
    );
    profile = [
        (x: -0.02, y: 0.0, crease: true),
        (x:  0.02, y: 0.0, crease: true),
        (x:  0.015, y: 0.025, crease: false),
        (x: -0.015, y: 0.025, crease: false),
    ];
    sweep_rail(res.loops[0], profile, res_v: 24, offset: 0.005, solid: true)
}
"#;
		let trim = eval_surface(closed_trim_src);
		let tsm = &trim.submeshes[0];
		assert!(!tsm.positions.is_empty());
		assert_eq!(tsm.normals.len(), tsm.positions.len());

		// Two-rail loft with mismatched point counts, ridge, offset, tilt, and thickness.
		let two_rail_src = r#"
fn main() -> Surface {
    rail_a = (
        points: [
            (position: (x: -0.2, y: 0.0, z: 0.0), normal: (x: 0.0, y: 0.0, z: 1.0), uv: (u: 0.0, v: 0.0)),
            (position: (x: -0.2, y: 1.0, z: 0.0), normal: (x: 0.0, y: 0.0, z: 1.0), uv: (u: 0.0, v: 1.0)),
        ],
        closed: false,
    );
    rail_b = (
        points: [
            (position: (x: 0.2, y: 0.0, z: 0.0), normal: (x: 0.0, y: 0.0, z: 1.0), uv: (u: 1.0, v: 0.0)),
            (position: (x: 0.2, y: 0.5, z: 0.0), normal: (x: 0.0, y: 0.0, z: 1.0), uv: (u: 1.0, v: 0.5)),
            (position: (x: 0.2, y: 1.0, z: 0.0), normal: (x: 0.0, y: 0.0, z: 1.0), uv: (u: 1.0, v: 1.0)),
        ],
        closed: false,
    );
    profile = [
        (x: 0.0, y: 0.02, crease: true),
        (x: 0.5, y: 0.03, crease: true),
        (x: 1.0, y: 0.02, crease: true),
        (x: 1.0, y: 0.0,  crease: true),
        (x: 0.0, y: 0.0,  crease: true),
    ];
    sweep_rail(
        rail_a,
        profile,
        rail_b: rail_b,
        res_v: 6,
        offset: fn(t: float) -> float { 0.01 },
        tilt: fn(t: float) -> float { 0.05 * t },
        thickness: fn(t: float) -> float { 1.0 },
        ridge: fn(t: float) -> float { 0.08 },
        solid: true,
    )
}
"#;
		let plate = eval_surface(two_rail_src);
		let psm = &plate.submeshes[0];
		let max_z = psm.positions.iter().map(|p| p[2]).fold(f32::NEG_INFINITY, f32::max);
		// Ridge 0.08 + profile top 0.03 + offset 0.01 = 0.12 (minus tiny tilt).
		assert!(max_z > 0.10, "expected ridge to raise center spine above 0.10, got {max_z}");
	}

	#[test]
	fn test_smooth_union_seam_band_preserves_outer_detail() {
		let src = r#"
fn make_sphere(cx: float, r: float, name: string) -> Surface {
    res_u = 20;
    res_v = 12;
    ([(field: fn(u: float, t: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float)) {
        theta = u * 2.0 * 3.14159265;
        phi = (1.0 - t) * 3.14159265;
        sp = sin(phi);
        (
            position: (x: cx + sp * cos(theta) * r, y: cos(phi) * r, z: sp * sin(theta) * r),
            color: (r: 0.7, g: 0.6, b: 0.5),
        )
    }, res_v: res_v, v0: 0.0, v1: 1.0, crease: false, u_closed: true)]
        |> bandmesh(res_u: res_u)).surface
        |> material(roughness: 0.5, metallic: 0.0, name: name)
}

fn main() -> Surface {
    a = make_sphere(-0.6, 1.0, "left");
    b = make_sphere(0.6, 1.0, "right");
    smooth_union([a, b], blend: 0.18, res: 24, seam_band: 0.25)
}
"#;
		let surf = eval_surface(src);
		let names: Vec<Option<&str>> = surf.submeshes.iter().map(|s| s.material.name.as_deref()).collect();
		assert!(names.contains(&Some("left")), "expected kept 'left' submesh, got {names:?}");
		assert!(names.contains(&Some("right")), "expected kept 'right' submesh, got {names:?}");
		assert!(names.contains(&Some("seam_blend")), "expected 'seam_blend' fillet submesh, got {names:?}");
		let blend_sm = surf.submeshes.iter().find(|s| s.material.name.as_deref() == Some("seam_blend")).unwrap();
		assert!(!blend_sm.indices.is_empty(), "seam_blend patch should have triangles");
		let blend_max_x = blend_sm.positions.iter().map(|p| p[0].abs()).fold(0.0f32, f32::max);
		assert!(blend_max_x < 1.35, "seam_blend should stay localized near overlap, got max |x|={blend_max_x}");
		let (bmin, bmax) = surf.bounds();
		assert!(bmin[0] < -1.5 && bmax[0] > 1.5, "outer sphere tips should be preserved: {bmin:?}..{bmax:?}");
	}
