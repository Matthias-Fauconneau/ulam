use std::rc::Rc;
use crate::{
	eval::{
		Value, extract, Environment, EvaluatedArg, FromValue, Result,
		TypeError,
		builtins::{register_with_named_args as register, Args},
	},
	ast::{
		Type, TypeKind,
		span::{Spanned, nospan},
		Parameter,
	},
};
use super::{vec3, rgb3};
use crate::{
	frame::Frame,
	surface::Surface,
};

#[allow(unused_doc_comments)] // `///` lines above `register(...)` are extracted by `docs.rs` for `ulam --builtins`.
pub(super) fn register_surface_ops<'t>(env: &mut Environment<'t>) {
	register(
		env,
		"blend_seam",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("base"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("radius"),
				ty: nospan(Type::anonymous(TypeKind::Float)),
				default: Some(nospan(crate::Expr::Float(0.08))),
			},
			Parameter {
				name: nospan("flare"),
				ty: nospan(Type::anonymous(TypeKind::Float)),
				default: Some(nospan(crate::Expr::Float(0.025))),
			},
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let base = args.get::<Rc<Surface>>("base")?;
			let radius = args.get::<f32>("radius")?;
			let flare = args.get::<f32>("flare")?;
			Ok(Value::Surface(Rc::new(surface.blend_seam(&base, radius, flare))))
		},
	);

	/// Blends each vertex normal (by `weight`) and/or vertex color (by `color_weight`) toward
	/// the closest interpolated smooth attributes on `base` in a single nearest-triangle pass.
	/// Marks output materials with `transferred_normals = true` when `weight > 0`.
	register(
		env,
		"transfer_attributes",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("base"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("weight"),
				ty: nospan(Type::anonymous(TypeKind::Float)),
				default: Some(nospan(crate::Expr::Float(1.0))),
			},
			Parameter {
				name: nospan("color_weight"),
				ty: nospan(Type::anonymous(TypeKind::Float)),
				default: Some(nospan(crate::Expr::Float(0.0))),
			},
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let base = args.get::<Rc<Surface>>("base")?;
			let weight = args.get_or::<f32>("weight", 1.0)?;
			let color_weight = args.get_or::<f32>("color_weight", 0.0)?;
			Ok(Value::Surface(Rc::new(
				surface.transfer_attributes(&base, weight, color_weight),
			)))
		},
	);

	/// Extrudes `layers` concentric shell copies of `surface` along vertex normals up to `thickness`
	/// (or per-vertex height from `thickness_map(position, normal)`), ramping alpha cutoff from
	/// `cutoff_start` to `cutoff_end` and vertex AO multiplier from `ao_start` to `ao_end`.
	/// `deform(position, normal, uv, layer_t, local_t)` returns a record with optional `position`,
	/// `normal`, and `color` overrides. Triangles whose local height is reached or at/below
	/// `prune_threshold` are culled per layer and unreferenced vertices are compacted.
	/// Call `material(...)` before `extrude_shells(...)` so per-layer `name_prefix`, `alpha_mode`,
	/// and `alpha_cutoff` settings are preserved.
	register(
		env,
		"extrude_shells",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("layers"),
				ty: nospan(Type::anonymous(TypeKind::Integer)),
				default: Some(nospan(crate::Expr::Integer(8))),
			},
			Parameter {
				name: nospan("thickness"),
				ty: nospan(Type::anonymous(TypeKind::Float)),
				default: Some(nospan(crate::Expr::Float(0.02))),
			},
			Parameter {
				name: nospan("cutoff_start"),
				ty: nospan(Type::anonymous(TypeKind::Float)),
				default: Some(nospan(crate::Expr::Float(-1.0))),
			},
			Parameter {
				name: nospan("cutoff_end"),
				ty: nospan(Type::anonymous(TypeKind::Float)),
				default: Some(nospan(crate::Expr::Float(-1.0))),
			},
			Parameter {
				name: nospan("alpha_mode"),
				ty: nospan(Type::anonymous(TypeKind::String)),
				default: Some(nospan(crate::Expr::String(String::new()))),
			},
			Parameter {
				name: nospan("ao_start"),
				ty: nospan(Type::anonymous(TypeKind::Float)),
				default: Some(nospan(crate::Expr::Float(1.0))),
			},
			Parameter {
				name: nospan("ao_end"),
				ty: nospan(Type::anonymous(TypeKind::Float)),
				default: Some(nospan(crate::Expr::Float(1.0))),
			},
			Parameter {
				name: nospan("normal_transfer"),
				ty: nospan(Type::anonymous(TypeKind::Float)),
				default: Some(nospan(crate::Expr::Float(0.0))),
			},
			Parameter {
				name: nospan("bias"),
				ty: nospan(vec3::expected_type()),
				default: Some(nospan(crate::Expr::Record(vec![
					("x", nospan(crate::Expr::Float(0.0))),
					("y", nospan(crate::Expr::Float(0.0))),
					("z", nospan(crate::Expr::Float(0.0))),
				]))),
			},
			Parameter {
				name: nospan("flip_winding"),
				ty: nospan(Type::anonymous(TypeKind::Bool)),
				default: Some(nospan(crate::Expr::Bool(false))),
			},
			Parameter {
				name: nospan("name_prefix"),
				ty: nospan(Type::anonymous(TypeKind::String)),
				default: Some(nospan(crate::Expr::String("shell".to_string()))),
			},
			Parameter {
				name: nospan("prune_threshold"),
				ty: nospan(Type::anonymous(TypeKind::Float)),
				default: Some(nospan(crate::Expr::Float(0.0))),
			},
			Parameter {
				name: nospan("thickness_map"),
				ty: nospan(Type {
					kind: TypeKind::Function {
						parameter_types: vec![nospan(vec3::expected_type()), nospan(vec3::expected_type())],
						return_type: Box::new(nospan(Type::anonymous(TypeKind::Float))),
					},
					alias: None,
				}),
				default: Some(nospan(crate::Expr::Bool(false))),
			},
			Parameter {
				name: nospan("deform"),
				ty: nospan(Type {
					kind: TypeKind::Function {
						parameter_types: vec![
							nospan(vec3::expected_type()),
							nospan(vec3::expected_type()),
							nospan(Type::anonymous(TypeKind::Record(vec![
								("u", nospan(Type::anonymous(TypeKind::Float))),
								("v", nospan(Type::anonymous(TypeKind::Float))),
							]))),
							nospan(Type::anonymous(TypeKind::Float)),
							nospan(Type::anonymous(TypeKind::Float)),
						],
						return_type: Box::new(nospan(Type::anonymous(TypeKind::Record(vec![])))),
					},
					alias: None,
				}),
				default: Some(nospan(crate::Expr::Bool(false))),
			},
		],
		Rc::<Surface>::expected_type(),
		|evaluator, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let layers = args.get_or::<i64>("layers", 8)?.max(0) as usize;
			let thickness = args.get_or::<f32>("thickness", 0.02)?;
			let cutoff_start_raw = args.get_or::<f32>("cutoff_start", -1.0)?;
			let cutoff_end_raw = args.get_or::<f32>("cutoff_end", -1.0)?;
			let alpha_mode_str = args.get_or::<String>("alpha_mode", String::new())?;
			let ao_start = args.get_or::<f32>("ao_start", 1.0)?;
			let ao_end = args.get_or::<f32>("ao_end", 1.0)?;
			let normal_transfer = args.get_or::<f32>("normal_transfer", 0.0)?;
			let bias = args.get_or::<vec3>("bias", vec3([0.0, 0.0, 0.0]))?.0;
			let flip_winding = args.get_or::<bool>("flip_winding", false)?;
			let name_prefix = args.get_or::<String>("name_prefix", "shell".to_string())?;
			let prune_threshold = args.get_or::<f32>("prune_threshold", 0.0)?;
			let thickness_value = args
				.named::<Value>("thickness_map")?
				.filter(|value| !matches!(value, Value::Bool(false)));
			let deform_value = args
				.named::<Value>("deform")?
				.filter(|value| !matches!(value, Value::Bool(false)));
			let span = args.call_span;

			let alpha_mode = match alpha_mode_str.as_str() {
				"" => None,
				"opaque" => Some(crate::surface::AlphaMode::Opaque),
				"mask" => Some(crate::surface::AlphaMode::Mask),
				"blend" => Some(crate::surface::AlphaMode::Blend),
				_ => {
					return Err(TypeError::Mismatch {
						expected: Spanned::new(
							Type {
								kind: TypeKind::String,
								alias: Some("alpha_mode (\"\" | \"opaque\" | \"mask\" | \"blend\")"),
							},
							span,
						),
						actual: Spanned::new(Type::anonymous(TypeKind::String), span),
					});
				},
			};

			let (cutoff_start, cutoff_end) = if cutoff_start_raw >= 0.0 && cutoff_end_raw >= 0.0 {
				(Some(cutoff_start_raw), Some(cutoff_end_raw))
			} else if cutoff_start_raw >= 0.0 {
				(Some(cutoff_start_raw), Some(cutoff_start_raw))
			} else {
				(None, None)
			};

			let options = crate::surface::ShellOptions {
				layers,
				thickness,
				alpha_mode,
				cutoff_start,
				cutoff_end,
				ao_start,
				ao_end,
				normal_transfer,
				bias,
				flip_winding,
				name_prefix,
				prune_threshold,
			};

			let make_vec3 = |v: [f32; 3]| {
				Value::Record(Rc::new(vec![
					("x", Value::Float(v[0])),
					("y", Value::Float(v[1])),
					("z", Value::Float(v[2])),
				]))
			};
			let make_uv = |uv: [f32; 2]| {
				Value::Record(Rc::new(vec![
					("u", Value::Float(uv[0])),
					("v", Value::Float(uv[1])),
				]))
			};

			let mut invoke_thickness = |env: &mut Environment<'t>,
			                            position: [f32; 3],
			                            normal: [f32; 3]|
			 -> Result<'t, f32> {
				let thickness_fn = thickness_value.as_ref().expect("thickness_map checked");
				let result = env.invoke_callable(
					Spanned::new(thickness_fn.clone(), span),
					&[
						EvaluatedArg {
							name: None,
							value: Spanned::new(make_vec3(position), span),
							span,
						},
						EvaluatedArg {
							name: None,
							value: Spanned::new(make_vec3(normal), span),
							span,
						},
					],
					span,
				)?;
				f32::from_value(&result, span)
			};

			let mut invoke_deform = |env: &mut Environment<'t>,
			                         position: [f32; 3],
			                         normal: [f32; 3],
			                         uv: [f32; 2],
			                         layer_t: f32,
			                         local_t: f32|
			 -> Result<'t, crate::surface::ShellVertexSample> {
				let deform_fn = deform_value.as_ref().expect("deform checked");
				let result = env.invoke_callable(
					Spanned::new(deform_fn.clone(), span),
					&[
						EvaluatedArg {
							name: None,
							value: Spanned::new(make_vec3(position), span),
							span,
						},
						EvaluatedArg {
							name: None,
							value: Spanned::new(make_vec3(normal), span),
							span,
						},
						EvaluatedArg {
							name: None,
							value: Spanned::new(make_uv(uv), span),
							span,
						},
						EvaluatedArg {
							name: None,
							value: Spanned::new(Value::Float(layer_t), span),
							span,
						},
						EvaluatedArg {
							name: None,
							value: Spanned::new(Value::Float(local_t), span),
							span,
						},
					],
					span,
				)?;

				let mut sample = crate::surface::ShellVertexSample::default();
				match &result {
					Value::Record(fields) => {
						if let Some((_, position_val)) = fields.iter().find(|(k, _)| *k == "position") {
							sample.position = Some(vec3::from_value(position_val, span)?.0);
						}
						if let Some((_, normal_val)) = fields.iter().find(|(k, _)| *k == "normal") {
							sample.normal = Some(vec3::from_value(normal_val, span)?.0);
						}
						if let Some((_, color_val)) = fields.iter().find(|(k, _)| *k == "color") {
							sample.color = Some(rgb3::from_value(color_val, span)?.0);
						}
					},
					other => {
						return Err(TypeError::Mismatch {
							expected: Spanned::new(Type::anonymous(TypeKind::Record(vec![])), span),
							actual: Spanned::new(other.type_of(), span),
						});
					},
				}
				Ok(sample)
			};

			let thickness_arg: Option<
				&mut (dyn FnMut(&mut Environment<'t>, [f32; 3], [f32; 3]) -> Result<'t, f32> + '_),
			> = if thickness_value.is_some() {
				Some(&mut invoke_thickness)
			} else {
				None
			};
			let deform_arg: Option<
				&mut (dyn FnMut(
					&mut Environment<'t>,
					[f32; 3],
					[f32; 3],
					[f32; 2],
					f32,
					f32,
				) -> Result<'t, crate::surface::ShellVertexSample> + '_),
			> = if deform_value.is_some() {
				Some(&mut invoke_deform)
			} else {
				None
			};

			let extruded = surface.extrude_shells(&options, evaluator, thickness_arg, deform_arg)?;
			Ok(Value::Surface(Rc::new(extruded)))
		},
	);


	register(
		env,
		"bounds",
		vec![Parameter {
			name: nospan("surface"),
			ty: nospan(Rc::<Surface>::expected_type()),
			default: None,
		}],
		Type::anonymous(TypeKind::Record(vec![
			("min", nospan(vec3::expected_type())),
			("max", nospan(vec3::expected_type())),
			("center", nospan(vec3::expected_type())),
			("size", nospan(vec3::expected_type())),
		])),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let (min, max) = surface.bounds();
			let center = [
				0.5 * (min[0] + max[0]),
				0.5 * (min[1] + max[1]),
				0.5 * (min[2] + max[2]),
			];
			let size = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
			let mk_v3 = |v: [f32; 3]| {
				Value::Record(Rc::new(vec![
					("x", Value::Float(v[0])),
					("y", Value::Float(v[1])),
					("z", Value::Float(v[2])),
				]))
			};
			Ok(Value::Record(Rc::new(vec![
				("min", mk_v3(min)),
				("max", mk_v3(max)),
				("center", mk_v3(center)),
				("size", mk_v3(size)),
			])))
		},
	);

	register(
		env,
		"combine",
		vec![Parameter {
			name: nospan("surfaces"),
			ty: nospan(Vec::<Rc<Surface>>::expected_type()),
			default: None,
		}],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let combined = Surface::combine(args.get::<Vec<Rc<Surface>>>("surfaces")?.iter().map(|v| v.as_ref()));
			//println!("Combined sub-meshes into {} vertices, {} triangles", combined.positions.len(), combined.indices.len());
			Ok(Value::Surface(Rc::new(combined)))
		},
	);


	/// Splits a `Surface` into its individual submeshes as a list `[Surface]`, preserving each
	/// submesh's material, texture, joints, and zone metadata.
	register(
		env,
		"parts",
		vec![Parameter {
			name: nospan("surface"),
			ty: nospan(Rc::<Surface>::expected_type()),
			default: None,
		}],
		Type::anonymous(TypeKind::List(Box::new(nospan(
			Rc::<Surface>::expected_type(),
		)))),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let items: Vec<Value<'t>> = surface
				.submeshes
				.iter()
				.map(|sm| {
					Value::Surface(Rc::new(Surface {
						submeshes: vec![sm.clone()],
						joints: surface.joints.clone(),
						skins: surface.skins.clone(),
						placements: Vec::new(),
					}))
				})
				.collect();
			Ok(Value::List(Rc::new(items)))
		},
	);

	/// Returns the material/part name of the first submesh of `surface` (or `""` if empty/unnamed).
	register(
		env,
		"part_name",
		vec![Parameter {
			name: nospan("surface"),
			ty: nospan(Rc::<Surface>::expected_type()),
			default: None,
		}],
		String::expected_type(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let name = surface
				.submeshes
				.first()
				.and_then(|sm| sm.material.name.clone())
				.unwrap_or_default();
			Ok(Value::String(name))
		},
	);


	/// Computes aggregate geometric statistics across `surface`:
	/// area-weighted `center` and unit `normal`, bounding box (`min`, `max`, `size`),
	/// total `area`, `vertices`, and `triangles`.
	register(
		env,
		"surface_stats",
		vec![Parameter {
			name: nospan("surface"),
			ty: nospan(Rc::<Surface>::expected_type()),
			default: None,
		}],
		Type::anonymous(TypeKind::Record(vec![
			("center", nospan(vec3::expected_type())),
			("normal", nospan(vec3::expected_type())),
			("min", nospan(vec3::expected_type())),
			("max", nospan(vec3::expected_type())),
			("size", nospan(vec3::expected_type())),
			("area", nospan(f32::expected_type())),
			("vertices", nospan(i64::expected_type())),
			("triangles", nospan(i64::expected_type())),
		])),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let (center, normal, min, max, area, vertices, triangles) = surface.surface_stats();
			let size = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
			let mk_v3 = |v: [f32; 3]| {
				Value::Record(Rc::new(vec![
					("x", Value::Float(v[0])),
					("y", Value::Float(v[1])),
					("z", Value::Float(v[2])),
				]))
			};
			Ok(Value::Record(Rc::new(vec![
				("center", mk_v3(center)),
				("normal", mk_v3(normal)),
				("min", mk_v3(min)),
				("max", mk_v3(max)),
				("size", mk_v3(size)),
				("area", Value::Float(area)),
				("vertices", Value::Integer(vertices as i64)),
				("triangles", Value::Integer(triangles as i64)),
			])))
		},
	);

	/// Collapses all submeshes of `surface` into a single submesh (one GLB draw call/material)
	/// while preserving split vertices, seam normals, vertex attributes, and per-triangle `zone` tags.
	/// Keeps the first submesh's material and texture, overriding `name` when non-empty.
	/// When `weld_epsilon > 0`, coincident vertices within Euclidean distance `weld_epsilon` are
	/// welded together, degenerate triangles are dropped, and welded seam vertices receive smooth
	/// area-weighted normals averaged across all incident triangles.
	register(
		env,
		"merge_submeshes",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("name"),
				ty: nospan(String::expected_type()),
				default: Some(nospan(crate::ast::Expr::String("".to_string()))),
			},
			Parameter {
				name: nospan("weld_epsilon"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.0))),
			},
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let name = args.get_or::<String>("name", String::new())?;
			let weld_epsilon = args.get_or::<f32>("weld_epsilon", 0.0)?.max(0.0);
			let name_opt = if name.is_empty() { None } else { Some(name) };
			if crate::eval::trace::should_keep_submeshes(name_opt.as_deref()) {
				if crate::eval::trace::verbose_enabled() {
					let label = name_opt.as_deref().unwrap_or("<unnamed>");
					eprintln!("[keep-submeshes] skipping merge_submeshes({label}) ({} submeshes kept)", surface.submeshes.len());
				}
				return Ok(Value::Surface(surface));
			}
			Ok(Value::Surface(Rc::new(surface.merge_submeshes(name_opt, weld_epsilon))))
		},
	);

	/// Offsets open boundary vertices of each submesh inward along the surface tangent plane
	/// by `distance` (negative values push outward). Inward steps are clamped safely against
	/// adjacent edge lengths so sharp corners stay non-inverted.
	register(
		env,
		"inset_surface",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("distance"),
				ty: nospan(f32::expected_type()),
				default: None,
			},
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let distance = args.get::<f32>("distance")?;
			Ok(Value::Surface(Rc::new(surface.inset_surface(distance))))
		},
	);

	/// Area-weighted Poisson surface sampling returning enriched `surface_sample` frames.
	/// `up` (`+Y`) = outward surface normal, `right` (`+X`) = projected `flow` direction, `forward` (`+Z`) = `up x right`.
	register(
		env,
		"sample_surface",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("count"),
				ty: nospan(usize::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(64))),
			},
			Parameter {
				name: nospan("seed"),
				ty: nospan(i64::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(0))),
			},
			Parameter {
				name: nospan("min_spacing"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.0))),
			},
			Parameter {
				name: nospan("density"),
				ty: nospan(Type {
					kind: TypeKind::Function {
						parameter_types: vec![nospan(vec3::expected_type()), nospan(vec3::expected_type())],
						return_type: Box::new(nospan(f32::expected_type())),
					},
					alias: None,
				}),
				default: Some(nospan(crate::ast::Expr::Bool(false))),
			},
			Parameter {
				name: nospan("flow"),
				ty: nospan(Type {
					kind: TypeKind::Function {
						parameter_types: vec![nospan(vec3::expected_type()), nospan(vec3::expected_type())],
						return_type: Box::new(nospan(vec3::expected_type())),
					},
					alias: None,
				}),
				default: Some(nospan(crate::ast::Expr::Bool(false))),
			},
		],
		Type::anonymous(TypeKind::List(Box::new(nospan(Type {
			kind: TypeKind::Record(vec![
				("position", nospan(vec3::expected_type())),
				("right", nospan(vec3::expected_type())),
				("up", nospan(vec3::expected_type())),
				("forward", nospan(vec3::expected_type())),
				("scale", nospan(vec3::expected_type())),
				(
					"uv",
					nospan(Type::anonymous(TypeKind::Record(vec![
						("u", nospan(f32::expected_type())),
						("v", nospan(f32::expected_type())),
					]))),
				),
				("color", nospan(rgb3::expected_type())),
			]),
			alias: Some("surface_sample"),
		})))),
		|env, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let count = args.get_or::<usize>("count", 64)?;
			let seed = args.get_or::<i64>("seed", 0)?;
			let min_spacing = args.get_or::<f32>("min_spacing", 0.0)?;
			let density_value = args
				.named::<Value>("density")?
				.filter(|val| !matches!(val, Value::Bool(false)));
			let flow_value = args
				.named::<Value>("flow")?
				.filter(|val| !matches!(val, Value::Bool(false)));
			let span = args.call_span;

			let make_vec3 = |v: [f32; 3]| {
				Value::Record(Rc::new(vec![
					("x", Value::Float(v[0])),
					("y", Value::Float(v[1])),
					("z", Value::Float(v[2])),
				]))
			};

			let mut invoke_density = |env: &mut Environment<'t>, pos: [f32; 3], norm: [f32; 3]| -> Result<'t, f32> {
				let density_fn = density_value.as_ref().expect("density checked");
				let result = env.invoke_callable(
					Spanned::new(density_fn.clone(), span),
					&[
						EvaluatedArg {
							name: None,
							value: Spanned::new(make_vec3(pos), span),
							span,
						},
						EvaluatedArg {
							name: None,
							value: Spanned::new(make_vec3(norm), span),
							span,
						},
					],
					span,
				)?;
				f32::from_value(&result, span)
			};
			let mut invoke_flow = |env: &mut Environment<'t>, pos: [f32; 3], norm: [f32; 3]| -> Result<'t, [f32; 3]> {
				let flow_fn = flow_value.as_ref().expect("flow checked");
				let result = env.invoke_callable(
					Spanned::new(flow_fn.clone(), span),
					&[
						EvaluatedArg {
							name: None,
							value: Spanned::new(make_vec3(pos), span),
							span,
						},
						EvaluatedArg {
							name: None,
							value: Spanned::new(make_vec3(norm), span),
							span,
						},
					],
					span,
				)?;
				Ok(vec3::from_value(&result, span)?.0)
			};
			let density_arg: Option<&mut dyn FnMut(&mut Environment<'t>, [f32; 3], [f32; 3]) -> Result<'t, f32>> =
				if density_value.is_some() {
					Some(&mut invoke_density)
				} else {
					None
				};
			let flow_arg: Option<&mut dyn FnMut(&mut Environment<'t>, [f32; 3], [f32; 3]) -> Result<'t, [f32; 3]>> =
				if flow_value.is_some() {
					Some(&mut invoke_flow)
				} else {
					None
				};
			let samples = surface.sample_surface(count, seed, min_spacing, env, density_arg, flow_arg)?;
			let sample_values = samples.into_iter().map(|sample| sample.to_value()).collect();
			Ok(Value::List(Rc::new(sample_values)))
		},
	);


	register(
		env,
		"instance",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("transforms"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(
					Frame::expected_type(),
				))))),
				default: None,
			},
			Parameter {
				name: nospan("colors"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(
					rgb3::expected_type(),
				))))),
				default: Some(nospan(crate::ast::Expr::List(Vec::new()))),
			},
			Parameter {
				name: nospan("normals"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(
					vec3::expected_type(),
				))))),
				default: Some(nospan(crate::ast::Expr::List(Vec::new()))),
			},
			Parameter {
				name: nospan("joints"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(
					Type::anonymous(TypeKind::Record(vec![
						("j0", nospan(i64::expected_type())),
						("j1", nospan(i64::expected_type())),
						("j2", nospan(i64::expected_type())),
						("j3", nospan(i64::expected_type())),
					])),
				))))),
				default: Some(nospan(crate::ast::Expr::List(Vec::new()))),
			},
			Parameter {
				name: nospan("weights"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(
					Type::anonymous(TypeKind::Record(vec![
						("w0", nospan(f32::expected_type())),
						("w1", nospan(f32::expected_type())),
						("w2", nospan(f32::expected_type())),
						("w3", nospan(f32::expected_type())),
					])),
				))))),
				default: Some(nospan(crate::ast::Expr::List(Vec::new()))),
			},
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let transforms = args.get::<Vec<Frame>>("transforms")?;
			let raw_colors = args.get_or::<Vec<rgb3>>("colors", Vec::new())?;
			if !raw_colors.is_empty() && raw_colors.len() != transforms.len() {
				return Err(TypeError::Mismatch {
					expected: Spanned::new(
						Type {
							kind: TypeKind::List(Box::new(nospan(rgb3::expected_type()))),
							alias: Some("colors list matching transforms length"),
						},
						args.call_span,
					),
					actual: Spanned::new(
						Type::anonymous(TypeKind::List(Box::new(nospan(rgb3::expected_type())))),
						args.call_span,
					),
				});
			}
			let raw_normals = args.get_or::<Vec<vec3>>("normals", Vec::new())?;
			if !raw_normals.is_empty() && raw_normals.len() != transforms.len() {
				return Err(TypeError::Mismatch {
					expected: Spanned::new(
						Type {
							kind: TypeKind::List(Box::new(nospan(vec3::expected_type()))),
							alias: Some("normals list matching transforms length"),
						},
						args.call_span,
					),
					actual: Spanned::new(
						Type::anonymous(TypeKind::List(Box::new(nospan(vec3::expected_type())))),
						args.call_span,
					),
				});
			}
			let raw_joints = args.get_or::<Vec<Value>>("joints", Vec::new())?;
			let raw_weights = args.get_or::<Vec<Value>>("weights", Vec::new())?;
			if !raw_joints.is_empty() && raw_joints.len() != transforms.len() {
				return Err(TypeError::Mismatch {
					expected: Spanned::new(
						Type {
							kind: TypeKind::List(Box::new(nospan(Type::anonymous(TypeKind::Record(vec![]))))),
							alias: Some("joints list matching transforms length"),
						},
						args.call_span,
					),
					actual: Spanned::new(Type::anonymous(TypeKind::List(Box::new(nospan(Type::anonymous(TypeKind::Record(vec![])))))), args.call_span),
				});
			}
			if !raw_weights.is_empty() && raw_weights.len() != transforms.len() {
				return Err(TypeError::Mismatch {
					expected: Spanned::new(
						Type {
							kind: TypeKind::List(Box::new(nospan(Type::anonymous(TypeKind::Record(vec![]))))),
							alias: Some("weights list matching transforms length"),
						},
						args.call_span,
					),
					actual: Spanned::new(Type::anonymous(TypeKind::List(Box::new(nospan(Type::anonymous(TypeKind::Record(vec![])))))), args.call_span),
				});
			}
			let mut joints_out: Vec<[u16; 4]> = Vec::with_capacity(raw_joints.len());
			for val in &raw_joints {
				match val {
					Value::Record(fields) => {
						let j0 = extract::<i64>(fields, "j0", args.call_span)?.max(0) as u16;
						let j1 = extract::<i64>(fields, "j1", args.call_span)?.max(0) as u16;
						let j2 = extract::<i64>(fields, "j2", args.call_span)?.max(0) as u16;
						let j3 = extract::<i64>(fields, "j3", args.call_span)?.max(0) as u16;
						joints_out.push([j0, j1, j2, j3]);
					},
					other => {
						return Err(TypeError::Mismatch {
							expected: nospan(Type {
								kind: TypeKind::Record(vec![]),
								alias: Some("(j0: int, j1: int, j2: int, j3: int)"),
							}),
							actual: Spanned::new(other.type_of(), args.call_span),
						});
					},
				}
			}
			let mut weights_out: Vec<[f32; 4]> = Vec::with_capacity(raw_weights.len());
			for val in &raw_weights {
				match val {
					Value::Record(fields) => {
						let w0 = extract::<f32>(fields, "w0", args.call_span)?;
						let w1 = extract::<f32>(fields, "w1", args.call_span)?;
						let w2 = extract::<f32>(fields, "w2", args.call_span)?;
						let w3 = extract::<f32>(fields, "w3", args.call_span)?;
						weights_out.push([w0, w1, w2, w3]);
					},
					other => {
						return Err(TypeError::Mismatch {
							expected: nospan(Type {
								kind: TypeKind::Record(vec![]),
								alias: Some("(w0: float, w1: float, w2: float, w3: float)"),
							}),
							actual: Spanned::new(other.type_of(), args.call_span),
						});
					},
				}
			}
			let colors: Vec<[f32; 3]> = raw_colors.into_iter().map(|rgb3(c)| c).collect();
			let normals: Vec<[f32; 3]> = raw_normals.into_iter().map(|vec3(n)| n).collect();
			let opt_colors = if colors.is_empty() { None } else { Some(colors.as_slice()) };
			let opt_normals = if normals.is_empty() { None } else { Some(normals.as_slice()) };
			let opt_joints = if joints_out.is_empty() { None } else { Some(joints_out.as_slice()) };
			let opt_weights = if weights_out.is_empty() { None } else { Some(weights_out.as_slice()) };
			Ok(Value::Surface(Rc::new(surface.instance(
				&transforms,
				opt_colors,
				opt_normals,
				opt_joints,
				opt_weights,
			))))
		},
	);

	register(
		env,
		"simplify",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("target_ratio"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.5))),
			},
			Parameter {
				name: nospan("target_tris"),
				ty: nospan(i64::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(0))),
			},
			Parameter {
				name: nospan("max_error"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.01))),
			},
			Parameter {
				name: nospan("lock_border"),
				ty: nospan(bool::expected_type()),
				default: Some(nospan(crate::ast::Expr::Bool(false))),
			},
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let target_ratio = args.get_or::<f32>("target_ratio", 0.5)?;
			let target_tris = args.get_or::<i64>("target_tris", 0)?.max(0) as usize;
			let max_error = args.get_or::<f32>("max_error", 0.01)?;
			let lock_border = args.get_or::<bool>("lock_border", false)?;
			let simplified = surface
				.simplify(target_ratio, target_tris, max_error, lock_border)
				.map_err(|_| TypeError::Mismatch {
					expected: Spanned::new(
						Type {
							kind: TypeKind::Surface,
							alias: Some("valid mesh for simplify"),
						},
						args.call_span,
					),
					actual: Spanned::new(Type::anonymous(TypeKind::Surface), args.call_span),
				})?;
			Ok(Value::Surface(Rc::new(simplified)))
		},
	);


	/// Mirrors `surface` across the plane orthogonal to `axis` (`"x"`, `"y"`, or `"z"`),
	/// negating positions, normals, and tangents along that axis, negating tangent handedness,
	/// and flipping triangle winding to preserve outward-facing normals.
	register(
		env,
		"mirror",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("axis"),
				ty: nospan(String::expected_type()),
				default: Some(nospan(crate::ast::Expr::String("x".to_string()))),
			},
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let axis_str = args.get_or::<String>("axis", "x".to_string())?;
			let span = args.call_span;
			let axis = match axis_str.to_ascii_lowercase().as_str() {
				"x" => 0usize,
				"y" => 1usize,
				"z" => 2usize,
				_ => {
					return Err(TypeError::Mismatch {
						expected: Spanned::new(
							Type {
								kind: TypeKind::String,
								alias: Some("mirror axis (\"x\" | \"y\" | \"z\")"),
							},
							span,
						),
						actual: Spanned::new(String::expected_type(), span),
					});
				},
			};
			let mut out_submeshes = Vec::with_capacity(surface.submeshes.len());
			for sm in &surface.submeshes {
				let mut cloned = sm.clone();
				for p in &mut cloned.positions {
					p[axis] = -p[axis];
				}
				for n in &mut cloned.normals {
					n[axis] = -n[axis];
				}
				for t in &mut cloned.tangents {
					t[axis] = -t[axis];
					t[3] = -t[3];
				}
				for tri in &mut cloned.indices {
					tri.swap(1, 2);
				}
				for m in &mut cloned.instance_transforms {
					// Flip row `axis` (Mat4 is row-major: index = row * 4 + col).
					for col in 0..4 {
						m.0[axis * 4 + col] = -m.0[axis * 4 + col];
					}
				}
				for n in &mut cloned.instance_normals {
					n[axis] = -n[axis];
				}
				out_submeshes.push(cloned);
			}
			Ok(Value::Surface(Rc::new(Surface {
				submeshes: out_submeshes,
				joints: surface.joints.clone(),
				skins: surface.skins.clone(),
				placements: surface.placements.clone(),
			})))
		},
	);

	/// Thickens open sheet surfaces along their vertex normals into closed solid shells
	/// with crisp-normal side walls and optional chamfered bevel rims along boundary edges.
	/// `center = 0.0` extrudes inward from the original surface, `0.5` centers symmetrically,
	/// and `1.0` extrudes outward from the original surface.
	register(
		env,
		"solidify",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("thickness"),
				ty: nospan(Type::anonymous(TypeKind::Float)),
				default: Some(nospan(crate::ast::Expr::Float(0.01))),
			},
			Parameter {
				name: nospan("bevel"),
				ty: nospan(Type::anonymous(TypeKind::Float)),
				default: Some(nospan(crate::ast::Expr::Float(0.0))),
			},
			Parameter {
				name: nospan("center"),
				ty: nospan(Type::anonymous(TypeKind::Float)),
				default: Some(nospan(crate::ast::Expr::Float(0.0))),
			},
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let thickness = args.get_or::<f32>("thickness", 0.01)?;
			let bevel = args.get_or::<f32>("bevel", 0.0)?;
			let center = args.get_or::<f32>("center", 0.0)?;
			Ok(Value::Surface(Rc::new(surface.solidify(thickness, bevel, center))))
		},
	);

	/// Pushes any vertex of `surface` that lies inside or closer than `clearance` along the
	/// closest triangle normal of `base` (`Surface` or `[Surface]`, within `max_dist`) outward
	/// to `hit_pos + normal * clearance`. Optional `part` restricts base triangles to the named
	/// material/part. When `rigid` is true, translates the entire surface rigidly along the
	/// aggregate push direction instead of deforming individual vertices (preserving smooth domes).
	/// When `hinge_axis` is non-zero, rotates the entire surface rigidly around the line
	/// `(hinge_origin, hinge_axis)` by the minimum angle needed to clear colliding vertices
	/// (keeping points along the hinge axis fixed).
	/// When `inside` is true, flips the target side to enforce clearance along `-normal`
	/// (keeping vertices inside or behind `base` rather than outside).
	/// When `front_only` is true, ignores `base` triangles whose normal opposes the vertex normal
	/// (preventing back-faces or thin solidified rim walls from snapping vertices incorrectly).
	/// When `verbose` is true, logs moved vertex count and max push distance to stderr.
	register(
		env,
		"ensure_clearance",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("base"),
				ty: nospan(Type::anonymous(TypeKind::Any)),
				default: None,
			},
			Parameter {
				name: nospan("clearance"),
				ty: nospan(Type::anonymous(TypeKind::Float)),
				default: Some(nospan(crate::ast::Expr::Float(0.002))),
			},
			Parameter {
				name: nospan("max_dist"),
				ty: nospan(Type::anonymous(TypeKind::Float)),
				default: Some(nospan(crate::ast::Expr::Float(0.1))),
			},
			Parameter {
				name: nospan("part"),
				ty: nospan(Type::anonymous(TypeKind::String)),
				default: Some(nospan(crate::ast::Expr::String(String::new()))),
			},
			Parameter {
				name: nospan("verbose"),
				ty: nospan(Type::anonymous(TypeKind::Bool)),
				default: Some(nospan(crate::ast::Expr::Bool(false))),
			},
			Parameter {
				name: nospan("rigid"),
				ty: nospan(Type::anonymous(TypeKind::Bool)),
				default: Some(nospan(crate::ast::Expr::Bool(false))),
			},
			Parameter {
				name: nospan("hinge_origin"),
				ty: nospan(vec3::expected_type()),
				default: Some(nospan(crate::ast::Expr::Record(vec![
					("x", nospan(crate::ast::Expr::Float(0.0))),
					("y", nospan(crate::ast::Expr::Float(0.0))),
					("z", nospan(crate::ast::Expr::Float(0.0))),
				]))),
			},
			Parameter {
				name: nospan("hinge_axis"),
				ty: nospan(vec3::expected_type()),
				default: Some(nospan(crate::ast::Expr::Record(vec![
					("x", nospan(crate::ast::Expr::Float(0.0))),
					("y", nospan(crate::ast::Expr::Float(0.0))),
					("z", nospan(crate::ast::Expr::Float(0.0))),
				]))),
			},
			Parameter {
				name: nospan("inside"),
				ty: nospan(Type::anonymous(TypeKind::Bool)),
				default: Some(nospan(crate::ast::Expr::Bool(false))),
			},
			Parameter {
				name: nospan("thickness_margin"),
				ty: nospan(Type::anonymous(TypeKind::Float)),
				default: Some(nospan(crate::ast::Expr::Float(0.0))),
			},
			Parameter {
				name: nospan("front_only"),
				ty: nospan(Type::anonymous(TypeKind::Bool)),
				default: Some(nospan(crate::ast::Expr::Bool(false))),
			},
			Parameter {
				name: nospan("max_push"),
				ty: nospan(Type::anonymous(TypeKind::Float)),
				default: Some(nospan(crate::ast::Expr::Float(-1.0))),
			},
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let base_val = args.get::<Value>("base")?;
			let base_surfaces: Vec<Rc<Surface>> = match base_val {
				Value::Surface(s) => vec![s],
				Value::List(items) => items
					.iter()
					.map(|item| match item {
						Value::Surface(s) => Ok(s.clone()),
						other => Err(TypeError::Mismatch {
							expected: nospan(Rc::<Surface>::expected_type()),
							actual: Spanned::new(other.type_of(), args.call_span),
						}),
					})
					.collect::<Result<Vec<_>>>()?,
				other => {
					return Err(TypeError::Mismatch {
						expected: nospan(Rc::<Surface>::expected_type()),
						actual: Spanned::new(other.type_of(), args.call_span),
					});
				}
			};
			let base_refs: Vec<&Surface> = base_surfaces.iter().map(|s| s.as_ref()).collect();
			let clearance = args.get_or::<f32>("clearance", 0.002)?;
			let max_dist = args.get_or::<f32>("max_dist", 0.1)?;
			let part = args.get_or::<String>("part", String::new())?;
			let verbose = args.get_or::<bool>("verbose", false)?;
			let rigid = args.get_or::<bool>("rigid", false)?;
			let hinge_origin = args.get_or::<vec3>("hinge_origin", vec3([0.0, 0.0, 0.0]))?.0;
			let hinge_axis = args.get_or::<vec3>("hinge_axis", vec3([0.0, 0.0, 0.0]))?.0;
			let inside = args.get_or::<bool>("inside", false)?;
			let front_only = args.get_or::<bool>("front_only", false)?;
			let max_push_arg = args.get_or::<f32>("max_push", -1.0)?;
			let max_push_limit = (max_push_arg >= 0.0).then_some(max_push_arg);
			let thickness_margin = args.get_or::<f32>("thickness_margin", 0.0)?.max(0.0);
			let effective_clearance = clearance + thickness_margin;
			let axis_len_sq = hinge_axis[0] * hinge_axis[0] + hinge_axis[1] * hinge_axis[1] + hinge_axis[2] * hinge_axis[2];
			let hinge = (axis_len_sq > 1e-12).then_some((hinge_origin, hinge_axis));
			let filter = if part.is_empty() { None } else { Some(part.as_str()) };
			let (result, stats) =
				surface.ensure_clearance_against(&base_refs, effective_clearance, max_dist, filter, rigid, hinge, inside, front_only, max_push_limit);
			if verbose {
				let label = if part.is_empty() { "" } else { part.as_str() };
				let prefix = if label.is_empty() {
					"[ensure_clearance]".to_string()
				} else {
					format!("[ensure_clearance part={label}]")
				};
				let worst_part = if stats.worst_target_part.is_empty() {
					"<unnamed>"
				} else {
					stats.worst_target_part.as_str()
				};
				eprintln!(
					"{prefix} moved {}/{} vertices (p95={:.5}, max={:.5}, clamped={}, worst_target={}, worst_vert={})",
					stats.moved_vertices,
					stats.total_vertices,
					stats.p95_push,
					stats.max_push,
					stats.clamped_vertices,
					worst_part,
					stats.worst_vertex_index,
				);
				if effective_clearance > 0.0 && stats.max_push > effective_clearance * 2.0 {
					eprintln!(
						"{prefix} WARNING: max push ({:.5}) exceeds 2x clearance ({:.5}) — target may be pinched or mis-matched",
						stats.max_push,
						effective_clearance * 2.0,
					);
				}
			}
			Ok(Value::Surface(Rc::new(result)))
		},
	);


	/// Displaces every vertex of `surface` using `field(position, normal, uv)`.
	/// Returning a `float` pushes along the vertex normal; returning a `vec3` applies a
	/// world-space offset directly. Recomputes smooth normals unless `recompute_normals` is false.
	register(
		env,
		"displace",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("field"),
				ty: nospan(Type {
					kind: TypeKind::Function {
						parameter_types: vec![
							nospan(vec3::expected_type()),
							nospan(vec3::expected_type()),
							nospan(Type::anonymous(TypeKind::Record(vec![
								("u", nospan(f32::expected_type())),
								("v", nospan(f32::expected_type())),
							]))),
						],
						return_type: Box::new(nospan(Type::anonymous(TypeKind::Any))),
					},
					alias: None,
				}),
				default: None,
			},
			Parameter {
				name: nospan("recompute_normals"),
				ty: nospan(bool::expected_type()),
				default: Some(nospan(crate::ast::Expr::Bool(true))),
			},
		],
		Rc::<Surface>::expected_type(),
		|evaluator, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let field_fn = args.get::<Value>("field")?;
			let recompute = args.get_or::<bool>("recompute_normals", true)?;
			let span = args.call_span;

			let mut out = (*surface).clone();
			let make_vec3 = |v: [f32; 3]| {
				Value::Record(Rc::new(vec![
					("x", Value::Float(v[0])),
					("y", Value::Float(v[1])),
					("z", Value::Float(v[2])),
				]))
			};
			for sm in &mut out.submeshes {
				let n_verts = sm.positions.len();
				sm.ensure_normals();
				let has_normals = sm.normals.len() == n_verts;
				let has_uvs = sm.uvs.len() == n_verts;
				let mut new_positions = Vec::with_capacity(n_verts);
				for i in 0..n_verts {
					let pos = sm.positions[i];
					let norm = if has_normals { sm.normals[i] } else { [0.0, 1.0, 0.0] };
					let uv = if has_uvs { sm.uvs[i] } else { [0.0, 0.0] };
					let res = evaluator.invoke_callable(
						Spanned::new(field_fn.clone(), span),
						&[
							crate::eval::EvaluatedArg {
								name: None,
								value: Spanned::new(make_vec3(pos), span),
								span,
							},
							crate::eval::EvaluatedArg {
								name: None,
								value: Spanned::new(make_vec3(norm), span),
								span,
							},
							crate::eval::EvaluatedArg {
								name: None,
								value: Spanned::new(
									Value::Record(Rc::new(vec![
										("u", Value::Float(uv[0])),
										("v", Value::Float(uv[1])),
									])),
									span,
								),
								span,
							},
						],
						span,
					)?;
					let displaced = match res {
						Value::Float(d) => [pos[0] + norm[0] * d, pos[1] + norm[1] * d, pos[2] + norm[2] * d],
						Value::Integer(d) => {
							let d = d as f32;
							[pos[0] + norm[0] * d, pos[1] + norm[1] * d, pos[2] + norm[2] * d]
						},
						Value::Record(ref fields) => {
							let vec3(off) = vec3::from_value(&Value::Record(fields.clone()), span)?;
							[pos[0] + off[0], pos[1] + off[1], pos[2] + off[2]]
						},
						other => {
							return Err(TypeError::Mismatch {
								expected: Spanned::new(Type::anonymous(TypeKind::Float), span),
								actual: Spanned::new(other.type_of(), span),
							});
						},
					};
					new_positions.push(displaced);
				}
				sm.positions = new_positions;
				sm.tangents.clear();
			}
			if recompute {
				out.recompute_smooth_normals();
			}
			Ok(Value::Surface(Rc::new(out)))
		},
	);

	/// Remaps vertices of every submesh via `field(position, normal, uv, color[, border_distance])`.
	/// Returning a record with any subset of `(position, normal, color, uv)` updates only those
	/// attributes; returning a `vec3` updates `position` directly. When `field` declares 5
	/// parameters, `border_distance` is the Euclidean distance to the nearest open boundary or
	/// zone-seam edge (`1000.0` when closed and unzoned).
	/// Leaves supplied normals intact unless `recompute_normals` is true.
	register(
		env,
		"map_vertices",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("field"),
				ty: nospan(Type::anonymous(TypeKind::Any)),
				default: None,
			},
			Parameter {
				name: nospan("recompute_normals"),
				ty: nospan(bool::expected_type()),
				default: Some(nospan(crate::ast::Expr::Bool(false))),
			},
		],
		Rc::<Surface>::expected_type(),
		|evaluator, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let field_fn = args.get::<Value>("field")?;
			let recompute = args.get_or::<bool>("recompute_normals", false)?;
			let span = args.call_span;
			let field_arity = match &field_fn {
				Value::Function { parameters, .. } => parameters.len(),
				Value::Builtin(b) => b.parameters.len(),
				_ => 4,
			};

			let mut out = (*surface).clone();
			let make_vec3 = |v: [f32; 3]| {
				Value::Record(Rc::new(vec![
					("x", Value::Float(v[0])),
					("y", Value::Float(v[1])),
					("z", Value::Float(v[2])),
				]))
			};
			let make_rgb = |c: [f32; 3]| {
				Value::Record(Rc::new(vec![
					("r", Value::Float(c[0])),
					("g", Value::Float(c[1])),
					("b", Value::Float(c[2])),
				]))
			};
			for sm in &mut out.submeshes {
				let n_verts = sm.positions.len();
				sm.ensure_normals();
				let has_normals = sm.normals.len() == n_verts;
				let has_uvs = sm.uvs.len() == n_verts;
				let has_colors = sm.colors.len() == n_verts;
				let border_dists = if field_arity >= 5 {
					Surface::submesh_border_distances(sm)
				} else {
					Vec::new()
				};
				let mut new_positions = Vec::with_capacity(n_verts);
				let mut new_normals = if has_normals { sm.normals.clone() } else { vec![[0.0, 1.0, 0.0]; n_verts] };
				let mut new_colors = if has_colors { sm.colors.clone() } else { vec![[1.0, 1.0, 1.0]; n_verts] };
				let mut new_uvs = if has_uvs { sm.uvs.clone() } else { vec![[0.0, 0.0]; n_verts] };
				let mut wrote_normal = false;
				let mut wrote_color = false;
				let mut wrote_uv = false;
				for i in 0..n_verts {
					let pos = sm.positions[i];
					let norm = if has_normals { sm.normals[i] } else { [0.0, 1.0, 0.0] };
					let uv = if has_uvs { sm.uvs[i] } else { [0.0, 0.0] };
					let col = if has_colors { sm.colors[i] } else { [1.0, 1.0, 1.0] };
					let mut call_args = vec![
						crate::eval::EvaluatedArg {
							name: None,
							value: Spanned::new(make_vec3(pos), span),
							span,
						},
						crate::eval::EvaluatedArg {
							name: None,
							value: Spanned::new(make_vec3(norm), span),
							span,
						},
						crate::eval::EvaluatedArg {
							name: None,
							value: Spanned::new(
								Value::Record(Rc::new(vec![
									("u", Value::Float(uv[0])),
									("v", Value::Float(uv[1])),
								])),
								span,
							),
							span,
						},
						crate::eval::EvaluatedArg {
							name: None,
							value: Spanned::new(make_rgb(col), span),
							span,
						},
					];
					if field_arity >= 5 {
						call_args.push(crate::eval::EvaluatedArg {
							name: None,
							value: Spanned::new(Value::Float(border_dists[i]), span),
							span,
						});
					}
					let res = evaluator.invoke_callable(
						Spanned::new(field_fn.clone(), span),
						&call_args,
						span,
					)?;
					let mut next_pos = pos;
					if let Value::Record(ref fields) = res {
						let is_pos_override = fields.iter().any(|(k, _)| matches!(*k, "position" | "normal" | "color" | "uv"));
						if is_pos_override {
							for (k, v) in fields.iter() {
								match *k {
									"position" => {
										let vec3(p) = vec3::from_value(v, span)?;
										next_pos = p;
									},
									"normal" => {
										let vec3(n) = vec3::from_value(v, span)?;
										let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
										new_normals[i] = if l > 1e-8 { [n[0] / l, n[1] / l, n[2] / l] } else { n };
										wrote_normal = true;
									},
									"color" => {
										let rgb3(c) = rgb3::from_value(v, span)?;
										new_colors[i] = c;
										wrote_color = true;
									},
									"uv" => {
										if let Value::Record(uf) = v {
											let mut u = new_uvs[i][0];
											let mut vv = new_uvs[i][1];
											for (uk, uv_val) in uf.iter() {
												match (*uk, uv_val) {
													("u", Value::Float(f)) => u = *f,
													("u", Value::Integer(x)) => u = *x as f32,
													("v", Value::Float(f)) => vv = *f,
													("v", Value::Integer(x)) => vv = *x as f32,
													_ => {},
												}
											}
											new_uvs[i] = [u, vv];
											wrote_uv = true;
										}
									},
									_ => {},
								}
							}
						} else {
							let vec3(p) = vec3::from_value(&res, span)?;
							next_pos = p;
						}
					} else {
						return Err(TypeError::Mismatch {
							expected: Spanned::new(Type::anonymous(TypeKind::Any), span),
							actual: Spanned::new(res.type_of(), span),
						});
					}
					new_positions.push(next_pos);
				}
				sm.positions = new_positions;
				if has_normals || wrote_normal {
					sm.normals = new_normals;
				}
				if has_colors || wrote_color {
					sm.colors = new_colors;
				}
				if has_uvs || wrote_uv {
					sm.uvs = new_uvs;
				}
				sm.tangents.clear();
			}
			if recompute {
				out.recompute_smooth_normals();
			}
			Ok(Value::Surface(Rc::new(out)))
		},
	);

	/// Recomputes vertex normals per submesh, splitting vertices across edges whose dihedral
	/// angle exceeds `angle` degrees (`0.0` produces fully flat-faceted shading).
	register(
		env,
		"crease_normals",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("angle"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.0))),
			},
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let angle = args.get_or::<f32>("angle", 0.0)?;
			Ok(Value::Surface(Rc::new(surface.crease_normals(angle))))
		},
	);


	/// Assigns non-overlapping 3x2 dominant-normal box-projected UVs per submesh,
	/// splitting only UV seam vertices while preserving smooth welded normals and all
	/// other vertex attributes. Use right before `bake(..., target: "texture")` on meshes
	/// without UVs (such as `quad_mesh` or SDF surfaces).
	register(
		env,
		"unwrap_box_uvs",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("gutter"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.02))),
			},
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let gutter = args.get_or("gutter", 0.02f32)?;
			Ok(Value::Surface(Rc::new(surface.unwrap_box_uvs(gutter))))
		},
	);

}
