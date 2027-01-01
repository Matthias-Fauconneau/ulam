use std::rc::Rc;
use crate::{
	eval::{
		Value, Environment, EvaluatedArg, FromValue,
		TypeError,
		builtins::{register_with_named_args as register, Args},
	},
	ast::{
		Type, TypeKind,
		span::{Spanned, nospan},
		Parameter,
	},
};
#[cfg(feature = "full")]
use super::sdf;
use super::{vec3, rgb3};
use crate::surface::{AlphaMode, Surface};

#[allow(unused_doc_comments)] // `///` lines above `register(...)` are extracted by `docs.rs` for `ulam --builtins`.
pub(super) fn register_material_texture<'t>(env: &mut Environment<'t>) {
	/// Applies PBR material properties (`roughness`, `metallic`, `name`, alpha mode/cutoff, sheen, anisotropy, clearcoat, linear-RGB `emissive`/`emissive_strength`, `normal_scale`, `transmission`, `ior`, `thickness`, `attenuation_color`, `attenuation_distance`, `iridescence`, and `iridescence_ior`) to all submeshes.
	register(
		env,
		"material",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("roughness"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.6))),
			},
			Parameter {
				name: nospan("metallic"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.0))),
			},
			Parameter {
				name: nospan("name"),
				ty: nospan(String::expected_type()),
				default: Some(nospan(crate::ast::Expr::String(String::new()))),
			},
			Parameter {
				name: nospan("alpha_cutoff"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(-1.0))),
			},
			Parameter {
				name: nospan("alpha_mode"),
				ty: nospan(String::expected_type()),
				default: Some(nospan(crate::ast::Expr::String(String::new()))),
			},
			Parameter {
				name: nospan("sheen_color"),
				ty: nospan(rgb3::expected_type()),
				default: Some(nospan(crate::ast::Expr::Record(vec![
					("r", nospan(crate::ast::Expr::Float(-1.0))),
					("g", nospan(crate::ast::Expr::Float(-1.0))),
					("b", nospan(crate::ast::Expr::Float(-1.0))),
				]))),
			},
			Parameter {
				name: nospan("sheen_roughness"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(-1.0))),
			},
			Parameter {
				name: nospan("anisotropy_strength"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(-1.0))),
			},
			Parameter {
				name: nospan("anisotropy_rotation"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.0))),
			},
			Parameter {
				name: nospan("clearcoat"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(-1.0))),
			},
			Parameter {
				name: nospan("clearcoat_roughness"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(-1.0))),
			},
			Parameter {
				name: nospan("emissive"),
				ty: nospan(rgb3::expected_type()),
				default: Some(nospan(crate::ast::Expr::Record(vec![
					("r", nospan(crate::ast::Expr::Float(-1.0))),
					("g", nospan(crate::ast::Expr::Float(-1.0))),
					("b", nospan(crate::ast::Expr::Float(-1.0))),
				]))),
			},
			Parameter {
				name: nospan("emissive_strength"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(-1.0))),
			},
			Parameter {
				name: nospan("normal_scale"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(-1.0))),
			},
			Parameter {
				name: nospan("transmission"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(-1.0))),
			},
			Parameter {
				name: nospan("ior"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(-1.0))),
			},
			Parameter {
				name: nospan("thickness"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(-1.0))),
			},
			Parameter {
				name: nospan("attenuation_color"),
				ty: nospan(rgb3::expected_type()),
				default: Some(nospan(crate::ast::Expr::Record(vec![
					("r", nospan(crate::ast::Expr::Float(-1.0))),
					("g", nospan(crate::ast::Expr::Float(-1.0))),
					("b", nospan(crate::ast::Expr::Float(-1.0))),
				]))),
			},
			Parameter {
				name: nospan("attenuation_distance"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(-1.0))),
			},
			Parameter {
				name: nospan("iridescence"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(-1.0))),
			},
			Parameter {
				name: nospan("iridescence_ior"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(-1.0))),
			},
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let roughness = args.get_or::<f32>("roughness", 0.6)?;
			let metallic = args.get_or::<f32>("metallic", 0.0)?;
			let raw_name = args.get_or::<String>("name", String::new())?;
			let name = (!raw_name.is_empty()).then_some(raw_name);
			let raw_cutoff = args.get_or::<f32>("alpha_cutoff", -1.0)?;
			let alpha_cutoff = (raw_cutoff >= 0.0).then_some(raw_cutoff);
			let raw_mode = args.get_or::<String>("alpha_mode", String::new())?;
			let alpha_mode = if raw_mode.is_empty() {
				None
			} else {
				match raw_mode.to_ascii_lowercase().as_str() {
					"opaque" => Some(AlphaMode::Opaque),
					"mask" => Some(AlphaMode::Mask),
					"blend" => Some(AlphaMode::Blend),
					_ => {
						return Err(TypeError::Mismatch {
							expected: Spanned::new(
								Type {
									kind: TypeKind::String,
									alias: Some("alpha_mode (\"opaque\" | \"mask\" | \"blend\")"),
								},
								args.call_span,
							),
							actual: Spanned::new(Type::anonymous(TypeKind::String), args.call_span),
						});
					},
				}
			};
			let sheen_color = args.named::<rgb3>("sheen_color")?.map(|rgb3(c)| c);
			let sheen_roughness = args.named::<f32>("sheen_roughness")?;
			let anisotropy_strength = args.named::<f32>("anisotropy_strength")?;
			let anisotropy_rotation = args.named::<f32>("anisotropy_rotation")?;
			let clearcoat = args.named::<f32>("clearcoat")?;
			let clearcoat_roughness = args.named::<f32>("clearcoat_roughness")?;
			let emissive = args.named::<rgb3>("emissive")?.map(|rgb3(c)| c);
			let emissive_strength = args.named::<f32>("emissive_strength")?;
			let normal_scale = args.named::<f32>("normal_scale")?;
			let transmission = args.named::<f32>("transmission")?;
			let ior = args.named::<f32>("ior")?;
			let thickness = args.named::<f32>("thickness")?;
			let attenuation_color = args.named::<rgb3>("attenuation_color")?.map(|rgb3(c)| c);
			let attenuation_distance = args.named::<f32>("attenuation_distance")?;
			let iridescence = args.named::<f32>("iridescence")?;
			let iridescence_ior = args.named::<f32>("iridescence_ior")?;
			Ok(Value::Surface(Rc::new(surface.with_material_ext(
				roughness,
				metallic,
				name,
				alpha_cutoff,
				alpha_mode,
				sheen_color,
				sheen_roughness,
				anisotropy_strength,
				anisotropy_rotation,
				clearcoat,
				clearcoat_roughness,
				emissive,
				emissive_strength,
				normal_scale,
				transmission,
				ior,
				thickness,
				attenuation_color,
				attenuation_distance,
				iridescence,
				iridescence_ior,
			))))
		},
	);


	register(
		env,
		"texture",
		vec![
			Parameter {
				name: nospan("width"),
				ty: nospan(usize::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(128))),
			},
			Parameter {
				name: nospan("height"),
				ty: nospan(usize::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(128))),
			},
			Parameter {
				name: nospan("eval"),
				ty: nospan(Type {
					kind: TypeKind::Function {
						parameter_types: vec![nospan(f32::expected_type()), nospan(f32::expected_type())],
						return_type: Box::new(nospan(Type::anonymous(TypeKind::Any))),
					},
					alias: None,
				}),
				default: None,
			},
		],
		Rc::<crate::surface::TextureData>::expected_type(),
		|evaluator, args: &mut Args| {
			let width = args.get_or::<usize>("width", 128)?.max(1) as u32;
			let height = args.get_or::<usize>("height", 128)?.max(1) as u32;
			let eval_fn = args.get::<Value>("eval")?;
			let total = (width as usize) * (height as usize);
			let mut rgb = vec![255u8; total * 3];
			let mut alpha_buf = vec![255u8; total];
			let mut normal_buf = vec![128u8; total * 3];
			let mut mr_buf = vec![0u8; total * 3];
			let mut emissive_buf = vec![0u8; total * 3];
			let mut has_color = false;
			let mut has_alpha = false;
			let mut has_normal = false;
			let mut has_mr = false;
			let mut has_emissive = false;

			let to_srgb_u8 = |c: f32| -> u8 {
				let c = c.clamp(0.0, 1.0);
				let s = if c <= 0.003_130_8 {
					c * 12.92
				} else {
					1.055 * c.powf(1.0 / 2.4) - 0.055
				};
				(s * 255.0).round().clamp(0.0, 255.0) as u8
			};

			for y in 0..height {
				let v = (y as f32 + 0.5) / height as f32;
				for x in 0..width {
					let u = (x as f32 + 0.5) / width as f32;
					let res = evaluator.invoke_callable(
						Spanned::new(eval_fn.clone(), args.call_span),
						&[
							crate::eval::EvaluatedArg {
								name: Some(Spanned::new("u", args.call_span)),
								value: Spanned::new(Value::Float(u), args.call_span),
								span: args.call_span,
							},
							crate::eval::EvaluatedArg {
								name: Some(Spanned::new("v", args.call_span)),
								value: Spanned::new(Value::Float(v), args.call_span),
								span: args.call_span,
							},
						],
						args.call_span,
					)?;
					let idx = (y as usize) * (width as usize) + (x as usize);
					let fields = match &res {
						Value::Record(f) => f.as_slice(),
						other => {
							return Err(TypeError::Mismatch {
								expected: Spanned::new(
									Type::anonymous(TypeKind::Record(vec![])),
									args.call_span,
								),
								actual: Spanned::new(other.type_of(), args.call_span),
							});
						},
					};
					if let Some(col_val) = crate::eval::args::get(fields, "color") {
						let rgb3(c) = rgb3::from_value(col_val, args.call_span)?;
						rgb[idx * 3] = to_srgb_u8(c[0]);
						rgb[idx * 3 + 1] = to_srgb_u8(c[1]);
						rgb[idx * 3 + 2] = to_srgb_u8(c[2]);
						has_color = true;
					}
					if let Some(a_val) = crate::eval::args::get(fields, "alpha") {
						let a = f32::from_value(a_val, args.call_span)?.clamp(0.0, 1.0);
						alpha_buf[idx] = (a * 255.0).round().clamp(0.0, 255.0) as u8;
						has_alpha = true;
					}
					if let Some(n_val) = crate::eval::args::get(fields, "normal") {
						let vec3(n) = vec3::from_value(n_val, args.call_span)?;
						let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
						let unit = if len > 1e-8 {
							[n[0] / len, n[1] / len, n[2] / len]
						} else {
							[0.0, 0.0, 1.0]
						};
						normal_buf[idx * 3] = ((unit[0] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
						normal_buf[idx * 3 + 1] = ((unit[1] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
						normal_buf[idx * 3 + 2] = ((unit[2] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
						has_normal = true;
					}
					if let Some(r_val) = crate::eval::args::get(fields, "roughness") {
						let r = f32::from_value(r_val, args.call_span)?.clamp(0.0, 1.0);
						mr_buf[idx * 3 + 1] = (r * 255.0).round() as u8;
						has_mr = true;
					}
					if let Some(m_val) = crate::eval::args::get(fields, "metallic") {
						let m = f32::from_value(m_val, args.call_span)?.clamp(0.0, 1.0);
						mr_buf[idx * 3 + 2] = (m * 255.0).round() as u8;
						has_mr = true;
					}
					if let Some(em_val) = crate::eval::args::get(fields, "emissive") {
						let rgb3(c) = rgb3::from_value(em_val, args.call_span)?;
						emissive_buf[idx * 3] = to_srgb_u8(c[0]);
						emissive_buf[idx * 3 + 1] = to_srgb_u8(c[1]);
						emissive_buf[idx * 3 + 2] = to_srgb_u8(c[2]);
						has_emissive = true;
					}
				}
			}

			Ok(Value::Texture(Rc::new(crate::surface::TextureData {
				width,
				height,
				rgb: has_color.then_some(rgb),
				alpha: has_alpha.then_some(alpha_buf),
				normal_rgb: has_normal.then_some(normal_buf),
				metallic_roughness_rgb: has_mr.then_some(mr_buf),
				biome_mask: None,
				occlusion: None,
				emissive_rgb: has_emissive.then_some(emissive_buf),
			})))
		},
	);

	register(
		env,
		"with_texture",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("texture"),
				ty: nospan(Rc::<crate::surface::TextureData>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("mode"),
				ty: nospan(String::expected_type()),
				default: Some(nospan(crate::ast::Expr::String("merge".to_string()))),
			},
			Parameter {
				name: nospan("channels"),
				ty: nospan(Vec::<String>::expected_type()),
				default: Some(nospan(crate::ast::Expr::List(Vec::new()))),
			},
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let texture = args.get::<Rc<crate::surface::TextureData>>("texture")?;
			let mode_str = args.get_or::<String>("mode", "merge".to_string())?;
			let mode = match mode_str.as_str() {
				"merge" => crate::surface::TextureMergeMode::Merge,
				"keep" => crate::surface::TextureMergeMode::Keep,
				"replace" => crate::surface::TextureMergeMode::Replace,
				_ => {
					return Err(TypeError::Mismatch {
						expected: Spanned::new(
							Type {
								kind: TypeKind::String,
								alias: Some("texture merge mode (\"merge\" | \"keep\" | \"replace\")"),
							},
							args.call_span,
						),
						actual: Spanned::new(Type::anonymous(TypeKind::String), args.call_span),
					});
				},
			};
			let channels = args.get_or::<Vec<String>>("channels", Vec::new())?;
			for ch in &channels {
				if !matches!(
					ch.as_str(),
					"color" | "alpha" | "normal" | "metallic_roughness" | "biome_mask" | "occlusion" | "emissive"
				) {
					return Err(TypeError::Mismatch {
						expected: Spanned::new(
							Type {
								kind: TypeKind::String,
								alias: Some("channel (\"color\" | \"alpha\" | \"normal\" | \"metallic_roughness\" | \"biome_mask\" | \"occlusion\" | \"emissive\")"),
							},
							args.call_span,
						),
						actual: Spanned::new(Type::anonymous(TypeKind::String), args.call_span),
					});
				}
			}
			Ok(Value::Surface(Rc::new(surface.with_texture_options(texture, mode, &channels))))
		},
	);


	/// Bakes ambient occlusion, curvature, and optional procedural `shade(pos, norm[, uv[, color[, zone[, border_distance[, texel_world_size]]]]])`
	/// into vertex attributes (`target: "vertex"`) or PBR textures (`target: "texture"`).
	/// Returns `color`, `roughness`, `metallic`, `normal`, and `emissive` channels when present.
	/// When `shade` accepts a 7th parameter, `texel_world_size` is the approximate world-space width
	/// of one texel on the current triangle for derivative-aware anti-aliasing of fine procedural edges.
	/// Set `samples` (e.g. `4` for 2x2 stratified supersampling) to anti-alias procedural texture shading.
	register(
		env,
		"bake",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("against"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(
					Rc::<Surface>::expected_type(),
				))))),
				default: Some(nospan(crate::ast::Expr::List(vec![]))),
			},
			Parameter {
				name: nospan("self_occlude"),
				ty: nospan(bool::expected_type()),
				default: Some(nospan(crate::ast::Expr::Bool(true))),
			},
			Parameter {
				name: nospan("rays"),
				ty: nospan(usize::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(16))),
			},
			Parameter {
				name: nospan("radius"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.25))),
			},
			Parameter {
				name: nospan("strength"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(1.0))),
			},
			Parameter {
				name: nospan("bias"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.002))),
			},
			Parameter {
				name: nospan("target"),
				ty: nospan(String::expected_type()),
				default: Some(nospan(crate::ast::Expr::String("vertex".to_string()))),
			},
			Parameter {
				name: nospan("shade"),
				ty: nospan(Type::anonymous(TypeKind::Any)),
				default: Some(nospan(crate::ast::Expr::Bool(false))),
			},
			Parameter {
				name: nospan("resolution"),
				ty: nospan(usize::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(0))),
			},
			Parameter {
				name: nospan("curvature"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.0))),
			},
			Parameter {
				name: nospan("samples"),
				ty: nospan(usize::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(1))),
			},
		],
		Rc::<Surface>::expected_type(),
		|evaluator, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let against_surfaces = args.get_or::<Vec<Rc<Surface>>>("against", Vec::new())?;
			let self_occlude = args.get_or::<bool>("self_occlude", true)?;
			let rays = args.get_or::<usize>("rays", 16)?;
			let radius = args.get_or::<f32>("radius", 0.25)?;
			let strength = args.get_or::<f32>("strength", 1.0)?;
			let bias = args.get_or::<f32>("bias", 0.002)?;
			let target_str = args.get_or::<String>("target", "vertex".to_string())?;
			let shade_value = args
				.named::<Value>("shade")?
				.filter(|val| !matches!(val, Value::Bool(false)));
			let resolution = args.get_or::<usize>("resolution", 0)?;
			let curvature = args.get_or::<f32>("curvature", 0.0)?;
			let shade_samples = args.get_or::<usize>("samples", 1)?;
			let span = args.call_span;

			let target = match target_str.as_str() {
				"vertex" => crate::surface::AoTarget::Vertex,
				"texture" => crate::surface::AoTarget::Texture,
				_ => {
					return Err(TypeError::Mismatch {
						expected: Spanned::new(
							Type {
								kind: TypeKind::String,
								alias: Some("bake target (\"vertex\" | \"texture\")"),
							},
							span,
						),
						actual: Spanned::new(Type::anonymous(TypeKind::String), span),
					});
				},
			};

			let make_vec3 = |v: [f32; 3]| {
				Value::Record(Rc::new(vec![
					("x", Value::Float(v[0])),
					("y", Value::Float(v[1])),
					("z", Value::Float(v[2])),
				]))
			};

			struct BakeShadeJit {
				closure: crate::eval::jit::CompiledClosure,
				max_slots: usize,
				px_slot: usize,
				py_slot: usize,
				pz_slot: usize,
				nx_slot: usize,
				ny_slot: usize,
				nz_slot: usize,
				uv_slots: Option<[usize; 2]>,
				vcol_slots: Option<[usize; 3]>,
				zone_slot: Option<usize>,
				zone_ids: std::collections::HashMap<String, i64>,
				empty_zone_id: i64,
				border_dist_slot: Option<usize>,
				texel_world_size_slot: Option<usize>,
				color_slots: Option<[usize; 3]>,
				roughness_slot: Option<usize>,
				metallic_slot: Option<usize>,
				normal_slots: Option<[usize; 3]>,
				emissive_slots: Option<[usize; 3]>,
			}

			let shade_arity = match shade_value.as_ref() {
				Some(Value::Function { parameters, .. }) => parameters.len(),
				Some(Value::Builtin(b)) => b.parameters.len(),
				_ => 0,
			};
			let mut bake_jit: Option<BakeShadeJit> = None;
			if let Some(shade_fn) = shade_value.as_ref() {
				if (2..=7).contains(&shade_arity) && !crate::eval::jit::disabled() {
					let compiled_opt = if shade_arity == 2 {
						crate::eval::jit::check_closure_undefined_vars(shade_fn)?;
						Some(crate::eval::jit::compile_closure_checked(shade_fn).map_err(|reason| {
							TypeError::JitCompileError {
								context: "bake(shade)",
								reason,
								span,
							}
						})?)
					} else {
						crate::eval::jit::compile_closure_checked(shade_fn).ok()
					};
					if let Some(closure) = compiled_opt {
						let out_slots = closure.float_output_slots().unwrap_or(0);
						let in_slots = closure.input_slots();
						let max_slots = out_slots.max(in_slots);
						let px_slot = closure.record_float_field_slot(0, "x");
						let py_slot = closure.record_float_field_slot(0, "y");
						let pz_slot = closure.record_float_field_slot(0, "z");
						let nx_slot = closure.record_float_field_slot(1, "x");
						let ny_slot = closure.record_float_field_slot(1, "y");
						let nz_slot = closure.record_float_field_slot(1, "z");
						let uv_slots = if shade_arity >= 3 {
							match (
								closure.record_float_field_slot(2, "u"),
								closure.record_float_field_slot(2, "v"),
							) {
								(Some(u), Some(v)) => Some([u, v]),
								_ => None,
							}
						} else {
							None
						};
						let vcol_slots = if shade_arity >= 4 {
							match (
								closure.record_float_field_slot(3, "r"),
								closure.record_float_field_slot(3, "g"),
								closure.record_float_field_slot(3, "b"),
							) {
								(Some(r), Some(g), Some(b)) => Some([r, g, b]),
								_ => None,
							}
						} else {
							None
						};
						let zone_slot = if shade_arity >= 5 {
							closure.param_string_slot_at(4)
						} else {
							None
						};
						let border_dist_slot = if shade_arity >= 6 {
							closure.param_float_slot_at(5)
						} else {
							None
						};
						let texel_world_size_slot = if shade_arity >= 7 {
							closure.param_float_slot_at(6)
						} else {
							None
						};
						let optional_ok = (shade_arity < 3 || uv_slots.is_some())
							&& (shade_arity < 4 || vcol_slots.is_some())
							&& (shade_arity < 5 || zone_slot.is_some())
							&& (shade_arity < 6 || border_dist_slot.is_some())
							&& (shade_arity < 7 || texel_world_size_slot.is_some());
						if optional_ok && max_slots <= 64 {
							if let (Some(px), Some(py), Some(pz), Some(nx), Some(ny), Some(nz)) =
								(px_slot, py_slot, pz_slot, nx_slot, ny_slot, nz_slot)
							{
								let color_slots = match (
									closure.ret_record_float_slot("color", Some("r")),
									closure.ret_record_float_slot("color", Some("g")),
									closure.ret_record_float_slot("color", Some("b")),
								) {
									(Some(r), Some(g), Some(b)) => Some([r, g, b]),
									_ => match (
										closure.ret_record_float_slot("r", None),
										closure.ret_record_float_slot("g", None),
										closure.ret_record_float_slot("b", None),
									) {
										(Some(r), Some(g), Some(b)) => Some([r, g, b]),
										_ => None,
									},
								};
								let roughness_slot = closure.ret_record_float_slot("roughness", None);
								let metallic_slot = closure.ret_record_float_slot("metallic", None);
								let normal_slots = match (
									closure.ret_record_float_slot("normal", Some("x")),
									closure.ret_record_float_slot("normal", Some("y")),
									closure.ret_record_float_slot("normal", Some("z")),
								) {
									(Some(x), Some(y), Some(z)) => Some([x, y, z]),
									_ => None,
								};
								let emissive_slots = match (
									closure.ret_record_float_slot("emissive", Some("r")),
									closure.ret_record_float_slot("emissive", Some("g")),
									closure.ret_record_float_slot("emissive", Some("b")),
								) {
									(Some(r), Some(g), Some(b)) => Some([r, g, b]),
									_ => None,
								};
								let mut zone_ids = std::collections::HashMap::new();
								let empty_zone_id = if zone_slot.is_some() {
									let empty_id = crate::eval::jit::intern_string("");
									for sm in &surface.submeshes {
										for zr in &sm.zones {
											if !zr.name.is_empty() && !zone_ids.contains_key(zr.name.as_str()) {
												zone_ids.insert(zr.name.clone(), crate::eval::jit::intern_string(&zr.name));
											}
										}
									}
									empty_id
								} else {
									0
								};
								bake_jit = Some(BakeShadeJit {
									closure,
									max_slots,
									px_slot: px,
									py_slot: py,
									pz_slot: pz,
									nx_slot: nx,
									ny_slot: ny,
									nz_slot: nz,
									uv_slots,
									vcol_slots,
									zone_slot,
									zone_ids,
									empty_zone_id,
									border_dist_slot,
									texel_world_size_slot,
									color_slots,
									roughness_slot,
									metallic_slot,
									normal_slots,
									emissive_slots,
								});
							}
						}
					}
				}
			}

			let invoke_jit = |pos: [f32; 3], norm: [f32; 3], uv: [f32; 2], vcol: [f32; 3], zone: &str, border_distance: f32, texel_world_size: f32| -> std::result::Result<crate::surface::ShadeSample, String> {
				let jit = bake_jit.as_ref().expect("bake_jit checked");
				let mut slots = [0u64; 64];
				slots[jit.px_slot] = pos[0].to_bits() as u64;
				slots[jit.py_slot] = pos[1].to_bits() as u64;
				slots[jit.pz_slot] = pos[2].to_bits() as u64;
				slots[jit.nx_slot] = norm[0].to_bits() as u64;
				slots[jit.ny_slot] = norm[1].to_bits() as u64;
				slots[jit.nz_slot] = norm[2].to_bits() as u64;
				if let Some([ui, vi]) = jit.uv_slots {
					slots[ui] = uv[0].to_bits() as u64;
					slots[vi] = uv[1].to_bits() as u64;
				}
				if let Some([ri, gi, bi]) = jit.vcol_slots {
					slots[ri] = vcol[0].to_bits() as u64;
					slots[gi] = vcol[1].to_bits() as u64;
					slots[bi] = vcol[2].to_bits() as u64;
				}
				if let Some(zi) = jit.zone_slot {
					let id = if zone.is_empty() {
						jit.empty_zone_id
					} else {
						jit.zone_ids.get(zone).copied().unwrap_or_else(|| crate::eval::jit::intern_string(zone))
					};
					slots[zi] = id as u64;
				}
				if let Some(bdi) = jit.border_dist_slot {
					slots[bdi] = border_distance.to_bits() as u64;
				}
				if let Some(twi) = jit.texel_world_size_slot {
					slots[twi] = texel_world_size.to_bits() as u64;
				}
				jit.closure.call_raw(&mut slots[..jit.max_slots]);
				let mut sample = crate::surface::ShadeSample::default();
				if let Some([ri, gi, bi]) = jit.color_slots {
					sample.color = Some([
						f32::from_bits(slots[ri] as u32),
						f32::from_bits(slots[gi] as u32),
						f32::from_bits(slots[bi] as u32),
					]);
				}
				if let Some(ri) = jit.roughness_slot {
					sample.roughness = Some(f32::from_bits(slots[ri] as u32).clamp(0.0, 1.0));
				}
				if let Some(mi) = jit.metallic_slot {
					sample.metallic = Some(f32::from_bits(slots[mi] as u32).clamp(0.0, 1.0));
				}
				if let Some([xi, yi, zi]) = jit.normal_slots {
					sample.normal = Some([
						f32::from_bits(slots[xi] as u32),
						f32::from_bits(slots[yi] as u32),
						f32::from_bits(slots[zi] as u32),
					]);
				}
				if let Some([ri, gi, bi]) = jit.emissive_slots {
					sample.emissive = Some([
						f32::from_bits(slots[ri] as u32),
						f32::from_bits(slots[gi] as u32),
						f32::from_bits(slots[bi] as u32),
					]);
				}
				Ok(sample)
			};

			let mut shade_error: Option<TypeError<'t>> = None;
			let mut invoke_shade = |pos: [f32; 3], norm: [f32; 3], uv: [f32; 2], vcol: [f32; 3], zone: &str, border_distance: f32, texel_world_size: f32| -> std::result::Result<crate::surface::ShadeSample, String> {
				let shade_fn = shade_value.as_ref().expect("shade checked");
				let mut call_args = vec![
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
				];
				if shade_arity >= 3 {
					call_args.push(EvaluatedArg {
						name: None,
						value: Spanned::new(
							Value::Record(Rc::new(vec![
								("u", Value::Float(uv[0])),
								("v", Value::Float(uv[1])),
							])),
							span,
						),
						span,
					});
				}
				if shade_arity >= 4 {
					call_args.push(EvaluatedArg {
						name: None,
						value: Spanned::new(
							Value::Record(Rc::new(vec![
								("r", Value::Float(vcol[0])),
								("g", Value::Float(vcol[1])),
								("b", Value::Float(vcol[2])),
							])),
							span,
						),
						span,
					});
				}
				if shade_arity >= 5 {
					call_args.push(EvaluatedArg {
						name: None,
						value: Spanned::new(Value::String(zone.to_string()), span),
						span,
					});
				}
				if shade_arity >= 6 {
					call_args.push(EvaluatedArg {
						name: None,
						value: Spanned::new(Value::Float(border_distance), span),
						span,
					});
				}
				if shade_arity >= 7 {
					call_args.push(EvaluatedArg {
						name: None,
						value: Spanned::new(Value::Float(texel_world_size), span),
						span,
					});
				}
				let result = match evaluator.invoke_callable(
					Spanned::new(shade_fn.clone(), span),
					&call_args,
					span,
				) {
					Ok(val) => val,
					Err(err) => {
						shade_error = Some(err);
						return Err("shade evaluation failed".to_string());
					},
				};
				let mut sample = crate::surface::ShadeSample::default();
				match &result {
					Value::Record(fields) => {
						if let Some((_, col_val)) = fields.iter().find(|(k, _)| *k == "color") {
							match rgb3::from_value(col_val, span) {
								Ok(rgb3(c)) => sample.color = Some(c),
								Err(err) => {
									shade_error = Some(err);
									return Err("invalid shade color".to_string());
								},
							}
						} else if fields.iter().any(|(k, _)| *k == "r")
							&& fields.iter().any(|(k, _)| *k == "g")
							&& fields.iter().any(|(k, _)| *k == "b")
						{
							match rgb3::from_value(&result, span) {
								Ok(rgb3(c)) => sample.color = Some(c),
								Err(err) => {
									shade_error = Some(err);
									return Err("invalid shade color".to_string());
								},
							}
						}
						if let Some((_, r_val)) = fields.iter().find(|(k, _)| *k == "roughness") {
							match f32::from_value(r_val, span) {
								Ok(r) => sample.roughness = Some(r.clamp(0.0, 1.0)),
								Err(err) => {
									shade_error = Some(err);
									return Err("invalid shade roughness".to_string());
								},
							}
						}
						if let Some((_, m_val)) = fields.iter().find(|(k, _)| *k == "metallic") {
							match f32::from_value(m_val, span) {
								Ok(m) => sample.metallic = Some(m.clamp(0.0, 1.0)),
								Err(err) => {
									shade_error = Some(err);
									return Err("invalid shade metallic".to_string());
								},
							}
						}
						if let Some((_, n_val)) = fields.iter().find(|(k, _)| *k == "normal") {
							match vec3::from_value(n_val, span) {
								Ok(vec3(n)) => sample.normal = Some(n),
								Err(err) => {
									shade_error = Some(err);
									return Err("invalid shade normal".to_string());
								},
							}
						}
						if let Some((_, em_val)) = fields.iter().find(|(k, _)| *k == "emissive") {
							match rgb3::from_value(em_val, span) {
								Ok(rgb3(e)) => sample.emissive = Some(e),
								Err(err) => {
									shade_error = Some(err);
									return Err("invalid shade emissive".to_string());
								},
							}
						}
						// Extra fields (e.g. tangent, joints, weights, joint, part, position) are ignored.
					},
					other => {
						shade_error = Some(TypeError::Mismatch {
							expected: Spanned::new(
								Type::anonymous(TypeKind::Record(vec![])),
								span,
							),
							actual: Spanned::new(other.type_of(), span),
						});
						return Err("shade must return a record".to_string());
					},
				}
				Ok(sample)
			};

			let against_refs: Vec<&Surface> = against_surfaces.iter().map(|s| s.as_ref()).collect();
			let shade_arg: Option<crate::surface::BakeShade<'_>> = if bake_jit.is_some() {
				Some(crate::surface::BakeShade::Parallel(&invoke_jit))
			} else if shade_value.is_some() {
				Some(crate::surface::BakeShade::Sequential(&mut invoke_shade))
			} else {
				None
			};
			// Skip expensive per-texel border-edge distance queries when the 6th parameter
			// is explicitly ignored (prefixed with `_`, e.g. to read the 7th `texel_world_size` arg).
			let want_border_distance = match shade_value.as_ref() {
				Some(Value::Function { parameters, .. }) => {
					parameters.get(5).is_some_and(|p| !p.name.inner.starts_with('_'))
				},
				Some(Value::Builtin(b)) => {
					b.parameters.get(5).is_some_and(|p| !p.name.inner.starts_with('_'))
				},
				_ => false,
			};
			let baked = surface
				.bake(
					&against_refs,
					self_occlude,
					rays,
					radius,
					strength,
					bias,
					target,
					resolution,
					curvature,
					shade_samples,
					shade_arg,
					want_border_distance,
				)
				.map_err(|_| {
					if let Some(err) = shade_error.take() {
						err
					} else {
						TypeError::Mismatch {
							expected: Spanned::new(
								Type {
									kind: TypeKind::Surface,
									alias: Some("UV-mapped Surface (required for target=\"texture\")"),
								},
								span,
							),
							actual: Spanned::new(Rc::<Surface>::expected_type(), span),
						}
					}
				})?;
			Ok(Value::Surface(Rc::new(baked)))
		},
	);


	/// Computes chart UVs for each submesh via `uvunwrap` or box projection.
	/// For `mode: "uvunwrap"`, `packing` selects `"shape"` (concavity-nesting, default) or `"fast"` (row-folding, much faster for many charts).
	#[cfg(feature = "full")]
	register(
		env,
		"unwrap",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("mode"),
				ty: nospan(String::expected_type()),
				default: Some(nospan(crate::ast::Expr::String("uvunwrap".to_string()))),
			},
			Parameter {
				name: nospan("seam"),
				ty: nospan(Type {
					kind: TypeKind::Function {
						parameter_types: vec![nospan(vec3::expected_type()), nospan(vec3::expected_type())],
						return_type: Box::new(nospan(bool::expected_type())),
					},
					alias: None,
				}),
				default: Some(nospan(crate::ast::Expr::Bool(false))),
			},
			Parameter {
				name: nospan("packing"),
				ty: nospan(String::expected_type()),
				default: Some(nospan(crate::ast::Expr::String("shape".to_string()))),
			},
		],
		Rc::<Surface>::expected_type(),
		|evaluator, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let mode = args.get_or::<String>("mode", "uvunwrap".to_string())?;
			let packing_name = args.get_or::<String>("packing", "shape".to_string())?;
			let seam_value = args
				.named::<Value>("seam")?
				.filter(|val| !matches!(val, Value::Bool(false)));
			let span = args.call_span;
			if mode != "uvunwrap" && mode != "box" {
				return Err(TypeError::Mismatch {
					expected: Spanned::new(
						Type {
							kind: TypeKind::String,
							alias: Some("unwrap mode (\"uvunwrap\" | \"box\")"),
						},
						span,
					),
					actual: Spanned::new(Type::anonymous(TypeKind::String), span),
				});
			}
			let packing = match packing_name.as_str() {
				"shape" => uvunwrap::Packing::Shape,
				"fast" => uvunwrap::Packing::Fast,
				_ => {
					return Err(TypeError::Mismatch {
						expected: Spanned::new(
							Type {
								kind: TypeKind::String,
								alias: Some("unwrap packing (\"shape\" | \"fast\")"),
							},
							span,
						),
						actual: Spanned::new(Type::anonymous(TypeKind::String), span),
					});
				}
			};
			let make_vec3 = |v: [f32; 3]| {
				Value::Record(Rc::new(vec![
					("x", Value::Float(v[0])),
					("y", Value::Float(v[1])),
					("z", Value::Float(v[2])),
				]))
			};
			let mut out_submeshes = Vec::with_capacity(surface.submeshes.len());
			for sm in &surface.submeshes {
				let mut positions = sm.positions.clone();
				let mut normals = sm.normals.clone();
				let mut tangents = sm.tangents.clone();
				let mut colors = sm.colors.clone();
				let mut vert_joints = sm.joints.clone();
				let mut vert_weights = sm.weights.clone();
				let mut part_names: Vec<String> = if !sm.zones.is_empty() {
					let mut names = vec![String::new(); positions.len()];
					for zr in &sm.zones {
						for &[start, end] in &zr.ranges {
							let s = start.min(sm.indices.len());
							let e = end.min(sm.indices.len());
							for tri in &sm.indices[s..e] {
								for &vi in tri {
									let idx = vi as usize;
									if idx < names.len() && names[idx].is_empty() {
										names[idx] = zr.name.clone();
									}
								}
							}
						}
					}
					names
				} else {
					Vec::new()
				};
				let mut indices = sm.indices.clone();
				let seam_flags: Option<Vec<[bool; 3]>> = if mode == "uvunwrap" {
					if let Some(ref seam_fn) = seam_value {
						let mut flags = Vec::with_capacity(indices.len());
						for tri in &indices {
							let mut edge_flags = [false; 3];
							for k in 0..3 {
								let a = positions[tri[k] as usize];
								let b = positions[tri[(k + 1) % 3] as usize];
								let val = evaluator.invoke_callable(
									Spanned::new(seam_fn.clone(), span),
									&[
										EvaluatedArg {
											name: None,
											value: Spanned::new(make_vec3(a), span),
											span,
										},
										EvaluatedArg {
											name: None,
											value: Spanned::new(make_vec3(b), span),
											span,
										},
									],
									span,
								)?;
								edge_flags[k] = matches!(val, Value::Bool(true));
							}
							flags.push(edge_flags);
						}
						Some(flags)
					} else {
						None
					}
				} else {
					None
				};
				let uvs = if positions.is_empty() || indices.is_empty() {
					Vec::new()
				} else if mode == "box" {
					sdf::box_uv_unwrap(
						&mut positions,
						&mut normals,
						&mut tangents,
						&mut colors,
						&mut vert_joints,
						&mut vert_weights,
						&mut part_names,
						&mut indices,
					)
				} else {
					sdf::uvunwrap_uv_unwrap(
						&mut positions,
						&mut normals,
						&mut tangents,
						&mut colors,
						&mut vert_joints,
						&mut vert_weights,
						&mut part_names,
						&mut indices,
						seam_flags.as_deref(),
						&[],
						packing,
					)
					.map_err(|_| TypeError::Mismatch {
						expected: Spanned::new(
							Type {
								kind: TypeKind::Surface,
								alias: Some("valid mesh for uvunwrap"),
							},
							span,
						),
						actual: Spanned::new(Type::anonymous(TypeKind::Surface), span),
					})?
				};
				let out_zones = if !sm.zones.is_empty() && part_names.len() == positions.len() && !indices.is_empty() {
					let mut zone_map: std::collections::BTreeMap<String, Vec<[usize; 2]>> =
						std::collections::BTreeMap::new();
					for (ti, tri) in indices.iter().enumerate() {
						let z = tri
							.iter()
							.map(|&vi| part_names[vi as usize].as_str())
							.find(|s| !s.is_empty())
							.unwrap_or("");
						if z.is_empty() {
							continue;
						}
						let ranges = zone_map.entry(z.to_string()).or_default();
						if let Some(last) = ranges.last_mut() {
							if last[1] == ti {
								last[1] = ti + 1;
								continue;
							}
						}
						ranges.push([ti, ti + 1]);
					}
					zone_map
						.into_iter()
						.map(|(name, ranges)| crate::surface::ZoneRange { name, ranges })
						.collect()
				} else {
					sm.zones.clone()
				};
				out_submeshes.push(crate::surface::SubMesh {
					positions,
					normals,
					tangents,
					colors,
					uvs,
					biome_weights: Vec::new(),
					joints: vert_joints,
					weights: vert_weights,
					skin_index: sm.skin_index,
					indices,
					material: sm.material.clone(),
					texture: None,
					sdf_info: None,
					instance_transforms: sm.instance_transforms.clone(),
					instance_colors: sm.instance_colors.clone(),
					instance_normals: sm.instance_normals.clone(),
					instance_joints: sm.instance_joints.clone(),
					instance_weights: sm.instance_weights.clone(),
					zones: out_zones,
				});
			}
			Ok(Value::Surface(Rc::new(Surface {
				submeshes: out_submeshes,
				joints: surface.joints.clone(),
				skins: surface.skins.clone(),
				placements: surface.placements.clone(),
			})))
		},
	);

	/// Writes a channel (`"rgba"`, `"rgb"`, `"color"`, `"alpha"`, `"normal"`, `"roughness"`,
	/// `"metallic"`, or `"occlusion"`) of a procedural `Texture` to a PNG file and returns `path`.
	#[cfg(feature = "full")]
	register(
		env,
		"save_texture",
		vec![
			Parameter {
				name: nospan("texture"),
				ty: nospan(Rc::<crate::surface::TextureData>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("path"),
				ty: nospan(String::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("channel"),
				ty: nospan(String::expected_type()),
				default: Some(nospan(crate::ast::Expr::String("rgba".to_string()))),
			},
		],
		String::expected_type(),
		|_, args: &mut Args| {
			let tex = args.get::<Rc<crate::surface::TextureData>>("texture")?;
			let path = args.get::<String>("path")?;
			let channel = args.get_or::<String>("channel", "rgba".to_string())?;
			let span = args.call_span;

			let make_err = |expected_msg: &'static str| -> TypeError<'t> {
				TypeError::Mismatch {
					expected: Spanned::new(
						Type {
							kind: TypeKind::String,
							alias: Some(expected_msg),
						},
						span,
					),
					actual: Spanned::new(Type::anonymous(TypeKind::String), span),
				}
			};

			let pixel_count = (tex.width as usize) * (tex.height as usize);
			let png_bytes = match channel.as_str() {
				"rgba" => {
					let rgb = tex.rgb.clone().unwrap_or_else(|| vec![255u8; pixel_count * 3]);
					let alpha = tex.alpha.clone().unwrap_or_else(|| vec![255u8; pixel_count]);
					crate::glb::encode_png_rgba_bytes(&rgb, &alpha, tex.width, tex.height)
				},
				"rgb" | "color" => {
					let rgb = tex.rgb.clone().unwrap_or_else(|| vec![255u8; pixel_count * 3]);
					crate::glb::encode_png_rgb_bytes(&rgb, tex.width, tex.height)
				},
				"alpha" => {
					let alpha = tex
						.alpha
						.as_ref()
						.ok_or_else(|| make_err("texture with alpha channel"))?;
					crate::glb::encode_png_l8(alpha, tex.width, tex.height)
				},
				"normal" => {
					let normal = tex
						.normal_rgb
						.as_ref()
						.ok_or_else(|| make_err("texture with normal channel"))?;
					crate::glb::encode_png_rgb_bytes(normal, tex.width, tex.height)
				},
				"roughness" => {
					let mr = tex
						.metallic_roughness_rgb
						.as_ref()
						.ok_or_else(|| make_err("texture with roughness channel"))?;
					let rough: Vec<u8> = mr.chunks_exact(3).map(|c| c[1]).collect();
					crate::glb::encode_png_l8(&rough, tex.width, tex.height)
				},
				"metallic" => {
					let mr = tex
						.metallic_roughness_rgb
						.as_ref()
						.ok_or_else(|| make_err("texture with metallic channel"))?;
					let met: Vec<u8> = mr.chunks_exact(3).map(|c| c[2]).collect();
					crate::glb::encode_png_l8(&met, tex.width, tex.height)
				},
				"occlusion" => {
					let occ = tex
						.occlusion
						.as_ref()
						.ok_or_else(|| make_err("texture with occlusion channel"))?;
					crate::glb::encode_png_l8(occ, tex.width, tex.height)
				},
				_ => {
					return Err(make_err(
						"channel (\"rgba\" | \"rgb\" | \"color\" | \"alpha\" | \"normal\" | \"roughness\" | \"metallic\" | \"occlusion\")",
					));
				},
			}
			.map_err(|_| make_err("valid PNG encoding"))?;

			let out_path = std::path::Path::new(&path);
			if let Some(parent) = out_path.parent()
				&& !parent.as_os_str().is_empty()
			{
				let _ = std::fs::create_dir_all(parent);
			}
			std::fs::write(out_path, png_bytes).map_err(|_| make_err("writable output path"))?;
			Ok(Value::String(path))
		},
	);


	/// Annotates `surface` with an intentional contact/overlap allowance against `partner`
	/// (exported to glTF material `extras.allowed_contacts` for `scripts/glb-audit.rs`).
	/// When `max_depth >= 0.0`, audits allow contact up to that penetration depth and fail if
	/// exceeded; a negative `max_depth` (the default) allows any depth. Optional `reason`
	/// documents why the overlap is intentional.
	register(
		env,
		"allow_contact",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("partner"),
				ty: nospan(Type::anonymous(TypeKind::String)),
				default: None,
			},
			Parameter {
				name: nospan("max_depth"),
				ty: nospan(Type::anonymous(TypeKind::Float)),
				default: Some(nospan(crate::ast::Expr::Float(-1.0))),
			},
			Parameter {
				name: nospan("reason"),
				ty: nospan(Type::anonymous(TypeKind::String)),
				default: Some(nospan(crate::ast::Expr::String(String::new()))),
			},
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let partner = args.get::<String>("partner")?;
			let max_depth_raw = args.get_or::<f32>("max_depth", -1.0)?;
			let max_depth = if max_depth_raw >= 0.0 { Some(max_depth_raw) } else { None };
			let reason_raw = args.get_or::<String>("reason", String::new())?;
			let reason = if reason_raw.is_empty() { None } else { Some(reason_raw) };
			Ok(Value::Surface(Rc::new(surface.with_allowed_contact(partner, max_depth, reason))))
		},
	);


}
