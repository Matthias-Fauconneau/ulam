use std::rc::Rc;
use crate::{
	eval::{
		Value, extract, Environment, EvaluatedArg, FromValue, Result,
		args::get,
		Span, TypeError,
		builtins::{register_core_builtins, register_with_named_args as register, Args},
	},
	ast::{
		Type, TypeKind,
		span::{Spanned, nospan},
		Parameter,
	},
};
use super::{
	frame::Frame,
	cubic_path::CubicPath,
	surface::{AlphaMode, Surface},
};

// fixme: glam?
#[allow(non_camel_case_types)]
pub struct vec3(pub [f32; 3]);
impl<'t> FromValue<'t> for vec3 {
	fn expected_type() -> Type<'t> {
		Type {
			kind: TypeKind::Record(vec![
				("x", nospan(Type::anonymous(TypeKind::Float))),
				("y", nospan(Type::anonymous(TypeKind::Float))),
				("z", nospan(Type::anonymous(TypeKind::Float))),
			]),
			alias: Some("vec3"),
		}
	}
	fn from_value(value: &Value<'t>, span: Span) -> Result<'t, vec3> {
		match value {
			Value::Record(vec) if ["x", "y", "z"].iter().all(|k| get(vec, k).is_some()) => {
				Ok(vec3([extract(vec, "x", span)?, extract(vec, "y", span)?, extract(vec, "z", span)?]))
			},
			other => Err(TypeError::Mismatch {
				expected: nospan(vec3::expected_type()),
				actual: Spanned {
					inner: other.type_of(),
					span,
				},
			}),
		}
	}
}

#[allow(non_camel_case_types)]
pub struct rgb3([f32; 3]);
impl<'t> FromValue<'t> for rgb3 {
	fn expected_type() -> Type<'t> {
		Type {
			kind: TypeKind::Record(vec![
				("r", nospan(Type::anonymous(TypeKind::Float))),
				("g", nospan(Type::anonymous(TypeKind::Float))),
				("b", nospan(Type::anonymous(TypeKind::Float))),
			]),
			alias: Some("rgb3"),
		}
	}
	fn from_value(value: &Value<'t>, span: Span) -> Result<'t, rgb3> {
		match value {
			Value::Record(vec) if ["r", "g", "b"].iter().all(|k| get(vec, k).is_some()) => {
				Ok(rgb3([extract(vec, "r", span)?, extract(vec, "g", span)?, extract(vec, "b", span)?]))
			},
			other => Err(TypeError::Mismatch {
				expected: Spanned {
					inner: Type {
						kind: TypeKind::Record(vec![
							("r", Spanned {
								inner: Type::anonymous(TypeKind::Float),
								span: Span::default(),
							}),
							("g", Spanned {
								inner: Type::anonymous(TypeKind::Float),
								span: Span::default(),
							}),
							("b", Spanned {
								inner: Type::anonymous(TypeKind::Float),
								span: Span::default(),
							}),
						]),
						alias: Some("rgb3"),
					},
					span: Span::<usize>::default(),
				},
				actual: Spanned {
					inner: other.type_of(),
					span,
				},
			}),
		}
	}
}

/// Spatial-hash mixing used by `rand`/`hash`/Worley noise (module level so
/// the JIT extern helpers below can share it).
mod docs;
mod bandmesh;
mod noise;
#[cfg(feature = "full")]
mod sdf;
mod io;
mod sweep_rail;
#[cfg(test)]
mod tests;

pub use docs::format_builtins_markdown;
pub use noise::{ulam_float_to_int, ulam_noise, ulam_worley, worley_core};
#[cfg(feature = "full")]
pub use sdf::ulam_sdf_capsule_chain;

#[allow(unused_doc_comments)] // `///` lines above `register(...)` are extracted by `docs.rs` for `ulam --builtins`.
pub fn register_std_builtins<'t>(env: &mut Environment<'t>) {
	register_core_builtins(env);
	noise::register_noise(env);

	// --- Surface operations ---
	/// Places `model` using `on` frame axes: `right` -> `+X`, `up` -> `+Y`, `forward` -> `+Z`.
	register(
		env,
		"place",
		vec![
			Parameter {
				name: nospan("model"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("on"),
				ty: nospan(Frame::expected_type()),
				default: None,
			},
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			Ok(Value::Surface(Rc::new(
				args.get::<Rc<Surface>>("model")?.transformed(&args.get::<Frame>("on")?.to_mat4()),
			)))
		},
	);

	/// Constructs a Catmull-Rom cubic spline passing through `points`. `alpha` controls the
	/// parameterization (`0.0` uniform, `0.5` centripetal, `1.0` chordal); `closed` wraps the
	/// path back to the first point.
	register(
		env,
		"catmull_rom",
		vec![
			Parameter {
				name: nospan("points"),
				ty: nospan(Vec::<vec3>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("alpha"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.5))),
			},
			Parameter {
				name: nospan("closed"),
				ty: nospan(bool::expected_type()),
				default: Some(nospan(crate::ast::Expr::Bool(false))),
			},
		],
		Rc::<CubicPath>::expected_type(),
		|_, args: &mut Args| {
			let points: Vec<[f32; 3]> = args.get::<Vec<vec3>>("points")?.into_iter().map(|vec3(p)| p).collect();
			let alpha = args.get_or::<f32>("alpha", 0.5)?;
			let closed = args.get_or::<bool>("closed", false)?;
			Ok(Value::CubicPath(Rc::new(CubicPath::catmull_rom(&points, alpha, closed))))
		},
	);

	/// Constructs a piecewise cubic Bezier path from chained control points
	/// `[p0, h0_out, h1_in, p1, h1_out, h2_in, p2, ...]`. When `closed` is true and the point
	/// count is a multiple of 3 (at least 3), the final segment closes back to `points[0]`.
	register(
		env,
		"bezier",
		vec![
			Parameter {
				name: nospan("points"),
				ty: nospan(Vec::<vec3>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("closed"),
				ty: nospan(bool::expected_type()),
				default: Some(nospan(crate::ast::Expr::Bool(false))),
			},
		],
		Rc::<CubicPath>::expected_type(),
		|_, args: &mut Args| {
			let points: Vec<[f32; 3]> = args.get::<Vec<vec3>>("points")?.into_iter().map(|vec3(p)| p).collect();
			let closed = args.get_or::<bool>("closed", false)?;
			Ok(Value::CubicPath(Rc::new(CubicPath::bezier(&points, closed))))
		},
	);

	register(
		env,
		"eval_tangent_frame",
		vec![
			Parameter {
				name: nospan("curve"),
				ty: nospan(Rc::<CubicPath>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("t"),
				ty: nospan(f32::expected_type()),
				default: None,
			},
		],
		Frame::expected_type(),
		|_, args: &mut Args| {
			let f = args.get::<Rc<CubicPath>>("curve")?.eval_tangent_frame(args.get("t")?);
			Ok(f.to_value())
		},
	);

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
		"eval_frame",
		vec![
			Parameter {
				name: nospan("curve"),
				ty: nospan(Rc::<CubicPath>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("t"),
				ty: nospan(f32::expected_type()),
				default: None,
			},
		],
		Frame::expected_type(),
		|_, args: &mut Args| {
			let spline = args.get::<Rc<CubicPath>>("curve")?;
			let t = args.get::<f32>("t")?;
			Ok(spline.eval_frame(t).to_value())
		},
	);

	register(
		env,
		"snap_to",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("point"),
				ty: nospan(vec3::expected_type()),
				default: None,
			},
		],
		Frame::expected_type(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let vec3(point) = args.get::<vec3>("point")?;
			Ok(surface.snap_to(point).to_value())
		},
	);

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
		"skin",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("joints"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(Type::anonymous(
					TypeKind::Record(vec![
						("name", nospan(Type::anonymous(TypeKind::String))),
						("parent", nospan(Type::anonymous(TypeKind::Integer))),
						("position", nospan(vec3::expected_type())),
						("radius", nospan(Type::anonymous(TypeKind::Float))),
					]),
				)))))),
				default: None,
			},
			Parameter {
				name: nospan("sharpness"),
				ty: nospan(Type::anonymous(TypeKind::Float)),
				default: Some(nospan(crate::Expr::Float(4.0))),
			},
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let raw_joints = args.get::<Vec<Value>>("joints")?;
			let sharpness = args.get_or::<f32>("sharpness", 4.0)?;
			let mut joints = Vec::with_capacity(raw_joints.len());
			for item in &raw_joints {
				let Value::Record(fields) = item else {
					return Err(TypeError::Mismatch {
						expected: nospan(Type::anonymous(TypeKind::String)),
						actual: Spanned::new(item.type_of(), args.call_span),
					});
				};
				let name = extract::<String>(fields, "name", args.call_span)?;
				let parent = extract::<i64>(fields, "parent", args.call_span)? as i32;
				let vec3(position) = extract::<vec3>(fields, "position", args.call_span)?;
				let radius = extract::<f32>(fields, "radius", args.call_span)?;
				joints.push(crate::surface::JointDef {
					name,
					parent,
					position,
					radius,
				});
			}
			Ok(Value::Surface(Rc::new(surface.skin(&joints, sharpness))))
		},
	);

	/// Assigns explicit per-vertex skin weights on `surface` for `joints` via
	/// `field(position, part, zone) -> [(joint: string, weight: float)]`.
	/// Keeps the top 4 positive weights normalized per vertex; returning an empty list
	/// falls back to automatic distance-based weighting using `sharpness`.
	register(
		env,
		"skin_weights",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("joints"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(Type::anonymous(
					TypeKind::Record(vec![
						("name", nospan(Type::anonymous(TypeKind::String))),
						("parent", nospan(Type::anonymous(TypeKind::Integer))),
						("position", nospan(vec3::expected_type())),
						("radius", nospan(Type::anonymous(TypeKind::Float))),
					]),
				)))))),
				default: None,
			},
			Parameter {
				name: nospan("field"),
				ty: nospan(Type::anonymous(TypeKind::Any)),
				default: None,
			},
			Parameter {
				name: nospan("sharpness"),
				ty: nospan(Type::anonymous(TypeKind::Float)),
				default: Some(nospan(crate::Expr::Float(4.0))),
			},
		],
		Rc::<Surface>::expected_type(),
		|evaluator, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let raw_joints = args.get::<Vec<Value>>("joints")?;
			let field_fn = args.get::<Value>("field")?;
			let sharpness = args.get_or::<f32>("sharpness", 4.0)?;
			let span = args.call_span;

			let mut joints = Vec::with_capacity(raw_joints.len());
			let mut joint_map = std::collections::HashMap::with_capacity(raw_joints.len());
			for (ji, item) in raw_joints.iter().enumerate() {
				let Value::Record(fields) = item else {
					return Err(TypeError::Mismatch {
						expected: nospan(Type::anonymous(TypeKind::String)),
						actual: Spanned::new(item.type_of(), span),
					});
				};
				let name = extract::<String>(fields, "name", span)?;
				let parent = extract::<i64>(fields, "parent", span)? as i32;
				let vec3(position) = extract::<vec3>(fields, "position", span)?;
				let radius = extract::<f32>(fields, "radius", span)?;
				joint_map.insert(name.clone(), ji as u16);
				joints.push(crate::surface::JointDef {
					name,
					parent,
					position,
					radius,
				});
			}

			let field_arity = match &field_fn {
				Value::Function { parameters, .. } => parameters.len(),
				Value::Builtin(b) => b.parameters.len(),
				_ => 3,
			};
			let make_vec3 = |v: [f32; 3]| {
				Value::Record(Rc::new(vec![
					("x", Value::Float(v[0])),
					("y", Value::Float(v[1])),
					("z", Value::Float(v[2])),
				]))
			};

			let out = surface.skin_with_weights(&joints, sharpness, |pos, part_name, zone_name| {
				let mut call_args = vec![EvaluatedArg {
					name: None,
					value: Spanned::new(make_vec3(pos), span),
					span,
				}];
				if field_arity >= 2 {
					call_args.push(EvaluatedArg {
						name: None,
						value: Spanned::new(Value::String(part_name.to_string()), span),
						span,
					});
				}
				if field_arity >= 3 {
					call_args.push(EvaluatedArg {
						name: None,
						value: Spanned::new(Value::String(zone_name.to_string()), span),
						span,
					});
				}
				let result = evaluator.invoke_callable(
					Spanned::new(field_fn.clone(), span),
					&call_args,
					span,
				)?;
				let Value::List(items) = result else {
					return Err(TypeError::Mismatch {
						expected: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(
							Type::anonymous(TypeKind::Record(vec![
								("joint", nospan(Type::anonymous(TypeKind::String))),
								("weight", nospan(Type::anonymous(TypeKind::Float))),
							])),
						))))),
						actual: Spanned::new(result.type_of(), span),
					});
				};
				let mut entries = Vec::with_capacity(items.len());
				for item in items.iter() {
					let Value::Record(fields) = item else {
						return Err(TypeError::Mismatch {
							expected: nospan(Type::anonymous(TypeKind::Record(vec![
								("joint", nospan(Type::anonymous(TypeKind::String))),
								("weight", nospan(Type::anonymous(TypeKind::Float))),
							]))),
							actual: Spanned::new(item.type_of(), span),
						});
					};
					let joint_name = extract::<String>(fields, "joint", span)?;
					let weight = extract::<f32>(fields, "weight", span)?;
					if let Some(&idx) = joint_map.get(&joint_name) {
						entries.push((idx, weight));
					}
				}
				Ok(entries)
			})?;
			Ok(Value::Surface(Rc::new(out)))
		},
	);

	/// Applies joint pose overrides (intrinsic YXZ yaw/pitch/roll in degrees, matching
	/// `glbviewer --pose`) to every skin and scene-placement handle attached to `surface`.
	register(
		env,
		"pose",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("poses"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(Type::anonymous(
					TypeKind::Record(vec![
						("joint", nospan(Type::anonymous(TypeKind::String))),
						("yaw", nospan(Type::anonymous(TypeKind::Float))),
						("pitch", nospan(Type::anonymous(TypeKind::Float))),
					]),
				)))))),
				default: None,
			},
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let raw_poses = args.get::<Vec<Value>>("poses")?;
			let mut poses = Vec::with_capacity(raw_poses.len());
			for item in &raw_poses {
				let Value::Record(fields) = item else {
					return Err(TypeError::Mismatch {
						expected: nospan(Type::anonymous(TypeKind::String)),
						actual: Spanned::new(item.type_of(), args.call_span),
					});
				};
				let joint = extract::<String>(fields, "joint", args.call_span)?;
				let yaw_deg = extract::<f32>(fields, "yaw", args.call_span)?;
				let pitch_deg = extract::<f32>(fields, "pitch", args.call_span)?;
				let roll_deg = fields
					.iter()
					.find(|(k, _)| *k == "roll")
					.map(|(_, v)| v.as_float(args.call_span))
					.transpose()?
					.unwrap_or(0.0);
				poses.push(crate::surface::JointPoseOverride {
					joint,
					yaw_deg,
					pitch_deg,
					roll_deg,
				});
			}
			Ok(Value::Surface(Rc::new(surface.with_pose(&poses))))
		},
	);

	/// Solves analytical 2-bone inverse kinematics for each `(joint, target, pole[, aim])` entry
	/// on `surface`'s skeleton, appending intrinsic YXZ joint pose overrides that compose cleanly
	/// with `pose(...)` and `place(...)`. `joint` is the end-effector (e.g. `"l_hand"` or
	/// `"l_ankle"`), `target` is the desired object-space position, `pole` guides the bend
	/// direction of the middle joint (elbow or knee), and optional `aim` aims the end-effector's
	/// first child joint (e.g. leveling `l_foot` flat on the ground).
	register(
		env,
		"ik",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("targets"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(Type::anonymous(
					TypeKind::Record(vec![
						("joint", nospan(Type::anonymous(TypeKind::String))),
						("target", nospan(vec3::expected_type())),
						("pole", nospan(vec3::expected_type())),
					]),
				)))))),
				default: None,
			},
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let raw_targets = args.get::<Vec<Value>>("targets")?;
			let mut targets = Vec::with_capacity(raw_targets.len());
			for item in &raw_targets {
				let Value::Record(fields) = item else {
					return Err(TypeError::Mismatch {
						expected: nospan(Type::anonymous(TypeKind::String)),
						actual: Spanned::new(item.type_of(), args.call_span),
					});
				};
				let joint = extract::<String>(fields, "joint", args.call_span)?;
				let target = extract::<vec3>(fields, "target", args.call_span)?.0;
				let pole = extract::<vec3>(fields, "pole", args.call_span)?.0;
				let aim = fields
					.iter()
					.find(|(k, _)| *k == "aim")
					.map(|(_, v)| vec3::from_value(v, args.call_span).map(|w| w.0))
					.transpose()?;
				let up = fields
					.iter()
					.find(|(k, _)| *k == "up")
					.map(|(_, v)| vec3::from_value(v, args.call_span).map(|w| w.0))
					.transpose()?;
				targets.push(crate::surface::JointIkTarget {
					joint,
					target,
					pole,
					aim,
					up,
				});
			}
			Ok(Value::Surface(Rc::new(surface.with_ik(&targets))))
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

	/// Inserts exact polygonal seam edges along the contour `field(position) == threshold`
	/// by splitting every triangle that straddles the level set while linearly interpolating all
	/// vertex attributes across cut edges. Compose with `split_by_region` and `parts` for clean
	/// region/panel separations.
	register(
		env,
		"cut_by_field",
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
						parameter_types: vec![nospan(vec3::expected_type())],
						return_type: Box::new(nospan(f32::expected_type())),
					},
					alias: None,
				}),
				default: None,
			},
			Parameter {
				name: nospan("threshold"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.0))),
			},
		],
		Rc::<Surface>::expected_type(),
		|evaluator, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let field_fn = args.get::<Value>("field")?;
			let threshold = args.get_or::<f32>("threshold", 0.0)?;
			let span = args.call_span;
			let make_vec3 = |v: [f32; 3]| {
				Value::Record(Rc::new(vec![
					("x", Value::Float(v[0])),
					("y", Value::Float(v[1])),
					("z", Value::Float(v[2])),
				]))
			};
			let mut eval_error: Option<TypeError<'t>> = None;
			let cut = surface.cut_by_field(threshold, |pos| {
				match evaluator.invoke_callable(
					Spanned::new(field_fn.clone(), span),
					&[EvaluatedArg {
						name: None,
						value: Spanned::new(make_vec3(pos), span),
						span,
					}],
					span,
				) {
					Ok(Value::Float(v)) => Ok(v),
					Ok(Value::Integer(v)) => Ok(v as f32),
					Ok(_) => Err("cut_by_field callback must return float".to_string()),
					Err(err) => {
						eval_error = Some(err);
						Err("cut_by_field callback failed".to_string())
					},
				}
			});
			if let Some(err) = eval_error {
				return Err(err);
			}
			let out = cut.map_err(|msg| TypeError::Mismatch {
				expected: Spanned::new(
					Type {
						kind: TypeKind::String,
						alias: Some(Box::leak(msg.into_boxed_str())),
					},
					span,
				),
				actual: Spanned::new(Type::anonymous(TypeKind::Surface), span),
			})?;
			Ok(Value::Surface(Rc::new(out)))
		},
	);

	/// Inserts exact polygonal seam edges along boundaries between arbitrary region IDs
	/// returned by `region(position[, normal[, uv]])` (`string` or `int`). Every straddling edge
	/// is binary-searched for `iterations` steps to locate the transition point, and every
	/// straddling triangle is split while linearly interpolating all vertex attributes.
	/// Triangles straddling 3 distinct regions (triple junctions) split through their centroid.
	/// Compose with `split_by_region`, `parts`, `surface_stats`, `map_vertices`, and `merge_submeshes`.
	register(
		env,
		"cut_by_region",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("region"),
				ty: nospan(Type::anonymous(TypeKind::Any)),
				default: None,
			},
			Parameter {
				name: nospan("iterations"),
				ty: nospan(i64::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(6))),
			},
		],
		Rc::<Surface>::expected_type(),
		|evaluator, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let region_fn = args.get::<Value>("region")?;
			let iterations = args.get_or::<i64>("iterations", 6)?.max(1) as usize;
			let span = args.call_span;
			let region_arity = match &region_fn {
				Value::Function { parameters, .. } => parameters.len(),
				Value::Builtin(b) => b.parameters.len(),
				_ => 1,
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
			let mut eval_error: Option<TypeError<'t>> = None;
			let cut = surface.cut_by_region(iterations, |pos, norm, uv| {
				let mut call_args = vec![EvaluatedArg {
					name: None,
					value: Spanned::new(make_vec3(pos), span),
					span,
				}];
				if region_arity >= 2 {
					call_args.push(EvaluatedArg {
						name: None,
						value: Spanned::new(make_vec3(norm), span),
						span,
					});
				}
				if region_arity >= 3 {
					call_args.push(EvaluatedArg {
						name: None,
						value: Spanned::new(make_uv(uv), span),
						span,
					});
				}
				match evaluator.invoke_callable(
					Spanned::new(region_fn.clone(), span),
					&call_args,
					span,
				) {
					Ok(Value::String(name)) => Ok(name),
					Ok(Value::Integer(id)) => Ok(id.to_string()),
					Ok(_) => Err("cut_by_region callback must return string or int".to_string()),
					Err(err) => {
						eval_error = Some(err);
						Err("cut_by_region callback failed".to_string())
					},
				}
			});
			if let Some(err) = eval_error {
				return Err(err);
			}
			let out = cut.map_err(|msg| TypeError::Mismatch {
				expected: Spanned::new(
					Type {
						kind: TypeKind::String,
						alias: Some(Box::leak(msg.into_boxed_str())),
					},
					span,
				),
				actual: Spanned::new(Type::anonymous(TypeKind::Surface), span),
			})?;
			Ok(Value::Surface(Rc::new(out)))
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
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let name = args.get_or::<String>("name", String::new())?;
			let name_opt = if name.is_empty() { None } else { Some(name) };
			Ok(Value::Surface(Rc::new(surface.merge_submeshes(name_opt))))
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
	/// Splits each submesh into separate named submeshes by evaluating `region(position[, normal[, uv]])`
	/// (`string` or `int`) at each triangle centroid, preserving original smooth welded normals,
	/// tangents, colors, UVs, and skin weights across seams.
	register(
		env,
		"split_by_region",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("region"),
				ty: nospan(Type::anonymous(TypeKind::Any)),
				default: None,
			},
		],
		Rc::<Surface>::expected_type(),
		|evaluator, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let region_fn = args.get::<Value>("region")?;
			let span = args.call_span;
			let region_arity = match &region_fn {
				Value::Function { parameters, .. } => parameters.len(),
				Value::Builtin(b) => b.parameters.len(),
				_ => 1,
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
			let mut eval_error: Option<TypeError<'t>> = None;
			let split = surface.split_by_region(|centroid, norm, uv| {
				let mut call_args = vec![EvaluatedArg {
					name: None,
					value: Spanned::new(make_vec3(centroid), span),
					span,
				}];
				if region_arity >= 2 {
					call_args.push(EvaluatedArg {
						name: None,
						value: Spanned::new(make_vec3(norm), span),
						span,
					});
				}
				if region_arity >= 3 {
					call_args.push(EvaluatedArg {
						name: None,
						value: Spanned::new(make_uv(uv), span),
						span,
					});
				}
				match evaluator.invoke_callable(
					Spanned::new(region_fn.clone(), span),
					&call_args,
					span,
				) {
					Ok(Value::String(name)) => Ok(name),
					Ok(Value::Integer(id)) => Ok(id.to_string()),
					Ok(_) => Err("split_by_region callback must return string or int".to_string()),
					Err(err) => {
						eval_error = Some(err);
						Err("split_by_region callback failed".to_string())
					},
				}
			});
			if let Some(err) = eval_error {
				return Err(err);
			}
			let result = split.map_err(|_| TypeError::Mismatch {
				expected: Spanned::new(
					Type {
						kind: TypeKind::String,
						alias: Some("region name"),
					},
					span,
				),
				actual: Spanned::new(Type::anonymous(TypeKind::Any), span),
			})?;
			Ok(Value::Surface(Rc::new(result)))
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
				if shade_arity == 2 && !crate::eval::jit::disabled() {
					let closure = crate::eval::jit::compile_closure_checked(shade_fn).map_err(|reason| {
						TypeError::JitCompileError {
							context: "bake(shade)",
							reason,
							span,
						}
					})?;
					let out_slots = closure.float_output_slots().unwrap_or(0);
					let in_slots = closure.input_slots();
					let max_slots = out_slots.max(in_slots);
					let px_slot = closure.record_float_field_slot(0, "x");
					let py_slot = closure.record_float_field_slot(0, "y");
					let pz_slot = closure.record_float_field_slot(0, "z");
					let nx_slot = closure.record_float_field_slot(1, "x");
					let ny_slot = closure.record_float_field_slot(1, "y");
					let nz_slot = closure.record_float_field_slot(1, "z");
					if in_slots == 6 && max_slots <= 64 {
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
							bake_jit = Some(BakeShadeJit {
								closure,
								max_slots,
								px_slot: px,
								py_slot: py,
								pz_slot: pz,
								nx_slot: nx,
								ny_slot: ny,
								nz_slot: nz,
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

			let mut shade_error: Option<TypeError<'t>> = None;
			let mut invoke_shade = |pos: [f32; 3], norm: [f32; 3], uv: [f32; 2], vcol: [f32; 3], zone: &str, border_distance: f32, texel_world_size: f32| -> std::result::Result<crate::surface::ShadeSample, String> {
				if let Some(jit) = bake_jit.as_ref() {
					let mut slots = [0u64; 64];
					slots[jit.px_slot] = pos[0].to_bits() as u64;
					slots[jit.py_slot] = pos[1].to_bits() as u64;
					slots[jit.pz_slot] = pos[2].to_bits() as u64;
					slots[jit.nx_slot] = norm[0].to_bits() as u64;
					slots[jit.ny_slot] = norm[1].to_bits() as u64;
					slots[jit.nz_slot] = norm[2].to_bits() as u64;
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
					return Ok(sample);
				}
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
			let shade_arg: Option<&mut dyn FnMut([f32; 3], [f32; 3], [f32; 2], [f32; 3], &str, f32, f32) -> std::result::Result<crate::surface::ShadeSample, String>> =
				if shade_value.is_some() {
					Some(&mut invoke_shade)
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

	/// Integrates a continuous 3D vector field `field(position, t)` from `origin` along `direction`
	/// for `steps` arc-length segments of size `step_size`, optionally deflecting outside a signed
	/// distance `collider(position)` by `clearance`. Returns the resulting `CubicPath`.
	register(
		env,
		"advect_curve",
		vec![
			Parameter {
				name: nospan("origin"),
				ty: nospan(vec3::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("direction"),
				ty: nospan(vec3::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("field"),
				ty: nospan(Type::anonymous(TypeKind::Function {
					parameter_types: vec![nospan(vec3::expected_type()), nospan(f32::expected_type())],
					return_type: Box::new(nospan(vec3::expected_type())),
				})),
				default: None,
			},
			Parameter {
				name: nospan("steps"),
				ty: nospan(i64::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(8))),
			},
			Parameter {
				name: nospan("step_size"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.04))),
			},
			Parameter {
				name: nospan("collider"),
				ty: nospan(Type::anonymous(TypeKind::Any)),
				default: Some(nospan(crate::ast::Expr::Bool(false))),
			},
			Parameter {
				name: nospan("clearance"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.005))),
			},
			Parameter {
				name: nospan("stiffness"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.0))),
			},
		],
		Rc::<CubicPath>::expected_type(),
		|env, args: &mut Args| {
			let vec3(origin) = args.get::<vec3>("origin")?;
			let vec3(direction) = args.get::<vec3>("direction")?;
			let field_fn = args.named::<Value>("field")?.ok_or_else(|| TypeError::Mismatch {
				expected: Spanned::new(Type::anonymous(TypeKind::Any), args.call_span),
				actual: Spanned::new(Type::anonymous(TypeKind::Any), args.call_span),
			})?;
			let steps = args.get_or::<i64>("steps", 8)?.clamp(1, 256) as usize;
			let step_size = args.get_or::<f32>("step_size", 0.04)?.max(1e-5);
			let collider_fn = args
				.named::<Value>("collider")?
				.filter(|v| !matches!(v, Value::Bool(false)));
			let clearance = args.get_or::<f32>("clearance", 0.005)?;
			let stiffness = args.get_or::<f32>("stiffness", 0.0)?.clamp(0.0, 0.99);
			let span = args.call_span;

			let make_vec3 = |v: [f32; 3]| {
				Value::Record(Rc::new(vec![
					("x", Value::Float(v[0])),
					("y", Value::Float(v[1])),
					("z", Value::Float(v[2])),
				]))
			};
			let normalize = |v: [f32; 3]| -> [f32; 3] {
				let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
				if len > 1e-8 { [v[0] / len, v[1] / len, v[2] / len] } else { [0.0, 0.0, 0.0] }
			};

			let mut dir = normalize(direction);
			if dir == [0.0, 0.0, 0.0] {
				dir = [0.0, 1.0, 0.0];
			}
			let mut pos = origin;
			let mut points = Vec::with_capacity(steps + 1);
			points.push(pos);

			let eps = (step_size * 0.15).max(0.002);
			for step in 1..=steps {
				let t = (step as f32) / (steps as f32);
				let f_val = env.invoke_callable(
					Spanned::new(field_fn.clone(), span),
					&[
						EvaluatedArg {
							name: None,
							value: Spanned::new(make_vec3(pos), span),
							span,
						},
						EvaluatedArg {
							name: None,
							value: Spanned::new(Value::Float(t), span),
							span,
						},
					],
					span,
				)?;
				let vec3(f_vec) = vec3::from_value(&f_val, span)?;
				let f_norm = normalize(f_vec);
				if f_norm != [0.0, 0.0, 0.0] {
					let blended = [
						f_norm[0] * (1.0 - stiffness) + dir[0] * stiffness,
						f_norm[1] * (1.0 - stiffness) + dir[1] * stiffness,
						f_norm[2] * (1.0 - stiffness) + dir[2] * stiffness,
					];
					let bn = normalize(blended);
					if bn != [0.0, 0.0, 0.0] {
						dir = bn;
					}
				}

				let mut next = [
					pos[0] + dir[0] * step_size,
					pos[1] + dir[1] * step_size,
					pos[2] + dir[2] * step_size,
				];

				if let Some(ref c_fn) = collider_fn {
					let eval_sdf = |env: &mut Environment<'t>, p: [f32; 3]| -> Result<'t, f32> {
						let res = env.invoke_callable(
							Spanned::new(c_fn.clone(), span),
							&[EvaluatedArg {
								name: None,
								value: Spanned::new(make_vec3(p), span),
								span,
							}],
							span,
						)?;
						f32::from_value(&res, span)
					};
					let d = eval_sdf(env, next)?;
					if d < clearance {
						let gx = eval_sdf(env, [next[0] + eps, next[1], next[2]])?
							- eval_sdf(env, [next[0] - eps, next[1], next[2]])?;
						let gy = eval_sdf(env, [next[0], next[1] + eps, next[2]])?
							- eval_sdf(env, [next[0], next[1] - eps, next[2]])?;
						let gz = eval_sdf(env, [next[0], next[1], next[2] + eps])?
							- eval_sdf(env, [next[0], next[1], next[2] - eps])?;
						let grad = normalize([gx, gy, gz]);
						if grad != [0.0, 0.0, 0.0] {
							let push = clearance - d;
							next = [
								next[0] + grad[0] * push,
								next[1] + grad[1] * push,
								next[2] + grad[2] * push,
							];
							let slide = normalize([next[0] - pos[0], next[1] - pos[1], next[2] - pos[2]]);
							if slide != [0.0, 0.0, 0.0] {
								dir = slide;
							}
						}
					}
				}

				pos = next;
				points.push(pos);
			}

			Ok(Value::CubicPath(Rc::new(CubicPath::catmull_rom(&points, 0.5, false))))
		},
	);

	/// Sweeps a twist-free parallel-transport (RMF) ribbon mesh along `curve` with flat card UVs
	/// (`u` in `[0, 1]` across width, `v` in `[0, 1]` root-to-tip), optional transverse `camber`
	/// cupping, optional `width_fn(v)` taper, optional `twist(v)` roll in radians, and optional
	/// `root_normal` scalp alignment so cards lie tangential to the growth surface without flipping.
	register(
		env,
		"sweep_ribbon",
		vec![
			Parameter {
				name: nospan("curve"),
				ty: nospan(Rc::<CubicPath>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("res_u"),
				ty: nospan(i64::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(2))),
			},
			Parameter {
				name: nospan("res_v"),
				ty: nospan(i64::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(10))),
			},
			Parameter {
				name: nospan("width"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.04))),
			},
			Parameter {
				name: nospan("width_fn"),
				ty: nospan(Type::anonymous(TypeKind::Any)),
				default: Some(nospan(crate::ast::Expr::Bool(false))),
			},
			Parameter {
				name: nospan("camber"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.0))),
			},
			Parameter {
				name: nospan("twist"),
				ty: nospan(Type::anonymous(TypeKind::Any)),
				default: Some(nospan(crate::ast::Expr::Bool(false))),
			},
			Parameter {
				name: nospan("root_normal"),
				ty: nospan(vec3::expected_type()),
				default: Some(nospan(crate::ast::Expr::Record(vec![
					("x", nospan(crate::ast::Expr::Float(0.0))),
					("y", nospan(crate::ast::Expr::Float(0.0))),
					("z", nospan(crate::ast::Expr::Float(0.0))),
				]))),
			},
			Parameter {
				name: nospan("color"),
				ty: nospan(Type::anonymous(TypeKind::Any)),
				default: Some(nospan(crate::ast::Expr::Bool(false))),
			},
			Parameter {
				name: nospan("joint"),
				ty: nospan(i64::expected_type()),
				default: Some(nospan(crate::ast::Expr::Unary {
					op: crate::ast::UnaryOp::Neg,
					operand: Box::new(nospan(crate::ast::Expr::Integer(1))),
				})),
			},
		],
		Rc::<Surface>::expected_type(),
		|env, args: &mut Args| {
			let curve = args.get::<Rc<CubicPath>>("curve")?;
			let res_u = args.get_or::<i64>("res_u", 2)?.max(2) as usize;
			let res_v = args.get_or::<i64>("res_v", 10)?.max(2) as usize;
			let width = args.get_or::<f32>("width", 0.04)?;
			let width_fn = args
				.named::<Value>("width_fn")?
				.filter(|v| !matches!(v, Value::Bool(false)));
			let camber = args.get_or::<f32>("camber", 0.0)?;
			let twist_fn = args
				.named::<Value>("twist")?
				.filter(|v| !matches!(v, Value::Bool(false)));
			let vec3(root_normal) = args.get_or::<vec3>("root_normal", vec3([0.0, 0.0, 0.0]))?;
			let color_fn = args
				.named::<Value>("color")?
				.filter(|v| !matches!(v, Value::Bool(false)));
			let joint_idx = args.get_or::<i64>("joint", -1)?;
			let span = args.call_span;

			let n_len_sq = root_normal[0] * root_normal[0]
				+ root_normal[1] * root_normal[1]
				+ root_normal[2] * root_normal[2];
			let normal_hint = if n_len_sq > 1e-8 { Some(root_normal) } else { None };
			let frames = curve.eval_frames_rmf(res_v, normal_hint);

			let mut positions = Vec::with_capacity(res_u * res_v);
			let mut normals = Vec::with_capacity(res_u * res_v);
			let mut tangents = Vec::with_capacity(res_u * res_v);
			let mut uvs = Vec::with_capacity(res_u * res_v);
			let mut colors = Vec::with_capacity(res_u * res_v);
			let mut indices = Vec::with_capacity((res_u - 1) * (res_v - 1) * 2);

			for (iv, frame) in frames.iter().enumerate() {
				let v = (iv as f32) / ((res_v - 1) as f32);
				let w = if let Some(ref wf) = width_fn {
					let res = env.invoke_callable(
						Spanned::new(wf.clone(), span),
						&[EvaluatedArg {
							name: None,
							value: Spanned::new(Value::Float(v), span),
							span,
						}],
						span,
					)?;
					f32::from_value(&res, span)?
				} else {
					width
				};
				let tw = if let Some(ref tf) = twist_fn {
					let res = env.invoke_callable(
						Spanned::new(tf.clone(), span),
						&[EvaluatedArg {
							name: None,
							value: Spanned::new(Value::Float(v), span),
							span,
						}],
						span,
					)?;
					f32::from_value(&res, span)?
				} else {
					0.0
				};
				let (st, ct) = tw.sin_cos();
				let rx = [
					frame.right[0] * ct + frame.forward[0] * st,
					frame.right[1] * ct + frame.forward[1] * st,
					frame.right[2] * ct + frame.forward[2] * st,
				];
				let fx = [
					-frame.right[0] * st + frame.forward[0] * ct,
					-frame.right[1] * st + frame.forward[1] * ct,
					-frame.right[2] * st + frame.forward[2] * ct,
				];

				for iu in 0..res_u {
					let u = (iu as f32) / ((res_u - 1) as f32);
					let s = u * 2.0 - 1.0;
					let arch = camber * (1.0 - s * s);
					let px = frame.position[0] + rx[0] * (s * 0.5 * w) + fx[0] * arch;
					let py = frame.position[1] + rx[1] * (s * 0.5 * w) + fx[1] * arch;
					let pz = frame.position[2] + rx[2] * (s * 0.5 * w) + fx[2] * arch;
					positions.push([px, py, pz]);

					let slope = if camber.abs() > 1e-6 && w.abs() > 1e-5 {
						4.0 * camber * s / w
					} else {
						0.0
					};
					let nx = fx[0] + rx[0] * slope;
					let ny = fx[1] + rx[1] * slope;
					let nz = fx[2] + rx[2] * slope;
					let nlen = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-8);
					normals.push([nx / nlen, ny / nlen, nz / nlen]);
					// Unit tangent aligned with +U (card width direction) for clean normal-map shading
					let rlen = (rx[0] * rx[0] + rx[1] * rx[1] + rx[2] * rx[2]).sqrt().max(1e-8);
					tangents.push([rx[0] / rlen, rx[1] / rlen, rx[2] / rlen, 1.0]);
					uvs.push([u, v]);

					let col = if let Some(ref cf) = color_fn {
						let res = env.invoke_callable(
							Spanned::new(cf.clone(), span),
							&[
								EvaluatedArg {
									name: None,
									value: Spanned::new(Value::Float(u), span),
									span,
								},
								EvaluatedArg {
									name: None,
									value: Spanned::new(Value::Float(v), span),
									span,
								},
							],
							span,
						)?;
						let rgb3(c) = rgb3::from_value(&res, span)?;
						c
					} else {
						[1.0, 1.0, 1.0]
					};
					colors.push(col);
				}
			}

			for iv in 0..(res_v - 1) {
				for iu in 0..(res_u - 1) {
					let a = (iv * res_u + iu) as u32;
					let b = a + 1;
					let c = ((iv + 1) * res_u + iu) as u32;
					let d = c + 1;
					indices.push([a, b, d]);
					indices.push([a, d, c]);
				}
			}

			let (joints, weights) = if joint_idx >= 0 {
				let j = joint_idx as u16;
				let count = positions.len();
				(vec![[j, 0, 0, 0]; count], vec![[1.0, 0.0, 0.0, 0.0]; count])
			} else {
				(Vec::new(), Vec::new())
			};

			Ok(Value::Surface(Rc::new(Surface {
				submeshes: vec![crate::surface::SubMesh {
					positions,
					normals,
					tangents,
					colors,
					uvs,
					biome_weights: Vec::new(),
					joints,
					weights,
					skin_index: None,
					indices,
					material: crate::surface::PbrMaterial::default(),
					texture: None,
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
			})))
		},
	);

	/// Sweeps a closed 2D cross-section `profile(u, v)` returning `(x: float, y: float)` along
	/// `curve` using twist-free parallel-transport (RMF) frames. `u` wraps `[0, 1]` around the
	/// closed loop and `v` runs `[0, 1]` from root to tip.
	register(
		env,
		"sweep_profile",
		vec![
			Parameter {
				name: nospan("curve"),
				ty: nospan(Rc::<CubicPath>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("profile"),
				ty: nospan(Type::anonymous(TypeKind::Any)),
				default: None,
			},
			Parameter {
				name: nospan("resolution_u"),
				ty: nospan(i64::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(12))),
			},
			Parameter {
				name: nospan("resolution_v"),
				ty: nospan(i64::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(12))),
			},
			Parameter {
				name: nospan("twist"),
				ty: nospan(Type::anonymous(TypeKind::Any)),
				default: Some(nospan(crate::ast::Expr::Bool(false))),
			},
			Parameter {
				name: nospan("root_normal"),
				ty: nospan(vec3::expected_type()),
				default: Some(nospan(crate::ast::Expr::Record(vec![
					("x", nospan(crate::ast::Expr::Float(0.0))),
					("y", nospan(crate::ast::Expr::Float(0.0))),
					("z", nospan(crate::ast::Expr::Float(0.0))),
				]))),
			},
			Parameter {
				name: nospan("color"),
				ty: nospan(Type::anonymous(TypeKind::Any)),
				default: Some(nospan(crate::ast::Expr::Bool(false))),
			},
			Parameter {
				name: nospan("cap_ends"),
				ty: nospan(bool::expected_type()),
				default: Some(nospan(crate::ast::Expr::Bool(true))),
			},
		],
		Rc::<Surface>::expected_type(),
		|env, args: &mut Args| {
			let curve = args.get::<Rc<CubicPath>>("curve")?;
			let profile_fn = args.get::<Value>("profile")?;
			let resolution_u = args.get_or::<i64>("resolution_u", 12)?.max(3) as usize;
			let resolution_v = args.get_or::<i64>("resolution_v", 12)?.max(2) as usize;
			let twist_fn = args
				.named::<Value>("twist")?
				.filter(|v| !matches!(v, Value::Bool(false)));
			let vec3(root_normal) = args.get_or::<vec3>("root_normal", vec3([0.0, 0.0, 0.0]))?;
			let color_fn = args
				.named::<Value>("color")?
				.filter(|v| !matches!(v, Value::Bool(false)));
			let cap_ends = args.get_or::<bool>("cap_ends", true)?;
			let span = args.call_span;

			let n_len_sq = root_normal[0] * root_normal[0]
				+ root_normal[1] * root_normal[1]
				+ root_normal[2] * root_normal[2];
			let normal_hint = if n_len_sq > 1e-8 { Some(root_normal) } else { None };
			let frames = curve.eval_frames_rmf(resolution_v, normal_hint);

			let cols = resolution_u + 1;
			let mut positions = Vec::with_capacity(cols * resolution_v + if cap_ends { 2 + cols * 2 } else { 0 });
			let mut normals = Vec::with_capacity(positions.capacity());
			let mut tangents = Vec::with_capacity(positions.capacity());
			let mut uvs = Vec::with_capacity(positions.capacity());
			let mut colors = Vec::with_capacity(positions.capacity());
			let mut indices = Vec::with_capacity(resolution_u * (resolution_v - 1) * 2 + if cap_ends { resolution_u * 2 } else { 0 });

			fn extract_xy<'t>(val: &Value<'t>, span: Span) -> Result<'t, (f32, f32)> {
				let expected_xy = || {
					nospan(Type::anonymous(TypeKind::Record(vec![
						("x", nospan(f32::expected_type())),
						("y", nospan(f32::expected_type())),
					])))
				};
				let fields = match val {
					Value::Record(fields) => fields,
					other => {
						return Err(TypeError::Mismatch {
							expected: expected_xy(),
							actual: Spanned::new(other.type_of(), span),
						});
					},
				};
				let get = |name: &'static str| -> Result<'t, f32> {
					let fv = fields.iter().find(|(k, _)| *k == name).map(|(_, v)| v).ok_or_else(|| {
						TypeError::Mismatch {
							expected: expected_xy(),
							actual: Spanned::new(val.type_of(), span),
						}
					})?;
					f32::from_value(fv, span)
				};
				Ok((get("x")?, get("y")?))
			}

			for (iv, frame) in frames.iter().enumerate() {
				let v = (iv as f32) / ((resolution_v - 1) as f32);
				let tw = if let Some(ref tf) = twist_fn {
					let res = env.invoke_callable(
						Spanned::new(tf.clone(), span),
						&[EvaluatedArg {
							name: None,
							value: Spanned::new(Value::Float(v), span),
							span,
						}],
						span,
					)?;
					f32::from_value(&res, span)?
				} else {
					0.0
				};
				let (st, ct) = tw.sin_cos();
				let rx = [
					frame.right[0] * ct + frame.forward[0] * st,
					frame.right[1] * ct + frame.forward[1] * st,
					frame.right[2] * ct + frame.forward[2] * st,
				];
				let fx = [
					-frame.right[0] * st + frame.forward[0] * ct,
					-frame.right[1] * st + frame.forward[1] * ct,
					-frame.right[2] * st + frame.forward[2] * ct,
				];

				for iu in 0..cols {
					let u = (iu as f32) / (resolution_u as f32);
					let u_eval = if iu == resolution_u { 0.0 } else { u };
					let prof_val = env.invoke_callable(
						Spanned::new(profile_fn.clone(), span),
						&[
							EvaluatedArg {
								name: None,
								value: Spanned::new(Value::Float(u_eval), span),
								span,
							},
							EvaluatedArg {
								name: None,
								value: Spanned::new(Value::Float(v), span),
								span,
							},
						],
						span,
					)?;
					let (px_local, py_local) = extract_xy(&prof_val, span)?;
					let px = frame.position[0] + rx[0] * px_local + fx[0] * py_local;
					let py = frame.position[1] + rx[1] * px_local + fx[1] * py_local;
					let pz = frame.position[2] + rx[2] * px_local + fx[2] * py_local;
					positions.push([px, py, pz]);
					normals.push([0.0, 0.0, 0.0]);
					let rlen = (rx[0] * rx[0] + rx[1] * rx[1] + rx[2] * rx[2]).sqrt().max(1e-8);
					tangents.push([rx[0] / rlen, rx[1] / rlen, rx[2] / rlen, 1.0]);
					uvs.push([u, v]);

					let col = if let Some(ref cf) = color_fn {
						let res = env.invoke_callable(
							Spanned::new(cf.clone(), span),
							&[
								EvaluatedArg {
									name: None,
									value: Spanned::new(Value::Float(u_eval), span),
									span,
								},
								EvaluatedArg {
									name: None,
									value: Spanned::new(Value::Float(v), span),
									span,
								},
							],
							span,
						)?;
						let rgb3(c) = rgb3::from_value(&res, span)?;
						c
					} else {
						[1.0, 1.0, 1.0]
					};
					colors.push(col);
				}
			}

			for iv in 0..(resolution_v - 1) {
				for iu in 0..resolution_u {
					let a = (iv * cols + iu) as u32;
					let b = a + 1;
					let c = ((iv + 1) * cols + iu) as u32;
					let d = c + 1;
					indices.push([a, b, d]);
					indices.push([a, d, c]);
				}
			}

			// Accumulate smooth outward vertex normals from swept quads.
			let cross3 = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] {
				[a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
			};
			let sub3 = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] {
				[a[0] - b[0], a[1] - b[1], a[2] - b[2]]
			};
			for tri in &indices {
				let p0 = positions[tri[0] as usize];
				let p1 = positions[tri[1] as usize];
				let p2 = positions[tri[2] as usize];
				let fnrm = cross3(sub3(p1, p0), sub3(p2, p0));
				for &idx in tri {
					let n = &mut normals[idx as usize];
					n[0] += fnrm[0];
					n[1] += fnrm[1];
					n[2] += fnrm[2];
				}
			}
			// Weld seam normals so u = 0 and u = 1 shade continuously.
			for iv in 0..resolution_v {
				let i0 = iv * cols;
				let i1 = iv * cols + resolution_u;
				let nx = normals[i0][0] + normals[i1][0];
				let ny = normals[i0][1] + normals[i1][1];
				let nz = normals[i0][2] + normals[i1][2];
				normals[i0] = [nx, ny, nz];
				normals[i1] = [nx, ny, nz];
			}
			for n in &mut normals {
				let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
				if len > 1e-8 {
					*n = [n[0] / len, n[1] / len, n[2] / len];
				} else {
					*n = [0.0, 1.0, 0.0];
				}
			}

			if cap_ends {
				// Start cap (v = 0)
				let f0 = &frames[0];
				let start_n = [-f0.up[0], -f0.up[1], -f0.up[2]];
				let start_center_idx = positions.len() as u32;
				let mut start_col = [0.0f32; 3];
				for iu in 0..resolution_u {
					let c = colors[iu];
					start_col = [start_col[0] + c[0], start_col[1] + c[1], start_col[2] + c[2]];
				}
				let inv_u = 1.0 / resolution_u as f32;
				positions.push(f0.position);
				normals.push(start_n);
				tangents.push([f0.right[0], f0.right[1], f0.right[2], 1.0]);
				uvs.push([0.5, 0.0]);
				colors.push([start_col[0] * inv_u, start_col[1] * inv_u, start_col[2] * inv_u]);
				let start_ring_base = positions.len() as u32;
				for iu in 0..cols {
					positions.push(positions[iu]);
					normals.push(start_n);
					tangents.push([f0.right[0], f0.right[1], f0.right[2], 1.0]);
					uvs.push(uvs[iu]);
					colors.push(colors[iu]);
				}
				for iu in 0..resolution_u {
					indices.push([start_center_idx, start_ring_base + iu as u32 + 1, start_ring_base + iu as u32]);
				}

				// End cap (v = 1)
				let f1 = &frames[resolution_v - 1];
				let end_n = f1.up;
				let end_row = (resolution_v - 1) * cols;
				let end_center_idx = positions.len() as u32;
				let mut end_col = [0.0f32; 3];
				for iu in 0..resolution_u {
					let c = colors[end_row + iu];
					end_col = [end_col[0] + c[0], end_col[1] + c[1], end_col[2] + c[2]];
				}
				positions.push(f1.position);
				normals.push(end_n);
				tangents.push([f1.right[0], f1.right[1], f1.right[2], 1.0]);
				uvs.push([0.5, 1.0]);
				colors.push([end_col[0] * inv_u, end_col[1] * inv_u, end_col[2] * inv_u]);
				let end_ring_base = positions.len() as u32;
				for iu in 0..cols {
					let src = end_row + iu;
					positions.push(positions[src]);
					normals.push(end_n);
					tangents.push([f1.right[0], f1.right[1], f1.right[2], 1.0]);
					uvs.push(uvs[src]);
					colors.push(colors[src]);
				}
				for iu in 0..resolution_u {
					indices.push([end_center_idx, end_ring_base + iu as u32, end_ring_base + iu as u32 + 1]);
				}
			}

			Ok(Value::Surface(Rc::new(Surface {
				submeshes: vec![crate::surface::SubMesh {
					positions,
					normals,
					tangents,
					colors,
					uvs,
					biome_weights: Vec::new(),
					joints: Vec::new(),
					weights: Vec::new(),
					skin_index: None,
					indices,
					material: crate::surface::PbrMaterial::default(),
					texture: None,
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
			})))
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

	bandmesh::register_bandmesh(env);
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
			let thickness_margin = args.get_or::<f32>("thickness_margin", 0.0)?.max(0.0);
			let effective_clearance = clearance + thickness_margin;
			let axis_len_sq = hinge_axis[0] * hinge_axis[0] + hinge_axis[1] * hinge_axis[1] + hinge_axis[2] * hinge_axis[2];
			let hinge = (axis_len_sq > 1e-12).then_some((hinge_origin, hinge_axis));
			let filter = if part.is_empty() { None } else { Some(part.as_str()) };
			let (result, (total, moved, max_push)) =
				surface.ensure_clearance_against(&base_refs, effective_clearance, max_dist, filter, rigid, hinge, inside, front_only);
			if verbose {
				let label = if part.is_empty() { "" } else { part.as_str() };
				if label.is_empty() {
					eprintln!("[ensure_clearance] moved {moved}/{total} vertices (max_push={max_push:.5})");
				} else {
					eprintln!(
						"[ensure_clearance part={label}] moved {moved}/{total} vertices (max_push={max_push:.5})"
					);
				}
			}
			Ok(Value::Surface(Rc::new(result)))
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

	/// Builds a welded indexed triangle `Surface` from `vertices` and quad faces `(a, b, c, d)`
	/// with an optional declarative `loops` list of ellipsoidal feature regions
	/// Builds a quad-dominant polygonal mesh from `vertices` and `quads` `(a, b, c, d)`,
	/// with optional declarative concentric O-loop insets `loops`
	/// `(center, radii, rings, scale)`, optional topological cutouts `open_loops`
	/// `(center, radii, rings, scale, depth, crease)` that inset concentric rings, recess
	/// them along `-patch_normal`, crease the outer rim, and remove the innermost patch to
	/// form pure-quad openings, optional `open_loops_subdivide` rounds of Catmull-Clark
	/// subdivision applied *before* `open_loops` (for finer cutout placement without
	/// increasing the base cage resolution), optional Catmull-Clark subdivision (`subdivide`),
	/// optional OpenSubdiv semi-sharp edge creases (`creases`: `(a, b, sharpness)` where each
	/// subdivision level decrements `sharpness` by `1.0`), and area-weighted smooth vertex normals.
	register(
		env,
		"quad_mesh",
		vec![
			Parameter {
				name: nospan("vertices"),
				ty: nospan(Vec::<vec3>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("quads"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(
					Type::anonymous(TypeKind::Record(vec![
						("a", nospan(i64::expected_type())),
						("b", nospan(i64::expected_type())),
						("c", nospan(i64::expected_type())),
						("d", nospan(i64::expected_type())),
					])),
				))))),
				default: None,
			},
			Parameter {
				name: nospan("loops"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(
					Type::anonymous(TypeKind::Record(vec![
						("center", nospan(vec3::expected_type())),
						("radii", nospan(vec3::expected_type())),
						("rings", nospan(i64::expected_type())),
						("scale", nospan(f32::expected_type())),
					])),
				))))),
				default: Some(nospan(crate::ast::Expr::List(Vec::new()))),
			},
			Parameter {
				name: nospan("subdivide"),
				ty: nospan(i64::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(0))),
			},
			Parameter {
				name: nospan("color"),
				ty: nospan(rgb3::expected_type()),
				default: Some(nospan(crate::ast::Expr::Record(vec![
					("r", nospan(crate::ast::Expr::Float(0.7))),
					("g", nospan(crate::ast::Expr::Float(0.7))),
					("b", nospan(crate::ast::Expr::Float(0.7))),
				]))),
			},
			Parameter {
				name: nospan("name"),
				ty: nospan(String::expected_type()),
				default: Some(nospan(crate::ast::Expr::String(String::new()))),
			},
			Parameter {
				name: nospan("creases"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(
					Type::anonymous(TypeKind::Record(vec![
						("a", nospan(i64::expected_type())),
						("b", nospan(i64::expected_type())),
						("sharpness", nospan(f32::expected_type())),
					])),
				))))),
				default: Some(nospan(crate::ast::Expr::List(Vec::new()))),
			},
			Parameter {
				name: nospan("open_loops"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(
					Type::anonymous(TypeKind::Record(vec![
						("center", nospan(vec3::expected_type())),
						("radii", nospan(vec3::expected_type())),
						("rings", nospan(i64::expected_type())),
						("scale", nospan(f32::expected_type())),
						("depth", nospan(f32::expected_type())),
						("crease", nospan(f32::expected_type())),
					])),
				))))),
				default: Some(nospan(crate::ast::Expr::List(Vec::new()))),
			},
			Parameter {
				name: nospan("open_loops_subdivide"),
				ty: nospan(i64::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(0))),
			},
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let vertices_raw = args.get::<Vec<vec3>>("vertices")?;
			let quads_val = args.get::<Vec<Value>>("quads")?;
			let loops_val = args.get_or::<Vec<Value>>("loops", Vec::new())?;
			let subdivide_steps = args.get_or::<i64>("subdivide", 0)?.clamp(0, 5) as usize;
			let color_val = args.get_or::<rgb3>("color", rgb3([0.7, 0.7, 0.7]))?;
			let name = args.get_or::<String>("name", String::new())?;
			let creases_val = args.get_or::<Vec<Value>>("creases", Vec::new())?;
			let open_loops_val = args.get_or::<Vec<Value>>("open_loops", Vec::new())?;
			let open_loops_subdivide = args
				.get_or::<i64>("open_loops_subdivide", 0)?
				.clamp(0, subdivide_steps as i64) as usize;
			let call_span = args.call_span;

			let mut positions: Vec<[f32; 3]> = vertices_raw.iter().map(|v| v.0).collect();
			let initial_vertex_count = positions.len();
			let mut quads: Vec<[usize; 4]> = Vec::with_capacity(quads_val.len());
			for item in &quads_val {
				let fields = match item {
					Value::Record(map) => map,
					other => {
						return Err(TypeError::Mismatch {
							expected: nospan(Type::anonymous(TypeKind::Record(vec![
								("a", nospan(i64::expected_type())),
								("b", nospan(i64::expected_type())),
								("c", nospan(i64::expected_type())),
								("d", nospan(i64::expected_type())),
							]))),
							actual: Spanned::new(other.type_of(), call_span),
						});
					},
				};
				let a = extract::<i64>(fields, "a", call_span)?;
				let b = extract::<i64>(fields, "b", call_span)?;
				let c = extract::<i64>(fields, "c", call_span)?;
				let d = extract::<i64>(fields, "d", call_span)?;
				for index in [a, b, c, d] {
					if index < 0 || index as usize >= initial_vertex_count {
						return Err(TypeError::Mismatch {
							expected: nospan(i64::expected_type()),
							actual: nospan(i64::expected_type()),
						});
					}
				}
				quads.push([a as usize, b as usize, c as usize, d as usize]);
			}

			// Declarative concentric quad O-loop insets: one pass per region in `loops`.
			// Inserts closed quad rings with exact valence-3/5 extraordinary corners — zero chaining.
			for loop_item in &loops_val {
				let fields = match loop_item {
					Value::Record(map) => map,
					other => {
						return Err(TypeError::Mismatch {
							expected: nospan(Type::anonymous(TypeKind::Record(vec![
								("center", nospan(vec3::expected_type())),
								("radii", nospan(vec3::expected_type())),
								("rings", nospan(i64::expected_type())),
								("scale", nospan(f32::expected_type())),
							]))),
							actual: Spanned::new(other.type_of(), call_span),
						});
					},
				};
				let center = extract::<vec3>(fields, "center", call_span)?.0;
				let radii = extract::<vec3>(fields, "radii", call_span)?.0;
				let rings = extract::<i64>(fields, "rings", call_span)?.clamp(0, 6) as usize;
				let scale = extract::<f32>(fields, "scale", call_span)?.clamp(0.15, 0.95);
				if rings == 0 {
					continue;
				}
				let rx = radii[0].max(1e-5);
				let ry = radii[1].max(1e-5);
				let rz = radii[2].max(1e-5);

				// Select non-degenerate quads whose centroid falls inside the ellipsoidal region.
				let selected: Vec<usize> = quads
					.iter()
					.enumerate()
					.filter_map(|(fi, q)| {
						if q[0] == q[3] || q[2] == q[3] {
							return None;
						}
						let mut cx = 0.0f32;
						let mut cy = 0.0f32;
						let mut cz = 0.0f32;
						for &vi in q {
							cx += positions[vi][0];
							cy += positions[vi][1];
							cz += positions[vi][2];
						}
						let dx = (cx * 0.25 - center[0]) / rx;
						let dy = (cy * 0.25 - center[1]) / ry;
						let dz = (cz * 0.25 - center[2]) / rz;
						if dx * dx + dy * dy + dz * dz <= 1.0 {
							Some(fi)
						} else {
							None
						}
					})
					.collect();
				if selected.is_empty() {
					continue;
				}

				for _ in 0..rings {
					let mut directed: std::collections::HashSet<(usize, usize)> =
						std::collections::HashSet::with_capacity(selected.len() * 4);
					for &fi in &selected {
						let q = quads[fi];
						for corner in 0..4 {
							let u = q[corner];
							let v = q[(corner + 1) % 4];
							if u != v {
								directed.insert((u, v));
							}
						}
					}
					let boundary_edges: Vec<(usize, usize)> = directed
						.iter()
						.copied()
						.filter(|&(u, v)| !directed.contains(&(v, u)))
						.collect();
					if boundary_edges.is_empty() {
						break;
					}

					// Compute centroid of the boundary loop so inner rings scale cleanly inward.
					let mut boundary_verts: std::collections::HashSet<usize> =
						std::collections::HashSet::with_capacity(boundary_edges.len());
					for &(u, v) in &boundary_edges {
						boundary_verts.insert(u);
						boundary_verts.insert(v);
					}
					let mut b_center = [0.0f32; 3];
					for &vi in &boundary_verts {
						b_center[0] += positions[vi][0];
						b_center[1] += positions[vi][1];
						b_center[2] += positions[vi][2];
					}
					let inv_b = 1.0 / boundary_verts.len() as f32;
					b_center[0] *= inv_b;
					b_center[1] *= inv_b;
					b_center[2] *= inv_b;

					let mut sorted_bv: Vec<usize> = boundary_verts.into_iter().collect();
					sorted_bv.sort_unstable();
					let mut remap: std::collections::HashMap<usize, usize> =
						std::collections::HashMap::with_capacity(sorted_bv.len());
					for vi in sorted_bv {
						let p = positions[vi];
						let new_p = [
							b_center[0] + (p[0] - b_center[0]) * scale,
							b_center[1] + (p[1] - b_center[1]) * scale,
							b_center[2] + (p[2] - b_center[2]) * scale,
						];
						let new_idx = positions.len();
						positions.push(new_p);
						remap.insert(vi, new_idx);
					}

					// Shrink selected interior patch to use the new inner vertices.
					for &fi in &selected {
						for slot in &mut quads[fi] {
							if let Some(&mapped) = remap.get(slot) {
								*slot = mapped;
							}
						}
					}

					// Stitch closed outward-facing quad O-ring from outer boundary to inner boundary.
					for (u, v) in boundary_edges {
						quads.push([u, v, remap[&v], remap[&u]]);
					}
				}
			}

			let mut edge_sharpness: std::collections::HashMap<(usize, usize), f32> =
				std::collections::HashMap::with_capacity(creases_val.len());
			for item in &creases_val {
				if let Value::Record(map) = item {
					let a = extract::<i64>(map, "a", call_span)?;
					let b = extract::<i64>(map, "b", call_span)?;
					let sharpness = extract::<f32>(map, "sharpness", call_span)?.max(0.0);
					if a >= 0 && b >= 0 && a != b && sharpness > 0.0 {
						let (u, v) = (a as usize, b as usize);
						let key = if u < v { (u, v) } else { (v, u) };
						edge_sharpness.insert(key, sharpness);
					}
				}
			}

			let subdivide_once = |positions: &mut Vec<[f32; 3]>,
			                      quads: &mut Vec<[usize; 4]>,
			                      edge_sharpness: &mut std::collections::HashMap<(usize, usize), f32>| {
				let nv = positions.len();
				let nf = quads.len();
				let mut face_points = Vec::with_capacity(nf);
				let mut edge_map: std::collections::HashMap<(usize, usize), Vec<usize>> =
					std::collections::HashMap::with_capacity(nf * 2);
				let mut vertex_faces: Vec<Vec<usize>> = vec![Vec::new(); nv];
				for (fi, q) in quads.iter().enumerate() {
					let mut fp = [0.0f32; 3];
					for &vi in q {
						fp[0] += positions[vi][0];
						fp[1] += positions[vi][1];
						fp[2] += positions[vi][2];
						vertex_faces[vi].push(fi);
					}
					face_points.push([fp[0] * 0.25, fp[1] * 0.25, fp[2] * 0.25]);
					for corner in 0..4 {
						let u = q[corner];
						let v = q[(corner + 1) % 4];
						if u == v {
							continue;
						}
						let key = if u < v { (u, v) } else { (v, u) };
						edge_map.entry(key).or_default().push(fi);
					}
				}

				let mut edge_index: std::collections::HashMap<(usize, usize), usize> =
					std::collections::HashMap::with_capacity(edge_map.len());
				let mut edge_points = Vec::with_capacity(edge_map.len());
				let mut vertex_edges: Vec<Vec<(usize, bool, f32)>> = vec![Vec::new(); nv];
				for (&(u, v), adj_faces) in &edge_map {
					let ei = edge_points.len();
					edge_index.insert((u, v), ei);
					let is_boundary = adj_faces.len() == 1;
					let sharp = edge_sharpness.get(&(u, v)).copied().unwrap_or(0.0);
					let sharp_ep = [
						(positions[u][0] + positions[v][0]) * 0.5,
						(positions[u][1] + positions[v][1]) * 0.5,
						(positions[u][2] + positions[v][2]) * 0.5,
					];
					let ep = if adj_faces.len() == 2 {
						let f0 = face_points[adj_faces[0]];
						let f1 = face_points[adj_faces[1]];
						let smooth_ep = [
							(positions[u][0] + positions[v][0] + f0[0] + f1[0]) * 0.25,
							(positions[u][1] + positions[v][1] + f0[1] + f1[1]) * 0.25,
							(positions[u][2] + positions[v][2] + f0[2] + f1[2]) * 0.25,
						];
						if sharp > 0.0 {
							let w = sharp.min(1.0);
							[
								smooth_ep[0] + (sharp_ep[0] - smooth_ep[0]) * w,
								smooth_ep[1] + (sharp_ep[1] - smooth_ep[1]) * w,
								smooth_ep[2] + (sharp_ep[2] - smooth_ep[2]) * w,
							]
						} else {
							smooth_ep
						}
					} else {
						sharp_ep
					};
					edge_points.push(ep);
					vertex_edges[u].push((v, is_boundary, sharp));
					vertex_edges[v].push((u, is_boundary, sharp));
				}

				let mut new_positions = vec![[0.0f32; 3]; nv + nf + edge_points.len()];
				for vi in 0..nv {
					let boundary_neighbors: Vec<usize> = vertex_edges[vi]
						.iter()
						.filter_map(|&(other, is_b, _)| if is_b { Some(other) } else { None })
						.collect();
					if boundary_neighbors.len() >= 2 {
						let p = positions[vi];
						let n0 = positions[boundary_neighbors[0]];
						let n1 = positions[boundary_neighbors[1]];
						new_positions[vi] = [
							(6.0 * p[0] + n0[0] + n1[0]) * 0.125,
							(6.0 * p[1] + n0[1] + n1[1]) * 0.125,
							(6.0 * p[2] + n0[2] + n1[2]) * 0.125,
						];
					} else if !vertex_faces[vi].is_empty() && !vertex_edges[vi].is_empty() {
						let n_f = vertex_faces[vi].len() as f32;
						let n_e = vertex_edges[vi].len() as f32;
						let mut f_avg = [0.0f32; 3];
						for &fi in &vertex_faces[vi] {
							f_avg[0] += face_points[fi][0];
							f_avg[1] += face_points[fi][1];
							f_avg[2] += face_points[fi][2];
						}
						let mut r_avg = [0.0f32; 3];
						for &(other, _, _) in &vertex_edges[vi] {
							r_avg[0] += (positions[vi][0] + positions[other][0]) * 0.5;
							r_avg[1] += (positions[vi][1] + positions[other][1]) * 0.5;
							r_avg[2] += (positions[vi][2] + positions[other][2]) * 0.5;
						}
						let p = positions[vi];
						let smooth_pos = [
							(f_avg[0] / n_f + 2.0 * (r_avg[0] / n_e) + (n_e - 3.0) * p[0]) / n_e,
							(f_avg[1] / n_f + 2.0 * (r_avg[1] / n_e) + (n_e - 3.0) * p[1]) / n_e,
							(f_avg[2] / n_f + 2.0 * (r_avg[2] / n_e) + (n_e - 3.0) * p[2]) / n_e,
						];
						let sharp_neighbors: Vec<(usize, f32)> = vertex_edges[vi]
							.iter()
							.filter_map(|&(other, _, s)| if s > 0.0 { Some((other, s)) } else { None })
							.collect();
						if sharp_neighbors.len() == 2 {
							let (n0_i, s0) = sharp_neighbors[0];
							let (n1_i, s1) = sharp_neighbors[1];
							let n0 = positions[n0_i];
							let n1 = positions[n1_i];
							let crease_pos = [
								(6.0 * p[0] + n0[0] + n1[0]) * 0.125,
								(6.0 * p[1] + n0[1] + n1[1]) * 0.125,
								(6.0 * p[2] + n0[2] + n1[2]) * 0.125,
							];
							let w = (0.5 * (s0 + s1)).min(1.0);
							new_positions[vi] = [
								smooth_pos[0] + (crease_pos[0] - smooth_pos[0]) * w,
								smooth_pos[1] + (crease_pos[1] - smooth_pos[1]) * w,
								smooth_pos[2] + (crease_pos[2] - smooth_pos[2]) * w,
							];
						} else if sharp_neighbors.len() >= 3 {
							let avg_s = sharp_neighbors.iter().map(|&(_, s)| s).sum::<f32>()
								/ sharp_neighbors.len() as f32;
							let w = avg_s.min(1.0);
							new_positions[vi] = [
								smooth_pos[0] + (p[0] - smooth_pos[0]) * w,
								smooth_pos[1] + (p[1] - smooth_pos[1]) * w,
								smooth_pos[2] + (p[2] - smooth_pos[2]) * w,
							];
						} else {
							new_positions[vi] = smooth_pos;
						}
					} else {
						new_positions[vi] = positions[vi];
					}
				}
				let face_base = nv;
				let edge_base = nv + nf;
				for (fi, fp) in face_points.iter().enumerate() {
					new_positions[face_base + fi] = *fp;
				}
				for (ei, ep) in edge_points.iter().enumerate() {
					new_positions[edge_base + ei] = *ep;
				}

				// Propagate decremented OpenSubdiv semi-sharp crease weights onto child edges.
				let mut next_edge_sharpness: std::collections::HashMap<(usize, usize), f32> =
					std::collections::HashMap::with_capacity(edge_sharpness.len() * 2);
				for (&(u, v), &s) in edge_sharpness.iter() {
					let child_s = (s - 1.0).max(0.0);
					if child_s > 0.0 {
						if let Some(&e_idx) = edge_index.get(&(u, v)) {
							let ei = edge_base + e_idx;
							let k0 = if u < ei { (u, ei) } else { (ei, u) };
							let k1 = if v < ei { (v, ei) } else { (ei, v) };
							next_edge_sharpness.insert(k0, child_s);
							next_edge_sharpness.insert(k1, child_s);
						}
					}
				}
				*edge_sharpness = next_edge_sharpness;

				let mut new_quads = Vec::with_capacity(nf * 4);
				let lookup = |u: usize, v: usize| -> usize {
					let key = if u < v { (u, v) } else { (v, u) };
					edge_base + edge_index[&key]
				};
				for (fi, q) in quads.iter().enumerate() {
					let fp = face_base + fi;
					let [a, b, c, d] = *q;
					if a == d {
						// Preserve pole triangles cleanly without zero-area duplicates.
						let eab = lookup(a, b);
						let ebc = lookup(b, c);
						let eca = lookup(c, a);
						new_quads.push([a, eab, fp, eca]);
						new_quads.push([eab, b, ebc, fp]);
						new_quads.push([fp, ebc, c, eca]);
					} else if c == d {
						let eab = lookup(a, b);
						let ebc = lookup(b, c);
						let eca = lookup(c, a);
						new_quads.push([a, eab, fp, eca]);
						new_quads.push([eab, b, ebc, fp]);
						new_quads.push([fp, ebc, c, eca]);
					} else {
						let eab = lookup(a, b);
						let ebc = lookup(b, c);
						let ecd = lookup(c, d);
						let eda = lookup(d, a);
						new_quads.push([a, eab, fp, eda]);
						new_quads.push([eab, b, ebc, fp]);
						new_quads.push([fp, ebc, c, ecd]);
						new_quads.push([eda, fp, ecd, d]);
					}
				}
				*positions = new_positions;
				*quads = new_quads;
			};

			// Optionally subdivide before cutting `open_loops` so cutouts snap to a finer grid.
			for _ in 0..open_loops_subdivide {
				subdivide_once(&mut positions, &mut quads, &mut edge_sharpness);
			}

			// Pure-quad topological openings (`open_loops`): inset concentric O-rings, push them
			// inward along `-patch_normal`, crease the outer rim edges, and drop the innermost patch
			// so openings subdivide cleanly with zero `cut_by_field` slivers.
			let mut removed_faces: std::collections::HashSet<usize> = std::collections::HashSet::new();
			for loop_item in &open_loops_val {
				let Value::Record(fields) = loop_item else {
					continue;
				};
				let center = extract::<vec3>(fields, "center", call_span)?.0;
				let radii = extract::<vec3>(fields, "radii", call_span)?.0;
				let rings = extract::<i64>(fields, "rings", call_span)?.clamp(1, 6) as usize;
				let scale = extract::<f32>(fields, "scale", call_span)?.clamp(0.15, 0.95);
				let depth = extract::<f32>(fields, "depth", call_span)?;
				let crease = extract::<f32>(fields, "crease", call_span)?.max(0.0);
				let rx = radii[0].max(1e-5);
				let ry = radii[1].max(1e-5);
				let rz = radii[2].max(1e-5);

				let selected: Vec<usize> = quads
					.iter()
					.enumerate()
					.filter_map(|(fi, q)| {
						if removed_faces.contains(&fi) || q[0] == q[3] || q[2] == q[3] {
							return None;
						}
						let mut cx = 0.0f32;
						let mut cy = 0.0f32;
						let mut cz = 0.0f32;
						for &vi in q {
							cx += positions[vi][0];
							cy += positions[vi][1];
							cz += positions[vi][2];
						}
						let dx = (cx * 0.25 - center[0]) / rx;
						let dy = (cy * 0.25 - center[1]) / ry;
						let dz = (cz * 0.25 - center[2]) / rz;
						if dx * dx + dy * dy + dz * dz <= 1.0 {
							Some(fi)
						} else {
							None
						}
					})
					.collect();
				if selected.is_empty() {
					continue;
				}

				// Compute area-weighted patch normal so `depth` pushes cleanly inward.
				let mut patch_n = [0.0f32; 3];
				for &fi in &selected {
					let [a, b, c, d] = quads[fi];
					let pa = positions[a];
					let pb = positions[b];
					let pc = positions[c];
					let pd = positions[d];
					let e1 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
					let e2 = [pd[0] - pb[0], pd[1] - pb[1], pd[2] - pb[2]];
					patch_n[0] += e1[1] * e2[2] - e1[2] * e2[1];
					patch_n[1] += e1[2] * e2[0] - e1[0] * e2[2];
					patch_n[2] += e1[0] * e2[1] - e1[1] * e2[0];
				}
				let pn_len = (patch_n[0] * patch_n[0] + patch_n[1] * patch_n[1] + patch_n[2] * patch_n[2]).sqrt();
				let normal = if pn_len > 1e-6 {
					[patch_n[0] / pn_len, patch_n[1] / pn_len, patch_n[2] / pn_len]
				} else {
					[0.0, 0.0, 1.0]
				};
				let step_push = -depth / rings as f32;

				for ring_idx in 0..rings {
					let mut directed: std::collections::HashSet<(usize, usize)> =
						std::collections::HashSet::with_capacity(selected.len() * 4);
					for &fi in &selected {
						let q = quads[fi];
						for corner in 0..4 {
							let u = q[corner];
							let v = q[(corner + 1) % 4];
							if u != v {
								directed.insert((u, v));
							}
						}
					}
					let boundary_edges: Vec<(usize, usize)> = directed
						.iter()
						.copied()
						.filter(|&(u, v)| !directed.contains(&(v, u)))
						.collect();
					if boundary_edges.is_empty() {
						break;
					}
					if ring_idx == 0 && crease > 0.0 {
						for &(u, v) in &boundary_edges {
							let key = if u < v { (u, v) } else { (v, u) };
							edge_sharpness.insert(key, crease);
						}
					}

					let mut boundary_verts: std::collections::HashSet<usize> =
						std::collections::HashSet::with_capacity(boundary_edges.len());
					for &(u, v) in &boundary_edges {
						boundary_verts.insert(u);
						boundary_verts.insert(v);
					}
					let mut b_center = [0.0f32; 3];
					for &vi in &boundary_verts {
						b_center[0] += positions[vi][0];
						b_center[1] += positions[vi][1];
						b_center[2] += positions[vi][2];
					}
					let inv_b = 1.0 / boundary_verts.len() as f32;
					b_center[0] *= inv_b;
					b_center[1] *= inv_b;
					b_center[2] *= inv_b;

					let mut sorted_bv: Vec<usize> = boundary_verts.into_iter().collect();
					sorted_bv.sort_unstable();
					let mut remap: std::collections::HashMap<usize, usize> =
						std::collections::HashMap::with_capacity(sorted_bv.len());
					for vi in sorted_bv {
						let p = positions[vi];
						let new_p = [
							b_center[0] + (p[0] - b_center[0]) * scale + normal[0] * step_push,
							b_center[1] + (p[1] - b_center[1]) * scale + normal[1] * step_push,
							b_center[2] + (p[2] - b_center[2]) * scale + normal[2] * step_push,
						];
						let new_idx = positions.len();
						positions.push(new_p);
						remap.insert(vi, new_idx);
					}

					for &fi in &selected {
						for slot in &mut quads[fi] {
							if let Some(&mapped) = remap.get(slot) {
								*slot = mapped;
							}
						}
					}
					for (u, v) in boundary_edges {
						quads.push([u, v, remap[&v], remap[&u]]);
					}
				}

				for &fi in &selected {
					removed_faces.insert(fi);
				}
			}
			if !removed_faces.is_empty() {
				quads = quads
					.into_iter()
					.enumerate()
					.filter_map(|(fi, q)| if removed_faces.contains(&fi) { None } else { Some(q) })
					.collect();
			}

			// Remaining exact O(N) Catmull-Clark subdivision rounds (handles interior, boundary,
			// extraordinary vertices, and OpenSubdiv semi-sharp edge creases).
			for _ in open_loops_subdivide..subdivide_steps {
				subdivide_once(&mut positions, &mut quads, &mut edge_sharpness);
			}

			let vertex_count = positions.len();
			let mut indices = Vec::with_capacity(quads.len() * 2);
			for &[a, b, c, d] in &quads {
				if a != b && b != c && c != a {
					indices.push([a as u32, b as u32, c as u32]);
				}
				if a != c && c != d && d != a {
					indices.push([a as u32, c as u32, d as u32]);
				}
			}
			let zones = Vec::new();

			let normals = vec![[0.0, 1.0, 0.0]; vertex_count];
			let colors = vec![color_val.0; vertex_count];
			let uvs = vec![[0.0, 0.0]; vertex_count];
			let mut material = crate::surface::PbrMaterial::default();
			if !name.is_empty() {
				material.name = Some(name);
			}
			let mut surface = Surface {
				submeshes: vec![crate::surface::SubMesh {
					positions,
					normals,
					tangents: Vec::new(),
					colors,
					uvs,
					biome_weights: Vec::new(),
					joints: Vec::new(),
					weights: Vec::new(),
					skin_index: None,
					indices,
					material,
					texture: None,
					sdf_info: None,
					instance_transforms: Vec::new(),
					instance_colors: Vec::new(),
					instance_normals: Vec::new(),
					instance_joints: Vec::new(),
					instance_weights: Vec::new(),
					zones,
				}],
				joints: Vec::new(),
				skins: Vec::new(),
				placements: Vec::new(),
			};
			surface.recompute_smooth_normals();
			Ok(Value::Surface(Rc::new(surface)))
		},
	);

	/// Extrudes closed open-boundary loops of `surface` whose centroids lie inside `[min, max]`
	/// inward along `-dir` (where `dir` is normalized `direction` if non-zero, else the loop's
	/// average vertex normal) by `depth`, optionally shrinking toward each loop centroid by `inset`
	/// over `steps` rings, and optionally capping the innermost ring (`cap: true`).
	register(
		env,
		"extrude_loop",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("depth"),
				ty: nospan(f32::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("inset"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.0))),
			},
			Parameter {
				name: nospan("steps"),
				ty: nospan(i64::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(1))),
			},
			Parameter {
				name: nospan("direction"),
				ty: nospan(vec3::expected_type()),
				default: Some(nospan(crate::ast::Expr::Record(vec![
					("x", nospan(crate::ast::Expr::Float(0.0))),
					("y", nospan(crate::ast::Expr::Float(0.0))),
					("z", nospan(crate::ast::Expr::Float(0.0))),
				]))),
			},
			Parameter {
				name: nospan("cap"),
				ty: nospan(bool::expected_type()),
				default: Some(nospan(crate::ast::Expr::Bool(false))),
			},
			Parameter {
				name: nospan("min"),
				ty: nospan(vec3::expected_type()),
				default: Some(nospan(crate::ast::Expr::Record(vec![
					("x", nospan(crate::ast::Expr::Float(-1000.0))),
					("y", nospan(crate::ast::Expr::Float(-1000.0))),
					("z", nospan(crate::ast::Expr::Float(-1000.0))),
				]))),
			},
			Parameter {
				name: nospan("max"),
				ty: nospan(vec3::expected_type()),
				default: Some(nospan(crate::ast::Expr::Record(vec![
					("x", nospan(crate::ast::Expr::Float(1000.0))),
					("y", nospan(crate::ast::Expr::Float(1000.0))),
					("z", nospan(crate::ast::Expr::Float(1000.0))),
				]))),
			},
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let depth = args.get::<f32>("depth")?;
			let inset = args.get_or("inset", 0.0f32)?;
			let steps = args.get_or::<i64>("steps", 1)?.clamp(1, 32) as usize;
			let direction = args.get_or("direction", vec3([0.0, 0.0, 0.0]))?;
			let cap = args.get_or("cap", false)?;
			let min_bound = args.get_or("min", vec3([-1000.0, -1000.0, -1000.0]))?;
			let max_bound = args.get_or("max", vec3([1000.0, 1000.0, 1000.0]))?;
			Ok(Value::Surface(Rc::new(surface.extrude_loop(
				depth,
				inset,
				steps,
				direction.0,
				cap,
				min_bound.0,
				max_bound.0,
			))))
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

	io::register_io(env);
	sweep_rail::register_sweep_rail(env);
	#[cfg(feature = "full")]
	sdf::register_sdf(env);
}
