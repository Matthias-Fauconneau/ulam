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
use super::vec3;
use crate::surface::Surface;

#[allow(unused_doc_comments)] // `///` lines above `register(...)` are extracted by `docs.rs` for `ulam --builtins`.
pub(super) fn register_regions<'t>(env: &mut Environment<'t>) {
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


}
