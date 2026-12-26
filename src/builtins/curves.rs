use std::rc::Rc;
use crate::{
	eval::{
		Value, Environment, EvaluatedArg, FromValue, Result,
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
use crate::{
	frame::Frame,
	cubic_path::CubicPath,
	surface::Surface,
};

#[allow(unused_doc_comments)] // `///` lines above `register(...)` are extracted by `docs.rs` for `ulam --builtins`.
pub(super) fn register_curves<'t>(env: &mut Environment<'t>) {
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


}
