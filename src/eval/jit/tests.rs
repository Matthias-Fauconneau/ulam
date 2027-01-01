use super::*;
	use crate::{builtins::register_std_builtins, eval::Environment, parser::parser};
	use chumsky::Parser;

	fn eval_closure_pair<'t>(program: &'t crate::ast::Program<'t>, fn_name: &'t str, arg: Value<'t>) -> (f32, f32) {
		let mut env = Environment::new_root();
		register_std_builtins(&mut env);
		env.load_program(program).expect("load_program");
		let closure = env.invoke_entry(fn_name, program.span, &[]).expect("entry");
		let compiled = compile_closure(&closure).expect("closure should JIT-compile");
		assert_eq!(compiled.input_slots(), 3);
		assert_eq!(compiled.float_output_slots(), Some(1));

		let sx = compiled.record_float_field_slot(0, "x").unwrap();
		let sy = compiled.record_float_field_slot(0, "y").unwrap();
		let sz = compiled.record_float_field_slot(0, "z").unwrap();
		let Value::Record(ref fields) = arg else { panic!("expected record") };
		let mut slots = [0u64; 3];
		for (k, v) in fields.iter() {
			let Value::Float(f) = v else { panic!("expected float") };
			let idx = match *k {
				"x" => sx,
				"y" => sy,
				"z" => sz,
				_ => panic!("unexpected field"),
			};
			slots[idx] = f.to_bits() as u64;
		}
		compiled.call_raw(&mut slots);
		let jit_out = f32::from_bits(slots[0] as u32);

		let interp_val = env
			.invoke_callable(
				Spanned::new(closure, program.span),
				&[EvaluatedArg { name: None, value: Spanned::new(arg, program.span), span: program.span }],
				program.span,
			)
			.expect("interp");
		let Value::Float(interp_out) = interp_val else { panic!("expected float") };
		(jit_out, interp_out)
	}

	#[test]
	fn test_jit_record_global_and_noise() {
		let src = r#"
			fn make_fn() -> fn((x: float, y: float, z: float)) -> float {
				offset = (x: 1.5, y: -0.5, z: 2.25);
				fn(p: (x: float, y: float, z: float)) -> float {
					dx = p.x - offset.x;
					dy = p.y - offset.y;
					dz = p.z - offset.z;
					n3 = noise(7, dx * 2.0, dy * 2.0, dz * 2.0);
					n2 = noise(11, p.x * 3.0, p.y * 3.0);
					sqrt(dx * dx + dy * dy + dz * dz) + n3 * 0.1 + n2 * 0.05
				}
			}
		"#;
		let p = Value::Record(Rc::new(vec![
			("x", Value::Float(0.75)),
			("y", Value::Float(0.25)),
			("z", Value::Float(1.1)),
		]));
		let (program, errors) = parser().parse(src).into_output_errors();
		assert!(errors.is_empty(), "parse errors: {:?}", errors);
		let program = program.expect("program");
		let (jit, interp) = eval_closure_pair(&program, "make_fn", p);
		assert!((jit - interp).abs() < 1e-6, "jit={jit} interp={interp}");
	}

	#[test]
	fn test_jit_sdf_spline() {
		let src = r#"
			fn make_fn() -> fn((x: float, y: float, z: float)) -> float {
				c = catmull_rom([
					(x: 0.0, y: 0.0, z: 0.0),
					(x: 0.2, y: 0.5, z: -0.3),
					(x: 0.0, y: 1.0, z: -0.6),
				]);
				fn(p: (x: float, y: float, z: float)) -> float {
					sdf_tube(p, c, fn(t: float) -> float { 0.2 - 0.15 * t + 0.04 * sin(t * 3.14159) }, 6)
				}
			}
		"#;
		let p = Value::Record(Rc::new(vec![
			("x", Value::Float(0.15)),
			("y", Value::Float(0.45)),
			("z", Value::Float(-0.2)),
		]));
		let (program, errors) = parser().parse(src).into_output_errors();
		assert!(errors.is_empty(), "parse errors: {:?}", errors);
		let program = program.expect("program");
		let (jit, interp) = eval_closure_pair(&program, "make_fn", p);
		assert!((jit - interp).abs() < 1e-6, "jit={jit} interp={interp}");
	}

	#[test]
	fn test_jit_eval_frame() {
		let src = r#"
			fn make_fn() -> fn((x: float, y: float, z: float)) -> float {
				c = catmull_rom([
					(x: 0.0, y: 0.0, z: 0.0),
					(x: 0.2, y: 0.5, z: -0.3),
					(x: 0.0, y: 1.0, z: -0.6),
				]);
				fn(p: (x: float, y: float, z: float)) -> float {
					f = eval_frame(curve: c, t: p.x);
					g = eval_tangent_frame(c, p.y);
					f.position.y
						+ f.right.x
						+ f.up.z
						+ f.forward.x
						+ f.scale.x
						+ g.position.z
						+ g.right.y
						+ g.forward.z
				}
			}
		"#;
		let p = Value::Record(Rc::new(vec![
			("x", Value::Float(0.35)),
			("y", Value::Float(0.62)),
			("z", Value::Float(0.1)),
		]));
		let (program, errors) = parser().parse(src).into_output_errors();
		assert!(errors.is_empty(), "parse errors: {:?}", errors);
		let program = program.expect("program");
		let (jit, interp) = eval_closure_pair(&program, "make_fn", p);
		assert!((jit - interp).abs() < 1e-5, "jit={jit} interp={interp}");
	}

	#[test]
	fn test_jit_eval_frame_through_user_fn() {
		let src = r#"
			fn frame_at(curve: CubicPath, t: float) -> (position: (x: float, y: float, z: float), right: (x: float, y: float, z: float), up: (x: float, y: float, z: float), forward: (x: float, y: float, z: float), scale: (x: float, y: float, z: float)) {
				f = eval_frame(curve, t);
				(
					position: f.position,
					right: f.right,
					up: f.up,
					forward: f.forward,
					scale: f.scale,
				)
			}
			fn make_fn() -> fn((x: float, y: float, z: float)) -> float {
				c = catmull_rom([
					(x: 0.0, y: 0.0, z: 0.0),
					(x: 0.2, y: 0.5, z: -0.3),
					(x: 0.0, y: 1.0, z: -0.6),
				]);
				fn(p: (x: float, y: float, z: float)) -> float {
					f = frame_at(c, p.x);
					f.position.y + f.right.x + f.forward.z + f.scale.y
				}
			}
		"#;
		let p = Value::Record(Rc::new(vec![
			("x", Value::Float(0.35)),
			("y", Value::Float(0.62)),
			("z", Value::Float(0.1)),
		]));
		let (program, errors) = parser().parse(src).into_output_errors();
		assert!(errors.is_empty(), "parse errors: {:?}", errors);
		let program = program.expect("program");
		let (jit, interp) = eval_closure_pair(&program, "make_fn", p);
		assert!((jit - interp).abs() < 1e-5, "jit={jit} interp={interp}");
	}

	#[test]
	fn test_jit_sdf_bounded() {
		let src = r#"
			fn make_fn() -> fn((x: float, y: float, z: float)) -> float {
				fn(p: (x: float, y: float, z: float)) -> float {
					sdf_bounded(
						p,
						(x: 1.0, y: 0.0, z: 0.0),
						0.5,
						fn(q: (x: float, y: float, z: float)) -> float {
							dx = q.x - 1.0;
							sqrt(dx * dx + q.y * q.y + q.z * q.z) - 0.25
						},
						0.1
					)
				}
			}
		"#;
		let (program, errors) = parser().parse(src).into_output_errors();
		assert!(errors.is_empty(), "parse errors: {:?}", errors);
		let program = program.expect("program");
		for px in [1.1f32, 2.5f32, -0.5f32] {
			let p = Value::Record(Rc::new(vec![
				("x", Value::Float(px)),
				("y", Value::Float(0.0)),
				("z", Value::Float(0.0)),
			]));
			let (jit, interp) = eval_closure_pair(&program, "make_fn", p);
			assert!((jit - interp).abs() < 1e-5, "px={px} jit={jit} interp={interp}");
		}
	}

	#[test]
	fn test_jit_sdf_bounded_box() {
		let src = r#"
			fn make_fn() -> fn((x: float, y: float, z: float)) -> float {
				fn(p: (x: float, y: float, z: float)) -> float {
					sdf_bounded_box(
						p,
						(x: -0.5, y: 0.0, z: -0.5),
						(x: 0.5, y: 0.4, z: 0.5),
						fn(q: (x: float, y: float, z: float)) -> float {
							sqrt(q.x * q.x + q.y * q.y + q.z * q.z) - 0.2
						},
						0.08
					)
				}
			}
		"#;
		let (program, errors) = parser().parse(src).into_output_errors();
		assert!(errors.is_empty(), "parse errors: {:?}", errors);
		let program = program.expect("program");
		for (px, py, pz) in [(0.1f32, 0.1f32, 0.0f32), (2.0f32, 0.2f32, 0.0f32), (0.0f32, -1.0f32, 0.0f32)] {
			let p = Value::Record(Rc::new(vec![
				("x", Value::Float(px)),
				("y", Value::Float(py)),
				("z", Value::Float(pz)),
			]));
			let (jit, interp) = eval_closure_pair(&program, "make_fn", p);
			assert!((jit - interp).abs() < 1e-5, "p=({px},{py},{pz}) jit={jit} interp={interp}");
		}
	}

	#[test]
	fn test_jit_auto_aabb_guard_union_smin_max() {
		let src = r#"
			fn min_f(a: float, b: float) -> float = if a < b { a } else { b };
			fn max_f(a: float, b: float) -> float = if a > b { a } else { b };
			fn smin(a: float, b: float, k: float) -> float {
				h = if k > 0.0 {
					t = 0.5 + 0.5 * (b - a) / k;
					if t < 0.0 { 0.0 } else if t > 1.0 { 1.0 } else { t }
				} else { 0.0 };
				b * (1.0 - h) + a * h - k * h * (1.0 - h)
			}
			fn v3(x: float, y: float, z: float) -> (x: float, y: float, z: float) = (x: x, y: y, z: z);
			fn sdf_ellipsoid(p: (x: float, y: float, z: float), c: (x: float, y: float, z: float), r: (x: float, y: float, z: float)) -> float {
				dx = (p.x - c.x) / r.x;
				dy = (p.y - c.y) / r.y;
				dz = (p.z - c.z) / r.z;
				(sqrt(dx * dx + dy * dy + dz * dz) - 1.0) * min_f(r.x, min_f(r.y, r.z))
			}
			fn sdf_sphere(p: (x: float, y: float, z: float), c: (x: float, y: float, z: float), r: float) -> float {
				dx = p.x - c.x;
				dy = p.y - c.y;
				dz = p.z - c.z;
				sqrt(dx * dx + dy * dy + dz * dz) - r
			}
			fn make_fn() -> fn((x: float, y: float, z: float)) -> float {
				fn(p: (x: float, y: float, z: float)) -> float {
					a = sdf_ellipsoid(p, v3(0.0, 0.2, 0.0), v3(0.2, 0.2, 0.2));
					b = sdf_sphere(p, v3(0.3, 0.2, 0.0), 0.15);
					max_f(smin(a, b, 0.05), -p.y)
				}
			}
		"#;
		let (program, errors) = parser().parse(src).into_output_errors();
		assert!(errors.is_empty(), "parse errors: {:?}", errors);
		let program = program.expect("program");
		// Near point: inside guard (exact match). Far point: guard triggers conservative lower bound <= true distance.
		let near = Value::Record(Rc::new(vec![
			("x", Value::Float(0.15)),
			("y", Value::Float(0.2)),
			("z", Value::Float(0.0)),
		]));
		let (jit_near, interp_near) = eval_closure_pair(&program, "make_fn", near);
		assert!((jit_near - interp_near).abs() < 1e-5, "near jit={jit_near} interp={interp_near}");

		let far = Value::Record(Rc::new(vec![
			("x", Value::Float(2.0)),
			("y", Value::Float(2.0)),
			("z", Value::Float(0.0)),
		]));
		let (jit_far, interp_far) = eval_closure_pair(&program, "make_fn", far);
		assert!(jit_far > 0.0 && jit_far <= interp_far + 1e-4, "far jit={jit_far} interp={interp_far}");
	}

	#[test]
	fn test_jit_list_literal_and_return() {
		let src = r#"
			type Point2 = (x: float, y: float, crease: bool);
			fn make_points(w: float, h: float) -> [Point2] {
				[
					(x: -w, y: 0.0, crease: true),
					(x:  w, y: h,   crease: false),
				]
			}
		"#;
		let (program, errors) = parser().parse(src).into_output_errors();
		assert!(errors.is_empty(), "parse errors: {:?}", errors);
		let program = program.expect("program");
		let mut env = Environment::new_root();
		register_std_builtins(&mut env);
		env.load_program(&program).expect("load_program");
		let callee = env.lookup("make_points", program.span).expect("make_points").inner;
		let args = vec![
			EvaluatedArg {
				name: None,
				value: Spanned::new(Value::Float(0.25), program.span),
				span: program.span,
			},
			EvaluatedArg {
				name: None,
				value: Spanned::new(Value::Float(0.5), program.span),
				span: program.span,
			},
		];
		let out = try_invoke(&callee, &args).expect("JIT should compile and return list");
		let Value::List(items) = out else {
			panic!("expected list, got {out:?}");
		};
		assert_eq!(items.len(), 2);
		let get_f = |v: &Value, field: &str| -> f32 {
			match v {
				Value::Record(fields) => match fields.iter().find(|(k, _)| *k == field).map(|(_, val)| val) {
					Some(Value::Float(f)) => *f,
					other => panic!("expected float for {field}, got {other:?}"),
				},
				other => panic!("expected record, got {other:?}"),
			}
		};
		let get_b = |v: &Value, field: &str| -> bool {
			match v {
				Value::Record(fields) => match fields.iter().find(|(k, _)| *k == field).map(|(_, val)| val) {
					Some(Value::Bool(b)) => *b,
					other => panic!("expected bool for {field}, got {other:?}"),
				},
				other => panic!("expected record, got {other:?}"),
			}
		};
		assert!((get_f(&items[0], "x") - (-0.25)).abs() < 1e-6);
		assert!((get_f(&items[0], "y") - 0.0).abs() < 1e-6);
		assert!(get_b(&items[0], "crease"));
		assert!((get_f(&items[1], "x") - 0.25).abs() < 1e-6);
		assert!((get_f(&items[1], "y") - 0.5).abs() < 1e-6);
		assert!(!get_b(&items[1], "crease"));
	}

	#[test]
	fn test_jit_range_pipe_map_and_bool_unpack() {
		let src = r#"
type Point = (position: (x: float, y: float), flag: bool);
type Loop = (points: [Point], closed: bool);

fn make_loop(start: int, stop: int, closed: bool) -> Loop {
    pts = range(start, stop) |>> fn(i: int) -> Point {
        (position: (x: i * 1.0, y: i * 2.0), flag: i == 0)
    };
    (points: pts, closed: closed)
}
"#;
		let (program, errors) = parser().parse(src).into_output_errors();
		assert!(errors.is_empty(), "parse errors: {:?}", errors);
		let program = program.expect("program");
		let mut env = Environment::new_root();
		register_std_builtins(&mut env);
		env.load_program(&program).expect("load_program");
		let callee = env.lookup("make_loop", program.span).expect("make_loop").inner;

		// Non-empty range with `closed: false` (verifies Bool unpack ignores stale upper 32 bits)
		let args = vec![
			EvaluatedArg {
				name: None,
				value: Spanned::new(Value::Integer(0), program.span),
				span: program.span,
			},
			EvaluatedArg {
				name: None,
				value: Spanned::new(Value::Integer(4), program.span),
				span: program.span,
			},
			EvaluatedArg {
				name: None,
				value: Spanned::new(Value::Bool(false), program.span),
				span: program.span,
			},
		];
		let out = try_invoke(&callee, &args).expect("JIT should compile range PipeMap");
		let Value::Record(fields) = out else {
			panic!("expected record, got {out:?}");
		};
		let closed = fields.iter().find(|(k, _)| *k == "closed").map(|(_, v)| v);
		assert!(matches!(closed, Some(Value::Bool(false))), "expected closed=false, got {closed:?}");
		let Some(Value::List(points)) = fields.iter().find(|(k, _)| *k == "points").map(|(_, v)| v) else {
			panic!("expected points list");
		};
		assert_eq!(points.len(), 4);

		// Empty range
		let empty_args = vec![
			EvaluatedArg {
				name: None,
				value: Spanned::new(Value::Integer(5), program.span),
				span: program.span,
			},
			EvaluatedArg {
				name: None,
				value: Spanned::new(Value::Integer(5), program.span),
				span: program.span,
			},
			EvaluatedArg {
				name: None,
				value: Spanned::new(Value::Bool(true), program.span),
				span: program.span,
			},
		];
		let empty_out = try_invoke(&callee, &empty_args).expect("JIT should handle empty range");
		let Value::Record(empty_fields) = empty_out else {
			panic!("expected record");
		};
		let empty_closed = empty_fields.iter().find(|(k, _)| *k == "closed").map(|(_, v)| v);
		assert!(matches!(empty_closed, Some(Value::Bool(true))), "expected closed=true, got {empty_closed:?}");
		let Some(Value::List(empty_points)) = empty_fields.iter().find(|(k, _)| *k == "points").map(|(_, v)| v) else {
			panic!("expected empty points list");
		};
		assert_eq!(empty_points.len(), 0);
	}

	#[test]
	fn jit_captures_record_with_list_field() {
		let src = r#"
			let ring = (points: [(x: 1.0, y: 2.0), (x: 3.0, y: 4.0), (x: 5.0, y: 6.0)], closed: true);
			fn eval_at(i: int) -> float {
				pt = ring.points[i];
				pt.x + pt.y
			}
		"#;
		let (program, errors) = Parser::parse(&crate::parser::parser(), src).into_output_errors();
		assert!(errors.is_empty(), "parse errors: {errors:?}");
		let program = program.expect("program");
		let mut env = Environment::new_root();
		env.load_program(&program).expect("load");
		crate::builtins::register_std_builtins(&mut env);
		let callee = env.get("eval_at").expect("eval_at").inner.clone();
		let out = try_invoke(
			&callee,
			&[EvaluatedArg {
				name: None,
				value: Spanned::new(Value::Integer(1), program.span),
				span: program.span,
			}],
		)
		.unwrap_or_else(|| panic!("JIT bail: {:?}", LAST_BAIL_REASON.with(|c| c.borrow().clone())));
		match out {
			Value::Float(v) => assert!((v - 7.0).abs() < 1e-5, "expected 7.0, got {v}"),
			other => panic!("expected Float, got {other:?}"),
		}
	}

	#[test]
	fn test_jit_higher_order_callback_defaults_and_recursion() {
		let src = r#"
			type P = (x: float, y: float, z: float);
			fn march(eval_sdf: fn(P) -> float, p: P, steps: int = 5) -> float {
				d = eval_sdf(p);
				if steps <= 0 {
					d
				} else {
					march(eval_sdf, (x: p.x + d * 0.1, y: p.y, z: p.z), steps - 1)
				}
			}
			fn make_fn() -> fn(P) -> float {
				scale = 0.5;
				local = fn(q: P) -> float { q.x * scale + q.y * 0.25 - q.z };
				fn(p: P) -> float {
					march(local, p)
				}
			}
		"#;
		let p = Value::Record(Rc::new(vec![
			("x", Value::Float(0.75)),
			("y", Value::Float(0.25)),
			("z", Value::Float(0.1)),
		]));
		let (program, errors) = parser().parse(src).into_output_errors();
		assert!(errors.is_empty(), "parse errors: {:?}", errors);
		let program = program.expect("program");
		let (jit, interp) = eval_closure_pair(&program, "make_fn", p);
		assert!((jit - interp).abs() < 1e-5, "jit={jit} interp={interp}");
	}

	#[test]
	fn test_standalone_ident_rejected() {
		let src = r#"
			fn main() -> float {
				foo bar = 1.0;
				bar
			}
		"#;
		let (_, errors, _) = crate::parser::parse(src);
		assert!(!errors.is_empty(), "expected standalone identifier to fail to parse");
	}

	#[test]
	fn test_undefined_variable_errors_before_jit() {
		let src = r#"
			fn make_field() -> fn(float, float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float)) {
				fn(u: float, v: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float)) {
					x = u + missing_ident;
					(position: (x: x, y: v, z: 0.0), color: (r: 1.0, g: 0.0, b: 0.0))
				}
			}
		"#;
		let (program, errors, _) = crate::parser::parse(src);
		assert!(errors.is_empty(), "parse errors: {:?}", errors);
		let program = program.expect("program");
		let mut env = Environment::new_root();
		register_std_builtins(&mut env);
		env.load_program(&program).expect("load_program");
		let closure = env.invoke_entry("make_field", program.span, &[]).expect("entry");
		let err = check_closure_undefined_vars(&closure).expect_err("expected undefined variable error");
		assert!(
			matches!(err, crate::eval::error::TypeError::UndefinedVariable { name: "missing_ident", .. }),
			"expected UndefinedVariable, got {err:?}"
		);
	}

	#[test]
	fn test_feathered_crocodile_var_and_autocombine() {
		let common = include_str!("../../../examples/common.ulam");
		let crocodile = r#"
fn main(seed: int) -> Surface {
    gridmesh(res_u: 8, res_v: 4, field: fn(u: float, v: float) -> Vertex {
        var theta = u * 2.0 * pi;
        var phi = v * pi;
        var sp = sin(phi);
        var cp = cos(phi);
        var x = sp * cos(theta) * 2.0;
        var y = cp * 0.8;
        var z = sp * sin(theta) * 0.8;
        (
            position: v3(x, y, z),
            color: rgb(0.2, 0.4, 0.2),
        )
    }) |> material(roughness: 0.7, metallic: 0.1)

    gridmesh(res_u: 6, res_v: 4, field: fn(u: float, v: float) -> Vertex {
        var theta = u * 2.0 * pi;
        var phi = v * pi;
        var sp = sin(phi);
        var cp = cos(phi);
        var x = sp * cos(theta) * 0.6 + 2.5;
        var y = cp * 0.5;
        var z = sp * sin(theta) * 0.4;
        (
            position: v3(x, y, z),
            color: rgb(0.25, 0.45, 0.25),
        )
    }) |> material(roughness: 0.7, metallic: 0.1)
}
"#;
		let combined = format!("{common}\n{crocodile}");
		let (program, errors, warnings) = crate::parser::parse(&combined);
		assert!(errors.is_empty(), "parse errors: {:?}", errors);
		assert!(
			warnings.iter().any(|w| w.message.contains("var")),
			"expected warning about `var` keyword, got: {warnings:?}"
		);
		let program = program.expect("program");
		let mut env = Environment::new_root();
		register_std_builtins(&mut env);
		env.load_program(&program).expect("load_program");
		let args = vec![EvaluatedArg {
			name: Some(crate::ast::span::nospan("seed")),
			value: crate::ast::span::nospan(Value::Integer(1)),
			span: program.span,
		}];
		let result = env.invoke_entry("main", program.span, &args).expect("main should succeed");
		let Value::Surface(surface) = result else {
			panic!("expected Surface, got {:?}", result.type_name());
		};
		// 8x4x2 = 64 tris for body + 6x4x2 = 48 tris for head = 112 tris combined
		assert_eq!(
			surface.triangle_count(),
			112,
			"expected auto-combined surface with 112 triangles (64 + 48), got {}",
			surface.triangle_count()
		);
	}
