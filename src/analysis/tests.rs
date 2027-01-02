use super::*;
	use crate::parser;
	use chumsky::Parser as _;

	fn strip_single(src: &str, entries: &[&str]) -> (String, Vec<RemovedItem>) {
		let mut sm = SourceMap::new();
		sm.push("test.ulam", src.to_string());
		let (program, errors) = parser::parser().parse(sm.combined()).into_output_errors();
		assert!(errors.is_empty(), "parse errors: {:?}", errors);
		let program = program.unwrap();
		let res = strip_program(&sm, &program, entries).unwrap();
		(res.files.into_iter().next().unwrap().1, res.removed)
	}

	#[test]
	fn strips_unused_fn_binding_and_type_alias() {
		let src = "\
#!/usr/bin/env ulam test.ulam
// File header

type UnusedVec = (x: float, y: float);
type UsedNum = int;

let UNUSED_CONST = 99;
let USED_CONST = 41;

/// Doc for unused helper
fn unused_helper(x: int) -> int = x * 2;

fn used_helper(x: UsedNum) -> UsedNum = x + USED_CONST;

fn main() -> int = used_helper(1);
";
		let (stripped, removed) = strip_single(src, &["main"]);
		let names: Vec<(&str, &str)> = removed.iter().map(|r| (r.kind, r.name.as_str())).collect();
		assert_eq!(
			names,
			vec![("type", "UnusedVec"), ("let", "UNUSED_CONST"), ("fn", "unused_helper")]
		);
		assert!(stripped.contains("#!/usr/bin/env ulam test.ulam"));
		assert!(stripped.contains("// File header"));
		assert!(stripped.contains("type UsedNum = int;"));
		assert!(stripped.contains("let USED_CONST = 41;"));
		assert!(stripped.contains("fn used_helper"));
		assert!(stripped.contains("fn main()"));
		assert!(!stripped.contains("UnusedVec"));
		assert!(!stripped.contains("UNUSED_CONST"));
		assert!(!stripped.contains("unused_helper"));
		assert!(!stripped.contains("Doc for unused helper"));
	}

	#[test]
	fn respects_local_shadowing_of_top_level_names() {
		let src = "\
fn foo() -> int = 10;

fn main() -> int {
    foo = 5;
    foo + 1
}
";
		let (stripped, removed) = strip_single(src, &["main"]);
		assert_eq!(removed.len(), 1);
		assert_eq!(removed[0].name, "foo");
		assert!(!stripped.contains("fn foo()"));
	}

	#[test]
	fn keeps_transitive_type_and_closure_and_pipe_dependencies() {
		let src = "\
type Inner = float;
type Outer = [Inner];
type Dead = bool;

fn step(x: Inner) -> Inner = x + 1.0;

fn run(xs: Outer) -> Outer = xs |>> step;

fn main() -> Outer = run([1.0, 2.0]);
";
		let (stripped, removed) = strip_single(src, &["main"]);
		assert_eq!(removed.len(), 1);
		assert_eq!(removed[0].name, "Dead");
		assert!(stripped.contains("type Inner = float;"));
		assert!(stripped.contains("type Outer = [Inner];"));
		assert!(stripped.contains("fn step"));
		assert!(stripped.contains("fn run"));
	}

	#[test]
	fn handles_top_level_shadowing_and_binding_order() {
		let src = "\
let x = 10;
let y = x + 1;
let x = 20;

fn main() -> int = y;
";
		let (stripped, removed) = strip_single(src, &["main"]);
		// `y` depends on the first `x = 10`, so the second `x = 20` is unused!
		assert_eq!(removed.len(), 1);
		assert_eq!(removed[0].name, "x");
		assert!(stripped.contains("let x = 10;"));
		assert!(!stripped.contains("let x = 20;"));
	}

	#[test]
	fn errors_on_missing_entry_point() {
		let src = "fn helper() -> int = 1;";
		let mut sm = SourceMap::new();
		sm.push("test.ulam", src.to_string());
		let (program, _) = parser::parser().parse(sm.combined()).into_output_errors();
		let err = strip_program(&sm, &program.unwrap(), &["main"]).unwrap_err();
		assert!(err.contains("Entry point 'main' not found"), "got: {err}");
	}

	#[test]
	fn finds_unused_local_bindings_and_ignores_underscore() {
		let src = "\
fn main() -> int {
    used = 10;
    unused = 20;
    _ignored = 30;
    used + 1
}
";
		let mut sm = SourceMap::new();
		sm.push("test.ulam", src.to_string());
		let (program, errors) = parser::parser().parse(sm.combined()).into_output_errors();
		assert!(errors.is_empty(), "parse errors: {:?}", errors);
		let locals = find_unused_locals(&sm, &program.unwrap());
		assert_eq!(locals.len(), 1);
		assert_eq!(locals[0].owner, "main");
		assert_eq!(locals[0].name, "unused");
	}

	#[test]
	fn finds_unresolved_idents_including_inside_closures() {
		let src = r#"
			fn helper(x: float) -> float = x + 1.0;
			fn main(seed: int) -> float {
				c = fn(p: float) -> float { helper(p) + missing_fn(p) };
				c(1.0) + missing_var
			}
		"#;
		let mut sm = SourceMap::new();
		sm.push("test.ulam", src.to_string());
		let (program, errors) = parser::parser().parse(sm.combined()).into_output_errors();
		assert!(errors.is_empty(), "parse errors: {:?}", errors);
		let program = program.unwrap();
		let unresolved = find_unresolved_idents(&sm, &program, &["sin", "cos"]);
		let names: Vec<&str> = unresolved.iter().map(|u| u.name.as_str()).collect();
		assert_eq!(names, vec!["missing_fn", "missing_var"]);
	}

	fn check_calls_with_std(src: &str) -> Vec<CallError> {
		let mut sm = SourceMap::new();
		sm.push("test.ulam", src.to_string());
		let (program, errors) = parser::parser().parse(sm.combined()).into_output_errors();
		assert!(errors.is_empty(), "parse errors: {:?}", errors);
		let program = program.unwrap();
		let mut env = Environment::new_root();
		crate::builtins::register_std_builtins(&mut env);
		find_call_errors(&sm, &program, &env)
	}

	#[test]
	fn validates_arity_and_named_args_for_user_fns_and_builtins() {
		let src = r#"
			fn add(left: int, right: int = 1) -> int = left + right;
			fn main() -> float {
				a = add();
				b = add(1, 2, 3);
				c = add(1, rihgt: 2);
				d = add(1, left: 2);
				e = add(left: 1, 2);
				f = sin(1.0, 2.0);
				g = noise(1, 2.0, 3.0, sed: 4.0);
				float(a + b + c + d + e) + f + g
			}
		"#;
		let errs = check_calls_with_std(src);
		let msgs: Vec<&str> = errs.iter().map(|e| e.message.as_str()).collect();
		assert_eq!(
			msgs,
			vec![
				"missing required argument `left` in call to `add` (signature: fn add(left: int, right: int = 1) -> int)",
				"too many arguments in call to `add`: expected at most 2, got 3 (signature: fn add(left: int, right: int = 1) -> int)",
				"unknown named argument `rihgt` in call to `add` (did you mean `right`?) (signature: fn add(left: int, right: int = 1) -> int)",
				"duplicate argument `left` in call to `add` (signature: fn add(left: int, right: int = 1) -> int)",
				"positional argument after named argument `left` in call to `add` (signature: fn add(left: int, right: int = 1) -> int)",
				"too many arguments in call to `sin`: expected at most 1, got 2 (signature: fn sin(x: float) -> float)",
				"unknown named argument `sed` in call to `noise` (did you mean `seed`?) (signature: fn noise(seed: int, x: float, y: float, z: float = 0.0) -> float)",
			]
		);
	}

	#[test]
	fn accepts_valid_defaults_named_args_pipes_and_optional_builtins() {
		let src = r#"
			fn add(left: int, right: int = 10) -> int = left + right;
			fn step(x: float) -> float = x + 1.0;
			fn main() -> float {
				a = add(1);
				b = add(right: 2, left: 3);
				c = 5 |> add(right: 6);
				d = 1.0 |> step;
				e = [1.0, 2.0] |>> step;
				n2 = noise(1, 0.5, 0.5);
				n3 = noise(1, 0.5, 0.5, 0.5);
				w2 = worley(1, 0.5, 0.5);
				s = catmull_rom([(x: 0.0, y: 0.0, z: 0.0), (x: 1.0, y: 0.0, z: 0.0)]);
				d + n2 + n3 + w2.d1 + e[0] + float(a + b + c) + eval_frame(s, 0.5).p.x
			}
		"#;
		let errs = check_calls_with_std(src);
		assert!(errs.is_empty(), "expected no call errors, got: {:?}", errs);
	}

	#[test]
	fn validates_pipes_closures_shadowing_and_fn_type_aliases() {
		let src = r#"
			type EvalFn = fn(float, float) -> float;
			fn needs_two(a: float, b: float) -> float = a + b;
			fn call_alias(f: EvalFn) -> float = f(1.0, 2.0, 3.0);
			fn main() -> float {
				local_cl = fn(x: float, y: float = 1.0) -> float { x + y };
				ok = local_cl(2.0);
				bad_cl = local_cl(2.0, nope: 3.0);
				bad_pipe = 1.0 |> needs_two;
				bad_map = [1.0, 2.0] |>> needs_two;
				sin = fn(a: float, b: float) -> float { a + b };
				shadow_ok = sin(1.0, 2.0);
				shadow_bad = sin(1.0);
				ok + bad_cl + bad_pipe + bad_map[0] + shadow_ok + shadow_bad + call_alias(needs_two)
			}
		"#;
		let errs = check_calls_with_std(src);
		let msgs: Vec<&str> = errs.iter().map(|e| e.message.as_str()).collect();
		assert_eq!(
			msgs,
			vec![
				"too many arguments in call to `f`: expected at most 2, got 3 (signature: fn(float, float) -> float)",
				"unknown named argument `nope` in call to `local_cl` (signature: fn local_cl(x: float, y: float = 1.0) -> float)",
				"missing required argument `b` in call to `needs_two` (signature: fn needs_two(a: float, b: float) -> float)",
				"missing required argument `b` in call to `needs_two` (signature: fn needs_two(a: float, b: float) -> float)",
				"missing required argument `b` in call to `sin` (signature: fn sin(a: float, b: float) -> float)",
			]
		);
	}
