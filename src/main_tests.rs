use super::*;
use ulam::{
	eval::{EvaluatedArg, Value},
	expand_shebang_dependencies,
	span::Spanned,
};
use std::fs;

	fn to_args(items: &[&str]) -> Vec<String> {
		items.iter().map(|s| (*s).to_string()).collect()
	}

	#[test]
	fn test_parse_args_single_input() {
		let parsed = parse_args(to_args(&["ulam", "scene.ulam"])).unwrap();
		assert_eq!(parsed.input_paths, vec![PathBuf::from("scene.ulam")]);
		assert_eq!(parsed.output_path, PathBuf::from("scene.glb"));
		assert!(parsed.metadata);
	}

	#[test]
	fn test_parse_args_metadata_flag() {
		let parsed = parse_args(to_args(&["ulam", "--no-metadata", "scene.ulam"])).unwrap();
		assert!(!parsed.metadata);
		assert_eq!(parsed.input_paths, vec![PathBuf::from("scene.ulam")]);
	}

	#[test]
	fn test_parse_args_single_input_and_output_glb() {
		let parsed = parse_args(to_args(&["ulam", "scene.ulam", "out.glb"])).unwrap();
		assert_eq!(parsed.input_paths, vec![PathBuf::from("scene.ulam")]);
		assert_eq!(parsed.output_path, PathBuf::from("out.glb"));
	}

	#[test]
	fn test_parse_args_multiple_inputs() {
		let parsed = parse_args(to_args(&["ulam", "lib.ulam", "helpers.ulam", "main.ulam"])).unwrap();
		assert_eq!(
			parsed.input_paths,
			vec![
				PathBuf::from("lib.ulam"),
				PathBuf::from("helpers.ulam"),
				PathBuf::from("main.ulam"),
			]
		);
		assert_eq!(parsed.output_path, PathBuf::from("main.glb"));
	}

	#[test]
	fn test_parse_args_multiple_inputs_and_trailing_glb() {
		let parsed = parse_args(to_args(&["ulam", "lib.ulam", "main.ulam", "custom.glb"])).unwrap();
		assert_eq!(
			parsed.input_paths,
			vec![PathBuf::from("lib.ulam"), PathBuf::from("main.ulam")]
		);
		assert_eq!(parsed.output_path, PathBuf::from("custom.glb"));
	}

	#[test]
	fn test_parse_args_output_flags() {
		let parsed = parse_args(to_args(&["ulam", "-o", "out.glb", "a.ulam", "b.ulam"])).unwrap();
		assert_eq!(
			parsed.input_paths,
			vec![PathBuf::from("a.ulam"), PathBuf::from("b.ulam")]
		);
		assert_eq!(parsed.output_path, PathBuf::from("out.glb"));

		let parsed_eq = parse_args(to_args(&["ulam", "a.ulam", "b.ulam", "--output=out2.glb"])).unwrap();
		assert_eq!(
			parsed_eq.input_paths,
			vec![PathBuf::from("a.ulam"), PathBuf::from("b.ulam")]
		);
		assert_eq!(parsed_eq.output_path, PathBuf::from("out2.glb"));
	}

	#[test]
	fn test_parse_args_errors() {
		assert!(parse_args(to_args(&["ulam"])).is_err());
		assert!(parse_args(to_args(&["ulam", "-o", "out.glb"])).is_err());
		assert!(parse_args(to_args(&["ulam", "a.ulam", "-o"])).is_err());
		assert!(parse_args(to_args(&["ulam", "--output=", "a.ulam"])).is_err());
		assert!(parse_args(to_args(&["ulam", "a.ulam", "--=123"])).is_err());
	}

	#[test]
	fn test_parse_args_script_params() {
		let parsed = parse_args(to_args(&[
			"ulam",
			"--hollow",
			"scene.ulam",
			"--seed",
			"7",
			"--scale=1.5",
			"--offset",
			"-2.25",
			"out.glb",
		]))
		.unwrap();
		assert_eq!(parsed.input_paths, vec![PathBuf::from("scene.ulam")]);
		assert_eq!(parsed.output_path, PathBuf::from("out.glb"));
		assert_eq!(
			parsed.script_params,
			vec![
				CliParam {
					name: "hollow".to_string(),
					value: None,
				},
				CliParam {
					name: "seed".to_string(),
					value: Some("7".to_string()),
				},
				CliParam {
					name: "scale".to_string(),
					value: Some("1.5".to_string()),
				},
				CliParam {
					name: "offset".to_string(),
					value: Some("-2.25".to_string()),
				},
			]
		);
	}

	fn eval_script_with_cli<F>(src: &str, cli: &[&str], check: F) -> Result<(), String>
	where
		F: FnOnce(Value<'_>),
	{
		let (program, errors) = parser::parser().parse(src).into_output_errors();
		assert!(errors.is_empty(), "Unexpected parse errors: {:?}", errors);
		let program = program.unwrap();

		let mut env = Environment::new_root();
		env.load_program(&program).map_err(|e| format!("{:?}", e))?;
		register_std_builtins(&mut env);

		let parsed = parse_args(to_args(cli))?;
		let (main_args, _) = build_entry_args(&env, "main", &parsed.script_params, program.span)?;
		let val = env
			.invoke_entry("main", program.span, &main_args)
			.map_err(|e| format!("{:?}", e))?;
		check(val);
		Ok(())
	}

	#[test]
	fn test_main_args_matching_and_defaults() {
		let src = "fn main(seed: int, scale: float = 1.0, hollow: bool = false) -> float = (if hollow { -1.0 } else { 1.0 }) * seed * scale";

		// Default seed (47), default scale (1.0), default hollow (false)
		eval_script_with_cli(src, &["ulam", "test.ulam"], |val| match val {
			Value::Float(v) => assert!((v - 47.0).abs() < 1e-6),
			other => panic!("Expected Float, got {:?}", other),
		})
		.unwrap();

		// Override seed, scale, and set hollow flag without value
		eval_script_with_cli(
			src,
			&["ulam", "test.ulam", "--seed", "10", "--scale=2.5", "--hollow"],
			|val| match val {
				Value::Float(v) => assert!((v - (-25.0)).abs() < 1e-6),
				other => panic!("Expected Float, got {:?}", other),
			},
		)
		.unwrap();

		// Explicit boolean false
		eval_script_with_cli(src, &["ulam", "test.ulam", "--seed=3", "--hollow=false"], |val| match val {
			Value::Float(v) => assert!((v - 3.0).abs() < 1e-6),
			other => panic!("Expected Float, got {:?}", other),
		})
		.unwrap();
	}

	#[test]
	fn test_main_args_zero_params_and_script_default_seed() {
		eval_script_with_cli("fn main() -> int = 7", &["ulam", "test.ulam"], |val| match val {
			Value::Integer(7) => {},
			other => panic!("Expected Integer(7), got {:?}", other),
		})
		.unwrap();

		let src_default_seed = "fn main(seed: int = 99) -> int = seed";
		eval_script_with_cli(src_default_seed, &["ulam", "test.ulam"], |val| match val {
			Value::Integer(99) => {},
			other => panic!("Expected Integer(99), got {:?}", other),
		})
		.unwrap();
		eval_script_with_cli(src_default_seed, &["ulam", "test.ulam", "--seed", "5"], |val| match val {
			Value::Integer(5) => {},
			other => panic!("Expected Integer(5), got {:?}", other),
		})
		.unwrap();
	}

	#[test]
	fn test_main_args_errors() {
		let src = "fn main(seed: int, scale: float = 1.0) -> int = seed";

		let err = eval_script_with_cli(src, &["ulam", "test.ulam", "--seeeed", "1"], |_| {}).unwrap_err();
		assert!(err.contains("Unknown parameter '--seeeed'"), "got: {}", err);
		assert!(err.contains("Did you mean '--seed'?"), "got: {}", err);

		let err = eval_script_with_cli(src, &["ulam", "test.ulam", "--seed", "1", "--seed", "2"], |_| {}).unwrap_err();
		assert!(err.contains("Duplicate CLI parameter '--seed'"), "got: {}", err);

		let err = eval_script_with_cli(src, &["ulam", "test.ulam", "--seed", "abc"], |_| {}).unwrap_err();
		assert!(err.contains("Invalid integer value 'abc'"), "got: {}", err);

		let err = eval_script_with_cli(src, &["ulam", "test.ulam", "--seed"], |_| {}).unwrap_err();
		assert!(err.contains("requires an integer value"), "got: {}", err);
	}

	#[test]
	fn test_main_args_hyphen_to_underscore() {
		let src = "fn main(include_skin: bool = false, skin_res: int = 32) -> int = if include_skin { skin_res } else { -1 }";

		eval_script_with_cli(
			src,
			&["ulam", "test.ulam", "--include-skin=true", "--skin-res", "96"],
			|val| match val {
				Value::Integer(96) => {},
				other => panic!("Expected Integer(96), got {:?}", other),
			},
		)
		.unwrap();

		let err = eval_script_with_cli(
			src,
			&["ulam", "test.ulam", "--skin-res", "64", "--skin_res", "96"],
			|_| {},
		)
		.unwrap_err();
		assert!(err.contains("Duplicate CLI parameter"), "got: {}", err);
	}

	#[test]
	fn test_load_modules_concatenates_with_newline_and_parses() {
		let dir = std::env::temp_dir().join("ulam_test_multi_module");
		fs::create_dir_all(&dir).unwrap();
		let mod1 = dir.join("mod1.ulam");
		let mod2 = dir.join("mod2.ulam");

		// Intentionally omit trailing newline and end with a comment
		fs::write(&mod1, "fn add_one(x: int) -> int = x + 1\n// end of mod1").unwrap();
		fs::write(&mod2, "fn main(seed: int) -> int = add_one(seed)").unwrap();

		let source_map = load_modules(&[mod1.clone(), mod2.clone()]).unwrap();
		assert_eq!(
			source_map.combined(),
			"fn add_one(x: int) -> int = x + 1\n// end of mod1\nfn main(seed: int) -> int = add_one(seed)"
		);

		let (program, errors) = parser::parser().parse(source_map.combined()).into_output_errors();
		assert!(errors.is_empty(), "Unexpected parse errors: {:?}", errors);
		let program = program.unwrap();

		let mut env = Environment::new_root();
		env.load_program(&program).unwrap();
		register_std_builtins(&mut env);
		let result = env
			.invoke_entry(
				"main",
				program.span,
				&[EvaluatedArg {
					name: Some(Spanned::new("seed", program.span)),
					value: Spanned::new(Value::Integer(41), program.span),
					span: program.span,
				}],
			)
			.unwrap();

		match result {
			Value::Integer(42) => {},
			other => panic!("Expected Integer(42), got {:?}", other),
		}

		let _ = fs::remove_file(&mod1);
		let _ = fs::remove_file(&mod2);
		let _ = fs::remove_dir(&dir);
	}

	#[test]
	fn test_hash_line_comments_and_shebang() {
		let src = "\
#!/usr/bin/env ulam common.ulam test.ulam
# Leading hash comment
fn main(seed: int) -> int = # inline hash comment
	seed + 1 # trailing hash comment";

		eval_script_with_cli(src, &["ulam", "test.ulam", "--seed", "41"], |val| {
			match val {
				Value::Integer(42) => {},
				other => panic!("Expected Integer(42), got {:?}", other),
			}
		})
		.unwrap();
	}

	#[test]
	fn test_expand_shebang_dependencies() {
		let dir = std::env::temp_dir().join("ulam_test_shebang_deps");
		fs::create_dir_all(&dir).unwrap();
		let dep = dir.join("common.ulam");
		let script = dir.join("scene.ulam");
		let dep_only_shebang = dir.join("dep_only.ulam");
		let no_shebang = dir.join("plain.ulam");

		fs::write(&dep, "fn helper() -> int = 1").unwrap();
		fs::write(&script, "#!/usr/bin/env ulam common.ulam scene.ulam\nfn main() -> int = helper()").unwrap();
		fs::write(&dep_only_shebang, "#!/usr/bin/env -S ulam common.ulam\nfn main() -> int = helper()").unwrap();
		fs::write(&no_shebang, "fn main() -> int = 2").unwrap();

		assert_eq!(
			expand_shebang_dependencies(&script).unwrap(),
			vec![dep.clone(), script.clone()]
		);
		assert_eq!(
			expand_shebang_dependencies(&dep_only_shebang).unwrap(),
			vec![dep.clone(), dep_only_shebang.clone()]
		);
		assert_eq!(
			expand_shebang_dependencies(&no_shebang).unwrap(),
			vec![no_shebang.clone()]
		);

		// Simulate `#!/usr/bin/env -S ulam common.ulam scene.ulam` executed from outside `dir`
		assert_eq!(
			resolve_input_paths(&[
				PathBuf::from("common.ulam"),
				PathBuf::from("scene.ulam"),
				script.clone(),
			])
			.unwrap(),
			vec![dep.clone(), script.clone()]
		);

		let _ = fs::remove_file(&dep);
		let _ = fs::remove_file(&script);
		let _ = fs::remove_file(&dep_only_shebang);
		let _ = fs::remove_file(&no_shebang);
		let _ = fs::remove_dir(&dir);
	}

	#[test]
	fn test_parse_args_strip() {
		let parsed = parse_args(to_args(&[
			"ulam",
			"--strip",
			"-i",
			"--entry",
			"main",
			"--entry=extra",
			"scene.ulam",
		]))
		.unwrap();
		assert!(parsed.strip);
		assert!(parsed.in_place);
		assert!(!parsed.bundle);
		assert_eq!(parsed.entries, vec!["main".to_string(), "extra".to_string()]);
		assert_eq!(parsed.input_paths, vec![PathBuf::from("scene.ulam")]);

		let bundled = parse_args(to_args(&[
			"ulam",
			"--strip",
			"--bundle",
			"-o",
			"out.ulam",
			"common.ulam",
			"scene.ulam",
		]))
		.unwrap();
		assert!(bundled.strip);
		assert!(bundled.bundle);
		assert_eq!(bundled.explicit_output, Some(PathBuf::from("out.ulam")));

		assert!(parse_args(to_args(&["ulam", "-i", "scene.ulam"])).is_err());
		assert!(parse_args(to_args(&["ulam", "--bundle", "scene.ulam"])).is_err());
		let alt_entry = parse_args(to_args(&["ulam", "--entry", "check_coverage", "scene.ulam"])).unwrap();
		assert_eq!(alt_entry.entries, vec!["check_coverage".to_string()]);
		assert!(parse_args(to_args(&["ulam", "--entry", "a", "--entry", "b", "scene.ulam"])).is_err());
		assert!(parse_args(to_args(&["ulam", "--strip", "-i", "-o", "out.ulam", "scene.ulam"])).is_err());
		assert!(parse_args(to_args(&["ulam", "--strip", "-i", "--bundle", "scene.ulam"])).is_err());
	}
