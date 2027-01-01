mod cli;
#[cfg(test)]
mod main_tests;

use cli::{CliArgs, build_entry_args, parse_args, print_usage};
#[cfg(test)]
use cli::CliParam;
use ulam::{analysis, builtins, eval, glb, highlight, parser};
use ulam::{load_modules, resolve_input_paths};

use std::{
	collections::HashSet,
	env,
	path::{Path, PathBuf},
	process::ExitCode,
};
use parser::EmitParseError;
use eval::Environment;
use builtins::register_std_builtins;


fn main() -> ExitCode {
	let args: Vec<String> = env::args().collect();
	let program_name = args.first().map(String::as_str).unwrap_or("ulam");
	let CliArgs {
		input_paths,
		output_path,
		explicit_output,
		script_params,
		builtins,
		highlight,
		metadata,
		check,
		export_assets,
		force,
		verbose,
		strip,
		in_place,
		bundle,
		entries,
		keep_submeshes,
	} = match parse_args(args.clone()) {
		Ok(parsed) => parsed,
		Err(err) => {
			eprintln!("{}", err);
			print_usage(program_name);
			return ExitCode::FAILURE;
		},
	};
	if verbose {
		eval::trace::set_verbose(true);
	}
	eval::trace::set_keep_submeshes(keep_submeshes);

	if let Some(detail) = builtins {
		print!("{}", builtins::format_builtins_markdown_with_detail(detail));
		return ExitCode::SUCCESS;
	}

	let expanded_paths;
	let module_paths: &[PathBuf] = if !highlight {
		expanded_paths = match resolve_input_paths(&input_paths) {
			Ok(paths) => paths,
			Err(err) => {
				eprintln!("{}", err);
				return ExitCode::FAILURE;
			},
		};
		&expanded_paths
	} else {
		&input_paths
	};

	let source_map = match load_modules(module_paths) {
		Ok(map) => map,
		Err(err) => {
			eprintln!("{}", err);
			return ExitCode::FAILURE;
		},
	};

	if highlight {
		print!("{}", highlight::highlight_to_ansi(source_map.combined()));
		return ExitCode::SUCCESS;
	}

	let (program, parse_errors, parse_warnings) = parser::parse(source_map.combined());

	for warning in &parse_warnings {
		warning.emit(&source_map);
	}

	if !parse_errors.is_empty() {
		for err in parse_errors {
			err.emit(&source_map);
		}
		return ExitCode::FAILURE;
	}

	let Some(program) = program else { return ExitCode::FAILURE };

	if check {
		let target_file_id = source_map.files().last().map(|f| f.id.as_str()).unwrap_or("");
		let entry_refs: Vec<&str> = entries.iter().map(String::as_str).collect();
		let strip_res = match analysis::strip_program(&source_map, &program, &entry_refs) {
			Ok(res) => res,
			Err(err) => {
				eprintln!("Error: {}", err);
				return ExitCode::FAILURE;
			},
		};
		let unused_items: Vec<_> = strip_res
			.removed
			.into_iter()
			.filter(|r| r.file_id == target_file_id)
			.collect();
		let unused_locals: Vec<_> = analysis::find_unused_locals(&source_map, &program)
			.into_iter()
			.filter(|l| l.file_id == target_file_id)
			.collect();

		let mut env = Environment::new_root();
		register_std_builtins(&mut env);
		let builtin_names = env.visible_names();
		let unresolved = analysis::find_unresolved_idents(&source_map, &program, &builtin_names);
		for u in &unresolved {
			eprintln!(
				"error: unresolved identifier `{}` in `{}` ({}:{}:{})",
				u.name, u.owner, u.file_id, u.line, u.col
			);
		}
		let call_errors = analysis::find_call_errors(&source_map, &program, &env);
		for err in &call_errors {
			eprintln!(
				"error: {} in `{}` ({}:{}:{})",
				err.message, err.owner, err.file_id, err.line, err.col
			);
		}

		if !unresolved.is_empty() || !call_errors.is_empty() {
			return ExitCode::FAILURE;
		}
		if unused_items.is_empty() && unused_locals.is_empty() {
			println!("OK: no unresolved identifiers, call errors, unused items, or local bindings in {}.", target_file_id);
		} else {
			for item in &unused_items {
				eprintln!("warning: unused {} `{}` in {}", item.kind, item.name, item.file_id);
			}
			for local in &unused_locals {
				eprintln!(
					"warning: unused local `{}` in `{}` ({})",
					local.name, local.owner, local.file_id
				);
			}
		}
		return ExitCode::SUCCESS;
	}

	if strip {
		let entry_refs: Vec<&str> = entries.iter().map(String::as_str).collect();
		let strip_res = match analysis::strip_program(&source_map, &program, &entry_refs) {
			Ok(res) => res,
			Err(err) => {
				eprintln!("Error: {}", err);
				return ExitCode::FAILURE;
			},
		};

		let (out_text, target_label, removed_list): (String, String, Vec<&analysis::RemovedItem>) = if bundle {
			(
				strip_res.bundled(),
				"bundled output".to_string(),
				strip_res.removed.iter().collect(),
			)
		} else if let Some((file_id, content)) = strip_res.files.last() {
			let list = strip_res
				.removed
				.iter()
				.filter(|r| &r.file_id == file_id)
				.collect();
			(content.clone(), file_id.clone(), list)
		} else {
			eprintln!("Error: No input files to strip.");
			return ExitCode::FAILURE;
		};

		if in_place {
			let target_path = module_paths.last().unwrap_or(&input_paths[input_paths.len() - 1]);
			if let Err(err) = std::fs::write(target_path, &out_text) {
				eprintln!("Error writing {}: {}", target_path.display(), err);
				return ExitCode::FAILURE;
			}
		} else if let Some(out_path) = explicit_output {
			if let Err(err) = std::fs::write(&out_path, &out_text) {
				eprintln!("Error writing {}: {}", out_path.display(), err);
				return ExitCode::FAILURE;
			}
		} else {
			print!("{}", out_text);
		}

		if removed_list.is_empty() {
			eprintln!("No unused items found in {}.", target_label);
		} else {
			eprintln!("Stripped {} unused item(s) from {}:", removed_list.len(), target_label);
			for item in removed_list {
				eprintln!("  - {} {}", item.kind, item.name);
			}
		}
		return ExitCode::SUCCESS;
	}

	let entry_name = entries.first().map(String::as_str).unwrap_or("main");
	let (result, param_metadata, export_summary) = {
		let ref mut env = Environment::new_root();
		let export_dir = if export_assets {
			let dir = explicit_output.clone().unwrap_or_else(|| {
				let stem = output_path
					.file_stem()
					.map(|s| s.to_string_lossy().into_owned())
					.unwrap_or_else(|| "scene".to_string());
				let parent = output_path.parent().unwrap_or_else(|| Path::new("."));
				parent.join(format!("{stem}_assets"))
			});
			let newest_source = module_paths
				.iter()
				.filter_map(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok())
				.max();
			*env.asset_mode.borrow_mut() = eval::env::AssetMode::Export {
				output_dir: dir.clone(),
				force,
				newest_source,
				exported: HashSet::new(),
				written: 0,
				skipped: 0,
			};
			Some(dir)
		} else {
			None
		};
		if let Err(err) = env.load_program(&program) {
			err.emit(&source_map);
			return ExitCode::FAILURE;
		}
		register_std_builtins(env);
		let (entry_args, param_metadata) =
			match build_entry_args(env, entry_name, &script_params, program.span) {
				Ok(args) => args,
				Err(err) => {
					eprintln!("{}", err);
					return ExitCode::FAILURE;
				},
			};
		let eval_start = std::time::Instant::now();
		let val = match env.invoke_entry(entry_name, program.span, &entry_args) {
			Ok(val) => val,
			Err(err) => {
				err.emit(&source_map);
				return ExitCode::FAILURE;
			},
		};
		eval::trace::log_phase("eval", eval_start.elapsed());
		let summary = export_dir.map(|dir| {
			let mode = env.asset_mode.borrow();
			match &*mode {
				eval::env::AssetMode::Export { written, skipped, .. } => (dir, *written, *skipped),
				_ => (dir, 0, 0),
			}
		});
		(val, param_metadata, summary)
	};

	eval::trace::print_report();

	if let Some((dir, written, skipped)) = export_summary {
		println!(
			"Assets ready in '{}': {} exported, {} up-to-date",
			dir.display(),
			written,
			skipped
		);
		return ExitCode::SUCCESS;
	}

	match result {
		eval::Value::Surface(s) => {
			let glb_metadata = metadata.then(|| glb::GlbMetadata {
				name: output_path.file_stem().map(|n| n.to_string_lossy().into_owned()),
				inputs: module_paths.iter().map(|p| p.display().to_string()).collect(),
				entry: entry_name.to_string(),
				command_line: Some(glb::format_command_line(&args)),
				args: args.clone(),
				parameters: param_metadata,
			});
			let export_start = std::time::Instant::now();
			glb::export_surface_glb_with_metadata(&output_path, &s, glb_metadata.as_ref())
				.expect("Failed to write GLB");
			eval::trace::log_phase("glb_export", export_start.elapsed());
			println!(
				"Exported surface mesh to '{}' ({} vertices, {} triangles)",
				output_path.display(),
				s.vertex_count(),
				s.triangle_count()
			);
		},
		other => println!("Result: {}", other.type_name()),
	}

	ExitCode::SUCCESS
}
