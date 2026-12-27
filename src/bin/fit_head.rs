//! Dedicated regularized head-surface fitter against an OpenUSD reference mesh (e.g. `examples/human.usdc`).
//!
//! Directly fits the high-resolution Catmull-Clark head region (`y >= 1.615, |x| <= 0.125`) of the
//! `"skin"` submesh from `examples/skeleton_flesh.ulam` onto the target head surface using `parry3d`
//! BVH closest-point queries + damped Laplacian regularization, while pinning the neck boundary
//! smoothly onto the `morph_wrap` body collar.
//!
//! Build & run with `--features fit`:
//!   cargo run --release --features fit --bin fit_head -- \
//!     --target examples/human.usdc \
//!     --ulam-model examples/skeleton_flesh.ulam \
//!     --out-glb examples/skeleton_flesh_head_fitted.glb \
//!     --out-json /tmp/head_fit.json

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use openusd::{gf, sdf, tf, usd};
use openusd_schemas::geom::{self, GprimSchema, MeshSchema, PointBasedSchema};
use parry3d::{
	math::{Pose, Vector as P3Vec3},
	query::PointQuery,
	shape::TriMesh,
};
use ulam::{
	ast::span::{Span, nospan},
	builtins, eval, glb, parser,
	surface::Surface,
};

#[derive(Debug)]
struct Args {
	target_path: PathBuf,
	ulam_model_path: PathBuf,
	out_glb: Option<PathBuf>,
	out_json: Option<PathBuf>,
	skin_res: usize,
	iterations: usize,
	step: f32,
	relax: f32,
	max_dist: f32,
	y_start: f32,
	y_full: f32,
	x_limit: f32,
}

fn parse_args() -> Result<Args, String> {
	let mut target_path = PathBuf::from("examples/human.usdc");
	let mut ulam_model_path = PathBuf::from("examples/skeleton_flesh.ulam");
	let mut out_glb: Option<PathBuf> = None;
	let mut out_json: Option<PathBuf> = None;
	let mut skin_res = 96usize;
	let mut iterations = 14usize;
	let mut step = 0.42f32;
	let mut relax = 0.30f32;
	let mut max_dist = 0.035f32;
	let mut y_start = 1.615f32;
	let mut y_full = 1.648f32;
	let mut x_limit = 0.125f32;

	let raw: Vec<String> = std::env::args().skip(1).collect();
	let mut i = 0usize;
	while i < raw.len() {
		let flag = raw[i].as_str();
		let next_val = |idx: &mut usize| -> Result<String, String> {
			*idx += 1;
			raw.get(*idx)
				.cloned()
				.ok_or_else(|| format!("missing value for {flag}"))
		};
		match flag {
			"--target" => target_path = PathBuf::from(next_val(&mut i)?),
			"--ulam-model" => ulam_model_path = PathBuf::from(next_val(&mut i)?),
			"--out-glb" => out_glb = Some(PathBuf::from(next_val(&mut i)?)),
			"--out-json" => out_json = Some(PathBuf::from(next_val(&mut i)?)),
			"--skin-res" => {
				skin_res = next_val(&mut i)?
					.parse::<usize>()
					.map_err(|e| format!("invalid --skin-res: {e}"))?;
			}
			"--iterations" => {
				iterations = next_val(&mut i)?
					.parse::<usize>()
					.map_err(|e| format!("invalid --iterations: {e}"))?;
			}
			"--step" => {
				step = next_val(&mut i)?
					.parse::<f32>()
					.map_err(|e| format!("invalid --step: {e}"))?;
			}
			"--relax" => {
				relax = next_val(&mut i)?
					.parse::<f32>()
					.map_err(|e| format!("invalid --relax: {e}"))?;
			}
			"--max-dist" => {
				max_dist = next_val(&mut i)?
					.parse::<f32>()
					.map_err(|e| format!("invalid --max-dist: {e}"))?;
			}
			"--y-start" => {
				y_start = next_val(&mut i)?
					.parse::<f32>()
					.map_err(|e| format!("invalid --y-start: {e}"))?;
			}
			"--y-full" => {
				y_full = next_val(&mut i)?
					.parse::<f32>()
					.map_err(|e| format!("invalid --y-full: {e}"))?;
			}
			"--x-limit" => {
				x_limit = next_val(&mut i)?
					.parse::<f32>()
					.map_err(|e| format!("invalid --x-limit: {e}"))?;
			}
			"-h" | "--help" => {
				return Err(
					"Usage: fit_head [OPTIONS]\n\
					  --target PATH       OpenUSD target mesh (default: examples/human.usdc)\n\
					  --ulam-model PATH   Ulam model path (default: examples/skeleton_flesh.ulam)\n\
					  --out-glb PATH      Optional output fitted GLB path\n\
					  --out-json PATH     Optional output JSON report path\n\
					  --skin-res N        Skin resolution for body evaluation (default: 96)\n\
					  --iterations N      Projection + relax iterations (default: 14)\n\
					  --step F            Closest-point step damping (default: 0.42)\n\
					  --relax F           Laplacian smoothing weight (default: 0.30)\n\
					  --max-dist F        Max projection distance in meters (default: 0.035)\n\
					  --y-start F         Lower pinned neck blend Y (default: 1.615)\n\
					  --y-full F          Full head fit weight Y (default: 1.648)\n\
					  --x-limit F         Max |X| for head region (default: 0.125)"
						.to_string(),
				);
			}
			other => return Err(format!("unknown flag: {other}")),
		}
		i += 1;
	}

	Ok(Args {
		target_path,
		ulam_model_path,
		out_glb,
		out_json,
		skin_res,
		iterations,
		step,
		relax,
		max_dist,
		y_start,
		y_full,
		x_limit,
	})
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
	let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
	t * t * (3.0 - 2.0 * t)
}

#[inline]
fn transform_point_usd(mat: &gf::Mat4d, p: [f32; 3]) -> [f32; 3] {
	let m = &mat.0;
	let x = p[0] as f64;
	let y = p[1] as f64;
	let z = p[2] as f64;
	let tx = m[0] * x + m[4] * y + m[8] * z + m[12];
	let ty = m[1] * x + m[5] * y + m[9] * z + m[13];
	let tz = m[2] * x + m[6] * y + m[10] * z + m[14];
	let tw = m[3] * x + m[7] * y + m[11] * z + m[15];
	let inv_w = if tw.abs() > 1e-12 { 1.0 / tw } else { 1.0 };
	[(tx * inv_w) as f32, (ty * inv_w) as f32, (tz * inv_w) as f32]
}

fn load_usd_target(path: &Path) -> Result<(Vec<[f32; 3]>, Vec<[u32; 3]>), String> {
	let path_str = path
		.to_str()
		.ok_or_else(|| format!("non-UTF-8 USD path: {}", path.display()))?;
	let registry = openusd_schemas::schema_registry();
	let stage = usd::Stage::builder()
		.schema_registry(registry)
		.open(path_str)
		.map_err(|e| format!("failed to open USD stage {}: {e}", path.display()))?;

	let mut mesh_paths: Vec<sdf::Path> = Vec::new();
	stage
		.traverse(usd::PrimPredicate::DEFAULT, |prim_path| {
			if let Ok(prim) = stage.prim(prim_path.clone())
				&& prim.is_a("Mesh").unwrap_or(false)
			{
				mesh_paths.push(prim_path.clone());
			}
		})
		.map_err(|e| format!("failed to traverse USD stage {}: {e}", path.display()))?;

	if mesh_paths.is_empty() {
		return Err(format!("USD stage {} contains no UsdGeom Mesh prims", path.display()));
	}

	let mut xform_cache = geom::XformCache::new(None);
	let mut positions: Vec<[f32; 3]> = Vec::new();
	let mut indices: Vec<[u32; 3]> = Vec::new();

	for prim_path in &mesh_paths {
		let prim = stage
			.prim(prim_path.clone())
			.map_err(|e| format!("failed to read prim {prim_path}: {e}"))?;
		let Some(mesh) = geom::Mesh::from_prim(prim.clone())
			.map_err(|e| format!("failed to bind Mesh schema on {prim_path}: {e}"))?
		else {
			continue;
		};
		let world_mat = xform_cache
			.local_to_world_transform(&prim)
			.map_err(|e| format!("failed to compute world transform for {prim_path}: {e}"))?;

		let points = mesh
			.points_attr()
			.get::<Vec<gf::Vec3f>>()
			.map_err(|e| format!("failed to read points on {prim_path}: {e}"))?
			.unwrap_or_default();
		let face_counts = mesh
			.face_vertex_counts_attr()
			.get::<Vec<i32>>()
			.map_err(|e| format!("failed to read faceVertexCounts on {prim_path}: {e}"))?
			.unwrap_or_default();
		let face_indices = mesh
			.face_vertex_indices_attr()
			.get::<Vec<i32>>()
			.map_err(|e| format!("failed to read faceVertexIndices on {prim_path}: {e}"))?
			.unwrap_or_default();

		let left_handed = mesh
			.orientation_attr()
			.get::<tf::Token>()
			.ok()
			.flatten()
			.is_some_and(|t| t.as_str() == "leftHanded");

		let base_vert = positions.len() as u32;
		for pt in &points {
			positions.push(transform_point_usd(&world_mat, [pt.x, pt.y, pt.z]));
		}

		let mut cursor = 0usize;
		for &count_i32 in &face_counts {
			if count_i32 < 3 {
				cursor = cursor.saturating_add(count_i32.max(0) as usize);
				continue;
			}
			let count = count_i32 as usize;
			if cursor + count > face_indices.len() {
				break;
			}
			for i in 1..(count - 1) {
				let (o1, o2) = if left_handed { (i + 1, i) } else { (i, i + 1) };
				let Ok(v0) = u32::try_from(face_indices[cursor]) else { continue };
				let Ok(v1) = u32::try_from(face_indices[cursor + o1]) else { continue };
				let Ok(v2) = u32::try_from(face_indices[cursor + o2]) else { continue };
				let i0 = base_vert + v0;
				let i1 = base_vert + v1;
				let i2 = base_vert + v2;
				if (i0 as usize) < positions.len()
					&& (i1 as usize) < positions.len()
					&& (i2 as usize) < positions.len()
				{
					indices.push([i0, i1, i2]);
				}
			}
			cursor += count;
		}
	}

	let mut raw_min = [f32::INFINITY; 3];
	let mut raw_max = [f32::NEG_INFINITY; 3];
	for p in &positions {
		for k in 0..3 {
			raw_min[k] = raw_min[k].min(p[k]);
			raw_max[k] = raw_max[k].max(p[k]);
		}
	}
	if raw_max[2] - raw_min[2] > (raw_max[1] - raw_min[1]) * 1.5 {
		let z_floor = raw_min[2];
		for p in &mut positions {
			*p = [p[0], p[2] - z_floor, -p[1]];
		}
		let mut z_sum = 0.0f64;
		let mut z_cnt = 0usize;
		for p in &positions {
			if p[1] >= 1.10 && p[1] <= 1.45 && p[0].abs() < 0.17 {
				z_sum += p[2] as f64;
				z_cnt += 1;
			}
		}
		if z_cnt > 0 {
			let z_shift = (z_sum / z_cnt as f64) as f32;
			for p in &mut positions {
				p[2] -= z_shift;
			}
		}
	}

	Ok((positions, indices))
}

fn evaluate_model_surface(model_path: &Path, skin_res: usize) -> Result<Surface, String> {
	let source = fs::read_to_string(model_path)
		.map_err(|e| format!("failed to read {}: {e}", model_path.display()))?;
	let dir = model_path.parent().unwrap_or_else(|| Path::new("."));
	let mut module_paths: Vec<PathBuf> = Vec::new();
	if let Some(first_line) = source.lines().next()
		&& let Some(rest) = first_line.strip_prefix("#!/usr/bin/env -S ulam ")
	{
		for tok in rest.split_whitespace() {
			module_paths.push(dir.join(tok));
		}
	}
	if module_paths.is_empty() {
		module_paths.push(model_path.to_path_buf());
	}

	let mut combined = String::new();
	for path in &module_paths {
		let text = fs::read_to_string(path)
			.map_err(|e| format!("failed to read {}: {e}", path.display()))?;
		combined.push_str(&text);
		combined.push('\n');
	}
	let (program, parse_errors) =
		chumsky::Parser::parse(&parser::parser(), &combined).into_output_errors();
	let Some(program) = program else {
		return Err(format!("parse error in {}: {parse_errors:?}", model_path.display()));
	};

	let mut env = eval::Environment::new_root();
	env.load_program(&program).map_err(|e| format!("load_program failed: {e:?}"))?;
	builtins::register_std_builtins(&mut env);

	let span = Span { start: 0, end: 0, context: () };
	let eval_args = vec![
		eval::EvaluatedArg { name: Some(nospan("include_skeleton")), value: nospan(eval::Value::Bool(true)), span },
		eval::EvaluatedArg { name: Some(nospan("include_muscles")), value: nospan(eval::Value::Bool(true)), span },
		eval::EvaluatedArg { name: Some(nospan("include_fascia")), value: nospan(eval::Value::Bool(true)), span },
		eval::EvaluatedArg { name: Some(nospan("include_skin")), value: nospan(eval::Value::Bool(true)), span },
		eval::EvaluatedArg { name: Some(nospan("include_rig")), value: nospan(eval::Value::Bool(false)), span },
		eval::EvaluatedArg { name: Some(nospan("skin_res")), value: nospan(eval::Value::Integer(skin_res as i64)), span },
	];
	match env.invoke_entry("main", span, &eval_args) {
		Ok(eval::Value::Surface(surface)) => Ok((*surface).clone()),
		Ok(other) => Err(format!("expected Surface from main(), got {}", other.type_name())),
		Err(e) => Err(format!("failed to evaluate {}: {e:?}", model_path.display())),
	}
}

fn classify_head_zone(p: [f32; 3]) -> &'static str {
	let ax = p[0].abs();
	if p[1] >= 1.80 {
		"crown"
	} else if p[1] >= 1.74 && p[2] >= 0.04 {
		"forehead"
	} else if p[1] >= 1.68 && ax >= 0.064 && p[2] >= -0.045 && p[2] <= 0.025 {
		"ear"
	} else if p[1] >= 1.68 && p[2] >= 0.05 {
		"eyes_nose"
	} else if p[1] >= 1.62 && p[2] >= 0.05 {
		"mouth_chin"
	} else if p[2] <= -0.04 {
		"occiput"
	} else if p[1] < 1.65 {
		"jaw_neck"
	} else {
		"cheek"
	}
}

#[derive(Default)]
struct DistStats {
	count: usize,
	sum_abs: f64,
	sum_sq: f64,
	max_abs: f32,
	dists: Vec<f32>,
}

impl DistStats {
	fn push(&mut self, d: f32) {
		let a = d.abs();
		self.count += 1;
		self.sum_abs += a as f64;
		self.sum_sq += (a as f64) * (a as f64);
		if a > self.max_abs {
			self.max_abs = a;
		}
		self.dists.push(a);
	}

	fn rmse_mm(&self) -> f32 {
		if self.count == 0 {
			0.0
		} else {
			((self.sum_sq / self.count as f64).sqrt() * 1000.0) as f32
		}
	}

	fn mean_mm(&self) -> f32 {
		if self.count == 0 {
			0.0
		} else {
			((self.sum_abs / self.count as f64) * 1000.0) as f32
		}
	}

	fn p95_mm(&mut self) -> f32 {
		if self.dists.is_empty() {
			return 0.0;
		}
		self.dists.sort_by(|a, b| a.total_cmp(b));
		let idx = ((self.dists.len() - 1) as f32 * 0.95).round() as usize;
		self.dists[idx] * 1000.0
	}
}

fn measure_head(
	positions: &[[f32; 3]],
	target: &TriMesh,
	y_start: f32,
	x_limit: f32,
) -> (DistStats, Vec<(&'static str, DistStats)>) {
	let zones = [
		"crown",
		"forehead",
		"eyes_nose",
		"mouth_chin",
		"cheek",
		"ear",
		"occiput",
		"jaw_neck",
	];
	let mut overall = DistStats::default();
	let mut by_zone: Vec<(&'static str, DistStats)> =
		zones.iter().map(|&z| (z, DistStats::default())).collect();

	for &p in positions {
		if p[1] < y_start || p[0].abs() > x_limit {
			continue;
		}
		let proj = target.project_point(&Pose::identity(), P3Vec3::new(p[0], p[1], p[2]), true);
		let dx = proj.point.x - p[0];
		let dy = proj.point.y - p[1];
		let dz = proj.point.z - p[2];
		let d = (dx * dx + dy * dy + dz * dz).sqrt();
		overall.push(d);
		let zone = classify_head_zone(p);
		if let Some((_, zs)) = by_zone.iter_mut().find(|(z, _)| *z == zone) {
			zs.push(d);
		}
	}
	(overall, by_zone)
}

fn build_adjacency(vert_count: usize, indices: &[[u32; 3]]) -> Vec<Vec<usize>> {
	let mut adj = vec![Vec::<usize>::new(); vert_count];
	for tri in indices {
		let a = tri[0] as usize;
		let b = tri[1] as usize;
		let c = tri[2] as usize;
		if a < vert_count && b < vert_count && c < vert_count {
			adj[a].push(b);
			adj[a].push(c);
			adj[b].push(a);
			adj[b].push(c);
			adj[c].push(a);
			adj[c].push(b);
		}
	}
	for list in &mut adj {
		list.sort_unstable();
		list.dedup();
	}
	adj
}

fn main() -> ExitCode {
	let t0 = Instant::now();
	let args = match parse_args() {
		Ok(a) => a,
		Err(msg) => {
			eprintln!("{msg}");
			return ExitCode::FAILURE;
		}
	};

	println!("Loading target: {}", args.target_path.display());
	let (t_pos, t_idx) = match load_usd_target(&args.target_path) {
		Ok(m) => m,
		Err(e) => {
			eprintln!("error: {e}");
			return ExitCode::FAILURE;
		}
	};
	let target_verts: Vec<P3Vec3> = t_pos.iter().map(|p| P3Vec3::new(p[0], p[1], p[2])).collect();
	let target_tris = TriMesh::new(target_verts, t_idx).expect("failed to build target TriMesh");
	println!("  Target: {} verts, {} tris", t_pos.len(), target_tris.indices().len());

	println!("Evaluating model: {} (skin_res={})", args.ulam_model_path.display(), args.skin_res);
	let mut surface = match evaluate_model_surface(&args.ulam_model_path, args.skin_res) {
		Ok(s) => s,
		Err(e) => {
			eprintln!("error: {e}");
			return ExitCode::FAILURE;
		}
	};

	let Some(skin_idx) = surface
		.submeshes
		.iter()
		.position(|sm| sm.material.name.as_deref() == Some("skin"))
	else {
		eprintln!("error: model contains no submesh named 'skin'");
		return ExitCode::FAILURE;
	};

	let sm = &mut surface.submeshes[skin_idx];
	let weights: Vec<f32> = sm
		.positions
		.iter()
		.map(|p| {
			if p[0].abs() > args.x_limit || p[1] < args.y_start {
				0.0
			} else {
				let wy = smoothstep(args.y_start, args.y_full, p[1]);
				let wx = 1.0 - smoothstep(args.x_limit - 0.015, args.x_limit, p[0].abs());
				wy * wx
			}
		})
		.collect();
	let active_count = weights.iter().filter(|&&w| w > 0.0).count();
	println!("  Head fit vertices: {active_count} / {} total skin verts", sm.positions.len());

	let (mut before_all, before_zones) =
		measure_head(&sm.positions, &target_tris, args.y_start, args.x_limit);
	println!(
		"\n[BEFORE] head RMSE={:.2} mm  mean={:.2} mm  p95={:.2} mm  max={:.2} mm",
		before_all.rmse_mm(),
		before_all.mean_mm(),
		before_all.p95_mm(),
		before_all.max_abs * 1000.0
	);
	for (zone, zs) in &before_zones {
		if zs.count > 0 {
			println!("  {zone:<12} RMSE={:5.2} mm  mean={:5.2} mm  verts={}", zs.rmse_mm(), zs.mean_mm(), zs.count);
		}
	}

	let adj = build_adjacency(sm.positions.len(), &sm.indices);
	let mut next_pos = sm.positions.clone();

	for iter in 0..args.iterations {
		// Step 1: damped closest-point projection onto human.usdc
		for (i, &w) in weights.iter().enumerate() {
			if w <= 0.0 {
				next_pos[i] = sm.positions[i];
				continue;
			}
			let p = sm.positions[i];
			let proj = target_tris.project_point(&Pose::identity(), P3Vec3::new(p[0], p[1], p[2]), true);
			let dx = proj.point.x - p[0];
			let dy = proj.point.y - p[1];
			let dz = proj.point.z - p[2];
			let dist = (dx * dx + dy * dy + dz * dz).sqrt();
			if dist > args.max_dist || dist < 1e-6 {
				next_pos[i] = p;
				continue;
			}
			let alpha = args.step * w;
			next_pos[i] = [p[0] + dx * alpha, p[1] + dy * alpha, p[2] + dz * alpha];
		}

		// Step 2: damped Laplacian smoothing on head vertices to keep quad flow smooth
		if args.relax > 0.0 {
			let prev = next_pos.clone();
			for (i, &w) in weights.iter().enumerate() {
				if w <= 0.0 || adj[i].is_empty() {
					continue;
				}
				let mut avg = [0.0f32; 3];
				for &nb in &adj[i] {
					avg[0] += prev[nb][0];
					avg[1] += prev[nb][1];
					avg[2] += prev[nb][2];
				}
				let inv = 1.0 / adj[i].len() as f32;
				let r = args.relax * w;
				next_pos[i] = [
					prev[i][0] + (avg[0] * inv - prev[i][0]) * r,
					prev[i][1] + (avg[1] * inv - prev[i][1]) * r,
					prev[i][2] + (avg[2] * inv - prev[i][2]) * r,
				];
			}
		}

		sm.positions.copy_from_slice(&next_pos);
		if iter == args.iterations - 1 {
			sm.normals = Surface::compute_smooth_normals(&sm.positions, &sm.indices);
		}
	}

	let (mut after_all, after_zones) =
		measure_head(&sm.positions, &target_tris, args.y_start, args.x_limit);
	println!(
		"\n[AFTER ] head RMSE={:.2} mm  mean={:.2} mm  p95={:.2} mm  max={:.2} mm",
		after_all.rmse_mm(),
		after_all.mean_mm(),
		after_all.p95_mm(),
		after_all.max_abs * 1000.0
	);
	for (zone, zs) in &after_zones {
		if zs.count > 0 {
			println!("  {zone:<12} RMSE={:5.2} mm  mean={:5.2} mm  verts={}", zs.rmse_mm(), zs.mean_mm(), zs.count);
		}
	}

	if let Some(json_path) = &args.out_json {
		let mut out = String::new();
		let _ = writeln!(out, "{{");
		let _ = writeln!(out, "  \"iterations\": {},", args.iterations);
		let _ = writeln!(out, "  \"active_head_verts\": {active_count},");
		let _ = writeln!(out, "  \"before_rmse_mm\": {:.3},", before_all.rmse_mm());
		let _ = writeln!(out, "  \"after_rmse_mm\": {:.3},", after_all.rmse_mm());
		let _ = writeln!(out, "  \"after_mean_mm\": {:.3},", after_all.mean_mm());
		let _ = writeln!(out, "  \"after_p95_mm\": {:.3},", after_all.p95_mm());
		let _ = writeln!(out, "  \"after_max_mm\": {:.3},", after_all.max_abs * 1000.0);
		let _ = writeln!(out, "  \"zones\": [");
		let non_empty: Vec<_> = after_zones.iter().filter(|(_, s)| s.count > 0).collect();
		for (idx, (zone, zs)) in non_empty.iter().enumerate() {
			let comma = if idx + 1 < non_empty.len() { "," } else { "" };
			let _ = writeln!(
				out,
				"    {{\"zone\": \"{zone}\", \"rmse_mm\": {:.3}, \"mean_mm\": {:.3}, \"verts\": {}}}{comma}",
				zs.rmse_mm(),
				zs.mean_mm(),
				zs.count
			);
		}
		let _ = writeln!(out, "  ]");
		let _ = writeln!(out, "}}");
		if let Err(e) = fs::write(json_path, out) {
			eprintln!("error writing {}: {e}", json_path.display());
			return ExitCode::FAILURE;
		}
		println!("\nWrote report: {}", json_path.display());
	}

	if let Some(glb_path) = &args.out_glb {
		if let Err(e) = glb::export_surface_glb(glb_path, &surface) {
			eprintln!("error writing {}: {e}", glb_path.display());
			return ExitCode::FAILURE;
		}
		println!("Wrote fitted GLB: {}", glb_path.display());
	}

	println!("Done in {:.2}s", t0.elapsed().as_secs_f32());
	ExitCode::SUCCESS
}
