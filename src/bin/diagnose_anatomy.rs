//! Standalone missing-anatomy diagnostic tool.
//!
//! Compares an evaluated layered `.ulam` model (e.g. `examples/skeleton_flesh.ulam`)
//! against an OpenUSD reference mesh (e.g. `examples/human.usdc`), clusters bilateral
//! inward deficits (where our `skin` sits inside the target), classifies each cluster
//! as `empty_gap` vs `thin_or_misoriented` using distances to muscles, fascia, and bones,
//! and optionally saves/diffs JSON snapshots across edits.
//!
//! Usage:
//!   cargo run --release --features fit --bin diagnose_anatomy -- \
//!     --target examples/human.usdc \
//!     --ulam-model examples/skeleton_flesh.ulam \
//!     --save-json /tmp/anatomy_baseline.json
//!
//!   cargo run --release --features fit --bin diagnose_anatomy -- \
//!     --compare /tmp/anatomy_baseline.json

use std::{
	collections::HashMap,
	fs,
	path::{Path, PathBuf},
	process::ExitCode,
	time::Instant,
};

use openusd::{gf, sdf, tf, usd};
use openusd_schemas::geom::{self, GprimSchema, MeshSchema, PointBasedSchema};
use parry3d::{
	math::Vector,
	query::PointQuery,
	shape::{TriMesh, TriMeshFlags},
};
use rayon::prelude::*;
use ulam::{
	ast::span::nospan,
	builtins, eval, parser,
	surface::SubMesh,
	text,
};

// ---------------------------------------------------------------------------
// CLI options
// ---------------------------------------------------------------------------

struct CliConfig {
	target_path: PathBuf,
	ulam_model_path: PathBuf,
	threshold_mm: f32,
	cluster_radius: f32,
	top_n: usize,
	skin_res: i64,
	save_json: Option<PathBuf>,
	compare_json: Option<PathBuf>,
	include_protrusions: bool,
}

impl Default for CliConfig {
	fn default() -> Self {
		Self {
			target_path: PathBuf::from("examples/human.usdc"),
			ulam_model_path: PathBuf::from("examples/skeleton_flesh.ulam"),
			threshold_mm: 12.0,
			cluster_radius: 0.045,
			top_n: 8,
			skin_res: 96,
			save_json: None,
			compare_json: None,
			include_protrusions: false,
		}
	}
}

fn parse_args() -> Result<CliConfig, String> {
	let mut config = CliConfig::default();
	let mut args = std::env::args().skip(1);
	while let Some(arg) = args.next() {
		match arg.as_str() {
			"--target" => {
				config.target_path = PathBuf::from(args.next().ok_or("missing value for --target")?);
			}
			"--ulam-model" => {
				config.ulam_model_path = PathBuf::from(args.next().ok_or("missing value for --ulam-model")?);
			}
			"--threshold-mm" => {
				let v = args.next().ok_or("missing value for --threshold-mm")?;
				config.threshold_mm = v.parse().map_err(|_| format!("invalid --threshold-mm: {v}"))?;
			}
			"--cluster-radius" => {
				let v = args.next().ok_or("missing value for --cluster-radius")?;
				config.cluster_radius = v.parse().map_err(|_| format!("invalid --cluster-radius: {v}"))?;
			}
			"--top" => {
				let v = args.next().ok_or("missing value for --top")?;
				config.top_n = v.parse().map_err(|_| format!("invalid --top: {v}"))?;
			}
			"--skin-res" => {
				let v = args.next().ok_or("missing value for --skin-res")?;
				config.skin_res = v.parse().map_err(|_| format!("invalid --skin-res: {v}"))?;
			}
			"--save-json" => {
				config.save_json = Some(PathBuf::from(args.next().ok_or("missing value for --save-json")?));
			}
			"--compare" => {
				config.compare_json = Some(PathBuf::from(args.next().ok_or("missing value for --compare")?));
			}
			"--include-protrusions" => {
				config.include_protrusions = true;
			}
			"-h" | "--help" => {
				println!(
					"Usage: diagnose_anatomy [OPTIONS]\n\
					  --target PATH           OpenUSD target mesh (default: examples/human.usdc)\n\
					  --ulam-model PATH       Layered .ulam model (default: examples/skeleton_flesh.ulam)\n\
					  --threshold-mm FLOAT    Minimum error in mm to cluster (default: 12.0)\n\
					  --cluster-radius FLOAT  Bilateral cluster merge radius in meters (default: 0.045)\n\
					  --top N                 Number of clusters to display (default: 8)\n\
					  --skin-res INT          Override skin_res for faster iteration (default: 96)\n\
					  --save-json PATH        Write cluster report JSON snapshot\n\
					  --compare PATH          Diff against a previous JSON snapshot\n\
					  --include-protrusions   Also report outward protrusion clusters"
				);
				std::process::exit(0);
			}
			other => return Err(format!("unknown argument: {other}")),
		}
	}
	Ok(config)
}

// ---------------------------------------------------------------------------
// Minimal geometry & ray-parity containment
// ---------------------------------------------------------------------------

#[inline]
fn to_vec(p: [f32; 3]) -> Vector {
	Vector::new(p[0], p[1], p[2])
}

#[inline]
fn dist_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
	let dx = a[0] - b[0];
	let dy = a[1] - b[1];
	let dz = a[2] - b[2];
	dx * dx + dy * dy + dz * dz
}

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

struct MeshData {
	positions: Vec<[f32; 3]>,
	indices: Vec<[u32; 3]>,
	bvh: TriMesh,
	y_min: f32,
	y_span: f32,
	y_buckets: Vec<Vec<u32>>,
}

const Y_BUCKET_COUNT: usize = 128;

impl MeshData {
	fn from_raw(positions: Vec<[f32; 3]>, indices: Vec<[u32; 3]>, label: &str) -> Result<Self, String> {
		let parry_verts: Vec<Vector> = positions.iter().copied().map(to_vec).collect();
		let bvh = TriMesh::with_flags(parry_verts, indices.clone(), TriMeshFlags::empty())
			.map_err(|e| format!("failed to build TriMesh for {label}: {e}"))?;

		let mut y_min = f32::INFINITY;
		let mut y_max = f32::NEG_INFINITY;
		for p in &positions {
			y_min = y_min.min(p[1]);
			y_max = y_max.max(p[1]);
		}
		let y_span = (y_max - y_min).max(1e-5);
		let mut y_buckets = vec![Vec::new(); Y_BUCKET_COUNT];
		for (tri_idx, tri) in indices.iter().enumerate() {
			let a = positions[tri[0] as usize];
			let b = positions[tri[1] as usize];
			let c = positions[tri[2] as usize];
			let t_min = a[1].min(b[1]).min(c[1]);
			let t_max = a[1].max(b[1]).max(c[1]);
			let b0 = (((t_min - y_min) / y_span) * (Y_BUCKET_COUNT as f32))
				.floor()
				.clamp(0.0, (Y_BUCKET_COUNT - 1) as f32) as usize;
			let b1 = (((t_max - y_min) / y_span) * (Y_BUCKET_COUNT as f32))
				.floor()
				.clamp(0.0, (Y_BUCKET_COUNT - 1) as f32) as usize;
			for bucket in &mut y_buckets[b0..=b1] {
				bucket.push(tri_idx as u32);
			}
		}

		Ok(Self {
			positions,
			indices,
			bvh,
			y_min,
			y_span,
			y_buckets,
		})
	}

	fn closest_distance(&self, p: [f32; 3]) -> f32 {
		let proj = self.bvh.project_local_point(to_vec(p), false);
		let dx = p[0] - proj.point.x;
		let dy = p[1] - proj.point.y;
		let dz = p[2] - proj.point.z;
		(dx * dx + dy * dy + dz * dz).sqrt()
	}

	/// 3-ray majority-vote ±X ray-parity inside/outside test (resilient to flipped normals
	/// and single-ray parity flips near open seams or interior back-walls).
	fn contains_point(&self, q: [f32; 3]) -> bool {
		const OFFSETS: [(f32, f32, bool); 3] = [
			(1.37e-6, 2.91e-6, true),
			(-3.13e-6, 1.79e-6, false),
			(2.41e-6, -2.57e-6, true),
		];
		let mut inside_votes = 0u32;
		for &(dy, dz, pos_x) in &OFFSETS {
			if self.ray_parity_x(q, dy, dz, pos_x) {
				inside_votes += 1;
			}
		}
		inside_votes >= 2
	}

	fn ray_parity_x(&self, q: [f32; 3], dy: f32, dz: f32, pos_x: bool) -> bool {
		let py = q[1] + dy;
		let pz = q[2] + dz;
		if py < self.y_min || py > self.y_min + self.y_span {
			return false;
		}
		let bucket_idx = (((py - self.y_min) / self.y_span) * (Y_BUCKET_COUNT as f32))
			.floor()
			.clamp(0.0, (Y_BUCKET_COUNT - 1) as f32) as usize;
		let mut hits = 0u32;
		for &tri_idx in &self.y_buckets[bucket_idx] {
			let tri = self.indices[tri_idx as usize];
			let a = self.positions[tri[0] as usize];
			let b = self.positions[tri[1] as usize];
			let c = self.positions[tri[2] as usize];

			let ymin = a[1].min(b[1]).min(c[1]);
			let ymax = a[1].max(b[1]).max(c[1]);
			if py < ymin || py > ymax {
				continue;
			}
			let zmin = a[2].min(b[2]).min(c[2]);
			let zmax = a[2].max(b[2]).max(c[2]);
			if pz < zmin || pz > zmax {
				continue;
			}

			// 2D barycentric test in (Y, Z) plane
			let e1y = b[1] - a[1];
			let e1z = b[2] - a[2];
			let e2y = c[1] - a[1];
			let e2z = c[2] - a[2];
			let det = e1y * e2z - e1z * e2y;
			if det.abs() < 1e-12 {
				continue;
			}
			let inv_det = 1.0 / det;
			let ty = py - a[1];
			let tz = pz - a[2];
			let u = (ty * e2z - tz * e2y) * inv_det;
			if !(0.0..=1.0).contains(&u) {
				continue;
			}
			let v = (e1y * tz - e1z * ty) * inv_det;
			if v < 0.0 || u + v > 1.0 {
				continue;
			}
			let ix = a[0] + u * (b[0] - a[0]) + v * (c[0] - a[0]);
			if (pos_x && ix > q[0]) || (!pos_x && ix < q[0]) {
				hits += 1;
			}
		}
		hits % 2 == 1
	}
}

fn concat_submeshes(submeshes: &[&SubMesh]) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
	let mut positions = Vec::new();
	let mut indices = Vec::new();
	for sm in submeshes {
		let base = positions.len() as u32;
		positions.extend_from_slice(&sm.positions);
		for tri in &sm.indices {
			indices.push([base + tri[0], base + tri[1], base + tri[2]]);
		}
	}
	(positions, indices)
}

// ---------------------------------------------------------------------------
// Load OpenUSD target (matching fit_anatomy.rs Z-up -> Y-up convention)
// ---------------------------------------------------------------------------

fn load_usd_target(path: &Path) -> Result<MeshData, String> {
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

	MeshData::from_raw(positions, indices, &path.display().to_string())
}

// ---------------------------------------------------------------------------
// Evaluate layered .ulam model directly in memory
// ---------------------------------------------------------------------------

struct ModelLayers {
	skin: MeshData,
	muscles: Option<MeshData>,
	fascia: Option<MeshData>,
	bones: Vec<(String, MeshData)>,
}

fn load_model_layers(model_path: &Path, skin_res: i64) -> Result<ModelLayers, String> {
	let input_paths = vec![model_path.to_path_buf()];
	let resolved = text::resolve_input_paths(&input_paths)?;
	let source_map = text::load_modules(&resolved)?;
	let combined = source_map.combined().to_string();
	let (program, parse_errors) = chumsky::Parser::parse(&parser::parser(), &combined).into_output_errors();
	if !parse_errors.is_empty() {
		return Err(format!("parse error loading {}", model_path.display()));
	}
	let Some(program) = program else {
		return Err(format!("empty program loading {}", model_path.display()));
	};

	let mut env = eval::Environment::new_root();
	env.load_program(&program).map_err(|e| format!("load_program failed: {e:?}"))?;
	builtins::register_std_builtins(&mut env);

	let span = ulam::ast::span::Span { start: 0, end: 0, context: () };
	let args = vec![
		eval::EvaluatedArg { name: Some(nospan("include_skeleton")), value: nospan(eval::Value::Bool(true)), span },
		eval::EvaluatedArg { name: Some(nospan("include_muscles")), value: nospan(eval::Value::Bool(true)), span },
		eval::EvaluatedArg { name: Some(nospan("include_fascia")), value: nospan(eval::Value::Bool(true)), span },
		eval::EvaluatedArg { name: Some(nospan("include_skin")), value: nospan(eval::Value::Bool(true)), span },
		eval::EvaluatedArg { name: Some(nospan("include_rig")), value: nospan(eval::Value::Bool(false)), span },
		eval::EvaluatedArg { name: Some(nospan("skin_transmission")), value: nospan(eval::Value::Float(0.0)), span },
		eval::EvaluatedArg { name: Some(nospan("skin_res")), value: nospan(eval::Value::Integer(skin_res)), span },
	];
	let val = env
		.invoke_entry("main", span, &args)
		.map_err(|e| format!("failed to evaluate {}: {e:?}", model_path.display()))?;
	let surface = match val {
		eval::Value::Surface(surface) => (*surface).clone(),
		other => return Err(format!("expected Surface from main(), got {}", other.type_name())),
	};

	let mut skin_subs = Vec::new();
	let mut muscle_subs = Vec::new();
	let mut fascia_subs = Vec::new();
	let mut bone_groups: HashMap<String, Vec<&SubMesh>> = HashMap::new();

	for sm in &surface.submeshes {
		let name = sm.material.name.as_deref().unwrap_or("unnamed");
		match name {
			"skin" => skin_subs.push(sm),
			"muscles" => muscle_subs.push(sm),
			"fascia" => fascia_subs.push(sm),
			other => {
				bone_groups.entry(other.to_string()).or_default().push(sm);
			}
		}
	}

	if skin_subs.is_empty() {
		return Err("model produced no 'skin' submesh".to_string());
	}
	let (skin_p, skin_i) = concat_submeshes(&skin_subs);
	let skin = MeshData::from_raw(skin_p, skin_i, "skin")?;

	let muscles = if muscle_subs.is_empty() {
		None
	} else {
		let (p, i) = concat_submeshes(&muscle_subs);
		Some(MeshData::from_raw(p, i, "muscles")?)
	};
	let fascia = if fascia_subs.is_empty() {
		None
	} else {
		let (p, i) = concat_submeshes(&fascia_subs);
		Some(MeshData::from_raw(p, i, "fascia")?)
	};

	let mut bones = Vec::new();
	let mut bone_names: Vec<String> = bone_groups.keys().cloned().collect();
	bone_names.sort();
	for name in bone_names {
		let (p, i) = concat_submeshes(&bone_groups[&name]);
		if !p.is_empty() && !i.is_empty() {
			bones.push((name.clone(), MeshData::from_raw(p, i, &name)?));
		}
	}

	Ok(ModelLayers {
		skin,
		muscles,
		fascia,
		bones,
	})
}

// ---------------------------------------------------------------------------
// Error clustering & anatomical tagging
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct ErrorSample {
	mirrored: [f32; 3],
	error_mm: f32,
}

#[derive(Clone, Debug)]
struct AnatomyCluster {
	region: String,
	centroid: [f32; 3],
	bbox_min: [f32; 3],
	bbox_max: [f32; 3],
	peak_mm: f32,
	mean_mm: f32,
	vertex_count: usize,
	nearest_bone: String,
	bone_dist_mm: f32,
	muscle_dist_mm: f32,
	fascia_dist_mm: f32,
	diagnosis: String,
}

fn region_hint(c: [f32; 3], nearest_bone: &str) -> String {
	let ax = c[0];
	let y = c[1];
	let z = c[2];
	let side = if z >= 0.015 {
		"anterior"
	} else if z <= -0.025 {
		"posterior"
	} else {
		"lateral"
	};
	if y >= 1.63 {
		return format!("{side} head/jaw ({nearest_bone})");
	}
	if y >= 1.52 && ax < 0.12 {
		return format!("{side} neck ({nearest_bone})");
	}
	if y >= 1.44 && y < 1.56 && ax >= 0.02 && ax < 0.22 {
		return format!("{side} clavicle/shoulder ({nearest_bone})");
	}
	if y >= 1.32 && y < 1.46 && ax < 0.22 {
		return format!("{side} upper chest/back ({nearest_bone})");
	}
	if y >= 1.12 && y < 1.32 && ax < 0.20 {
		return format!("{side} mid torso/waist ({nearest_bone})");
	}
	if y >= 0.94 && y < 1.12 && ax < 0.22 {
		return format!("{side} pelvis/hip ({nearest_bone})");
	}
	if y >= 0.95 && ax >= 0.22 {
		return if y >= 1.24 {
			format!("{side} upper arm ({nearest_bone})")
		} else {
			format!("{side} forearm/hand ({nearest_bone})")
		};
	}
	if y >= 0.56 {
		return format!("{side} thigh ({nearest_bone})");
	}
	if y >= 0.46 {
		return format!("{side} knee ({nearest_bone})");
	}
	if y >= 0.10 {
		return format!("{side} lower leg/calf ({nearest_bone})");
	}
	format!("{side} ankle/foot ({nearest_bone})")
}

fn cluster_samples(
	samples: &[ErrorSample],
	radius: f32,
	layers: &ModelLayers,
) -> Vec<AnatomyCluster> {
	if samples.is_empty() {
		return Vec::new();
	}
	let r2 = radius * radius;
	let n = samples.len();
	let mut visited = vec![false; n];
	let mut clusters = Vec::new();

	// Sort descending by error so seeds start at local peaks.
	let mut order: Vec<usize> = (0..n).collect();
	order.sort_by(|&a, &b| samples[b].error_mm.total_cmp(&samples[a].error_mm));

	for seed_idx in order {
		if visited[seed_idx] {
			continue;
		}
		visited[seed_idx] = true;
		let mut members = vec![seed_idx];
		let mut queue = vec![seed_idx];
		while let Some(cur) = queue.pop() {
			let cp = samples[cur].mirrored;
			for j in 0..n {
				if !visited[j] && dist_sq(cp, samples[j].mirrored) <= r2 {
					visited[j] = true;
					members.push(j);
					queue.push(j);
				}
			}
		}

		// Ignore tiny single-vertex noise spikes.
		if members.len() < 3 {
			continue;
		}

		let mut sum = [0.0f64; 3];
		let mut bbox_min = [f32::INFINITY; 3];
		let mut bbox_max = [f32::NEG_INFINITY; 3];
		let mut peak_mm = 0.0f32;
		let mut err_sum = 0.0f64;
		for &m in &members {
			let s = &samples[m];
			for k in 0..3 {
				sum[k] += s.mirrored[k] as f64;
				bbox_min[k] = bbox_min[k].min(s.mirrored[k]);
				bbox_max[k] = bbox_max[k].max(s.mirrored[k]);
			}
			peak_mm = peak_mm.max(s.error_mm);
			err_sum += s.error_mm as f64;
		}
		let count = members.len();
		let centroid = [
			(sum[0] / count as f64) as f32,
			(sum[1] / count as f64) as f32,
			(sum[2] / count as f64) as f32,
		];
		let mean_mm = (err_sum / count as f64) as f32;

		let mut nearest_bone = "none".to_string();
		let mut bone_dist_mm = f32::INFINITY;
		for (name, mesh) in &layers.bones {
			let d = mesh.closest_distance(centroid) * 1000.0;
			if d < bone_dist_mm {
				bone_dist_mm = d;
				nearest_bone = name.clone();
			}
		}
		let muscle_dist_mm = layers
			.muscles
			.as_ref()
			.map(|m| m.closest_distance(centroid) * 1000.0)
			.unwrap_or(f32::INFINITY);
		let fascia_dist_mm = layers
			.fascia
			.as_ref()
			.map(|f| f.closest_distance(centroid) * 1000.0)
			.unwrap_or(f32::INFINITY);

		let diagnosis = if muscle_dist_mm > 15.0 && fascia_dist_mm > 12.0 {
			"empty_gap".to_string()
		} else {
			"thin_or_misoriented".to_string()
		};

		clusters.push(AnatomyCluster {
			region: region_hint(centroid, &nearest_bone),
			centroid,
			bbox_min,
			bbox_max,
			peak_mm,
			mean_mm,
			vertex_count: count,
			nearest_bone,
			bone_dist_mm,
			muscle_dist_mm,
			fascia_dist_mm,
			diagnosis,
		});
	}

	clusters.sort_by(|a, b| b.peak_mm.total_cmp(&a.peak_mm));
	clusters
}

// ---------------------------------------------------------------------------
// Minimal JSON serialization & baseline comparison (zero extra deps)
// ---------------------------------------------------------------------------

fn write_json_report(
	path: &Path,
	rmse_mm: f32,
	deficit_count: usize,
	clusters: &[AnatomyCluster],
) -> Result<(), String> {
	let mut out = String::new();
	out.push_str("{\n");
	out.push_str(&format!("  \"skin_to_target_rmse_mm\": {:.2},\n", rmse_mm));
	out.push_str(&format!("  \"deficit_vertex_count\": {},\n", deficit_count));
	out.push_str("  \"clusters\": [\n");
	for (idx, c) in clusters.iter().enumerate() {
		let comma = if idx + 1 < clusters.len() { "," } else { "" };
		out.push_str(&format!(
			"    {{\"region\": \"{}\", \"centroid\": [{:.4}, {:.4}, {:.4}], \"peak_mm\": {:.2}, \"mean_mm\": {:.2}, \"count\": {}, \"bone\": \"{}\", \"muscle_dist_mm\": {:.1}, \"fascia_dist_mm\": {:.1}, \"diagnosis\": \"{}\"}}{comma}\n",
			c.region.replace('"', "'"),
			c.centroid[0],
			c.centroid[1],
			c.centroid[2],
			c.peak_mm,
			c.mean_mm,
			c.vertex_count,
			c.nearest_bone.replace('"', "'"),
			c.muscle_dist_mm,
			c.fascia_dist_mm,
			c.diagnosis,
		));
	}
	out.push_str("  ]\n}\n");
	fs::write(path, out).map_err(|e| format!("failed to write {}: {e}", path.display()))
}

struct PrevCluster {
	region: String,
	centroid: [f32; 3],
	peak_mm: f32,
	mean_mm: f32,
}

fn extract_str(line: &str, key: &str) -> Option<String> {
	let pat = format!("\"{key}\": \"");
	let start = line.find(&pat)? + pat.len();
	let end = line[start..].find('"')? + start;
	Some(line[start..end].to_string())
}

fn extract_f32(line: &str, key: &str) -> Option<f32> {
	let pat = format!("\"{key}\": ");
	let start = line.find(&pat)? + pat.len();
	let rest = &line[start..];
	let end = rest.find([',', '}', ']', ' ']).unwrap_or(rest.len());
	rest[..end].trim().parse().ok()
}

fn extract_vec3(line: &str, key: &str) -> Option<[f32; 3]> {
	let pat = format!("\"{key}\": [");
	let start = line.find(&pat)? + pat.len();
	let end = line[start..].find(']')? + start;
	let parts: Vec<f32> = line[start..end]
		.split(',')
		.filter_map(|s| s.trim().parse().ok())
		.collect();
	if parts.len() == 3 {
		Some([parts[0], parts[1], parts[2]])
	} else {
		None
	}
}

fn load_prev_clusters(path: &Path) -> Result<(Option<f32>, Vec<PrevCluster>), String> {
	let text = fs::read_to_string(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
	let mut prev_rmse = None;
	let mut clusters = Vec::new();
	for line in text.lines() {
		if let Some(v) = extract_f32(line, "skin_to_target_rmse_mm") {
			prev_rmse = Some(v);
		}
		if line.contains("\"centroid\":")
			&& let (Some(region), Some(centroid), Some(peak_mm), Some(mean_mm)) = (
				extract_str(line, "region"),
				extract_vec3(line, "centroid"),
				extract_f32(line, "peak_mm"),
				extract_f32(line, "mean_mm"),
			)
		{
			clusters.push(PrevCluster {
				region,
				centroid,
				peak_mm,
				mean_mm,
			});
		}
	}
	Ok((prev_rmse, clusters))
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

fn run() -> Result<(), String> {
	let config = parse_args()?;
	let t0 = Instant::now();

	println!("Loading target: {}", config.target_path.display());
	let target = load_usd_target(&config.target_path)?;
	println!(
		"  Target mesh: {} verts, {} tris",
		target.positions.len(),
		target.indices.len()
	);

	println!(
		"Evaluating model: {} (skin_res={})",
		config.ulam_model_path.display(),
		config.skin_res
	);
	let layers = load_model_layers(&config.ulam_model_path, config.skin_res)?;
	println!(
		"  Model skin: {} verts, {} tris ({} bone groups)",
		layers.skin.positions.len(),
		layers.skin.indices.len(),
		layers.bones.len()
	);

	// 1. Compute inward deficits: target vertices outside our skin mesh.
	let deficit_samples: Vec<ErrorSample> = target
		.positions
		.par_iter()
		.filter_map(|&p| {
			if layers.skin.contains_point(p) {
				return None;
			}
			let d_mm = layers.skin.closest_distance(p) * 1000.0;
			if d_mm >= config.threshold_mm {
				Some(ErrorSample {
					mirrored: [p[0].abs(), p[1], p[2]],
					error_mm: d_mm,
				})
			} else {
				None
			}
		})
		.collect();

	// 2. Overall skin -> target RMSE (mirrors fit_anatomy metric).
	let skin_errors: Vec<(f32, bool)> = layers
		.skin
		.positions
		.par_iter()
		.map(|&s| {
			let d_mm = target.closest_distance(s) * 1000.0;
			let outside = if config.include_protrusions {
				!target.contains_point(s)
			} else {
				false
			};
			(d_mm, outside)
		})
		.collect();

	let rmse_mm = if skin_errors.is_empty() {
		0.0
	} else {
		let sum_sq: f64 = skin_errors.iter().map(|(d, _)| (*d as f64) * (*d as f64)).sum();
		(sum_sq / skin_errors.len() as f64).sqrt() as f32
	};

	let clusters = cluster_samples(&deficit_samples, config.cluster_radius, &layers);
	let shown = &clusters[..clusters.len().min(config.top_n)];

	println!("\n=== Missing Anatomy Report ({:.2}s) ===", t0.elapsed().as_secs_f32());
	println!(
		"Skin -> target RMSE: {:.2} mm | Inward deficit verts (>= {:.1} mm): {} | Clusters: {}",
		rmse_mm,
		config.threshold_mm,
		deficit_samples.len(),
		clusters.len()
	);

	if let Some(cmp_path) = &config.compare_json {
		let (prev_rmse, prev_clusters) = load_prev_clusters(cmp_path)?;
		if let Some(pr) = prev_rmse {
			println!("Delta RMSE vs {}: {:+.2} mm ({:.2} -> {:.2})", cmp_path.display(), rmse_mm - pr, pr, rmse_mm);
		}
		println!("\nTop inward deficit clusters (vs {}):", cmp_path.display());
		let mut matched_prev = vec![false; prev_clusters.len()];
		// Match against all current clusters so clusters ranked below --top are not falsely flagged as resolved.
		for c in &clusters {
			let mut best = None;
			let mut best_d = 0.08f32;
			for (pi, pc) in prev_clusters.iter().enumerate() {
				let d = dist_sq(c.centroid, pc.centroid).sqrt();
				if d < best_d {
					best_d = d;
					best = Some(pi);
				}
			}
			if let Some(pi) = best {
				matched_prev[pi] = true;
			}
		}
		for (idx, c) in shown.iter().enumerate() {
			let mut best = None;
			let mut best_d = 0.08f32;
			for (pi, pc) in prev_clusters.iter().enumerate() {
				let d = dist_sq(c.centroid, pc.centroid).sqrt();
				if d < best_d {
					best_d = d;
					best = Some(pi);
				}
			}
			let delta_tag = if let Some(pi) = best {
				format!(
					"delta peak={:+.1} mm, mean={:+.1} mm",
					c.peak_mm - prev_clusters[pi].peak_mm,
					c.mean_mm - prev_clusters[pi].mean_mm
				)
			} else {
				"NEW".to_string()
			};
			print_cluster(idx + 1, c, Some(&delta_tag));
		}
		let resolved: Vec<&PrevCluster> = prev_clusters
			.iter()
			.enumerate()
			.filter_map(|(i, pc)| if !matched_prev[i] { Some(pc) } else { None })
			.collect();
		if !resolved.is_empty() {
			println!("\nResolved / dropped below threshold:");
			for pc in resolved {
				println!("  - {} (was peak {:.1} mm, mean {:.1} mm)", pc.region, pc.peak_mm, pc.mean_mm);
			}
		}
	} else {
		println!("\nTop inward deficit clusters (model inside target):");
		for (idx, c) in shown.iter().enumerate() {
			print_cluster(idx + 1, c, None);
		}
	}

	if config.include_protrusions {
		let protrusion_samples: Vec<ErrorSample> = layers
			.skin
			.positions
			.iter()
			.zip(skin_errors.iter())
			.filter_map(|(&s, &(d_mm, outside))| {
				if outside && d_mm >= config.threshold_mm {
					Some(ErrorSample {
						mirrored: [s[0].abs(), s[1], s[2]],
						error_mm: d_mm,
					})
				} else {
					None
				}
			})
			.collect();
		let p_clusters = cluster_samples(&protrusion_samples, config.cluster_radius, &layers);
		println!("\nTop outward protrusion clusters (model outside target):");
		for (idx, c) in p_clusters.iter().take(config.top_n).enumerate() {
			print_cluster(idx + 1, c, None);
		}
	}

	if let Some(first) = shown.first() {
		println!(
			"\nNext step: inspect #1 ({}) in viewer:\n  viewer examples/skeleton_flesh.glb --mode clay --ortho --view front\n  viewer examples/skeleton_flesh.glb --mode lit --ortho --view 28,8 --hide skin --hide fascia\n  (centroid |x|={:.3}, y={:.3}, z={:.3})",
			first.region, first.centroid[0], first.centroid[1], first.centroid[2]
		);
	}

	if let Some(save_path) = &config.save_json {
		write_json_report(save_path, rmse_mm, deficit_samples.len(), &clusters)?;
		println!("Saved JSON snapshot to {}", save_path.display());
	}

	Ok(())
}

fn print_cluster(rank: usize, c: &AnatomyCluster, delta_tag: Option<&str>) {
	let extra = delta_tag.map(|t| format!(" | {t}")).unwrap_or_default();
	println!(
		"  #{rank} {:<36} peak={:5.1} mm  mean={:4.1} mm  verts={:<4} [{}]{extra}",
		c.region, c.peak_mm, c.mean_mm, c.vertex_count, c.diagnosis
	);
	println!(
		"       centroid=({:.3}, {:.3}, {:.3})  bbox_y=[{:.3}, {:.3}]  bone={} ({:.0} mm)  muscle={:.0} mm  fascia={:.0} mm",
		c.centroid[0],
		c.centroid[1],
		c.centroid[2],
		c.bbox_min[1],
		c.bbox_max[1],
		c.nearest_bone,
		c.bone_dist_mm,
		c.muscle_dist_mm,
		c.fascia_dist_mm
	);
}

fn main() -> ExitCode {
	match run() {
		Ok(()) => ExitCode::SUCCESS,
		Err(err) => {
			eprintln!("ERROR: {err}");
			ExitCode::FAILURE
		}
	}
}
