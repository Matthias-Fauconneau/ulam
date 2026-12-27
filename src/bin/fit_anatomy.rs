//! Automatic 3-stage anatomical optimizer (`skeleton` -> `muscle` -> `fascia/fat + skin wrap`)
//! fitting the layered `examples/skeleton_flesh.ulam` model directly against an OpenUSD target
//! mesh (e.g. `examples/human.usdc`).
//!
//! Reuses `openusd` (matching `viewer/src/usd.rs`), `parry3d` BVH queries, and `ulam`'s exact
//! `morph_wrap::morph_wrap_surface_adaptive` 3D EDT skin-wrap extractor.
//!
//! Usage:
//!   cargo run --release --features fit --bin fit_anatomy -- \
//!     --target examples/human.usdc \
//!     --ulam-model examples/skeleton_flesh.ulam \
//!     --out-json anatomy_fit.json \
//!     --out-glb examples/skeleton_flesh_fitted.glb

use std::{
	f32::consts::PI,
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
	builtins, eval, glb,
	morph_wrap::morph_wrap_surface_adaptive,
	parser,
	sdf::{SdfRefineBox},
	surface::{AlphaMode, PbrMaterial, SubMesh, Surface},
	text,
};

// ---------------------------------------------------------------------------
// Small vector helpers
// ---------------------------------------------------------------------------

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
	[a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
	[a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
	a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
	[
		a[1] * b[2] - a[2] * b[1],
		a[2] * b[0] - a[0] * b[2],
		a[0] * b[1] - a[1] * b[0],
	]
}

#[inline]
fn len3(a: [f32; 3]) -> f32 {
	dot3(a, a).sqrt()
}

#[inline]
fn norm3(a: [f32; 3]) -> [f32; 3] {
	let l = len3(a);
	if l > 1e-8 { scale3(a, 1.0 / l) } else { [0.0, 1.0, 0.0] }
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
	a + (b - a) * t
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
	let denom = edge1 - edge0;
	if denom.abs() < 1e-8 {
		return if x >= edge1 { 1.0 } else { 0.0 };
	}
	let t = ((x - edge0) / denom).clamp(0.0, 1.0);
	t * t * (3.0 - 2.0 * t)
}

#[inline]
fn to_vec(p: [f32; 3]) -> Vector {
	Vector::new(p[0], p[1], p[2])
}

#[inline]
fn from_vec(v: Vector) -> [f32; 3] {
	[v.x, v.y, v.z]
}

// ---------------------------------------------------------------------------
// CLI options
// ---------------------------------------------------------------------------

struct FitArgs {
	target_path: PathBuf,
	ulam_model_path: PathBuf,
	out_json: PathBuf,
	out_glb: Option<PathBuf>,
	coarse_res: usize,
	final_res: usize,
	bone_margin_mm: f32,
	muscle_margin_mm: f32,
	stage1_rounds: usize,
	stage2_rounds: usize,
	stage3_rounds: usize,
	skip_stage1: bool,
	skip_stage2: bool,
	skip_stage3: bool,
	apply: bool,
}

fn parse_args() -> Result<FitArgs, String> {
	let mut target_path = PathBuf::from("examples/human.usdc");
	let mut ulam_model_path = PathBuf::from("examples/skeleton_flesh.ulam");
	let mut out_json = PathBuf::from("anatomy_fit.json");
	let mut out_glb: Option<PathBuf> = None;
	let mut coarse_res = 48usize;
	let mut final_res = 88usize;
	let mut bone_margin_mm = 3.5f32;
	let mut muscle_margin_mm = 3.0f32;
	let mut stage1_rounds = 2usize;
	let mut stage2_rounds = 2usize;
	let mut stage3_rounds = 2usize;
	let mut skip_stage1 = false;
	let mut skip_stage2 = false;
	let mut skip_stage3 = false;
	let mut apply = false;

	let raw: Vec<String> = std::env::args().skip(1).collect();
	let mut i = 0;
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
			"--out-json" => out_json = PathBuf::from(next_val(&mut i)?),
			"--out-glb" => out_glb = Some(PathBuf::from(next_val(&mut i)?)),
			"--coarse-res" => {
				coarse_res = next_val(&mut i)?.parse().map_err(|_| "invalid --coarse-res")?
			},
			"--final-res" => {
				final_res = next_val(&mut i)?.parse().map_err(|_| "invalid --final-res")?
			},
			"--fascia-res" => {
				let _ = next_val(&mut i)?;
			},
			"--bone-margin-mm" => {
				bone_margin_mm = next_val(&mut i)?.parse().map_err(|_| "invalid --bone-margin-mm")?
			},
			"--muscle-margin-mm" => {
				muscle_margin_mm =
					next_val(&mut i)?.parse().map_err(|_| "invalid --muscle-margin-mm")?
			},
			"--stage1-rounds" => {
				stage1_rounds = next_val(&mut i)?.parse().map_err(|_| "invalid --stage1-rounds")?
			},
			"--stage2-rounds" => {
				stage2_rounds = next_val(&mut i)?.parse().map_err(|_| "invalid --stage2-rounds")?
			},
			"--stage3-rounds" => {
				stage3_rounds = next_val(&mut i)?.parse().map_err(|_| "invalid --stage3-rounds")?
			},
			"--skip-stage1" => skip_stage1 = true,
			"--skip-stage2" => skip_stage2 = true,
			"--skip-stage3" => skip_stage3 = true,
			"--apply" => apply = true,
			"-h" | "--help" => {
				println!(
					"Usage: fit_anatomy [OPTIONS]\n\
					  --target PATH           OpenUSD target mesh (default: examples/human.usdc)\n\
					  --ulam-model PATH       Baseline ulam model (default: examples/skeleton_flesh.ulam)\n\
					  --out-json PATH         Output JSON parameter report (default: anatomy_fit.json)\n\
					  --out-glb PATH          Optional exported fitted GLB\n\
					  --coarse-res N          Coarse morph_wrap base res (default: 48)\n\
					  --final-res N           Final verification morph_wrap base res (default: 88)\n\
					  --fascia-res N          Fascia SDF base res (default: 44)\n\
					  --bone-margin-mm F      Min bone-in-skin clearance in mm (default: 3.5)\n\
					  --muscle-margin-mm F    Min muscle-below-target clearance in mm (default: 3.0)\n\
					  --stage1-rounds N       Coordinate search rounds for skeleton (default: 2)\n\
					  --stage2-rounds N       Coordinate search rounds for muscles (default: 2)\n\
					  --stage3-rounds N       Coordinate search rounds for fascia+wrap (default: 2)\n\
					  --skip-stage1/2/3       Skip individual optimization stages\n\
					  --apply                 Write solved wrap/fascia parameters back to --ulam-model"
				);
				std::process::exit(0);
			},
			other => return Err(format!("unknown argument: {other}")),
		}
		i += 1;
	}

	Ok(FitArgs {
		target_path,
		ulam_model_path,
		out_json,
		out_glb,
		coarse_res: coarse_res.max(24),
		final_res: final_res.max(32),
		bone_margin_mm,
		muscle_margin_mm,
		stage1_rounds,
		stage2_rounds,
		stage3_rounds,
		skip_stage1,
		skip_stage2,
		skip_stage3,
		apply,
	})
}

// ---------------------------------------------------------------------------
// OpenUSD target mesh loader (matching viewer/src/usd.rs)
// ---------------------------------------------------------------------------

struct TargetMesh {
	positions: Vec<[f32; 3]>,
	indices: Vec<[u32; 3]>,
	bvh: TriMesh,
	min_bounds: [f32; 3],
	max_bounds: [f32; 3],
}

fn transform_point_usd(mat: &gf::Mat4d, p: [f32; 3]) -> [f32; 3] {
	// OpenUSD stores row-major row-vector matrices (translation at indices 12..15).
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

fn load_usd_target(path: &Path) -> Result<TargetMesh, String> {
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

	if positions.is_empty() || indices.is_empty() {
		return Err(format!("USD stage {} produced an empty mesh", path.display()));
	}

	// Detect USD Z-up stage (e.g. examples/human.usdc) and convert to ulam Y-up meters:
	// (x, y, z)_usd -> (x, z - z_min, -y) with torso centered in Z matching skeleton_flesh.ulam.
	let mut raw_min = [f32::INFINITY; 3];
	let mut raw_max = [f32::NEG_INFINITY; 3];
	for p in &positions {
		for k in 0..3 {
			raw_min[k] = raw_min[k].min(p[k]);
			raw_max[k] = raw_max[k].max(p[k]);
		}
	}
	let span_y = raw_max[1] - raw_min[1];
	let span_z = raw_max[2] - raw_min[2];
	let is_z_up = span_z > span_y * 1.5;
	if is_z_up {
		let z_floor = raw_min[2];
		for p in &mut positions {
			let ux = p[0];
			let uy = p[1];
			let uz = p[2];
			*p = [ux, uz - z_floor, -uy];
		}
		// Flip triangle winding? Determinant of [x, z, -y] is +1 (proper rotation about +X by -90 deg),
		// so winding is preserved!
		// Center torso (y in [1.10, 1.45], |x| < 0.17) on Z = 0.0 (matching examples/skeleton_flesh.ulam).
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
		println!("  Detected Z-up USD target -> converted to Y-up, grounded feet at y=0, centered torso Z=0");
	}

	let mut min_b = [f32::INFINITY; 3];
	let mut max_b = [f32::NEG_INFINITY; 3];
	for p in &positions {
		for k in 0..3 {
			min_b[k] = min_b[k].min(p[k]);
			max_b[k] = max_b[k].max(p[k]);
		}
	}

	let parry_verts: Vec<Vector> = positions.iter().copied().map(to_vec).collect();
	let bvh = TriMesh::with_flags(parry_verts, indices.clone(), TriMeshFlags::empty())
		.map_err(|e| format!("failed to build parry3d TriMesh for target: {e}"))?;

	Ok(TargetMesh {
		positions,
		indices,
		bvh,
		min_bounds: min_b,
		max_bounds: max_b,
	})
}

// ---------------------------------------------------------------------------
// Load exact baseline skeleton, muscles & fascia from examples/skeleton_flesh.ulam
// ---------------------------------------------------------------------------

struct BaselineLayers {
	skeleton: Surface,
	muscles: Surface,
	fascia: Surface,
}

fn load_baseline_layers(model_path: &Path) -> Result<BaselineLayers, String> {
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
		eval::EvaluatedArg { name: Some(nospan("include_skin")), value: nospan(eval::Value::Bool(false)), span },
		eval::EvaluatedArg { name: Some(nospan("include_rig")), value: nospan(eval::Value::Bool(false)), span },
	];
	let val = env
		.invoke_entry("main", span, &args)
		.map_err(|e| format!("failed to evaluate layers from {}: {e:?}", model_path.display()))?;
	let combined_surface = match val {
		eval::Value::Surface(surface) => (*surface).clone(),
		other => return Err(format!("expected Surface from main(), got {}", other.type_name())),
	};

	let mut skel_subs = Vec::new();
	let mut musc_subs = Vec::new();
	let mut fascia_subs = Vec::new();
	for sm in combined_surface.submeshes {
		match sm.material.name.as_deref().unwrap_or("") {
			"muscles" => musc_subs.push(sm),
			"fascia" => fascia_subs.push(sm),
			_ => skel_subs.push(sm),
		}
	}
	let wrap = |submeshes: Vec<SubMesh>| Surface {
		submeshes,
		skins: Vec::new(),
		joints: Vec::new(),
		placements: Vec::new(),
	};
	Ok(BaselineLayers {
		skeleton: wrap(skel_subs),
		muscles: wrap(musc_subs),
		fascia: wrap(fascia_subs),
	})
}

// ---------------------------------------------------------------------------
// Fast +X ray-parity containment test (matches scripts/audit_anatomy.py)
// ---------------------------------------------------------------------------

struct MeshQuery {
	triangles: Vec<[[f32; 3]; 3]>,
	bvh: TriMesh,
}

impl MeshQuery {
	fn from_indexed(positions: &[[f32; 3]], indices: &[[u32; 3]]) -> Result<Self, String> {
		let mut triangles = Vec::with_capacity(indices.len());
		for tri in indices {
			let a = positions[tri[0] as usize];
			let b = positions[tri[1] as usize];
			let c = positions[tri[2] as usize];
			triangles.push([a, b, c]);
		}
		let parry_verts: Vec<Vector> = positions.iter().copied().map(to_vec).collect();
		let bvh = TriMesh::with_flags(parry_verts, indices.to_vec(), TriMeshFlags::empty())
			.map_err(|e| format!("failed to build TriMesh: {e}"))?;
		Ok(Self { triangles, bvh })
	}

	fn ray_hits_axis(&self, q: [f32; 3], axis: usize, positive: bool) -> bool {
		let (a1, a2) = match axis {
			0 => (1, 2),
			1 => (0, 2),
			_ => (0, 1),
		};
		let p1 = q[a1] + 1.37e-6;
		let p2 = q[a2] + 2.91e-6;
		let mut hits = 0usize;
		for tri in &self.triangles {
			let [a, b, c] = *tri;
			let min1 = a[a1].min(b[a1]).min(c[a1]);
			let max1 = a[a1].max(b[a1]).max(c[a1]);
			if min1 > p1 || max1 < p1 {
				continue;
			}
			let min2 = a[a2].min(b[a2]).min(c[a2]);
			let max2 = a[a2].max(b[a2]).max(c[a2]);
			if min2 > p2 || max2 < p2 {
				continue;
			}
			let d11 = b[a1] - a[a1];
			let d12 = b[a2] - a[a2];
			let d21 = c[a1] - a[a1];
			let d22 = c[a2] - a[a2];
			let det = d11 * d22 - d21 * d12;
			if det.abs() < 1e-12 {
				continue;
			}
			let inv_det = 1.0 / det;
			let r1 = p1 - a[a1];
			let r2 = p2 - a[a2];
			let u = (r1 * d22 - d21 * r2) * inv_det;
			let v = (d11 * r2 - r1 * d12) * inv_det;
			if u >= 0.0 && v >= 0.0 && u + v <= 1.0 {
				let h = a[axis] + u * (b[axis] - a[axis]) + v * (c[axis] - a[axis]);
				if (positive && h > q[axis]) || (!positive && h < q[axis]) {
					hits += 1;
				}
			}
		}
		(hits & 1) == 1
	}

	fn is_inside(&self, q: [f32; 3]) -> bool {
		// 3-ray majority vote (+X, -X, +Z) eliminates single-ray grazing artifacts around thin creases.
		let mut votes = 0u8;
		if self.ray_hits_axis(q, 0, true) {
			votes += 1;
		}
		if self.ray_hits_axis(q, 0, false) {
			votes += 1;
		}
		if self.ray_hits_axis(q, 2, true) {
			votes += 1;
		}
		votes >= 2
	}

	/// Signed distance in meters (`< 0` inside, `> 0` outside).
	fn signed_distance(&self, q: [f32; 3]) -> f32 {
		let proj = self.bvh.project_local_point(to_vec(q), false);
		let d = len3(sub3(q, from_vec(proj.point)));
		if self.is_inside(q) { -d } else { d }
	}
}

// ---------------------------------------------------------------------------
// Anatomical region labeling (for diagnostic breakdown)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Region {
	Head,
	Neck,
	Chest,
	Abdomen,
	Pelvis,
	UpperArm,
	Forearm,
	Hand,
	Thigh,
	Calf,
	Foot,
}

const ALL_REGIONS: [Region; 11] = [
	Region::Head,
	Region::Neck,
	Region::Chest,
	Region::Abdomen,
	Region::Pelvis,
	Region::UpperArm,
	Region::Forearm,
	Region::Hand,
	Region::Thigh,
	Region::Calf,
	Region::Foot,
];

impl Region {
	fn label(self) -> &'static str {
		match self {
			Region::Head => "head",
			Region::Neck => "neck",
			Region::Chest => "chest",
			Region::Abdomen => "abdomen",
			Region::Pelvis => "pelvis",
			Region::UpperArm => "upper_arm",
			Region::Forearm => "forearm",
			Region::Hand => "hand",
			Region::Thigh => "thigh",
			Region::Calf => "calf",
			Region::Foot => "foot",
		}
	}

	fn index(self) -> usize {
		self as usize
	}
}

fn classify_region(p: [f32; 3]) -> Region {
	let ax = p[0].abs();
	let y = p[1];
	let z = p[2];
	if y >= 1.61 {
		Region::Head
	} else if y >= 1.50 && ax < 0.12 {
		Region::Neck
	} else if y >= 1.24 && ax >= 0.18 {
		Region::UpperArm
	} else if y >= 1.00 && ax >= 0.36 {
		if z >= 0.16 && ax >= 0.50 {
			Region::Hand
		} else {
			Region::Forearm
		}
	} else if y >= 1.30 {
		Region::Chest
	} else if y >= 1.09 {
		Region::Abdomen
	} else if y >= 0.92 {
		Region::Pelvis
	} else if y >= 0.52 {
		Region::Thigh
	} else if y >= 0.11 {
		Region::Calf
	} else {
		Region::Foot
	}
}

// ---------------------------------------------------------------------------
// Generic parameter vector & bounded coordinate-pattern optimizer
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct ParamSpec {
	name: &'static str,
	init: f32,
	min: f32,
	max: f32,
	step: f32,
}

impl ParamSpec {
	fn new(name: &'static str, init: f32, min: f32, max: f32, step: f32) -> Self {
		Self { name, init, min, max, step }
	}
}

fn coordinate_pattern_search<F>(
	specs: &[ParamSpec],
	mut x: Vec<f32>,
	rounds: usize,
	label: &str,
	mut eval_fn: F,
) -> (Vec<f32>, f32)
where
	F: FnMut(&[f32]) -> f32,
{
	let mut best_loss = eval_fn(&x);
	println!("  [{label}] initial loss = {best_loss:.4}");
	let mut step_scales = vec![1.0f32; specs.len()];

	for round in 0..rounds {
		let mut improved_any = false;
		let t0 = Instant::now();
		for i in 0..specs.len() {
			let s = specs[i].step * step_scales[i];
			if s < 1e-5 {
				continue;
			}
			let cur = x[i];
			let mut best_val = cur;

			for dir in [1.0f32, -1.0f32] {
				let cand = (cur + dir * s).clamp(specs[i].min, specs[i].max);
				if (cand - cur).abs() < 1e-6 {
					continue;
				}
				x[i] = cand;
				let loss = eval_fn(&x);
				if loss + 1e-5 < best_loss {
					best_loss = loss;
					best_val = cand;
					improved_any = true;
				}
			}
			x[i] = best_val;
			if (best_val - cur).abs() < 1e-6 {
				step_scales[i] *= 0.5;
			}
		}
		println!(
			"  [{label}] round {}/{rounds}: loss = {best_loss:.4} (improved={improved_any}, {:.2}s)",
			round + 1,
			t0.elapsed().as_secs_f32()
		);
		if !improved_any && round + 1 < rounds {
			for sc in &mut step_scales {
				*sc *= 0.6;
			}
		}
	}
	(x, best_loss)
}

// ---------------------------------------------------------------------------
// Stage 1: Skeleton bilateral parametric deformation
// ---------------------------------------------------------------------------

fn skeleton_param_specs() -> Vec<ParamSpec> {
	vec![
		ParamSpec::new("skel_head_scale", 1.0, 0.90, 1.12, 0.025),
		ParamSpec::new("skel_head_y_off", 0.0, -0.025, 0.025, 0.006),
		ParamSpec::new("skel_head_z_off", 0.0, -0.025, 0.025, 0.006),
		ParamSpec::new("skel_torso_scale_x", 1.0, 0.88, 1.12, 0.03),
		ParamSpec::new("skel_torso_scale_z", 1.0, 0.88, 1.12, 0.03),
		ParamSpec::new("skel_torso_z_off", 0.0, -0.025, 0.025, 0.006),
		ParamSpec::new("skel_pelvis_scale_x", 1.0, 0.88, 1.12, 0.03),
		ParamSpec::new("skel_pelvis_scale_z", 1.0, 0.88, 1.12, 0.03),
		ParamSpec::new("skel_pelvis_z_off", 0.0, -0.025, 0.025, 0.006),
		ParamSpec::new("skel_shoulder_x_off", 0.0, -0.025, 0.025, 0.006),
		ParamSpec::new("skel_arm_z_off", 0.0, -0.025, 0.025, 0.006),
		ParamSpec::new("skel_leg_x_off", 0.0, -0.020, 0.020, 0.005),
		ParamSpec::new("skel_leg_z_off", 0.0, -0.020, 0.020, 0.005),
	]
}

fn deform_skeleton(base: &Surface, p: &[f32]) -> Surface {
	let head_scale = p[0];
	let head_y = p[1];
	let head_z = p[2];
	let torso_sx = p[3];
	let torso_sz = p[4];
	let torso_z = p[5];
	let pelvis_sx = p[6];
	let pelvis_sz = p[7];
	let pelvis_z = p[8];
	let sh_x = p[9];
	let arm_z = p[10];
	let leg_x = p[11];
	let leg_z = p[12];

	let mut out = base.clone();
	for sm in &mut out.submeshes {
		let name = sm.material.name.as_deref().unwrap_or("");
		for pos in &mut sm.positions {
			let sign = if pos[0] >= 0.0 { 1.0 } else { -1.0 };
			match name {
				"cranium" | "mandible" | "upper_teeth" | "lower_teeth" | "eyeballs" => {
					let pivot = [0.0, 1.71, 0.005];
					pos[0] = pivot[0] + (pos[0] - pivot[0]) * head_scale;
					pos[1] = pivot[1] + (pos[1] - pivot[1]) * head_scale + head_y;
					pos[2] = pivot[2] + (pos[2] - pivot[2]) * head_scale + head_z;
				},
				"sternum" | "ribcage" | "clavicles" | "scapulae" => {
					pos[0] *= torso_sx;
					pos[2] = pos[2] * torso_sz + torso_z;
				},
				"spine" => {
					let t_head = smoothstep(1.52, 1.66, pos[1]);
					let t_pelv = smoothstep(1.16, 1.00, pos[1]);
					pos[2] += lerp(torso_z, head_z, t_head) + pelvis_z * t_pelv;
					pos[1] += head_y * t_head;
				},
				"pelvis" => {
					pos[0] *= pelvis_sx;
					pos[2] = pos[2] * pelvis_sz + pelvis_z;
				},
				"arms" => {
					pos[0] += sign * sh_x;
					pos[2] += arm_z;
				},
				"legs" => {
					pos[0] += sign * leg_x;
					pos[2] += leg_z;
				},
				_ => {},
			}
		}
		if !sm.positions.is_empty() && !sm.indices.is_empty() {
			sm.normals = Surface::compute_smooth_normals(&sm.positions, &sm.indices);
		}
	}
	out
}

fn collect_bone_samples(skel: &Surface, max_per_part: usize) -> Vec<([f32; 3], String)> {
	let mut samples = Vec::new();
	for sm in &skel.submeshes {
		let name = sm.material.name.clone().unwrap_or_else(|| "bone".to_string());
		let n = sm.positions.len();
		if n == 0 {
			continue;
		}
		let stride = (n / max_per_part.max(1)).max(1);
		for i in (0..n).step_by(stride) {
			samples.push((sm.positions[i], name.clone()));
		}
	}
	samples
}

fn eval_stage1_loss(
	base_skel: &Surface,
	target_query: &MeshQuery,
	params: &[f32],
	specs: &[ParamSpec],
	bone_margin_mm: f32,
) -> f32 {
	let skel = deform_skeleton(base_skel, params);
	let samples = collect_bone_samples(&skel, 140);
	let target_margin = bone_margin_mm.max(4.0);

	let pen_sum: f32 = samples
		.par_iter()
		.map(|(p, _)| {
			// Negative means inside target mesh.
			let sd_mm = target_query.signed_distance(*p) * 1000.0;
			let viol = (sd_mm + target_margin).max(0.0);
			let deep = (-sd_mm - 55.0).max(0.0); // softly discourage drifting absurdly deep
			viol * viol * 2.5 + deep * deep * 0.05
		})
		.sum();

	let reg: f32 = params
		.iter()
		.zip(specs.iter())
		.map(|(&v, s)| {
			let d = (v - s.init) / (s.max - s.min).max(1e-4);
			d * d * 40.0
		})
		.sum();

	pen_sum / (samples.len().max(1) as f32) + reg
}

// ---------------------------------------------------------------------------
// Stage 2: Exact mirror of examples/skeleton_flesh.ulam muscles
// ---------------------------------------------------------------------------

fn frame_between(start: [f32; 3], end: [f32; 3], hint_fwd: [f32; 3]) -> ([f32; 3], [f32; 3], [f32; 3], f32) {
	let delta = sub3(end, start);
	let length = len3(delta);
	let up = if length > 1e-5 { scale3(delta, 1.0 / length) } else { [0.0, 1.0, 0.0] };
	let right_raw = cross3(up, hint_fwd);
	let right = if len3(right_raw) > 1e-4 { norm3(right_raw) } else { [1.0, 0.0, 0.0] };
	let fwd = norm3(cross3(right, up));
	(right, up, fwd, length)
}

#[allow(clippy::too_many_arguments)]
fn make_muscle_submesh(
	positions: &mut Vec<[f32; 3]>,
	indices: &mut Vec<[u32; 3]>,
	origin: [f32; 3],
	insertion: [f32; 3],
	rx_belly: f32,
	rz_belly: f32,
	r_origin: f32,
	r_insert: f32,
	belly_pos: f32,
	bow_fwd: f32,
	bow_lat: f32,
	hint_fwd: [f32; 3],
	res_u: usize,
	res_v: usize,
) {
	let (right, up, fwd, length) = frame_between(origin, insertion, hint_fwd);
	let base = positions.len() as u32;
	let cols = res_u + 1;
	for iv in 0..=res_v {
		let t = iv as f32 / res_v as f32;
		let cap = smoothstep(0.0, 0.05, t).min(smoothstep(1.0, 0.95, t));
		let skew = if t < belly_pos {
			((t / belly_pos.max(0.05)).clamp(0.0, 1.0) * PI * 0.5).sin()
		} else {
			(((1.0 - t) / (1.0 - belly_pos).max(0.05)).clamp(0.0, 1.0) * PI * 0.5).sin()
		};
		let bell = skew.powf(1.25);
		let tendon_base = lerp(r_origin, r_insert, t);
		let rad_x = (lerp(tendon_base, rx_belly, bell) * cap).max(0.0);
		let rad_z = (lerp(tendon_base, rz_belly, bell) * cap).max(0.0);
		let bow_curve = (t * PI).sin();

		for iu in 0..=res_u {
			let u = iu as f32 / res_u as f32;
			let angle = u * 2.0 * PI;
			let px = angle.cos() * rad_x + bow_curve * bow_lat;
			let py = t * length;
			let pz = angle.sin() * rad_z + bow_curve * bow_fwd;
			let world = [
				origin[0] + right[0] * px + up[0] * py + fwd[0] * pz,
				origin[1] + right[1] * px + up[1] * py + fwd[1] * pz,
				origin[2] + right[2] * px + up[2] * py + fwd[2] * pz,
			];
			positions.push(world);
		}
	}
	for iv in 0..res_v {
		for iu in 0..res_u {
			let a = base + (iv * cols + iu) as u32;
			let b = a + 1;
			let c = a + cols as u32;
			let d = c + 1;
			indices.push([a, c, b]);
			indices.push([b, c, d]);
		}
	}
}

fn muscle_param_specs() -> Vec<ParamSpec> {
	vec![
		ParamSpec::new("musc_neck_scale", 1.0, 0.70, 1.35, 0.08),
		ParamSpec::new("musc_trap_scale", 1.0, 0.65, 1.40, 0.08),
		ParamSpec::new("musc_pec_scale", 1.0, 0.70, 1.35, 0.08),
		ParamSpec::new("musc_pec_z_off", 0.0, -0.025, 0.025, 0.006),
		ParamSpec::new("musc_ab_scale", 1.0, 0.65, 1.35, 0.08),
		ParamSpec::new("musc_ab_z_off", 0.0, -0.025, 0.025, 0.006),
		ParamSpec::new("musc_oblique_scale", 1.0, 0.65, 1.35, 0.08),
		ParamSpec::new("musc_lat_scale", 1.0, 0.65, 1.35, 0.08),
		ParamSpec::new("musc_back_z_off", 0.0, -0.025, 0.025, 0.006),
		ParamSpec::new("musc_delt_scale", 1.0, 0.70, 1.35, 0.08),
		ParamSpec::new("musc_upper_arm_scale", 1.0, 0.70, 1.35, 0.08),
		ParamSpec::new("musc_forearm_scale", 1.0, 0.70, 1.35, 0.08),
		ParamSpec::new("musc_glute_scale", 1.0, 0.70, 1.35, 0.08),
		ParamSpec::new("musc_glute_z_off", 0.0, -0.025, 0.025, 0.006),
		ParamSpec::new("musc_thigh_scale", 1.0, 0.70, 1.35, 0.08),
		ParamSpec::new("musc_calf_scale", 1.0, 0.70, 1.35, 0.08),
		ParamSpec::new("musc_calf_z_off", 0.0, -0.020, 0.020, 0.005),
	]
}

fn build_muscles_surface(p: &[f32], res_u: usize, res_v: usize) -> Surface {
	let neck_s = p[0];
	let trap_s = p[1];
	let pec_s = p[2];
	let pec_z = p[3];
	let ab_s = p[4];
	let ab_z = p[5];
	let obl_s = p[6];
	let lat_s = p[7];
	let back_z = p[8];
	let delt_s = p[9];
	let uarm_s = p[10];
	let farm_s = p[11];
	let glute_s = p[12];
	let glute_z = p[13];
	let thigh_s = p[14];
	let calf_s = p[15];
	let calf_z = p[16];

	let mut positions = Vec::new();
	let mut indices = Vec::new();

	for sign in [1.0f32, -1.0f32] {
		// Head & neck
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.052, 1.678, -0.020], [sign * 0.018, 1.508, 0.038], 0.013 * neck_s, 0.011 * neck_s, 0.008, 0.009, 0.45, 0.008, sign * 0.006, [0.0, 0.0, 1.0], res_u, res_v);
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.052, 1.678, -0.020], [sign * 0.060, 1.504, 0.034], 0.011 * neck_s, 0.009 * neck_s, 0.007, 0.010, 0.46, 0.006, sign * 0.006, [0.0, 0.0, 1.0], res_u, res_v);
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.034, 1.622, -0.056], [sign * 0.184, 1.502, -0.036], 0.020 * trap_s, 0.014 * trap_s, 0.014, 0.015, 0.54, -0.004, 0.0, [0.0, 0.0, -1.0], res_u, res_v);
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.058, 1.706, 0.032], [sign * 0.052, 1.652, 0.020], 0.009, 0.015, 0.006, 0.007, 0.52, 0.004, sign * 0.003, [0.0, 0.0, 1.0], 8, 8);
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.064, 1.760, 0.018], [sign * 0.052, 1.702, 0.028], 0.007, 0.024, 0.005, 0.006, 0.44, 0.004, 0.002, [sign, 0.0, 0.0], 8, 8);

		// Pectorals
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.016, 1.494, 0.042 + pec_z], [sign * 0.192, 1.438, -0.004 + pec_z], 0.036 * pec_s, 0.016 * pec_s, 0.018, 0.012, 0.36, 0.012, 0.0, [0.0, 1.0, 0.0], res_u, res_v);
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.014, 1.442, 0.058 + pec_z], [sign * 0.193, 1.428, -0.008 + pec_z], 0.042 * pec_s, 0.018 * pec_s, 0.020, 0.012, 0.34, 0.016, 0.0, [0.0, 1.0, 0.0], res_u, res_v);
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.020, 1.390, 0.064 + pec_z], [sign * 0.192, 1.418, -0.010 + pec_z], 0.036 * pec_s, 0.016 * pec_s, 0.018, 0.012, 0.34, 0.014, 0.0, [0.0, 1.0, 0.0], res_u, res_v);

		// Abs
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.025, 1.348, 0.044 + ab_z], [sign * 0.025, 1.258, 0.042 + ab_z], 0.028 * ab_s, 0.010 * ab_s, 0.020, 0.020, 0.50, 0.003, 0.0, [0.0, 0.0, 1.0], res_u, res_v);
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.025, 1.270, 0.042 + ab_z], [sign * 0.024, 1.180, 0.038 + ab_z], 0.028 * ab_s, 0.010 * ab_s, 0.020, 0.020, 0.50, 0.003, 0.0, [0.0, 0.0, 1.0], res_u, res_v);
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.024, 1.192, 0.038 + ab_z], [sign * 0.022, 1.098, 0.032 + ab_z], 0.027 * ab_s, 0.010 * ab_s, 0.020, 0.018, 0.50, 0.003, 0.0, [0.0, 0.0, 1.0], res_u, res_v);
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.022, 1.112, 0.032 + ab_z], [sign * 0.016, 0.960, 0.018 + ab_z], 0.024 * ab_s, 0.010 * ab_s, 0.018, 0.012, 0.36, 0.003, 0.0, [0.0, 0.0, 1.0], res_u, res_v);

		// Obliques
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.108, 1.318, 0.014], [sign * 0.104, 1.098, 0.022], 0.024 * obl_s, 0.044 * obl_s, 0.016, 0.018, 0.50, 0.008, sign * 0.004, [0.0, 0.0, 1.0], res_u, res_v);
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.118, 1.284, -0.038], [sign * 0.116, 1.098, -0.018], 0.022 * obl_s, 0.042 * obl_s, 0.016, 0.018, 0.50, 0.004, sign * 0.004, [0.0, 0.0, 1.0], res_u, res_v);

		// Lats, mid/low traps, erector, infra
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.046, 1.320, -0.104 + back_z], [sign * 0.190, 1.414, -0.032 + back_z], 0.046 * lat_s, 0.022 * lat_s, 0.018, 0.012, 0.48, -0.024, sign * 0.016, [0.0, 0.0, -1.0], res_u, res_v);
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.072, 1.120, -0.088 + back_z], [sign * 0.186, 1.404, -0.034 + back_z], 0.038 * lat_s, 0.022 * lat_s, 0.018, 0.012, 0.56, -0.020, sign * 0.018, [0.0, 0.0, -1.0], res_u, res_v);
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.018, 1.500, -0.104 + back_z], [sign * 0.172, 1.482, -0.082 + back_z], 0.034 * trap_s, 0.014 * trap_s, 0.016, 0.012, 0.45, -0.018, 0.0, [0.0, 1.0, 0.0], res_u, res_v);
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.014, 1.280, -0.102 + back_z], [sign * 0.128, 1.462, -0.118 + back_z], 0.028 * trap_s, 0.014 * trap_s, 0.010, 0.014, 0.55, -0.018, 0.0, [0.0, 0.0, -1.0], res_u, res_v);
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.034, 1.096, -0.084 + back_z], [sign * 0.028, 1.480, -0.106 + back_z], 0.024 * lat_s, 0.020 * lat_s, 0.016, 0.014, 0.45, -0.014, 0.0, [0.0, 0.0, -1.0], res_u, res_v);
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.092, 1.400, -0.120 + back_z], [sign * 0.188, 1.480, -0.040 + back_z], 0.032 * trap_s, 0.016 * trap_s, 0.014, 0.011, 0.46, -0.010, 0.0, [0.0, 0.0, -1.0], res_u, res_v);

		// Deltoids & arms
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.178, 1.518, 0.002], [sign * 0.282, 1.396, -0.012], 0.028 * delt_s, 0.026 * delt_s, 0.016, 0.010, 0.38, 0.012, sign * 0.012, [0.0, 0.0, 1.0], res_u, res_v);
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.203, 1.526, -0.022], [sign * 0.288, 1.392, -0.016], 0.034 * delt_s, 0.032 * delt_s, 0.018, 0.011, 0.34, 0.0, sign * 0.022, [0.0, 0.0, 1.0], res_u, res_v);
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.186, 1.512, -0.056], [sign * 0.282, 1.398, -0.022], 0.028 * delt_s, 0.026 * delt_s, 0.016, 0.010, 0.38, -0.012, sign * 0.012, [0.0, 0.0, 1.0], res_u, res_v);
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.214, 1.456, -0.004], [sign * 0.394, 1.274, 0.000], 0.022 * uarm_s, 0.026 * uarm_s, 0.009, 0.007, 0.52, 0.014, 0.0, [0.0, 0.0, 1.0], res_u, res_v);
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.210, 1.460, -0.042], [sign * 0.394, 1.272, -0.030], 0.024 * uarm_s, 0.026 * uarm_s, 0.010, 0.009, 0.44, -0.016, -sign * 0.004, [0.0, 0.0, 1.0], res_u, res_v);
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.222, 1.424, -0.038], [sign * 0.400, 1.274, -0.026], 0.022 * uarm_s, 0.022 * uarm_s, 0.009, 0.009, 0.42, -0.014, sign * 0.008, [0.0, 0.0, 1.0], res_u, res_v);
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.390, 1.284, -0.002], [sign * 0.536, 1.148, 0.175], 0.018 * farm_s, 0.019 * farm_s, 0.008, 0.005, 0.32, 0.008, sign * 0.010, [0.0, 0.0, 1.0], res_u, res_v);
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.394, 1.264, 0.000], [sign * 0.528, 1.142, 0.179], 0.019 * farm_s, 0.019 * farm_s, 0.009, 0.006, 0.30, 0.008, -sign * 0.006, [0.0, 0.0, 1.0], res_u, res_v);
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.404, 1.268, -0.026], [sign * 0.534, 1.142, 0.165], 0.018 * farm_s, 0.018 * farm_s, 0.009, 0.006, 0.30, -0.008, sign * 0.006, [0.0, 0.0, 1.0], res_u, res_v);

		// Glutes & legs
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.044, 1.090, -0.100 + glute_z], [sign * 0.148, 0.848, -0.038 + glute_z], 0.068 * glute_s, 0.052 * glute_s, 0.034, 0.018, 0.44, -0.034, sign * 0.014, [0.0, 0.0, -1.0], res_u, res_v);
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.124, 1.088, -0.036 + glute_z], [sign * 0.150, 0.978, -0.034 + glute_z], 0.032 * glute_s, 0.042 * glute_s, 0.018, 0.016, 0.42, 0.0, sign * 0.014, [0.0, 0.0, 1.0], res_u, res_v);
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.118, 1.052, 0.020], [sign * 0.156, 0.544, 0.026], 0.034 * thigh_s, 0.033 * thigh_s, 0.012, 0.012, 0.46, 0.024, 0.0, [0.0, 0.0, 1.0], res_u, res_v);
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.144, 0.952, -0.016], [sign * 0.172, 0.578, 0.016], 0.039 * thigh_s, 0.042 * thigh_s, 0.016, 0.014, 0.48, 0.012, sign * 0.020, [0.0, 0.0, 1.0], res_u, res_v);
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.110, 0.910, -0.004], [sign * 0.140, 0.570, 0.016], 0.033 * thigh_s, 0.035 * thigh_s, 0.014, 0.015, 0.68, 0.014, -sign * 0.016, [0.0, 0.0, 1.0], res_u, res_v);
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.048, 0.938, 0.014], [sign * 0.138, 0.620, -0.008], 0.035 * thigh_s, 0.038 * thigh_s, 0.018, 0.012, 0.40, 0.008, -sign * 0.012, [0.0, 0.0, 1.0], res_u, res_v);
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.092, 0.930, -0.050], [sign * 0.180, 0.496, -0.028], 0.033 * thigh_s, 0.035 * thigh_s, 0.014, 0.009, 0.46, -0.024, sign * 0.006, [0.0, 0.0, 1.0], res_u, res_v);
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.080, 0.924, -0.052], [sign * 0.136, 0.504, -0.030], 0.032 * thigh_s, 0.033 * thigh_s, 0.014, 0.009, 0.44, -0.024, -sign * 0.006, [0.0, 0.0, 1.0], res_u, res_v);
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.174, 0.534, -0.028 + calf_z], [sign * 0.210, 0.058, -0.068 + calf_z], 0.032 * calf_s, 0.036 * calf_s, 0.012, 0.008, 0.28, -0.040, sign * 0.012, [0.0, 0.0, 1.0], res_u, res_v);
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.138, 0.534, -0.028 + calf_z], [sign * 0.206, 0.058, -0.068 + calf_z], 0.034 * calf_s, 0.038 * calf_s, 0.012, 0.008, 0.29, -0.042, -sign * 0.012, [0.0, 0.0, 1.0], res_u, res_v);
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.162, 0.480, -0.026 + calf_z], [sign * 0.208, 0.076, -0.060 + calf_z], 0.042 * calf_s, 0.032 * calf_s, 0.016, 0.009, 0.22, -0.024, 0.0, [0.0, 0.0, 1.0], res_u, res_v);
		make_muscle_submesh(&mut positions, &mut indices, [sign * 0.182, 0.488, -0.002], [sign * 0.208, 0.082, -0.004], 0.018 * calf_s, 0.022 * calf_s, 0.010, 0.006, 0.34, 0.012, sign * 0.006, [0.0, 0.0, 1.0], res_u, res_v);
	}

	let normals = Surface::compute_smooth_normals(&positions, &indices);
	let colors = vec![[0.54, 0.115, 0.088]; positions.len()];
	let uvs = vec![[0.0, 0.0]; positions.len()];
	let submesh = SubMesh {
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
		material: PbrMaterial {
			name: Some("muscles".to_string()),
			roughness: 0.42,
			metallic: 0.0,
			..PbrMaterial::default()
		},
		texture: None,
		sdf_info: None,
		instance_transforms: Vec::new(),
		instance_colors: Vec::new(),
		instance_normals: Vec::new(),
		instance_joints: Vec::new(),
		instance_weights: Vec::new(),
		zones: Vec::new(),
	};
	Surface {
		submeshes: vec![submesh],
		skins: Vec::new(),
		joints: Vec::new(),
		placements: Vec::new(),
	}
}

fn eval_stage2_loss(
	target_query: &MeshQuery,
	params: &[f32],
	specs: &[ParamSpec],
	muscle_margin_mm: f32,
) -> f32 {
	let musc = build_muscles_surface(params, 8, 8);
	let sm = &musc.submeshes[0];
	let stride = (sm.positions.len() / 2200).max(1);
	let sampled: Vec<[f32; 3]> = sm.positions.iter().step_by(stride).copied().collect();

	// Ideal muscle surface sits ~muscle_margin_mm..~14mm inside target skin (leaving space for fascia+skin).
	let desired_depth = muscle_margin_mm + 4.0;
	let pen_sum: f32 = sampled
		.par_iter()
		.map(|p| {
			let sd_mm = target_query.signed_distance(*p) * 1000.0;
			let protrude = (sd_mm + muscle_margin_mm).max(0.0);
			let gap_err = sd_mm + desired_depth;
			protrude * protrude * 8.0 + gap_err * gap_err * 0.25
		})
		.sum();

	let reg: f32 = params
		.iter()
		.zip(specs.iter())
		.map(|(&v, s)| {
			let d = (v - s.init) / (s.max - s.min).max(1e-4);
			d * d * 25.0
		})
		.sum();

	pen_sum / (sampled.len().max(1) as f32) + reg
}

// ---------------------------------------------------------------------------
// Stage 3: Skin smoothing & morph_wrap_surface_adaptive
// ---------------------------------------------------------------------------

fn smooth_submesh(sm: &mut SubMesh, iterations: usize, strength: f32) {
	let n = sm.positions.len();
	if n == 0 || sm.indices.is_empty() || iterations == 0 {
		return;
	}
	let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n];
	for tri in &sm.indices {
		for k in 0..3 {
			let a = tri[k] as usize;
			let b = tri[(k + 1) % 3] as usize;
			adj[a].push(b as u32);
			adj[b].push(a as u32);
		}
	}
	let mut next = sm.positions.clone();
	for _ in 0..iterations {
		for i in 0..n {
			let nbrs = &adj[i];
			if nbrs.is_empty() {
				next[i] = sm.positions[i];
				continue;
			}
			let mut sum = [0.0f32; 3];
			for &j in nbrs {
				let p = sm.positions[j as usize];
				sum[0] += p[0];
				sum[1] += p[1];
				sum[2] += p[2];
			}
			let inv = 1.0 / nbrs.len() as f32;
			let avg = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
			let cur = sm.positions[i];
			next[i] = [
				lerp(cur[0], avg[0], strength),
				lerp(cur[1], avg[1], strength),
				lerp(cur[2], avg[2], strength),
			];
		}
		std::mem::swap(&mut sm.positions, &mut next);
	}
	sm.normals = Surface::compute_smooth_normals(&sm.positions, &sm.indices);
}

fn fascia_param_specs() -> Vec<ParamSpec> {
	vec![
		ParamSpec::new("fat_head_scale", 1.0, 0.94, 1.20, 0.04),
		ParamSpec::new("fat_neck_scale", 1.0, 0.60, 1.30, 0.08),
		ParamSpec::new("fat_neck_z_off", 0.0, -0.025, 0.020, 0.006),
		ParamSpec::new("fat_pec_scale", 1.0, 0.65, 1.40, 0.08),
		ParamSpec::new("fat_pec_z_off", 0.0, -0.025, 0.025, 0.006),
		ParamSpec::new("fat_ab_scale", 1.0, 0.65, 1.45, 0.08),
		ParamSpec::new("fat_ab_z_off", 0.0, -0.025, 0.030, 0.006),
		ParamSpec::new("fat_flank_scale", 1.0, 0.65, 1.40, 0.08),
		ParamSpec::new("fat_hip_scale", 1.0, 0.65, 1.45, 0.08),
		ParamSpec::new("fat_hip_x_off", 0.0, -0.020, 0.025, 0.005),
		ParamSpec::new("fat_back_scale", 1.0, 0.65, 1.40, 0.08),
		ParamSpec::new("fat_back_z_off", 0.0, -0.025, 0.025, 0.006),
		ParamSpec::new("fat_glute_scale", 1.0, 0.65, 1.45, 0.08),
		ParamSpec::new("fat_glute_z_off", 0.0, -0.025, 0.025, 0.006),
		ParamSpec::new("fat_thigh_scale", 1.0, 0.65, 1.40, 0.08),
		ParamSpec::new("fat_thigh_z_off", 0.0, -0.020, 0.020, 0.005),
		ParamSpec::new("r_bridge_body", 0.024, 0.012, 0.042, 0.004),
		ParamSpec::new("r_bridge_head", 0.0115, 0.006, 0.024, 0.002),
		ParamSpec::new("t_skin", 0.005, 0.004, 0.014, 0.002),
	]
}

fn combine_surfaces(parts: &[&Surface]) -> Surface {
	let mut submeshes = Vec::new();
	for s in parts {
		submeshes.extend(s.submeshes.iter().cloned());
	}
	Surface {
		submeshes,
		skins: Vec::new(),
		joints: Vec::new(),
		placements: Vec::new(),
	}
}

fn wrap_skin(skel: &Surface, musc: &Surface, fascia: &Surface, skin_res: usize, r_bridge_body: f32, r_bridge_head: f32, t_skin: f32) -> Surface {
	let ecorche = combine_surfaces(&[skel, musc, fascia]);
	let refine = [
		SdfRefineBox { min: [-0.105, 1.595, -0.125], max: [0.105, 1.860, 0.130], scale: 2 },
		SdfRefineBox { min: [0.490, 0.990, 0.180], max: [0.635, 1.180, 0.365], scale: 2 },
		SdfRefineBox { min: [-0.635, 0.990, 0.180], max: [-0.490, 1.180, 0.365], scale: 2 },
		SdfRefineBox { min: [0.150, -0.010, 0.080], max: [0.270, 0.065, 0.180], scale: 2 },
		SdfRefineBox { min: [-0.270, -0.010, 0.080], max: [-0.150, 0.065, 0.180], scale: 2 },
	];
	let r_bridge_fn = |pos: [f32; 3]| -> f32 {
		let ax = pos[0].abs();
		let in_head = ax <= 0.105 && pos[1] >= 1.595 && pos[1] <= 1.860 && pos[2] >= -0.125 && pos[2] <= 0.130;
		let in_hand = ax >= 0.485 && ax <= 0.635 && pos[1] >= 0.990 && pos[1] <= 1.160 && pos[2] >= 0.215 && pos[2] <= 0.365;
		let in_toe = ax >= 0.150 && ax <= 0.270 && pos[1] >= -0.010 && pos[1] <= 0.060 && pos[2] >= 0.088 && pos[2] <= 0.180;
		if in_hand || in_toe {
			0.0045
		} else if in_head {
			r_bridge_head
		} else {
			r_bridge_body
		}
	};
	let res = [
		((skin_res as f32) * 1.15) as usize,
		((skin_res as f32) * 1.80) as usize,
		((skin_res as f32) * 0.52) as usize,
	];
	let mut skin = morph_wrap_surface_adaptive(
		&ecorche,
		[-0.640, -0.016, -0.180],
		[0.640, 1.880, 0.370],
		res,
		r_bridge_body,
		t_skin,
		Some(0.0),
		[0.92, 0.74, 0.64],
		&refine,
		Some(&r_bridge_fn),
	);
	if let Some(sm) = skin.submeshes.first_mut() {
		smooth_submesh(sm, 4, 0.42);
		sm.material.name = Some("skin".to_string());
		sm.material.roughness = 0.48;
		sm.material.alpha_mode = Some(AlphaMode::Opaque);
	}
	skin
}

// ---------------------------------------------------------------------------
// Bidirectional evaluation & per-region diagnostics
// ---------------------------------------------------------------------------

struct SkinMetrics {
	loss: f32,
	skin_to_target_rmse_mm: f32,
	target_to_skin_rmse_mm: f32,
	skin_to_target_p95_mm: f32,
	normal_err: f32,
	mean_ndot: f32,
	bone_viol_count: usize,
	bone_total: usize,
	max_bone_sd_mm: f32,
	region_rmse_mm: [f32; 11],
	region_bias_mm: [f32; 11],
	region_counts: [usize; 11],
	worst_bones: Vec<String>,
}

fn evaluate_skin(
	skin: &Surface,
	target: &TargetMesh,
	bone_samples: &[([f32; 3], String)],
	bone_margin_mm: f32,
) -> Result<SkinMetrics, String> {
	let Some(sm) = skin.submeshes.first() else {
		return Err("skin surface has no submesh".to_string());
	};
	let skin_query = MeshQuery::from_indexed(&sm.positions, &sm.indices)?;
	let skin_normals = if sm.normals.len() == sm.positions.len() {
		sm.normals.clone()
	} else {
		Surface::compute_smooth_normals(&sm.positions, &sm.indices)
	};

	// Skin -> Target (subsample if huge during inner loops)
	let skin_positions = &sm.positions;
	let s_stride = (skin_positions.len() / 6000).max(1);
	let mut s_results: Vec<(f32, f32, f32, f32, f32, usize)> = (0..skin_positions.len())
		.step_by(s_stride)
		.collect::<Vec<_>>()
		.par_iter()
		.map(|&idx| {
			let p = skin_positions[idx];
			let n = skin_normals[idx];
			let (proj, feat) = target.bvh.project_local_point_and_get_feature(to_vec(p));
			let diff = sub3(p, from_vec(proj.point));
			let d_mm = len3(diff) * 1000.0;
			let tri_idx = match feat {
				parry3d::shape::FeatureId::Face(f) => Some(f as usize),
				_ => None,
			};
			let tn = tri_idx
				.and_then(|fi| target.indices.get(fi))
				.map(|tri| {
					let a = target.positions[tri[0] as usize];
					let b = target.positions[tri[1] as usize];
					let c = target.positions[tri[2] as usize];
					norm3(cross3(sub3(b, a), sub3(c, a)))
				})
				.unwrap_or(n);
			let ndot = dot3(n, tn).clamp(-1.0, 1.0);
			let n_err = 0.5 * (1.0 - ndot);
			// Signed radial offset along target outward normal (+ = outside target, - = inside target)
			let signed_mm = if dot3(diff, tn) >= 0.0 { d_mm } else { -d_mm };
			(d_mm, n_err, ndot, signed_mm, p[2], classify_region(p).index())
		})
		.collect();

	let mut dists_mm = Vec::with_capacity(s_results.len());
	let mut s2t_sq = 0.0f64;
	let mut n_err_sum = 0.0f64;
	let mut ndot_sum = 0.0f64;
	let mut reg_sq = [0.0f64; 11];
	let mut reg_signed_sum = [0.0f64; 11];
	let mut reg_cnt = [0usize; 11];
	for &(d, ne, nd, sd, _, ri) in s_results.iter() {
		dists_mm.push(d);
		s2t_sq += (d as f64) * (d as f64);
		n_err_sum += ne as f64;
		ndot_sum += nd as f64;
		reg_sq[ri] += (d as f64) * (d as f64);
		reg_signed_sum[ri] += sd as f64;
		reg_cnt[ri] += 1;
	}
	s_results.clear();
	let s_n = dists_mm.len().max(1) as f64;
	let s2t_rmse = (s2t_sq / s_n).sqrt() as f32;
	let normal_err = (n_err_sum / s_n) as f32;
	let mean_ndot = (ndot_sum / s_n) as f32;
	dists_mm.sort_by(|a, b| a.total_cmp(b));
	let p95_idx = ((dists_mm.len() as f32) * 0.95) as usize;
	let s2t_p95 = dists_mm.get(p95_idx.min(dists_mm.len().saturating_sub(1))).copied().unwrap_or(0.0);

	// Target -> Skin
	let t_stride = (target.positions.len() / 6000).max(1);
	let t_sq_vals: Vec<f32> = (0..target.positions.len())
		.step_by(t_stride)
		.collect::<Vec<_>>()
		.par_iter()
		.map(|&idx| {
			let p = target.positions[idx];
			let proj = skin_query.bvh.project_local_point(to_vec(p), false);
			let d_mm = len3(sub3(p, from_vec(proj.point))) * 1000.0;
			d_mm * d_mm
		})
		.collect();
	let t2s_rmse = (t_sq_vals.iter().map(|&v| v as f64).sum::<f64>() / t_sq_vals.len().max(1) as f64).sqrt() as f32;

	// Bone-in-skin clearance
	let bone_sds: Vec<f32> = bone_samples
		.par_iter()
		.map(|(p, _)| skin_query.signed_distance(*p) * 1000.0)
		.collect();
	let mut bone_viol = 0usize;
	let mut bone_pen = 0.0f64;
	let mut max_bone_sd = f32::NEG_INFINITY;
	let mut worst_bones: Vec<(f32, &str, [f32; 3])> = Vec::new();
	for ((p, label), &sd) in bone_samples.iter().zip(bone_sds.iter()) {
		if sd > max_bone_sd {
			max_bone_sd = sd;
		}
		if sd > -1.5 {
			bone_viol += 1;
			worst_bones.push((sd, label.as_str(), *p));
		}
		let v = (sd + bone_margin_mm).max(0.0) as f64;
		bone_pen += v * v;
	}
	worst_bones.sort_by(|a, b| b.0.total_cmp(&a.0));
	let bone_pen_mean = (bone_pen / bone_sds.len().max(1) as f64) as f32;

	let mut region_rmse = [0.0f32; 11];
	let mut region_bias = [0.0f32; 11];
	for i in 0..11 {
		if reg_cnt[i] > 0 {
			region_rmse[i] = (reg_sq[i] / reg_cnt[i] as f64).sqrt() as f32;
			region_bias[i] = (reg_signed_sum[i] / reg_cnt[i] as f64) as f32;
		}
	}

	let loss = s2t_rmse * s2t_rmse
		+ t2s_rmse * t2s_rmse
		+ 0.25 * s2t_p95 * s2t_p95
		+ 40.0 * normal_err
		+ 25.0 * bone_pen_mean;

	let bone_total: usize = bone_sds.len();
	let worst_bone_summary: Vec<String> = worst_bones
		.iter()
		.take(3)
		.map(|(sd, label, p)| format!("{label} {sd:+.2}mm@({:.3},{:.3},{:.3})", p[0], p[1], p[2]))
		.collect();

	Ok(SkinMetrics {
		loss,
		skin_to_target_rmse_mm: s2t_rmse,
		target_to_skin_rmse_mm: t2s_rmse,
		skin_to_target_p95_mm: s2t_p95,
		normal_err,
		mean_ndot,
		bone_viol_count: bone_viol,
		bone_total,
		max_bone_sd_mm: max_bone_sd,
		region_rmse_mm: region_rmse,
		region_bias_mm: region_bias,
		region_counts: reg_cnt,
		worst_bones: worst_bone_summary,
	})
}

fn print_metrics(label: &str, m: &SkinMetrics) {
	println!(
		"[{label}] loss={:.2}  skin->target={:.2} mm (p95={:.2} mm)  target->skin={:.2} mm  normal_err={:.4} (dot={:+.3})  bone_viol={}/{} (max_sd={:+.2} mm)",
		m.loss,
		m.skin_to_target_rmse_mm,
		m.skin_to_target_p95_mm,
		m.target_to_skin_rmse_mm,
		m.normal_err,
		m.mean_ndot,
		m.bone_viol_count,
		m.bone_total,
		m.max_bone_sd_mm,
	);
	let mut parts = Vec::new();
	for r in ALL_REGIONS {
		let idx = r.index();
		if m.region_counts[idx] > 0 {
			parts.push(format!("{}:{:.1}({:+.1})", r.label(), m.region_rmse_mm[idx], m.region_bias_mm[idx]));
		}
	}
	println!("  regions: {}", parts.join("  "));
	if !m.worst_bones.is_empty() {
		println!("  worst bones: {}", m.worst_bones.join(" | "));
	}
}

// ---------------------------------------------------------------------------
// JSON report writer (zero extra dependencies)
// ---------------------------------------------------------------------------

fn write_json_report(
	path: &Path,
	target_path: &Path,
	skel_specs: &[ParamSpec],
	skel_x: &[f32],
	musc_specs: &[ParamSpec],
	musc_x: &[f32],
	fascia_specs: &[ParamSpec],
	fascia_x: &[f32],
	before: &SkinMetrics,
	after: &SkinMetrics,
) -> Result<(), String> {
	let mut s = String::new();
	s.push_str("{\n");
	s.push_str(&format!("  \"target\": \"{}\",\n", target_path.display()));
	s.push_str(&format!(
		"  \"before\": {{ \"loss\": {:.4}, \"skin_to_target_rmse_mm\": {:.3}, \"target_to_skin_rmse_mm\": {:.3}, \"skin_to_target_p95_mm\": {:.3}, \"normal_err\": {:.5}, \"bone_viol\": {}, \"max_bone_sd_mm\": {:.3} }},\n",
		before.loss, before.skin_to_target_rmse_mm, before.target_to_skin_rmse_mm, before.skin_to_target_p95_mm, before.normal_err, before.bone_viol_count, before.max_bone_sd_mm
	));
	s.push_str(&format!(
		"  \"after\": {{ \"loss\": {:.4}, \"skin_to_target_rmse_mm\": {:.3}, \"target_to_skin_rmse_mm\": {:.3}, \"skin_to_target_p95_mm\": {:.3}, \"normal_err\": {:.5}, \"bone_viol\": {}, \"max_bone_sd_mm\": {:.3} }},\n",
		after.loss, after.skin_to_target_rmse_mm, after.target_to_skin_rmse_mm, after.skin_to_target_p95_mm, after.normal_err, after.bone_viol_count, after.max_bone_sd_mm
	));

	let push_group = |out: &mut String, title: &str, specs: &[ParamSpec], vals: &[f32], comma: bool| {
		out.push_str(&format!("  \"{title}\": {{\n"));
		for (i, (sp, &v)) in specs.iter().zip(vals.iter()).enumerate() {
			let tail = if i + 1 < specs.len() { "," } else { "" };
			out.push_str(&format!("    \"{}\": {:.5}{tail}\n", sp.name, v));
		}
		out.push_str(if comma { "  },\n" } else { "  }\n" });
	};

	push_group(&mut s, "skeleton", skel_specs, skel_x, true);
	push_group(&mut s, "muscles", musc_specs, musc_x, true);
	push_group(&mut s, "fascia_and_wrap", fascia_specs, fascia_x, true);

	s.push_str("  \"regions_after_rmse_mm\": {\n");
	for (i, r) in ALL_REGIONS.iter().enumerate() {
		let tail = if i + 1 < ALL_REGIONS.len() { "," } else { "" };
		s.push_str(&format!("    \"{}\": {:.3}{tail}\n", r.label(), after.region_rmse_mm[r.index()]));
	}
	s.push_str("  }\n}\n");

	fs::write(path, s).map_err(|e| format!("failed to write {}: {e}", path.display()))
}

// ---------------------------------------------------------------------------
// Apply solved fascia & morph_wrap parameters back to examples/skeleton_flesh.ulam
// ---------------------------------------------------------------------------

fn replace_exact_once(content: &mut String, old: &str, new: &str, label: &str) -> Result<(), String> {
	let count = content.matches(old).count();
	if count != 1 {
		return Err(format!("--apply failed for {label}: expected 1 match, found {count} for `{old}`"));
	}
	*content = content.replacen(old, new, 1);
	Ok(())
}

fn apply_muscles_to_ulam_model(content: &mut String, mp: &[f32]) -> Result<(), String> {
	let neck_s = mp[0];
	let trap_s = mp[1];
	let pec_s = mp[2];
	let pec_z = mp[3];
	let delt_s = mp[9];
	let uarm_s = mp[10];
	let farm_s = mp[11];
	let calf_s = mp[15];
	let calf_z = mp[16];

	// Head & neck muscles (SCM + upper trapezius)
	replace_exact_once(
		content,
		"        scm_stern = make_muscle(\n            v3(sign * 0.052, 1.678, -0.020),\n            v3(sign * 0.018, 1.508, 0.038),\n            0.013, 0.011, 0.008, 0.009, 0.45, 0.008, sign * 0.006, 0.16, 0.22,",
		&format!(
			"        scm_stern = make_muscle(\n            v3(sign * 0.052, 1.678, -0.020),\n            v3(sign * 0.018, 1.508, 0.038),\n            {:.4}, {:.4}, 0.008, 0.009, 0.45, 0.008, sign * 0.006, 0.16, 0.22,",
			0.013 * neck_s, 0.011 * neck_s
		),
		"scm_stern",
	)?;
	replace_exact_once(
		content,
		"        scm_clav = make_muscle(\n            v3(sign * 0.052, 1.678, -0.020),\n            v3(sign * 0.060, 1.504, 0.034),\n            0.011, 0.009, 0.007, 0.010, 0.46, 0.006, sign * 0.006, 0.16, 0.20,",
		&format!(
			"        scm_clav = make_muscle(\n            v3(sign * 0.052, 1.678, -0.020),\n            v3(sign * 0.060, 1.504, 0.034),\n            {:.4}, {:.4}, 0.007, 0.010, 0.46, 0.006, sign * 0.006, 0.16, 0.20,",
			0.011 * neck_s, 0.009 * neck_s
		),
		"scm_clav",
	)?;
	replace_exact_once(
		content,
		"        trap_up = make_muscle(\n            v3(sign * 0.034, 1.622, -0.056),\n            v3(sign * 0.184, 1.502, -0.036),\n            0.020, 0.014, 0.014, 0.015, 0.54, -0.004, 0.0, 0.12, 0.14,",
		&format!(
			"        trap_up = make_muscle(\n            v3(sign * 0.034, 1.622, -0.056),\n            v3(sign * 0.184, 1.502, -0.036),\n            {:.4}, {:.4}, 0.014, 0.015, 0.54, -0.004, 0.0, 0.12, 0.14,",
			0.020 * trap_s, 0.014 * trap_s
		),
		"trap_up",
	)?;

	// Pectorals
	replace_exact_once(
		content,
		"        pec_up = make_muscle(\n            v3(sign * 0.016, 1.494, 0.042),\n            v3(sign * 0.192, 1.438, -0.004),\n            0.036, 0.016, 0.018, 0.012, 0.36, 0.012, 0.0, 0.10, 0.22,",
		&format!(
			"        pec_up = make_muscle(\n            v3(sign * 0.016, 1.494, {:.3}),\n            v3(sign * 0.192, 1.438, {:.3}),\n            {:.4}, {:.4}, 0.018, 0.012, 0.36, 0.012, 0.0, 0.10, 0.22,",
			0.042 + pec_z, -0.004 + pec_z, 0.036 * pec_s, 0.016 * pec_s
		),
		"pec_up",
	)?;
	replace_exact_once(
		content,
		"        pec_mid = make_muscle(\n            v3(sign * 0.014, 1.442, 0.058),\n            v3(sign * 0.193, 1.428, -0.008),\n            0.042, 0.018, 0.020, 0.012, 0.34, 0.016, 0.0, 0.08, 0.22,",
		&format!(
			"        pec_mid = make_muscle(\n            v3(sign * 0.014, 1.442, {:.3}),\n            v3(sign * 0.193, 1.428, {:.3}),\n            {:.4}, {:.4}, 0.020, 0.012, 0.34, 0.016, 0.0, 0.08, 0.22,",
			0.058 + pec_z, -0.008 + pec_z, 0.042 * pec_s, 0.018 * pec_s
		),
		"pec_mid",
	)?;
	replace_exact_once(
		content,
		"        pec_low = make_muscle(\n            v3(sign * 0.020, 1.390, 0.064),\n            v3(sign * 0.192, 1.418, -0.010),\n            0.036, 0.016, 0.018, 0.012, 0.34, 0.014, 0.0, 0.08, 0.24,",
		&format!(
			"        pec_low = make_muscle(\n            v3(sign * 0.020, 1.390, {:.3}),\n            v3(sign * 0.192, 1.418, {:.3}),\n            {:.4}, {:.4}, 0.018, 0.012, 0.34, 0.014, 0.0, 0.08, 0.24,",
			0.064 + pec_z, -0.010 + pec_z, 0.036 * pec_s, 0.016 * pec_s
		),
		"pec_low",
	)?;

	// Upper limb (deltoid, biceps, triceps, forearm)
	replace_exact_once(
		content,
		"        delt_ant = make_muscle(v3(sign * 0.178, 1.518, 0.002), v3(sign * 0.282, 1.396, -0.012), 0.028, 0.026, 0.016, 0.010, 0.38, 0.012, sign * 0.012, 0.12, 0.20, v3(0.0, 0.0, 1.0), 40);",
		&format!(
			"        delt_ant = make_muscle(v3(sign * 0.178, 1.518, 0.002), v3(sign * 0.282, 1.396, -0.012), {:.4}, {:.4}, 0.016, 0.010, 0.38, 0.012, sign * 0.012, 0.12, 0.20, v3(0.0, 0.0, 1.0), 40);",
			0.028 * delt_s, 0.026 * delt_s
		),
		"delt_ant",
	)?;
	replace_exact_once(
		content,
		"        delt_lat = make_muscle(v3(sign * 0.203, 1.526, -0.022), v3(sign * 0.288, 1.392, -0.016), 0.034, 0.032, 0.018, 0.011, 0.34, 0.0, sign * 0.022, 0.10, 0.22, v3(0.0, 0.0, 1.0), 41);",
		&format!(
			"        delt_lat = make_muscle(v3(sign * 0.203, 1.526, -0.022), v3(sign * 0.288, 1.392, -0.016), {:.4}, {:.4}, 0.018, 0.011, 0.34, 0.0, sign * 0.022, 0.10, 0.22, v3(0.0, 0.0, 1.0), 41);",
			0.034 * delt_s, 0.032 * delt_s
		),
		"delt_lat",
	)?;
	replace_exact_once(
		content,
		"        delt_post = make_muscle(v3(sign * 0.186, 1.512, -0.056), v3(sign * 0.282, 1.398, -0.022), 0.028, 0.026, 0.016, 0.010, 0.38, -0.012, sign * 0.012, 0.12, 0.20, v3(0.0, 0.0, 1.0), 42);",
		&format!(
			"        delt_post = make_muscle(v3(sign * 0.186, 1.512, -0.056), v3(sign * 0.282, 1.398, -0.022), {:.4}, {:.4}, 0.016, 0.010, 0.38, -0.012, sign * 0.012, 0.12, 0.20, v3(0.0, 0.0, 1.0), 42);",
			0.028 * delt_s, 0.026 * delt_s
		),
		"delt_post",
	)?;
	replace_exact_once(
		content,
		"        bicep = make_muscle(v3(sign * 0.214, 1.456, -0.004), v3(sign * 0.394, 1.274, 0.000), 0.022, 0.026, 0.009, 0.007, 0.52, 0.014, 0.0, 0.18, 0.20, v3(0.0, 0.0, 1.0), 43);",
		&format!(
			"        bicep = make_muscle(v3(sign * 0.214, 1.456, -0.004), v3(sign * 0.394, 1.274, 0.000), {:.4}, {:.4}, 0.009, 0.007, 0.52, 0.014, 0.0, 0.18, 0.20, v3(0.0, 0.0, 1.0), 43);",
			0.022 * uarm_s, 0.026 * uarm_s
		),
		"bicep",
	)?;
	replace_exact_once(
		content,
		"        tricep_l = make_muscle(v3(sign * 0.210, 1.460, -0.042), v3(sign * 0.394, 1.272, -0.030), 0.024, 0.026, 0.010, 0.009, 0.44, -0.016, -sign * 0.004, 0.16, 0.22, v3(0.0, 0.0, 1.0), 44);",
		&format!(
			"        tricep_l = make_muscle(v3(sign * 0.210, 1.460, -0.042), v3(sign * 0.394, 1.272, -0.030), {:.4}, {:.4}, 0.010, 0.009, 0.44, -0.016, -sign * 0.004, 0.16, 0.22, v3(0.0, 0.0, 1.0), 44);",
			0.024 * uarm_s, 0.026 * uarm_s
		),
		"tricep_l",
	)?;
	replace_exact_once(
		content,
		"        tricep_o = make_muscle(v3(sign * 0.222, 1.424, -0.038), v3(sign * 0.400, 1.274, -0.026), 0.022, 0.022, 0.009, 0.009, 0.42, -0.014, sign * 0.008, 0.14, 0.24, v3(0.0, 0.0, 1.0), 45);",
		&format!(
			"        tricep_o = make_muscle(v3(sign * 0.222, 1.424, -0.038), v3(sign * 0.400, 1.274, -0.026), {:.4}, {:.4}, 0.009, 0.009, 0.42, -0.014, sign * 0.008, 0.14, 0.24, v3(0.0, 0.0, 1.0), 45);",
			0.022 * uarm_s, 0.022 * uarm_s
		),
		"tricep_o",
	)?;
	replace_exact_once(
		content,
		"        brachiorad = make_muscle(v3(sign * 0.390, 1.284, -0.002), v3(sign * 0.536, 1.148, 0.175), 0.018, 0.019, 0.008, 0.005, 0.32, 0.008, sign * 0.010, 0.14, 0.30, v3(0.0, 0.0, 1.0), 46);",
		&format!(
			"        brachiorad = make_muscle(v3(sign * 0.390, 1.284, -0.002), v3(sign * 0.536, 1.148, 0.175), {:.4}, {:.4}, 0.008, 0.005, 0.32, 0.008, sign * 0.010, 0.14, 0.30, v3(0.0, 0.0, 1.0), 46);",
			0.018 * farm_s, 0.019 * farm_s
		),
		"brachiorad",
	)?;
	replace_exact_once(
		content,
		"        flexor_f = make_muscle(v3(sign * 0.394, 1.264, 0.000), v3(sign * 0.528, 1.142, 0.179), 0.019, 0.019, 0.009, 0.006, 0.30, 0.008, -sign * 0.006, 0.12, 0.34, v3(0.0, 0.0, 1.0), 47);",
		&format!(
			"        flexor_f = make_muscle(v3(sign * 0.394, 1.264, 0.000), v3(sign * 0.528, 1.142, 0.179), {:.4}, {:.4}, 0.009, 0.006, 0.30, 0.008, -sign * 0.006, 0.12, 0.34, v3(0.0, 0.0, 1.0), 47);",
			0.019 * farm_s, 0.019 * farm_s
		),
		"flexor_f",
	)?;
	replace_exact_once(
		content,
		"        extensor_f = make_muscle(v3(sign * 0.404, 1.268, -0.026), v3(sign * 0.534, 1.142, 0.165), 0.018, 0.018, 0.009, 0.006, 0.30, -0.008, sign * 0.006, 0.12, 0.34, v3(0.0, 0.0, 1.0), 48);",
		&format!(
			"        extensor_f = make_muscle(v3(sign * 0.404, 1.268, -0.026), v3(sign * 0.534, 1.142, 0.165), {:.4}, {:.4}, 0.009, 0.006, 0.30, -0.008, sign * 0.006, 0.12, 0.34, v3(0.0, 0.0, 1.0), 48);",
			0.018 * farm_s, 0.018 * farm_s
		),
		"extensor_f",
	)?;

	// Lower leg (gastrocnemius, soleus, tibialis anterior)
	replace_exact_once(
		content,
		"        gastroc_l = make_muscle(v3(sign * 0.174, 0.534, -0.028), v3(sign * 0.210, 0.058, -0.068), 0.032, 0.036, 0.012, 0.008, 0.28, -0.040, sign * 0.012, 0.10, 0.38, v3(0.0, 0.0, 1.0), 58, 14, 16);",
		&format!(
			"        gastroc_l = make_muscle(v3(sign * 0.174, 0.534, {:.3}), v3(sign * 0.210, 0.058, {:.3}), {:.4}, {:.4}, 0.012, 0.008, 0.28, -0.040, sign * 0.012, 0.10, 0.38, v3(0.0, 0.0, 1.0), 58, 14, 16);",
			-0.028 + calf_z, -0.068 + calf_z, 0.032 * calf_s, 0.036 * calf_s
		),
		"gastroc_l",
	)?;
	replace_exact_once(
		content,
		"        gastroc_m = make_muscle(v3(sign * 0.138, 0.534, -0.028), v3(sign * 0.206, 0.058, -0.068), 0.034, 0.038, 0.012, 0.008, 0.29, -0.042, -sign * 0.012, 0.10, 0.38, v3(0.0, 0.0, 1.0), 59, 14, 16);",
		&format!(
			"        gastroc_m = make_muscle(v3(sign * 0.138, 0.534, {:.3}), v3(sign * 0.206, 0.058, {:.3}), {:.4}, {:.4}, 0.012, 0.008, 0.29, -0.042, -sign * 0.012, 0.10, 0.38, v3(0.0, 0.0, 1.0), 59, 14, 16);",
			-0.028 + calf_z, -0.068 + calf_z, 0.034 * calf_s, 0.038 * calf_s
		),
		"gastroc_m",
	)?;
	replace_exact_once(
		content,
		"        soleus = make_muscle(v3(sign * 0.162, 0.480, -0.026), v3(sign * 0.208, 0.076, -0.060), 0.042, 0.032, 0.016, 0.009, 0.22, -0.024, 0.0, 0.10, 0.34, v3(0.0, 0.0, 1.0), 61, 14, 14);",
		&format!(
			"        soleus = make_muscle(v3(sign * 0.162, 0.480, {:.3}), v3(sign * 0.208, 0.076, {:.3}), {:.4}, {:.4}, 0.016, 0.009, 0.22, -0.024, 0.0, 0.10, 0.34, v3(0.0, 0.0, 1.0), 61, 14, 14);",
			-0.026 + calf_z, -0.060 + calf_z, 0.042 * calf_s, 0.032 * calf_s
		),
		"soleus",
	)?;
	replace_exact_once(
		content,
		"        tib_ant = make_muscle(v3(sign * 0.182, 0.488, -0.002), v3(sign * 0.208, 0.082, -0.004), 0.018, 0.022, 0.010, 0.006, 0.34, 0.012, sign * 0.006, 0.10, 0.34, v3(0.0, 0.0, 1.0), 60, 12, 14);",
		&format!(
			"        tib_ant = make_muscle(v3(sign * 0.182, 0.488, -0.002), v3(sign * 0.208, 0.082, -0.004), {:.4}, {:.4}, 0.010, 0.006, 0.34, 0.012, sign * 0.006, 0.10, 0.34, v3(0.0, 0.0, 1.0), 60, 12, 14);",
			0.018 * calf_s, 0.022 * calf_s
		),
		"tib_ant",
	)?;
	Ok(())
}

fn apply_to_ulam_model(path: &Path, mp: &[f32], fp: &[f32]) -> Result<(), String> {
	let mut content = fs::read_to_string(path)
		.map_err(|e| format!("failed to read {}: {e}", path.display()))?;
	apply_muscles_to_ulam_model(&mut content, mp)?;

	let neck_s = fp[1];
	let neck_z = fp[2];
	let pec_s = fp[3];
	let pec_z = fp[4];
	let ab_s = fp[5];
	let ab_z = fp[6];
	let flank_s = fp[7];
	let hip_s = fp[8];
	let hip_x = fp[9];
	let back_s = fp[10];
	let back_z = fp[11];
	let glute_s = fp[12];
	let glute_z = fp[13];
	let thigh_s = fp[14];
	let thigh_z = fp[15];
	let r_bridge_body = fp[16];
	let r_bridge_head = fp[17];
	let t_skin = fp[18];

	// Patch main() defaults for morph_wrap_mesh
	replace_exact_once(
		&mut content,
		"r_bridge_body: float = 0.024,",
		&format!("r_bridge_body: float = {r_bridge_body:.4},"),
		"r_bridge_body",
	)?;
	replace_exact_once(
		&mut content,
		"r_bridge_head: float = 0.0115,",
		&format!("r_bridge_head: float = {r_bridge_head:.4},"),
		"r_bridge_head",
	)?;
	replace_exact_once(
		&mut content,
		"t_skin: float = 0.005,",
		&format!("t_skin: float = {t_skin:.4},"),
		"t_skin",
	)?;

	// Patch fascia_fat_field SCALIS lines verbatim
	replace_exact_once(
		&mut content,
		"neck_platysma = scalis_segment(p, v3(0.000, 1.630, 0.040), v3(0.000, 1.512, 0.020), 0.024, 0.030);",
		&format!(
			"neck_platysma = scalis_segment(p, v3(0.000, 1.630, {:.3}), v3(0.000, 1.512, {:.3}), {:.4}, {:.4});",
			0.040 + neck_z, 0.020 + neck_z, 0.024 * neck_s, 0.030 * neck_s
		),
		"neck_platysma",
	)?;
	replace_exact_once(
		&mut content,
		"neck_trap_fill = scalis_segment(p, v3(0.000, 1.514, -0.040), v3(0.000, 1.662, -0.028), 0.052, 0.046)\n        + scalis_segment(p, v3(0.028, 1.564, -0.036), v3(0.132, 1.512, -0.028), 0.038, 0.032);",
		&format!(
			"neck_trap_fill = scalis_segment(p, v3(0.000, 1.514, {:.3}), v3(0.000, 1.662, {:.3}), {:.4}, {:.4})\n        + scalis_segment(p, v3(0.028, 1.564, {:.3}), v3(0.132, 1.512, {:.3}), {:.4}, {:.4});",
			-0.040 + neck_z, -0.028 + neck_z, 0.052 * neck_s, 0.046 * neck_s,
			-0.036 + neck_z, -0.028 + neck_z, 0.038 * neck_s, 0.032 * neck_s
		),
		"neck_trap_fill",
	)?;
	replace_exact_once(
		&mut content,
		"pec_bridge = scalis_segment(p, v3(0.024, 1.442, 0.038), v3(0.168, 1.430, 0.004), 0.030, 0.026);",
		&format!(
			"pec_bridge = scalis_segment(p, v3(0.024, 1.442, {:.3}), v3(0.168, 1.430, {:.3}), {:.4}, {:.4});",
			0.038 + pec_z, 0.004 + pec_z, 0.030 * pec_s, 0.026 * pec_s
		),
		"pec_bridge",
	)?;
	replace_exact_once(
		&mut content,
		"ab_upper = scalis_segment(p, v3(0.000, 1.376, 0.030), v3(0.000, 1.202, 0.026), 0.048, 0.044);",
		&format!(
			"ab_upper = scalis_segment(p, v3(0.000, 1.376, {:.3}), v3(0.000, 1.202, {:.3}), {:.4}, {:.4});",
			0.030 + ab_z, 0.026 + ab_z, 0.048 * ab_s, 0.044 * ab_s
		),
		"ab_upper",
	)?;
	replace_exact_once(
		&mut content,
		"ab_lower = scalis_segment(p, v3(0.000, 1.202, 0.026), v3(0.000, 0.990, 0.016), 0.044, 0.042);",
		&format!(
			"ab_lower = scalis_segment(p, v3(0.000, 1.202, {:.3}), v3(0.000, 0.990, {:.3}), {:.4}, {:.4});",
			0.026 + ab_z, 0.016 + ab_z, 0.044 * ab_s, 0.042 * ab_s
		),
		"ab_lower",
	)?;
	replace_exact_once(
		&mut content,
		"ab_oblique_fill = scalis_segment(p, v3(0.066, 1.334, 0.014), v3(0.074, 1.065, 0.012), 0.034, 0.038);",
		&format!(
			"ab_oblique_fill = scalis_segment(p, v3(0.066, 1.334, 0.014), v3(0.074, 1.065, 0.012), {:.4}, {:.4});",
			0.034 * flank_s, 0.038 * flank_s
		),
		"ab_oblique_fill",
	)?;
	replace_exact_once(
		&mut content,
		"inguinal_bridge = scalis_segment(p, v3(0.000, 0.990, 0.016), v3(0.106, 1.032, 0.004), 0.040, 0.034);",
		&format!(
			"inguinal_bridge = scalis_segment(p, v3(0.000, 0.990, {:.3}), v3({:.3}, 1.032, 0.004), {:.4}, {:.4});",
			0.016 + ab_z, 0.106 + hip_x, 0.040 * hip_s, 0.034 * hip_s
		),
		"inguinal_bridge",
	)?;
	replace_exact_once(
		&mut content,
		"flank_bridge = scalis_segment(p, v3(0.116, 1.310, -0.010), v3(0.120, 1.084, -0.010), 0.028, 0.038);",
		&format!(
			"flank_bridge = scalis_segment(p, v3(0.116, 1.310, -0.010), v3({:.3}, 1.084, -0.010), {:.4}, {:.4});",
			0.120 + hip_x, 0.028 * flank_s, 0.038 * flank_s
		),
		"flank_bridge",
	)?;
	replace_exact_once(
		&mut content,
		"back_upper = scalis_segment(p, v3(0.060, 1.422, -0.108), v3(0.168, 1.422, -0.046), 0.032, 0.028);",
		&format!(
			"back_upper = scalis_segment(p, v3(0.060, 1.422, {:.3}), v3(0.168, 1.422, {:.3}), {:.4}, {:.4});",
			-0.108 + back_z, -0.046 + back_z, 0.032 * back_s, 0.028 * back_s
		),
		"back_upper",
	)?;
	replace_exact_once(
		&mut content,
		"lumbar_sheet = scalis_segment(p, v3(0.000, 1.342, -0.094), v3(0.000, 1.044, -0.088), 0.046, 0.048);",
		&format!(
			"lumbar_sheet = scalis_segment(p, v3(0.000, 1.342, {:.3}), v3(0.000, 1.044, {:.3}), {:.4}, {:.4});",
			-0.094 + back_z, -0.088 + back_z, 0.046 * back_s, 0.048 * back_s
		),
		"lumbar_sheet",
	)?;
	replace_exact_once(
		&mut content,
		"infraglute_ham = scalis_segment(p, v3(0.088, 0.928, -0.062), v3(0.098, 0.760, -0.046), 0.044, 0.034);",
		&format!(
			"infraglute_ham = scalis_segment(p, v3(0.088, 0.928, {:.3}), v3(0.098, 0.760, {:.3}), {:.4}, {:.4});",
			-0.062 + glute_z, -0.046 + thigh_z, 0.044 * thigh_s, 0.034 * thigh_s
		),
		"infraglute_ham",
	)?;
	replace_exact_once(
		&mut content,
		"it_band = scalis_segment(p, v3(0.122, 1.084, -0.010), v3(0.164, 0.538, -0.006), 0.042, 0.028);",
		&format!(
			"it_band = scalis_segment(p, v3({:.3}, 1.084, {:.3}), v3(0.164, 0.538, {:.3}), {:.4}, {:.4});",
			0.122 + hip_x, -0.010 + thigh_z, -0.006 + thigh_z, 0.042 * thigh_s, 0.028 * thigh_s
		),
		"it_band",
	)?;
	replace_exact_once(
		&mut content,
		"mirror_ing = scalis_segment(pm, v3(0.000, 0.990, 0.030), v3(0.106, 1.032, 0.010), 0.044, 0.038);",
		&format!(
			"mirror_ing = scalis_segment(pm, v3(0.000, 0.990, {:.3}), v3({:.3}, 1.032, 0.010), {:.4}, {:.4});",
			0.030 + ab_z, 0.106 + hip_x, 0.044 * hip_s, 0.038 * hip_s
		),
		"mirror_ing",
	)?;
	let _ = glute_s; // arc radii updated via glute_bridge / mirror_glute below
	replace_exact_once(
		&mut content,
		"glute_bridge = scalis_arc(\n        p,\n        v3(0.052, 0.996, -0.024),\n        v3(0.680, 0.000, -0.73),\n        v3(0.0, 1.0, 0.0),\n        0.078,\n        -0.78,\n        0.72,\n        0.052,\n        0.046,\n    );",
		&format!(
			"glute_bridge = scalis_arc(\n        p,\n        v3(0.052, 0.996, {:.3}),\n        v3(0.680, 0.000, -0.73),\n        v3(0.0, 1.0, 0.0),\n        0.078,\n        -0.78,\n        0.72,\n        {:.4},\n        {:.4},\n    );",
			-0.024 + glute_z, 0.052 * glute_s, 0.046 * glute_s
		),
		"glute_bridge",
	)?;
	replace_exact_once(
		&mut content,
		"mirror_glute = scalis_arc(\n        pm,\n        v3(0.052, 0.996, -0.024),\n        v3(0.680, 0.000, -0.73),\n        v3(0.0, 1.0, 0.0),\n        0.078,\n        -0.78,\n        0.72,\n        0.052,\n        0.046,\n    );",
		&format!(
			"mirror_glute = scalis_arc(\n        pm,\n        v3(0.052, 0.996, {:.3}),\n        v3(0.680, 0.000, -0.73),\n        v3(0.0, 1.0, 0.0),\n        0.078,\n        -0.78,\n        0.72,\n        {:.4},\n        {:.4},\n    );",
			-0.024 + glute_z, 0.052 * glute_s, 0.046 * glute_s
		),
		"mirror_glute",
	)?;

	fs::write(path, content).map_err(|e| format!("failed to write {}: {e}", path.display()))
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

fn main() -> ExitCode {
	let args = match parse_args() {
		Ok(a) => a,
		Err(err) => {
			eprintln!("error: {err}");
			return ExitCode::FAILURE;
		},
	};

	let t_start = Instant::now();
	println!("Loading USD target: {}", args.target_path.display());
	let target = match load_usd_target(&args.target_path) {
		Ok(t) => t,
		Err(err) => {
			eprintln!("error: {err}");
			return ExitCode::FAILURE;
		},
	};
	println!(
		"  Target mesh: {} verts, {} tris, bounds min=({:.3},{:.3},{:.3}) max=({:.3},{:.3},{:.3})",
		target.positions.len(),
		target.indices.len(),
		target.min_bounds[0],
		target.min_bounds[1],
		target.min_bounds[2],
		target.max_bounds[0],
		target.max_bounds[1],
		target.max_bounds[2],
	);
	let target_query = match MeshQuery::from_indexed(&target.positions, &target.indices) {
		Ok(q) => q,
		Err(err) => {
			eprintln!("error: {err}");
			return ExitCode::FAILURE;
		},
	};

	println!("Loading baseline layers from: {}", args.ulam_model_path.display());
	let layers = match load_baseline_layers(&args.ulam_model_path) {
		Ok(l) => l,
		Err(err) => {
			eprintln!("error: {err}");
			return ExitCode::FAILURE;
		},
	};
	let base_skel = layers.skeleton;
	let total_bone_verts: usize = base_skel.submeshes.iter().map(|s| s.positions.len()).sum();
	let total_musc_verts: usize = layers.muscles.submeshes.iter().map(|s| s.positions.len()).sum();
	let total_fascia_verts: usize = layers.fascia.submeshes.iter().map(|s| s.positions.len()).sum();
	println!(
		"  Loaded real .ulam layers: skeleton {} submeshes ({} verts), muscles {} verts, fascia {} verts",
		base_skel.submeshes.len(),
		total_bone_verts,
		total_musc_verts,
		total_fascia_verts,
	);

	let skel_specs = skeleton_param_specs();
	let musc_specs = muscle_param_specs();
	let fascia_specs = fascia_param_specs();

	let skel_x0: Vec<f32> = skel_specs.iter().map(|s| s.init).collect();
	let musc_x0: Vec<f32> = musc_specs.iter().map(|s| s.init).collect();
	let fascia_x0: Vec<f32> = fascia_specs.iter().map(|s| s.init).collect();

	// Baseline evaluation directly on the loaded .ulam layers (single source of truth)
	println!("\nEvaluating baseline skin wrap from actual .ulam layers (res={})...", args.final_res);
	let base_skin = wrap_skin(
		&base_skel,
		&layers.muscles,
		&layers.fascia,
		args.final_res,
		0.019,
		0.0115,
		0.006,
	);
	let base_bone_samples = collect_bone_samples(&base_skel, 180);
	let before_metrics = match evaluate_skin(&base_skin, &target, &base_bone_samples, args.bone_margin_mm) {
		Ok(m) => m,
		Err(err) => {
			eprintln!("error: {err}");
			return ExitCode::FAILURE;
		},
	};
	print_metrics("BEFORE", &before_metrics);

	// Stage 1: Skeleton
	let skel_x = if args.skip_stage1 || args.stage1_rounds == 0 {
		skel_x0.clone()
	} else {
		println!("\n=== Stage 1: Skeleton Clearance & Centering ===");
		let (solved, _) = coordinate_pattern_search(
			&skel_specs,
			skel_x0.clone(),
			args.stage1_rounds,
			"stage1-skeleton",
			|x| eval_stage1_loss(&base_skel, &target_query, x, &skel_specs, args.bone_margin_mm),
		);
		solved
	};
	let fitted_skel = deform_skeleton(&base_skel, &skel_x);
	let fitted_bone_samples = collect_bone_samples(&fitted_skel, 180);

	// Stage 2: Muscles (uses real loaded .ulam muscles when skipped)
	let musc_x = if args.skip_stage2 || args.stage2_rounds == 0 {
		musc_x0.clone()
	} else {
		println!("\n=== Stage 2: Muscle Belly & Offset Fit ===");
		let (solved, _) = coordinate_pattern_search(
			&musc_specs,
			musc_x0.clone(),
			args.stage2_rounds,
			"stage2-muscles",
			|x| eval_stage2_loss(&target_query, x, &musc_specs, args.muscle_margin_mm),
		);
		solved
	};
	let fitted_musc = if args.skip_stage2 || args.stage2_rounds == 0 {
		layers.muscles.clone()
	} else {
		build_muscles_surface(&musc_x, 10, 10)
	};

	// Stage 3: Direct Regional Soft-Tissue Fit on the REAL .ulam muscles + fascia
	// Targets the exact proud regions (neck, upper_arm, calf) and centered shape-mismatch
	// regions (pelvis, chest, abdomen, thigh) with zero duplicated geometry constants.
	let regional_specs = vec![
		ParamSpec::new("neck_rad_scale", 1.0, 0.65, 1.15, 0.08),
		ParamSpec::new("neck_z_off", 0.0, -0.025, 0.020, 0.006),
		ParamSpec::new("upper_arm_rad_scale", 1.0, 0.65, 1.15, 0.08),
		ParamSpec::new("calf_rad_scale", 1.0, 0.70, 1.15, 0.08),
		ParamSpec::new("pelvis_scale_x", 1.0, 0.80, 1.25, 0.05),
		ParamSpec::new("pelvis_front_z", 0.0, -0.030, 0.030, 0.008),
		ParamSpec::new("pelvis_back_z", 0.0, -0.030, 0.030, 0.008),
		ParamSpec::new("chest_scale_x", 1.0, 0.80, 1.25, 0.05),
		ParamSpec::new("chest_front_z", 0.0, -0.030, 0.030, 0.008),
		ParamSpec::new("chest_back_z", 0.0, -0.030, 0.030, 0.008),
		ParamSpec::new("abdomen_scale_x", 1.0, 0.80, 1.25, 0.05),
		ParamSpec::new("abdomen_front_z", 0.0, -0.025, 0.025, 0.006),
		ParamSpec::new("abdomen_back_z", 0.0, -0.025, 0.025, 0.006),
		ParamSpec::new("thigh_scale_x", 1.0, 0.82, 1.20, 0.05),
		ParamSpec::new("thigh_scale_z", 1.0, 0.82, 1.20, 0.05),
		ParamSpec::new("r_bridge_body", 0.019, 0.016, 0.034, 0.003),
		ParamSpec::new("t_skin", 0.006, 0.004, 0.010, 0.001),
		ParamSpec::new("r_bridge_head", 0.0115, 0.006, 0.024, 0.002),
	];
	let regional_x0: Vec<f32> = regional_specs.iter().map(|s| s.init).collect();

	let apply_regional = |surf: &Surface, rp: &[f32]| -> Surface {
		let neck_r = rp[0];
		let neck_z = rp[1];
		let uarm_r = rp[2];
		let calf_r = rp[3];
		let pelv_sx = rp[4];
		let pelv_fz = rp[5];
		let pelv_bz = rp[6];
		let chest_sx = rp[7];
		let chest_fz = rp[8];
		let chest_bz = rp[9];
		let ab_sx = rp[10];
		let ab_fz = rp[11];
		let ab_bz = rp[12];
		let thigh_sx = rp[13];
		let thigh_sz = rp[14];

		let mut out = surf.clone();
		for sm in &mut out.submeshes {
			for p in &mut sm.positions {
				let ax = p[0].abs();
				let y = p[1];
				let z = p[2];
				let sign = if p[0] >= 0.0 { 1.0 } else { -1.0 };

				// Neck radial scale + Z offset
				let w_neck = smoothstep(1.48, 1.52, y) * smoothstep(1.66, 1.62, y) * smoothstep(0.14, 0.09, ax);
				if w_neck > 0.0 {
					let cx = 0.0f32;
					let cz = -0.020f32;
					p[0] = lerp(p[0], cx + (p[0] - cx) * neck_r, w_neck);
					p[2] = lerp(p[2], cz + (p[2] - cz) * neck_r + neck_z, w_neck);
				}

				// Upper arm radial scale around shoulder->elbow line
				let w_uarm = smoothstep(1.22, 1.28, y) * smoothstep(1.52, 1.46, y) * smoothstep(0.18, 0.22, ax) * smoothstep(0.45, 0.40, ax);
				if w_uarm > 0.0 {
					let t = ((y - 1.484) / (1.269 - 1.484)).clamp(0.0, 1.0);
					let ax_x = sign * lerp(0.203, 0.398, t);
					let ax_z = lerp(-0.022, -0.015, t);
					p[0] = lerp(p[0], ax_x + (p[0] - ax_x) * uarm_r, w_uarm);
					p[2] = lerp(p[2], ax_z + (p[2] - ax_z) * uarm_r, w_uarm);
				}

				// Calf radial scale around knee->ankle line
				let w_calf = smoothstep(0.10, 0.16, y) * smoothstep(0.52, 0.46, y);
				if w_calf > 0.0 {
					let t = ((y - 0.538) / (0.078 - 0.538)).clamp(0.0, 1.0);
					let ax_x = sign * lerp(0.156, 0.210, t);
					let ax_z = lerp(-0.006, -0.034, t);
					p[0] = lerp(p[0], ax_x + (p[0] - ax_x) * calf_r, w_calf);
					p[2] = lerp(p[2], ax_z + (p[2] - ax_z) * calf_r, w_calf);
				}

				// Pelvis (centered cross-section shaping)
				let w_pelv = smoothstep(0.88, 0.94, y) * smoothstep(1.14, 1.08, y) * smoothstep(0.24, 0.17, ax);
				if w_pelv > 0.0 {
					p[0] *= lerp(1.0, pelv_sx, w_pelv);
					let w_front = smoothstep(-0.02, 0.05, z);
					let w_back = smoothstep(0.02, -0.05, z);
					p[2] += (pelv_fz * w_front + pelv_bz * w_back) * w_pelv;
				}

				// Chest (centered cross-section shaping)
				let w_chest = smoothstep(1.28, 1.33, y) * smoothstep(1.52, 1.47, y) * smoothstep(0.22, 0.17, ax);
				if w_chest > 0.0 {
					p[0] *= lerp(1.0, chest_sx, w_chest);
					let w_front = smoothstep(-0.02, 0.05, z);
					let w_back = smoothstep(0.02, -0.05, z);
					p[2] += (chest_fz * w_front + chest_bz * w_back) * w_chest;
				}

				// Abdomen (centered cross-section shaping)
				let w_ab = smoothstep(1.08, 1.13, y) * smoothstep(1.33, 1.28, y) * smoothstep(0.20, 0.15, ax);
				if w_ab > 0.0 {
					p[0] *= lerp(1.0, ab_sx, w_ab);
					let w_front = smoothstep(-0.02, 0.04, z);
					let w_back = smoothstep(0.02, -0.04, z);
					p[2] += (ab_fz * w_front + ab_bz * w_back) * w_ab;
				}

				// Thigh (centered cross-section shaping)
				let w_thigh = smoothstep(0.52, 0.58, y) * smoothstep(0.92, 0.86, y);
				if w_thigh > 0.0 {
					let t = ((y - 1.005) / (0.538 - 1.005)).clamp(0.0, 1.0);
					let ax_x = sign * lerp(0.110, 0.156, t);
					let ax_z = lerp(-0.036, -0.006, t);
					p[0] = lerp(p[0], ax_x + (p[0] - ax_x) * thigh_sx, w_thigh);
					p[2] = lerp(p[2], ax_z + (p[2] - ax_z) * thigh_sz, w_thigh);
				}
			}
			if !sm.positions.is_empty() && !sm.indices.is_empty() {
				sm.normals = Surface::compute_smooth_normals(&sm.positions, &sm.indices);
			}
		}
		out
	};

	let fascia_x = fascia_x0.clone();
	let regional_x = if args.skip_stage3 || args.stage3_rounds == 0 {
		regional_x0.clone()
	} else {
		println!(
			"\n=== Stage 3: Direct Regional Soft-Tissue Fit on Real .ulam Layers (coarse res={}) ===",
			args.coarse_res
		);
		let (solved, _) = coordinate_pattern_search(
			&regional_specs,
			regional_x0.clone(),
			args.stage3_rounds,
			"stage3-regional-ulam",
			|x| {
				let musc_d = apply_regional(&fitted_musc, x);
				let fascia_d = apply_regional(&layers.fascia, x);
				let skin = wrap_skin(&fitted_skel, &musc_d, &fascia_d, args.coarse_res, x[15], x[17], x[16]);
				let reg: f32 = x
					.iter()
					.zip(regional_specs.iter())
					.map(|(&v, s)| {
						let d = (v - s.init) / (s.max - s.min).max(1e-4);
						d * d * 6.0
					})
					.sum();
				evaluate_skin(&skin, &target, &fitted_bone_samples, args.bone_margin_mm)
					.map(|m| m.loss + reg)
					.unwrap_or(1e6)
			},
		);
		solved
	};

	// Final high-resolution verification on the real deformed .ulam layers
	println!("\nEvaluating final fitted skin wrap (res={})...", args.final_res);
	let fitted_musc_final = apply_regional(&fitted_musc, &regional_x);
	let fitted_fascia = apply_regional(&layers.fascia, &regional_x);
	let fitted_skin = wrap_skin(
		&fitted_skel,
		&fitted_musc_final,
		&fitted_fascia,
		args.final_res,
		regional_x[15],
		regional_x[17],
		regional_x[16],
	);
	let after_metrics = match evaluate_skin(&fitted_skin, &target, &fitted_bone_samples, args.bone_margin_mm) {
		Ok(m) => m,
		Err(err) => {
			eprintln!("error: {err}");
			return ExitCode::FAILURE;
		},
	};
	print_metrics("AFTER ", &after_metrics);

	println!("\nSolved parameters:");
	let print_group = |title: &str, specs: &[ParamSpec], x0: &[f32], x1: &[f32]| {
		println!("  [{title}]");
		for (sp, (&v0, &v1)) in specs.iter().zip(x0.iter().zip(x1.iter())) {
			let mark = if (v1 - v0).abs() > 1e-4 { "*" } else { " " };
			println!("   {mark} {:22} {:.4} -> {:.4} (bounds {:.3}..{:.3})", sp.name, v0, v1, sp.min, sp.max);
		}
	};
	print_group("skeleton", &skel_specs, &skel_x0, &skel_x);
	print_group("regional_soft_tissue", &regional_specs, &regional_x0, &regional_x);

	if let Err(err) = write_json_report(
		&args.out_json,
		&args.target_path,
		&skel_specs,
		&skel_x,
		&musc_specs,
		&musc_x,
		&regional_specs,
		&regional_x,
		&before_metrics,
		&after_metrics,
	) {
		eprintln!("error: {err}");
		return ExitCode::FAILURE;
	}
	println!("\nWrote report: {}", args.out_json.display());

	if let Some(glb_path) = &args.out_glb {
		let combined = combine_surfaces(&[&fitted_skel, &fitted_musc_final, &fitted_fascia, &fitted_skin]);
		if let Err(err) = glb::export_surface_glb(glb_path, &combined) {
			eprintln!("error writing {}: {err}", glb_path.display());
			return ExitCode::FAILURE;
		}
		println!("Wrote fitted GLB: {}", glb_path.display());
	}

	if args.apply {
		if let Err(err) = apply_to_ulam_model(&args.ulam_model_path, &musc_x, &fascia_x) {
			eprintln!("error: {err}");
			return ExitCode::FAILURE;
		}
		println!("Applied solved muscle, fascia & wrap parameters to: {}", args.ulam_model_path.display());
	}

	println!("Done in {:.1}s", t_start.elapsed().as_secs_f32());
	ExitCode::SUCCESS
}
