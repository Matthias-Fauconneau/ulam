mod mesh_sdf;
mod regions;
mod shells;
mod skin;
mod spatial;
mod texture_bake;

pub use mesh_sdf::MeshSdf;
pub use shells::{ShellOptions, ShellVertexSample};
pub use skin::solve_two_bone_ik;
use spatial::load_placement_glb_triangles;

use std::rc::Rc;
use crate::{
	ast::{Type, TypeKind, span::Spanned},
	eval::{Value, FromValue, Span, Result, TypeError, nospan},
};
use super::mat4::Mat4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlphaMode {
	Opaque,
	Mask,
	Blend,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AllowedContact {
	pub partner: String,
	pub max_depth: Option<f32>,
	pub reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PbrMaterial {
	pub name: Option<String>,
	pub roughness: f32,
	pub metallic: f32,
	pub alpha_cutoff: Option<f32>,
	pub alpha_mode: Option<AlphaMode>,
	pub sheen_color: Option<[f32; 3]>,
	pub sheen_roughness: Option<f32>,
	pub anisotropy_strength: Option<f32>,
	pub anisotropy_rotation: Option<f32>,
	pub clearcoat: Option<f32>,
	pub clearcoat_roughness: Option<f32>,
	pub emissive: Option<[f32; 3]>,
	pub emissive_strength: Option<f32>,
	pub normal_scale: Option<f32>,
	pub transmission: Option<f32>,
	pub ior: Option<f32>,
	pub thickness: Option<f32>,
	pub attenuation_color: Option<[f32; 3]>,
	pub attenuation_distance: Option<f32>,
	pub iridescence: Option<f32>,
	pub iridescence_ior: Option<f32>,
	/// True when normals were transferred from a donor volume surface (disables backface normal flipping).
	pub transferred_normals: bool,
	/// Intentional contact/overlap allowances exported to glTF material `extras.allowed_contacts`.
	pub allowed_contacts: Vec<AllowedContact>,
}

impl Default for PbrMaterial {
	fn default() -> Self {
		Self {
			name: None,
			roughness: 0.6,
			metallic: 0.0,
			alpha_cutoff: None,
			alpha_mode: None,
			sheen_color: None,
			sheen_roughness: None,
			anisotropy_strength: None,
			anisotropy_rotation: None,
			clearcoat: None,
			clearcoat_roughness: None,
			emissive: None,
			emissive_strength: None,
			normal_scale: None,
			transmission: None,
			ior: None,
			thickness: None,
			attenuation_color: None,
			attenuation_distance: None,
			iridescence: None,
			iridescence_ior: None,
			transferred_normals: false,
			allowed_contacts: Vec::new(),
		}
	}
}

#[derive(Debug, Clone, PartialEq)]
pub struct TextureData {
	pub width: u32,
	pub height: u32,
	/// Optional row-major sRGB bytes (width * height * 3)
	pub rgb: Option<Vec<u8>>,
	/// Optional row-major linear alpha channel (width * height * 1)
	pub alpha: Option<Vec<u8>>,
	/// Optional row-major tangent-space normal map RGB8 bytes (width * height * 3)
	pub normal_rgb: Option<Vec<u8>>,
	/// Optional row-major glTF metallicRoughness RGB8 bytes (R=0, G=roughness, B=metallic)
	pub metallic_roughness_rgb: Option<Vec<u8>>,
	/// Optional row-major linear biome weight mask (width * height * 1)
	pub biome_mask: Option<Vec<u8>>,
	/// Optional row-major linear ambient occlusion channel (width * height * 1)
	pub occlusion: Option<Vec<u8>>,
	/// Optional row-major sRGB emissive texture (width * height * 3)
	pub emissive_rgb: Option<Vec<u8>>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SdfGridInfo {
	pub res: [usize; 3],
	pub min_voxel: [f32; 3],
	pub max_voxel: [f32; 3],
}

#[derive(Debug, Clone, PartialEq)]
pub struct RaycastHit {
	pub position: [f32; 3],
	pub normal: [f32; 3],
	pub uv: [f32; 2],
	pub distance: f32,
	pub part: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct JointDef {
	pub name: String,
	pub parent: i32,
	pub position: [f32; 3],
	pub radius: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct JointPoseOverride {
	pub joint: String,
	/// Yaw (Y), pitch (X), roll (Z) in degrees, matching `viewer --pose`.
	pub yaw_deg: f32,
	pub pitch_deg: f32,
	pub roll_deg: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct JointIkTarget {
	/// End-effector joint name (middle = parent, root = grandparent).
	pub joint: String,
	/// Desired object-space position for the end-effector joint.
	pub target: [f32; 3],
	/// Object-space guide point controlling which way the middle joint bends.
	pub pole: [f32; 3],
	/// Optional object-space point to aim the end-effector's first child joint toward
	/// (e.g. aiming `l_foot` flat forward-and-out on the ground after solving `l_ankle`).
	pub aim: Option<[f32; 3]>,
	/// Optional object-space up direction used to roll/twist the aimed end-effector
	/// flat around the `aim` axis (e.g. keeping a wide webbed foot horizontal with `+Y` up).
	pub up: Option<[f32; 3]>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SkinDef {
	pub name: Option<String>,
	pub joints: Vec<JointDef>,
	pub poses: Vec<JointPoseOverride>,
	/// Cumulative placement transform applied to this skin after binding, used to
	/// conjugate local-space joint pose rotations into world-aligned joint space.
	pub bind_transform: Mat4,
}

/// Lightweight placement reference emitted when evaluating an `@asset` function
/// in scene-resolver mode (consumed by `viewer` without running geometry generation).
#[derive(Debug, Clone, PartialEq)]
pub struct AssetPlacement {
	pub key: String,
	pub path: std::path::PathBuf,
	pub transform: Mat4,
	pub poses: Vec<JointPoseOverride>,
	pub ik_targets: Vec<JointIkTarget>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZoneRange {
	pub name: String,
	/// Half-open triangle index ranges `[start_tri, end_tri)` into `SubMesh::indices`.
	pub ranges: Vec<[usize; 2]>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SubMesh {
	pub positions: Vec<[f32; 3]>,
	pub normals: Vec<[f32; 3]>,
	/// Optional per-vertex tangent vectors (xyz + w handedness, matching glTF TANGENT)
	pub tangents: Vec<[f32; 4]>,
	pub colors: Vec<[f32; 3]>,
	pub uvs: Vec<[f32; 2]>,
	pub biome_weights: Vec<f32>,
	pub joints: Vec<[u16; 4]>,
	pub weights: Vec<[f32; 4]>,
	/// Index into `Surface::skins` when this submesh belongs to a specific skin.
	pub skin_index: Option<usize>,
	pub indices: Vec<[u32; 3]>,
	pub material: PbrMaterial,
	pub texture: Option<Rc<TextureData>>,
	pub sdf_info: Option<SdfGridInfo>,
	/// Optional per-instance world transform matrices (empty => single uninstanced mesh)
	pub instance_transforms: Vec<Mat4>,
	/// Optional per-instance linear-RGB color multipliers (aligned with `instance_transforms`)
	pub instance_colors: Vec<[f32; 3]>,
	/// Optional per-instance unit normal overrides in object space (aligned with `instance_transforms`)
	pub instance_normals: Vec<[f32; 3]>,
	/// Optional per-instance skinning joint indices (aligned with `instance_transforms`)
	pub instance_joints: Vec<[u16; 4]>,
	/// Optional per-instance skinning joint weights (aligned with `instance_transforms`)
	pub instance_weights: Vec<[f32; 4]>,
	/// Optional named triangle-index zones within this submesh (exported to `extras.ulam`).
	pub zones: Vec<ZoneRange>,
}

impl SubMesh {
	/// Computes area-weighted smooth vertex normals when `normals` is missing or
	/// misaligned with `positions` and the submesh has triangles. Leaves
	/// already-populated normals untouched.
	pub fn ensure_normals(&mut self) {
		if self.normals.len() != self.positions.len()
			&& !self.positions.is_empty()
			&& !self.indices.is_empty()
		{
			self.normals = Surface::compute_smooth_normals(&self.positions, &self.indices);
		}
	}
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AoTarget {
	Vertex,
	Texture,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextureMergeMode {
	Merge,
	Keep,
	Replace,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ShadeSample {
	pub color: Option<[f32; 3]>,
	pub roughness: Option<f32>,
	pub metallic: Option<f32>,
	pub normal: Option<[f32; 3]>,
	pub emissive: Option<[f32; 3]>,
}

/// Callback strategy for [`Surface::bake`] shading evaluation.
pub enum BakeShade<'a> {
	/// Sequential fallback for interpreted closures that mutate evaluator state.
	Sequential(&'a mut dyn FnMut([f32; 3], [f32; 3], [f32; 2], [f32; 3], &str, f32, f32) -> std::result::Result<ShadeSample, String>),
	/// Thread-safe JIT-compiled shader evaluated in parallel across texels via `rayon`.
	Parallel(&'a (dyn Fn([f32; 3], [f32; 3], [f32; 2], [f32; 3], &str, f32, f32) -> std::result::Result<ShadeSample, String> + Sync)),
}

#[derive(Debug, Clone, PartialEq)]
pub struct SurfaceSample {
	pub frame: crate::frame::Frame,
	pub uv: [f32; 2],
	pub color: [f32; 3],
}

impl SurfaceSample {
	pub fn to_value<'t>(&self) -> Value<'t> {
		let to_vec3 = |p: [f32; 3]| {
			Value::Record(Rc::new(vec![
				("x", Value::Float(p[0])),
				("y", Value::Float(p[1])),
				("z", Value::Float(p[2])),
			]))
		};
		let to_uv = |uv: [f32; 2]| {
			Value::Record(Rc::new(vec![
				("u", Value::Float(uv[0])),
				("v", Value::Float(uv[1])),
			]))
		};
		let to_color = |c: [f32; 3]| {
			Value::Record(Rc::new(vec![
				("r", Value::Float(c[0])),
				("g", Value::Float(c[1])),
				("b", Value::Float(c[2])),
			]))
		};
		Value::Record(Rc::new(vec![
			("position", to_vec3(self.frame.position)),
			("right", to_vec3(self.frame.right)),
			("up", to_vec3(self.frame.up)),
			("forward", to_vec3(self.frame.forward)),
			("scale", to_vec3(self.frame.scale)),
			("uv", to_uv(self.uv)),
			("color", to_color(self.color)),
		]))
	}
}

#[derive(Debug, Clone, PartialEq)]
pub struct Surface {
	pub submeshes: Vec<SubMesh>,
	pub joints: Vec<JointDef>,
	/// Distinct skeletons preserved across `combine(...)`. When empty and `joints` is
	/// non-empty, callers should treat `joints` as a single unnamed skin at index 0.
	pub skins: Vec<SkinDef>,
	/// Lightweight `.glb` placement references populated in scene-resolver mode.
	pub placements: Vec<AssetPlacement>,
}

impl<'t> FromValue<'t> for Rc<Surface> {
	fn expected_type() -> Type<'t> {
		Type {
			kind: TypeKind::Surface,
			alias: None,
		}
	}
	fn from_value(val: &Value<'t>, span: Span) -> Result<'t, Self> {
		match val {
			Value::Surface(surface) => Ok(Rc::clone(surface)),
			other => Err(TypeError::Mismatch {
				expected: nospan(Self::expected_type()),
				actual: Spanned::new(other.type_of(), span),
			}),
		}
	}
}

impl<'t> FromValue<'t> for Rc<TextureData> {
	fn expected_type() -> Type<'t> {
		Type {
			kind: TypeKind::Texture,
			alias: None,
		}
	}
	fn from_value(val: &Value<'t>, span: Span) -> Result<'t, Self> {
		match val {
			Value::Texture(tex) => Ok(Rc::clone(tex)),
			other => Err(TypeError::Mismatch {
				expected: nospan(Self::expected_type()),
				actual: Spanned::new(other.type_of(), span),
			}),
		}
	}
}

impl Surface {
	#[cfg(test)]
	pub fn from_mesh(positions: Vec<[f32; 3]>, colors: Vec<[f32; 3]>, indices: Vec<[u32; 3]>) -> Self {
		Self::from_mesh_with_biome(positions, colors, Vec::new(), indices)
	}

	pub fn from_mesh_with_biome(
		positions: Vec<[f32; 3]>,
		colors: Vec<[f32; 3]>,
		biome_weights: Vec<f32>,
		indices: Vec<[u32; 3]>,
	) -> Self {
		Self {
			submeshes: vec![SubMesh {
				positions,
				normals: Vec::new(),
				tangents: Vec::new(),
				colors,
				uvs: Vec::new(),
				biome_weights,
				joints: Vec::new(),
				weights: Vec::new(),
				skin_index: None,
				indices,
				material: PbrMaterial::default(),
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
		}
	}

	pub fn from_textured_mesh(
		positions: Vec<[f32; 3]>,
		uvs: Vec<[f32; 2]>,
		indices: Vec<[u32; 3]>,
		texture: Rc<TextureData>,
	) -> Self {
		Self {
			submeshes: vec![SubMesh {
				positions,
				normals: Vec::new(),
				tangents: Vec::new(),
				colors: Vec::new(),
				uvs,
				biome_weights: Vec::new(),
				joints: Vec::new(),
				weights: Vec::new(),
				skin_index: None,
				indices,
				material: PbrMaterial::default(),
				texture: Some(texture),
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
		}
	}

	/// Creates a lightweight placement-only surface referencing an exported `.glb` asset.
	pub fn from_asset_placement(key: String, path: std::path::PathBuf) -> Self {
		Self {
			submeshes: Vec::new(),
			joints: Vec::new(),
			skins: Vec::new(),
			placements: vec![AssetPlacement {
				key,
				path,
				transform: Mat4::identity(),
				poses: Vec::new(),
				ik_targets: Vec::new(),
			}],
		}
	}

	/// Populates `SubMesh.instance_transforms` (and optional `instance_colors`, `instance_normals`,
	/// `instance_joints`, `instance_weights`) from the supplied `Frame` list without duplicating geometry.
	pub fn instance(
		&self,
		frames: &[crate::frame::Frame],
		colors: Option<&[[f32; 3]]>,
		normals: Option<&[[f32; 3]]>,
		joints: Option<&[[u16; 4]]>,
		weights: Option<&[[f32; 4]]>,
	) -> Self {
		let transforms: Vec<Mat4> = frames.iter().map(|frame| frame.to_mat4()).collect();
		let instance_colors: Vec<[f32; 3]> = colors.map(|c| c.to_vec()).unwrap_or_default();
		let instance_normals: Vec<[f32; 3]> = normals
			.map(|ns| {
				ns.iter()
					.map(|&n| {
						let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
						if len > 1e-8 {
							[n[0] / len, n[1] / len, n[2] / len]
						} else {
							[0.0, 1.0, 0.0]
						}
					})
					.collect()
			})
			.unwrap_or_default();
		let instance_joints: Vec<[u16; 4]> = joints.map(|j| j.to_vec()).unwrap_or_default();
		let instance_weights: Vec<[f32; 4]> = weights.map(|w| w.to_vec()).unwrap_or_default();
		Self {
			submeshes: self
				.submeshes
				.iter()
				.map(|sm| {
					let mut out = sm.clone();
					out.instance_transforms = transforms.clone();
					out.instance_colors = instance_colors.clone();
					out.instance_normals = instance_normals.clone();
					out.instance_joints = instance_joints.clone();
					out.instance_weights = instance_weights.clone();
					out
				})
				.collect(),
			joints: self.joints.clone(),
			skins: self.skins.clone(),
			placements: self.placements.clone(),
		}
	}


	pub fn vertex_count(&self) -> usize { self.submeshes.iter().map(|sm| sm.positions.len()).sum() }

	pub fn triangle_count(&self) -> usize { self.submeshes.iter().map(|sm| sm.indices.len()).sum() }

	/// Computes axis-aligned bounding box `(min, max)` across all vertices of the surface.
	/// Returns `([0,0,0], [0,0,0])` if the surface has no vertices.
	pub fn bounds(&self) -> ([f32; 3], [f32; 3]) {
		let mut min = [f32::INFINITY; 3];
		let mut max = [f32::NEG_INFINITY; 3];
		let mut any = false;
		for sm in &self.submeshes {
			for p in &sm.positions {
				any = true;
				min[0] = min[0].min(p[0]);
				min[1] = min[1].min(p[1]);
				min[2] = min[2].min(p[2]);
				max[0] = max[0].max(p[0]);
				max[1] = max[1].max(p[1]);
				max[2] = max[2].max(p[2]);
			}
		}
		if any {
			(min, max)
		} else {
			([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
		}
	}

	/// Finds the closest point on any triangle of the surface to `target` and returns
	/// a `Frame` positioned there with `tangent` aligned to the triangle's outward normal.
	pub fn snap_to(&self, target: [f32; 3]) -> crate::frame::Frame {
		let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
		let add = |a: [f32; 3], b: [f32; 3]| [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
		let mul = |a: [f32; 3], s: f32| [a[0] * s, a[1] * s, a[2] * s];
		let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
		let cross = |a: [f32; 3], b: [f32; 3]| {
			[
				a[1] * b[2] - a[2] * b[1],
				a[2] * b[0] - a[0] * b[2],
				a[0] * b[1] - a[1] * b[0],
			]
		};

		let closest_on_tri = |p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]| -> [f32; 3] {
			let ab = sub(b, a);
			let ac = sub(c, a);
			let ap = sub(p, a);
			let d1 = dot(ab, ap);
			let d2 = dot(ac, ap);
			if d1 <= 0.0 && d2 <= 0.0 {
				return a;
			}
			let bp = sub(p, b);
			let d3 = dot(ab, bp);
			let d4 = dot(ac, bp);
			if d3 >= 0.0 && d4 <= d3 {
				return b;
			}
			let vc = d1 * d4 - d3 * d2;
			if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
				let v = d1 / (d1 - d3);
				return add(a, mul(ab, v));
			}
			let cp = sub(p, c);
			let d5 = dot(ab, cp);
			let d6 = dot(ac, cp);
			if d6 >= 0.0 && d5 <= d6 {
				return c;
			}
			let vb = d5 * d2 - d1 * d6;
			if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
				let w = d2 / (d2 - d6);
				return add(a, mul(ac, w));
			}
			let va = d3 * d6 - d5 * d4;
			if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
				let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
				return add(b, mul(sub(c, b), w));
			}
			let denom = 1.0 / (va + vb + vc);
			let v = vb * denom;
			let w = vc * denom;
			add(a, add(mul(ab, v), mul(ac, w)))
		};

		let mut best_dist_sq = f32::INFINITY;
		let mut best_pt = target;
		let mut best_normal = [0.0, 1.0, 0.0];

		let mut test_tri = |a: [f32; 3], b: [f32; 3], c: [f32; 3]| {
			let q = closest_on_tri(target, a, b, c);
			let d = sub(q, target);
			let dist_sq = dot(d, d);
			if dist_sq < best_dist_sq {
				best_dist_sq = dist_sq;
				best_pt = q;
				let n = cross(sub(b, a), sub(c, a));
				let len = dot(n, n).sqrt();
				if len > 1e-8 {
					best_normal = mul(n, 1.0 / len);
				}
			}
		};

		let mut had_triangles = false;
		for sm in &self.submeshes {
			for tri in &sm.indices {
				let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
				if i0 >= sm.positions.len() || i1 >= sm.positions.len() || i2 >= sm.positions.len() {
					continue;
				}
				had_triangles = true;
				test_tri(sm.positions[i0], sm.positions[i1], sm.positions[i2]);
			}
		}

		// In scene-resolver mode (`@asset`), `submeshes` is empty; fall back to reading
		// triangles from the exported placement GLB(s) so `snap_to` works identically.
		if !had_triangles && !self.placements.is_empty() {
			for placement in &self.placements {
				for [a, b, c] in load_placement_glb_triangles(&placement.path, &placement.transform) {
					test_tri(a, b, c);
				}
			}
		}

		crate::frame::Frame::from_tangent(best_pt, best_normal, [1.0, 1.0, 1.0])
	}

	pub fn transformed(&self, mat: &Mat4) -> Self {
		Self {
			submeshes: self
				.submeshes
				.iter()
				.map(|sm| SubMesh {
					positions: sm.positions.iter().map(|&p| mat.transform_point(p)).collect(),
					normals: sm.normals.iter().map(|&n| mat.transform_normal(n)).collect(),
					tangents: sm
						.tangents
						.iter()
						.map(|&t| {
							let v = mat.transform_normal([t[0], t[1], t[2]]);
							[v[0], v[1], v[2], t[3]]
						})
						.collect(),
					indices: sm.indices.clone(),
					colors: sm.colors.clone(),
					uvs: sm.uvs.clone(),
					biome_weights: sm.biome_weights.clone(),
					joints: sm.joints.clone(),
					weights: sm.weights.clone(),
					skin_index: sm.skin_index,
					material: sm.material.clone(),
					texture: sm.texture.clone(),
					sdf_info: sm.sdf_info,
					instance_transforms: sm.instance_transforms.clone(),
					instance_colors: sm.instance_colors.clone(),
					instance_normals: sm.instance_normals.clone(),
					instance_joints: sm.instance_joints.clone(),
					instance_weights: sm.instance_weights.clone(),
					zones: sm.zones.clone(),
				})
				.collect(),
			joints: self
				.joints
				.iter()
				.map(|j| JointDef {
					name: j.name.clone(),
					parent: j.parent,
					position: mat.transform_point(j.position),
					radius: j.radius,
				})
				.collect(),
			skins: self
				.skins
				.iter()
				.map(|skin| SkinDef {
					name: skin.name.clone(),
					joints: skin
						.joints
						.iter()
						.map(|j| JointDef {
							name: j.name.clone(),
							parent: j.parent,
							position: mat.transform_point(j.position),
							radius: j.radius,
						})
						.collect(),
					poses: skin.poses.clone(),
					bind_transform: mat.mul(&skin.bind_transform),
				})
				.collect(),
			placements: self
				.placements
				.iter()
				.map(|p| AssetPlacement {
					key: p.key.clone(),
					path: p.path.clone(),
					transform: mat.mul(&p.transform),
					poses: p.poses.clone(),
					ik_targets: p.ik_targets.clone(),
				})
				.collect(),
		}
	}

	pub fn combine<'t>(surfaces: impl IntoIterator<Item = &'t Surface>) -> Self {
		let mut grouped: Vec<SubMesh> = Vec::new();
		let mut skins: Vec<SkinDef> = Vec::new();
		let mut placements: Vec<AssetPlacement> = Vec::new();

		for s in surfaces.into_iter() {
			placements.extend(s.placements.iter().cloned());
			let skin_offset = skins.len();
			let surface_has_skins = if !s.skins.is_empty() {
				skins.extend(s.skins.iter().cloned());
				true
			} else if !s.joints.is_empty() {
				skins.push(SkinDef {
					name: None,
					joints: s.joints.clone(),
					poses: Vec::new(),
					bind_transform: Mat4::identity(),
				});
				true
			} else {
				false
			};
			for sm in &s.submeshes {
				if sm.positions.is_empty() && sm.indices.is_empty() {
					continue;
				}
				let sm_skin_index = match sm.skin_index {
					Some(idx) if surface_has_skins => Some(skin_offset + idx),
					None if surface_has_skins && !sm.joints.is_empty() => Some(skin_offset),
					_ => None,
				};
				fn opt_f32_bits(v: Option<f32>) -> Option<u32> {
					v.map(f32::to_bits)
				}
				fn opt_rgb_bits(v: Option<[f32; 3]>) -> Option<[u32; 3]> {
					v.map(|c| [c[0].to_bits(), c[1].to_bits(), c[2].to_bits()])
				}
				fn alpha_mode_key(m: Option<AlphaMode>) -> u8 {
					match m {
						None => 0u8,
						Some(AlphaMode::Opaque) => 1u8,
						Some(AlphaMode::Mask) => 2u8,
						Some(AlphaMode::Blend) => 3u8,
					}
				}
				fn mat_key(mat: &PbrMaterial) -> (
					Option<&str>,
					u32,
					u32,
					u8,
					Option<u32>,
					Option<[u32; 3]>,
					Option<u32>,
					Option<u32>,
					Option<u32>,
					Option<u32>,
					Option<u32>,
					(
						Option<[u32; 3]>,
						Option<u32>,
						Option<u32>,
						Option<u32>,
						Option<u32>,
						Option<u32>,
						Option<[u32; 3]>,
						Option<u32>,
						Option<u32>,
						Option<u32>,
						bool,
						Vec<(&str, Option<u32>, Option<&str>)>,
					),
				) {
					(
						mat.name.as_deref(),
						mat.roughness.to_bits(),
						mat.metallic.to_bits(),
						alpha_mode_key(mat.alpha_mode),
						opt_f32_bits(mat.alpha_cutoff),
						opt_rgb_bits(mat.sheen_color),
						opt_f32_bits(mat.sheen_roughness),
						opt_f32_bits(mat.anisotropy_strength),
						opt_f32_bits(mat.anisotropy_rotation),
						opt_f32_bits(mat.clearcoat),
						opt_f32_bits(mat.clearcoat_roughness),
						(
							opt_rgb_bits(mat.emissive),
							opt_f32_bits(mat.emissive_strength),
							opt_f32_bits(mat.normal_scale),
							opt_f32_bits(mat.transmission),
							opt_f32_bits(mat.ior),
							opt_f32_bits(mat.thickness),
							opt_rgb_bits(mat.attenuation_color),
							opt_f32_bits(mat.attenuation_distance),
							opt_f32_bits(mat.iridescence),
							opt_f32_bits(mat.iridescence_ior),
							mat.transferred_normals,
							mat.allowed_contacts
								.iter()
								.map(|c| (c.partner.as_str(), opt_f32_bits(c.max_depth), c.reason.as_deref()))
								.collect(),
						),
					)
				}
				let key = mat_key(&sm.material);
				let same_tex = |a: &Option<Rc<TextureData>>, b: &Option<Rc<TextureData>>| match (a, b) {
					(None, None) => true,
					(Some(ra), Some(rb)) => Rc::ptr_eq(ra, rb),
					_ => false,
				};
				if let Some(target) = grouped.iter_mut().find(|g| {
					g.skin_index == sm_skin_index
						&& mat_key(&g.material) == key
						&& same_tex(&g.texture, &sm.texture)
				}) {
					let base_offset = target.positions.len() as u32;
					let tri_offset = target.indices.len();
					if !target.biome_weights.is_empty() || !sm.biome_weights.is_empty() {
						if target.biome_weights.is_empty() {
							target.biome_weights.resize(target.positions.len(), 0.0);
						}
						if sm.biome_weights.is_empty() {
							target.biome_weights.resize(target.positions.len() + sm.positions.len(), 0.0);
						} else {
							target.biome_weights.extend_from_slice(&sm.biome_weights);
						}
					}
					if !target.normals.is_empty() || !sm.normals.is_empty() {
						if target.normals.is_empty() {
							target.normals = Self::compute_smooth_normals(&target.positions, &target.indices);
						}
						if sm.normals.is_empty() {
							target.normals.extend(Self::compute_smooth_normals(&sm.positions, &sm.indices));
						} else {
							target.normals.extend_from_slice(&sm.normals);
						}
					}
					if !target.tangents.is_empty() || !sm.tangents.is_empty() {
						if target.tangents.is_empty() {
							target.tangents.resize(target.positions.len(), [1.0, 0.0, 0.0, 1.0]);
						}
						if sm.tangents.is_empty() {
							target.tangents.resize(target.positions.len() + sm.positions.len(), [1.0, 0.0, 0.0, 1.0]);
						} else {
							target.tangents.extend_from_slice(&sm.tangents);
						}
					}
					if !target.joints.is_empty() || !sm.joints.is_empty() {
						if target.joints.is_empty() {
							target.joints.resize(target.positions.len(), [0, 0, 0, 0]);
							target.weights.resize(target.positions.len(), [1.0, 0.0, 0.0, 0.0]);
						}
						if sm.joints.is_empty() {
							target.joints.resize(target.positions.len() + sm.positions.len(), [0, 0, 0, 0]);
							target.weights.resize(target.positions.len() + sm.positions.len(), [1.0, 0.0, 0.0, 0.0]);
						} else {
							target.joints.extend_from_slice(&sm.joints);
							target.weights.extend_from_slice(&sm.weights);
						}
					}
					target.positions.extend_from_slice(&sm.positions);
					target.colors.extend_from_slice(&sm.colors);
					target.uvs.extend_from_slice(&sm.uvs);
					for tri in &sm.indices {
						target.indices.push([tri[0] + base_offset, tri[1] + base_offset, tri[2] + base_offset]);
					}
					for zr in &sm.zones {
						let shifted: Vec<[usize; 2]> = zr
							.ranges
							.iter()
							.map(|&[s, e]| [s + tri_offset, e + tri_offset])
							.collect();
						if let Some(existing) = target.zones.iter_mut().find(|z| z.name == zr.name) {
							existing.ranges.extend(shifted);
						} else {
							target.zones.push(ZoneRange {
								name: zr.name.clone(),
								ranges: shifted,
							});
						}
					}
				} else {
					let mut cloned = sm.clone();
					cloned.skin_index = sm_skin_index;
					grouped.push(cloned);
				}
			}
		}

		let joints = skins.first().map(|s| s.joints.clone()).unwrap_or_default();
		Self { submeshes: grouped, joints, skins, placements }
	}

}
