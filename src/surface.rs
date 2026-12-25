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
	/// Yaw (Y), pitch (X), roll (Z) in degrees, matching `glbviewer --pose`.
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
/// in scene-resolver mode (consumed by `glbviewer` without running geometry generation).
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

	/// Attaches `texture` to every submesh using `mode: "merge"` and no channel filter.
	pub fn with_texture(&self, texture: Rc<TextureData>) -> Self {
		self.with_texture_options(texture, TextureMergeMode::Merge, &[])
	}

	/// Attaches `texture` to every submesh with explicit merge policy and optional channel filter.
	/// Valid channel names: `"color"`, `"alpha"`, `"normal"`, `"metallic_roughness"`, `"biome_mask"`, `"occlusion"`.
	pub fn with_texture_options(
		&self,
		texture: Rc<TextureData>,
		mode: TextureMergeMode,
		channels: &[String],
	) -> Self {
		let allow = |name: &str| channels.is_empty() || channels.iter().any(|c| c == name);
		let pick_channel = |name: &str,
		                    existing: &Option<Vec<u8>>,
		                    incoming: &Option<Vec<u8>>,
		                    overwritten: &mut Vec<&'static str>,
		                    static_name: &'static str|
		 -> Option<Vec<u8>> {
			if !allow(name) {
				return existing.clone();
			}
			match mode {
				TextureMergeMode::Replace => incoming.clone(),
				TextureMergeMode::Keep => existing.clone().or_else(|| incoming.clone()),
				TextureMergeMode::Merge => {
					if incoming.is_some() && existing.is_some() {
						overwritten.push(static_name);
					}
					incoming.clone().or_else(|| existing.clone())
				},
			}
		};
		Self {
			submeshes: self
				.submeshes
				.iter()
				.map(|sm| {
					let merged_texture = match &sm.texture {
						Some(existing)
							if mode != TextureMergeMode::Replace
								&& existing.width == texture.width
								&& existing.height == texture.height =>
						{
							let mut overwritten = Vec::new();
							let rgb = pick_channel("color", &existing.rgb, &texture.rgb, &mut overwritten, "color");
							let alpha = pick_channel("alpha", &existing.alpha, &texture.alpha, &mut overwritten, "alpha");
							let normal_rgb = pick_channel(
								"normal",
								&existing.normal_rgb,
								&texture.normal_rgb,
								&mut overwritten,
								"normal",
							);
							let metallic_roughness_rgb = pick_channel(
								"metallic_roughness",
								&existing.metallic_roughness_rgb,
								&texture.metallic_roughness_rgb,
								&mut overwritten,
								"metallic_roughness",
							);
							let biome_mask = pick_channel(
								"biome_mask",
								&existing.biome_mask,
								&texture.biome_mask,
								&mut overwritten,
								"biome_mask",
							);
							let occlusion = pick_channel(
								"occlusion",
								&existing.occlusion,
								&texture.occlusion,
								&mut overwritten,
								"occlusion",
							);
							let emissive_rgb = pick_channel(
								"emissive",
								&existing.emissive_rgb,
								&texture.emissive_rgb,
								&mut overwritten,
								"emissive",
							);
							if !overwritten.is_empty() {
								let label = sm
									.material
									.name
									.as_deref()
									.filter(|n| !n.is_empty())
									.unwrap_or("unnamed");
								eprintln!(
									"warning: with_texture overwrote existing channel(s) [{}] on material '{}'; pass mode: \"keep\" | \"replace\" or channels: [...] to make this explicit",
									overwritten.join(", "),
									label
								);
							}
							Rc::new(TextureData {
								width: texture.width,
								height: texture.height,
								rgb,
								alpha,
								normal_rgb,
								metallic_roughness_rgb,
								biome_mask,
								occlusion,
								emissive_rgb,
							})
						},
						Some(existing) if mode == TextureMergeMode::Merge && channels.is_empty() => {
							let label = sm
								.material
								.name
								.as_deref()
								.filter(|n| !n.is_empty())
								.unwrap_or("unnamed");
							eprintln!(
								"warning: with_texture replaced {}x{} texture with {}x{} texture on material '{}' (dimensions differ)",
								existing.width,
								existing.height,
								texture.width,
								texture.height,
								label
							);
							Rc::clone(&texture)
						},
						_ if !channels.is_empty() => Rc::new(TextureData {
							width: texture.width,
							height: texture.height,
							rgb: if allow("color") { texture.rgb.clone() } else { None },
							alpha: if allow("alpha") { texture.alpha.clone() } else { None },
							normal_rgb: if allow("normal") { texture.normal_rgb.clone() } else { None },
							metallic_roughness_rgb: if allow("metallic_roughness") {
								texture.metallic_roughness_rgb.clone()
							} else {
								None
							},
							biome_mask: if allow("biome_mask") { texture.biome_mask.clone() } else { None },
							occlusion: if allow("occlusion") { texture.occlusion.clone() } else { None },
							emissive_rgb: if allow("emissive") { texture.emissive_rgb.clone() } else { None },
						}),
						_ => Rc::clone(&texture),
					};
					SubMesh {
						positions: sm.positions.clone(),
						normals: sm.normals.clone(),
						tangents: sm.tangents.clone(),
						colors: sm.colors.clone(),
						uvs: sm.uvs.clone(),
						biome_weights: sm.biome_weights.clone(),
						joints: sm.joints.clone(),
						weights: sm.weights.clone(),
						skin_index: sm.skin_index,
						indices: sm.indices.clone(),
						material: sm.material.clone(),
						texture: Some(merged_texture),
						sdf_info: sm.sdf_info,
						instance_transforms: sm.instance_transforms.clone(),
						instance_colors: sm.instance_colors.clone(),
						instance_normals: sm.instance_normals.clone(),
						instance_joints: sm.instance_joints.clone(),
						instance_weights: sm.instance_weights.clone(),
						zones: sm.zones.clone(),
					}
				})
				.collect(),
			joints: self.joints.clone(),
			skins: self.skins.clone(),
			placements: self.placements.clone(),
		}
	}

	/// Inserts exact polygonal seam edges along the zero-crossing `field(position) == threshold`
	/// by splitting every triangle that straddles the contour (1 triangle on the lone side, 2 on the
	/// opposite side) while linearly interpolating all vertex attributes across cut edges.
	pub fn cut_by_field(
		&self,
		threshold: f32,
		mut field: impl FnMut([f32; 3]) -> std::result::Result<f32, String>,
	) -> std::result::Result<Self, String> {
		let eps = 1e-6f32;
		let mut out_submeshes = Vec::with_capacity(self.submeshes.len());
		for sm in &self.submeshes {
			let n_verts = sm.positions.len();
			let has_normals = sm.normals.len() == n_verts;
			let has_tangents = sm.tangents.len() == n_verts;
			let has_colors = sm.colors.len() == n_verts;
			let has_uvs = sm.uvs.len() == n_verts;
			let has_biomes = sm.biome_weights.len() == n_verts;
			let has_joints = sm.joints.len() == n_verts;
			let has_weights = sm.weights.len() == n_verts;

			let mut vals = Vec::with_capacity(n_verts);
			for &p in &sm.positions {
				vals.push(field(p)? - threshold);
			}

			let mut positions = sm.positions.clone();
			let mut normals = sm.normals.clone();
			let mut tangents = sm.tangents.clone();
			let mut colors = sm.colors.clone();
			let mut uvs = sm.uvs.clone();
			let mut biome_weights = sm.biome_weights.clone();
			let mut joints = sm.joints.clone();
			let mut weights = sm.weights.clone();
			let mut edge_cache: std::collections::HashMap<(u32, u32), u32> =
				std::collections::HashMap::new();

			let mut interp_edge = |a: u32, b: u32| -> u32 {
				let key = if a < b { (a, b) } else { (b, a) };
				if let Some(&idx) = edge_cache.get(&key) {
					return idx;
				}
				let (ia, ib) = (a as usize, b as usize);
				let va = vals[ia];
				let vb = vals[ib];
				let denom = vb - va;
				let t = if denom.abs() > 1e-12 {
					(-va / denom).clamp(0.0, 1.0)
				} else {
					0.5
				};
				if t <= 1e-3 {
					return a;
				}
				if t >= 1.0 - 1e-3 {
					return b;
				}
				let lerp3 = |u: [f32; 3], v: [f32; 3]| {
					[
						u[0] + (v[0] - u[0]) * t,
						u[1] + (v[1] - u[1]) * t,
						u[2] + (v[2] - u[2]) * t,
					]
				};
				let idx = positions.len() as u32;
				positions.push(lerp3(positions[ia], positions[ib]));
				if has_normals {
					let n = lerp3(normals[ia], normals[ib]);
					let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
					normals.push(if len > 1e-8 {
						[n[0] / len, n[1] / len, n[2] / len]
					} else {
						normals[ia]
					});
				}
				if has_tangents {
					let tg = lerp3(
						[tangents[ia][0], tangents[ia][1], tangents[ia][2]],
						[tangents[ib][0], tangents[ib][1], tangents[ib][2]],
					);
					let len = (tg[0] * tg[0] + tg[1] * tg[1] + tg[2] * tg[2]).sqrt();
					let handed = tangents[ia][3];
					tangents.push(if len > 1e-8 {
						[tg[0] / len, tg[1] / len, tg[2] / len, handed]
					} else {
						tangents[ia]
					});
				}
				if has_colors {
					colors.push(lerp3(colors[ia], colors[ib]));
				}
				if has_uvs {
					uvs.push([
						uvs[ia][0] + (uvs[ib][0] - uvs[ia][0]) * t,
						uvs[ia][1] + (uvs[ib][1] - uvs[ia][1]) * t,
					]);
				}
				if has_biomes {
					biome_weights.push(biome_weights[ia] + (biome_weights[ib] - biome_weights[ia]) * t);
				}
				if has_joints {
					joints.push(if t < 0.5 { joints[ia] } else { joints[ib] });
				}
				if has_weights {
					weights.push([
						weights[ia][0] + (weights[ib][0] - weights[ia][0]) * t,
						weights[ia][1] + (weights[ib][1] - weights[ia][1]) * t,
						weights[ia][2] + (weights[ib][2] - weights[ia][2]) * t,
						weights[ia][3] + (weights[ib][3] - weights[ia][3]) * t,
					]);
				}
				edge_cache.insert(key, idx);
				idx
			};

			let mut indices = Vec::with_capacity(sm.indices.len());
			for &tri in &sm.indices {
				let s = [
					if vals[tri[0] as usize] >= eps {
						1i8
					} else if vals[tri[0] as usize] <= -eps {
						-1i8
					} else {
						0i8
					},
					if vals[tri[1] as usize] >= eps {
						1i8
					} else if vals[tri[1] as usize] <= -eps {
						-1i8
					} else {
						0i8
					},
					if vals[tri[2] as usize] >= eps {
						1i8
					} else if vals[tri[2] as usize] <= -eps {
						-1i8
					} else {
						0i8
					},
				];
				let pos_count = s.iter().filter(|&&v| v > 0).count();
				let neg_count = s.iter().filter(|&&v| v < 0).count();
				if pos_count == 0 || neg_count == 0 {
					indices.push(tri);
					continue;
				}
				let mut push_tri = |t0: u32, t1: u32, t2: u32| {
					if t0 != t1 && t1 != t2 && t2 != t0 {
						indices.push([t0, t1, t2]);
					}
				};
				if pos_count == 1 && neg_count == 1 {
					let zero_k = (0..3).find(|&k| s[k] == 0).unwrap();
					let i0 = tri[zero_k];
					let i1 = tri[(zero_k + 1) % 3];
					let i2 = tri[(zero_k + 2) % 3];
					let m = interp_edge(i1, i2);
					push_tri(i0, i1, m);
					push_tri(i0, m, i2);
					continue;
				}
				let lone_sign = if pos_count == 1 { 1i8 } else { -1i8 };
				let lone_k = (0..3).find(|&k| s[k] == lone_sign).unwrap();
				let i0 = tri[lone_k];
				let i1 = tri[(lone_k + 1) % 3];
				let i2 = tri[(lone_k + 2) % 3];
				let m01 = interp_edge(i0, i1);
				let m02 = interp_edge(i0, i2);
				push_tri(i0, m01, m02);
				push_tri(m01, i1, i2);
				push_tri(m01, i2, m02);
			}

			out_submeshes.push(SubMesh {
				positions,
				normals,
				tangents,
				colors,
				uvs,
				biome_weights,
				joints,
				weights,
				skin_index: sm.skin_index,
				indices,
				material: sm.material.clone(),
				texture: sm.texture.clone(),
				sdf_info: sm.sdf_info,
				instance_transforms: sm.instance_transforms.clone(),
				instance_colors: sm.instance_colors.clone(),
				instance_normals: sm.instance_normals.clone(),
				instance_joints: sm.instance_joints.clone(),
				instance_weights: sm.instance_weights.clone(),
				zones: sm.zones.clone(),
			});
		}
		Ok(Self {
			submeshes: out_submeshes,
			joints: self.joints.clone(),
			skins: self.skins.clone(),
			placements: self.placements.clone(),
		})
	}

	/// Inserts exact polygonal seam edges along the boundaries between arbitrary regions
	/// returned by `region(position[, normal[, uv]])`. Every edge whose endpoints fall in
	/// different regions is binary-searched for `iterations` steps to locate the transition
	/// point, and every straddling triangle is split while linearly interpolating all vertex
	/// attributes. Triangles straddling 3 distinct regions (triple junctions) split through
	/// their centroid so polygon corners stay sharp.
	pub fn cut_by_region(
		&self,
		iterations: usize,
		mut region: impl FnMut([f32; 3], [f32; 3], [f32; 2]) -> std::result::Result<String, String>,
	) -> std::result::Result<Self, String> {
		let depth = iterations.clamp(1, 16);
		let mut out_submeshes = Vec::with_capacity(self.submeshes.len());
		for sm in &self.submeshes {
			let n_verts = sm.positions.len();
			let computed_normals;
			let source_normals: &[[f32; 3]] = if sm.normals.len() == n_verts {
				&sm.normals
			} else if !sm.indices.is_empty() {
				computed_normals = Self::compute_smooth_normals(&sm.positions, &sm.indices);
				&computed_normals
			} else {
				&[]
			};
			let has_normals = source_normals.len() == n_verts;
			let has_tangents = sm.tangents.len() == n_verts;
			let has_colors = sm.colors.len() == n_verts;
			let has_uvs = sm.uvs.len() == n_verts;
			let has_biomes = sm.biome_weights.len() == n_verts;
			let has_joints = sm.joints.len() == n_verts;
			let has_weights = sm.weights.len() == n_verts;

			let mut labels = Vec::with_capacity(n_verts);
			for i in 0..n_verts {
				let p = sm.positions[i];
				let n = if has_normals { source_normals[i] } else { [0.0, 1.0, 0.0] };
				let uv = if has_uvs { sm.uvs[i] } else { [0.0, 0.0] };
				labels.push(region(p, n, uv)?);
			}

			let mut positions = sm.positions.clone();
			let mut normals = if has_normals && sm.normals.len() != n_verts {
				source_normals.to_vec()
			} else {
				sm.normals.clone()
			};
			let mut tangents = sm.tangents.clone();
			let mut colors = sm.colors.clone();
			let mut uvs = sm.uvs.clone();
			let mut biome_weights = sm.biome_weights.clone();
			let mut joints = sm.joints.clone();
			let mut weights = sm.weights.clone();
			let mut edge_cache: std::collections::HashMap<(u32, u32), u32> =
				std::collections::HashMap::new();

			let mut interp_edge = |a: u32, b: u32| -> std::result::Result<u32, String> {
				let (u, v) = if a < b { (a, b) } else { (b, a) };
				if let Some(&idx) = edge_cache.get(&(u, v)) {
					return Ok(idx);
				}
				let (ia, ib) = (u as usize, v as usize);
				let pa = positions[ia];
				let pb = positions[ib];
				let na = if has_normals { normals[ia] } else { [0.0, 1.0, 0.0] };
				let nb = if has_normals { normals[ib] } else { [0.0, 1.0, 0.0] };
				let uva = if has_uvs { uvs[ia] } else { [0.0, 0.0] };
				let uvb = if has_uvs { uvs[ib] } else { [0.0, 0.0] };
				let label_a = &labels[ia];
				let mut lo = 0.0f32;
				let mut hi = 1.0f32;
				for _ in 0..depth {
					let mid = 0.5 * (lo + hi);
					let pm = [
						pa[0] + (pb[0] - pa[0]) * mid,
						pa[1] + (pb[1] - pa[1]) * mid,
						pa[2] + (pb[2] - pa[2]) * mid,
					];
					let nm_raw = [
						na[0] + (nb[0] - na[0]) * mid,
						na[1] + (nb[1] - na[1]) * mid,
						na[2] + (nb[2] - na[2]) * mid,
					];
					let nm_len = (nm_raw[0] * nm_raw[0] + nm_raw[1] * nm_raw[1] + nm_raw[2] * nm_raw[2]).sqrt();
					let nm = if nm_len > 1e-8 {
						[nm_raw[0] / nm_len, nm_raw[1] / nm_len, nm_raw[2] / nm_len]
					} else {
						na
					};
					let uvm = [
						uva[0] + (uvb[0] - uva[0]) * mid,
						uva[1] + (uvb[1] - uva[1]) * mid,
					];
					let lm = region(pm, nm, uvm)?;
					if &lm == label_a {
						lo = mid;
					} else {
						hi = mid;
					}
				}
				let t = (0.5 * (lo + hi)).clamp(0.0, 1.0);
				let lerp3 = |x: [f32; 3], y: [f32; 3]| {
					[
						x[0] + (y[0] - x[0]) * t,
						x[1] + (y[1] - x[1]) * t,
						x[2] + (y[2] - x[2]) * t,
					]
				};
				let idx = positions.len() as u32;
				positions.push(lerp3(pa, pb));
				if has_normals {
					let n = lerp3(normals[ia], normals[ib]);
					let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
					normals.push(if len > 1e-8 {
						[n[0] / len, n[1] / len, n[2] / len]
					} else {
						normals[ia]
					});
				}
				if has_tangents {
					let tg = lerp3(
						[tangents[ia][0], tangents[ia][1], tangents[ia][2]],
						[tangents[ib][0], tangents[ib][1], tangents[ib][2]],
					);
					let len = (tg[0] * tg[0] + tg[1] * tg[1] + tg[2] * tg[2]).sqrt();
					let handed = tangents[ia][3];
					tangents.push(if len > 1e-8 {
						[tg[0] / len, tg[1] / len, tg[2] / len, handed]
					} else {
						tangents[ia]
					});
				}
				if has_colors {
					colors.push(lerp3(colors[ia], colors[ib]));
				}
				if has_uvs {
					uvs.push([
						uvs[ia][0] + (uvs[ib][0] - uvs[ia][0]) * t,
						uvs[ia][1] + (uvs[ib][1] - uvs[ia][1]) * t,
					]);
				}
				if has_biomes {
					biome_weights.push(biome_weights[ia] + (biome_weights[ib] - biome_weights[ia]) * t);
				}
				if has_joints {
					joints.push(if t < 0.5 { joints[ia] } else { joints[ib] });
				}
				if has_weights {
					weights.push([
						weights[ia][0] + (weights[ib][0] - weights[ia][0]) * t,
						weights[ia][1] + (weights[ib][1] - weights[ia][1]) * t,
						weights[ia][2] + (weights[ib][2] - weights[ia][2]) * t,
						weights[ia][3] + (weights[ib][3] - weights[ia][3]) * t,
					]);
				}
				edge_cache.insert((u, v), idx);
				Ok(idx)
			};

			let mut indices = Vec::with_capacity(sm.indices.len());
			let mut triple_junction_tris: Vec<([u32; 3], [u32; 3])> = Vec::new();
			for &tri in &sm.indices {
				let l0 = &labels[tri[0] as usize];
				let l1 = &labels[tri[1] as usize];
				let l2 = &labels[tri[2] as usize];
				let eq01 = l0 == l1;
				let eq12 = l1 == l2;
				let eq20 = l2 == l0;
				if eq01 && eq12 {
					indices.push(tri);
				} else if eq01 {
					// Lone vertex is tri[2]
					let i0 = tri[2];
					let i1 = tri[0];
					let i2 = tri[1];
					let m01 = interp_edge(i0, i1)?;
					let m02 = interp_edge(i0, i2)?;
					indices.push([i0, m01, m02]);
					indices.push([m01, i1, i2]);
					indices.push([m01, i2, m02]);
				} else if eq12 {
					// Lone vertex is tri[0]
					let i0 = tri[0];
					let i1 = tri[1];
					let i2 = tri[2];
					let m01 = interp_edge(i0, i1)?;
					let m02 = interp_edge(i0, i2)?;
					indices.push([i0, m01, m02]);
					indices.push([m01, i1, i2]);
					indices.push([m01, i2, m02]);
				} else if eq20 {
					// Lone vertex is tri[1]
					let i0 = tri[1];
					let i1 = tri[2];
					let i2 = tri[0];
					let m01 = interp_edge(i0, i1)?;
					let m02 = interp_edge(i0, i2)?;
					indices.push([i0, m01, m02]);
					indices.push([m01, i1, i2]);
					indices.push([m01, i2, m02]);
				} else {
					let m01 = interp_edge(tri[0], tri[1])?;
					let m12 = interp_edge(tri[1], tri[2])?;
					let m20 = interp_edge(tri[2], tri[0])?;
					triple_junction_tris.push((tri, [m01, m12, m20]));
				}
			}
			drop(interp_edge);
			for (tri, [m01, m12, m20]) in triple_junction_tris {
				let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
				let avg3 = |a: [f32; 3], b: [f32; 3], c: [f32; 3]| {
					[
						(a[0] + b[0] + c[0]) / 3.0,
						(a[1] + b[1] + c[1]) / 3.0,
						(a[2] + b[2] + c[2]) / 3.0,
					]
				};
				let center = positions.len() as u32;
				positions.push(avg3(positions[i0], positions[i1], positions[i2]));
				if has_normals {
					let n = avg3(normals[i0], normals[i1], normals[i2]);
					let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
					normals.push(if len > 1e-8 {
						[n[0] / len, n[1] / len, n[2] / len]
					} else {
						normals[i0]
					});
				}
				if has_tangents {
					let tg = avg3(
						[tangents[i0][0], tangents[i0][1], tangents[i0][2]],
						[tangents[i1][0], tangents[i1][1], tangents[i1][2]],
						[tangents[i2][0], tangents[i2][1], tangents[i2][2]],
					);
					let len = (tg[0] * tg[0] + tg[1] * tg[1] + tg[2] * tg[2]).sqrt();
					let handed = tangents[i0][3];
					tangents.push(if len > 1e-8 {
						[tg[0] / len, tg[1] / len, tg[2] / len, handed]
					} else {
						tangents[i0]
					});
				}
				if has_colors {
					colors.push(avg3(colors[i0], colors[i1], colors[i2]));
				}
				if has_uvs {
					uvs.push([
						(uvs[i0][0] + uvs[i1][0] + uvs[i2][0]) / 3.0,
						(uvs[i0][1] + uvs[i1][1] + uvs[i2][1]) / 3.0,
					]);
				}
				if has_biomes {
					biome_weights.push((biome_weights[i0] + biome_weights[i1] + biome_weights[i2]) / 3.0);
				}
				if has_joints {
					joints.push(joints[i0]);
				}
				if has_weights {
					weights.push([
						(weights[i0][0] + weights[i1][0] + weights[i2][0]) / 3.0,
						(weights[i0][1] + weights[i1][1] + weights[i2][1]) / 3.0,
						(weights[i0][2] + weights[i1][2] + weights[i2][2]) / 3.0,
						(weights[i0][3] + weights[i1][3] + weights[i2][3]) / 3.0,
					]);
				}
				indices.push([tri[0], m01, center]);
				indices.push([m01, tri[1], center]);
				indices.push([tri[1], m12, center]);
				indices.push([m12, tri[2], center]);
				indices.push([tri[2], m20, center]);
				indices.push([m20, tri[0], center]);
			}

			out_submeshes.push(SubMesh {
				positions,
				normals,
				tangents,
				colors,
				uvs,
				biome_weights,
				joints,
				weights,
				skin_index: sm.skin_index,
				indices,
				material: sm.material.clone(),
				texture: sm.texture.clone(),
				sdf_info: sm.sdf_info,
				instance_transforms: sm.instance_transforms.clone(),
				instance_colors: sm.instance_colors.clone(),
				instance_normals: sm.instance_normals.clone(),
				instance_joints: sm.instance_joints.clone(),
				instance_weights: sm.instance_weights.clone(),
				zones: sm.zones.clone(),
			});
		}
		Ok(Self {
			submeshes: out_submeshes,
			joints: self.joints.clone(),
			skins: self.skins.clone(),
			placements: self.placements.clone(),
		})
	}

	/// Computes aggregate geometric statistics across all submeshes (area-weighted centroid,
	/// area-weighted unit normal, bounding box, total surface area, vertex & triangle counts).
	pub fn surface_stats(&self) -> ([f32; 3], [f32; 3], [f32; 3], [f32; 3], f32, usize, usize) {
		let (min, max) = self.bounds();
		let mut area_sum = 0.0f64;
		let mut centroid_acc = [0.0f64; 3];
		let mut normal_acc = [0.0f64; 3];
		let mut vert_count = 0usize;
		let mut tri_count = 0usize;
		for sm in &self.submeshes {
			vert_count += sm.positions.len();
			tri_count += sm.indices.len();
			for tri in &sm.indices {
				let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
				if i0 >= sm.positions.len() || i1 >= sm.positions.len() || i2 >= sm.positions.len() {
					continue;
				}
				let p0 = sm.positions[i0];
				let p1 = sm.positions[i1];
				let p2 = sm.positions[i2];
				let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
				let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
				let cx = (e1[1] * e2[2] - e1[2] * e2[1]) as f64;
				let cy = (e1[2] * e2[0] - e1[0] * e2[2]) as f64;
				let cz = (e1[0] * e2[1] - e1[1] * e2[0]) as f64;
				let doubled_area = (cx * cx + cy * cy + cz * cz).sqrt();
				if doubled_area > 1e-12 {
					let area = 0.5 * doubled_area;
					area_sum += area;
					centroid_acc[0] += ((p0[0] + p1[0] + p2[0]) as f64 / 3.0) * area;
					centroid_acc[1] += ((p0[1] + p1[1] + p2[1]) as f64 / 3.0) * area;
					centroid_acc[2] += ((p0[2] + p1[2] + p2[2]) as f64 / 3.0) * area;
					normal_acc[0] += cx * 0.5;
					normal_acc[1] += cy * 0.5;
					normal_acc[2] += cz * 0.5;
				}
			}
		}
		let center = if area_sum > 1e-12 {
			[
				(centroid_acc[0] / area_sum) as f32,
				(centroid_acc[1] / area_sum) as f32,
				(centroid_acc[2] / area_sum) as f32,
			]
		} else {
			[
				0.5 * (min[0] + max[0]),
				0.5 * (min[1] + max[1]),
				0.5 * (min[2] + max[2]),
			]
		};
		let nlen = (normal_acc[0] * normal_acc[0]
			+ normal_acc[1] * normal_acc[1]
			+ normal_acc[2] * normal_acc[2])
			.sqrt();
		let normal = if nlen > 1e-12 {
			[
				(normal_acc[0] / nlen) as f32,
				(normal_acc[1] / nlen) as f32,
				(normal_acc[2] / nlen) as f32,
			]
		} else {
			[0.0, 1.0, 0.0]
		};
		(center, normal, min, max, area_sum as f32, vert_count, tri_count)
	}

	/// Collapses all submeshes into a single submesh (one GLB draw call/material)
	/// while preserving split vertices, seam normals, attributes, and per-triangle zones.
	pub fn merge_submeshes(&self, name: Option<String>) -> Self {
		let Some(first) = self.submeshes.first() else {
			return self.clone();
		};
		if self.submeshes.len() == 1 {
			let mut out = self.clone();
			if let Some(n) = name.filter(|s| !s.is_empty()) {
				out.submeshes[0].material.name = Some(n);
			}
			return out;
		}
		let any_normals = self.submeshes.iter().any(|s| s.normals.len() == s.positions.len() && !s.positions.is_empty());
		let any_tangents = self.submeshes.iter().any(|s| s.tangents.len() == s.positions.len() && !s.positions.is_empty());
		let any_colors = self.submeshes.iter().any(|s| s.colors.len() == s.positions.len() && !s.positions.is_empty());
		let any_uvs = self.submeshes.iter().any(|s| s.uvs.len() == s.positions.len() && !s.positions.is_empty());
		let any_biomes = self.submeshes.iter().any(|s| s.biome_weights.len() == s.positions.len() && !s.positions.is_empty());
		let any_joints = self.submeshes.iter().any(|s| s.joints.len() == s.positions.len() && !s.positions.is_empty());
		let any_weights = self.submeshes.iter().any(|s| s.weights.len() == s.positions.len() && !s.positions.is_empty());

		let mut positions = Vec::new();
		let mut normals = Vec::new();
		let mut tangents = Vec::new();
		let mut colors = Vec::new();
		let mut uvs = Vec::new();
		let mut biome_weights = Vec::new();
		let mut joints = Vec::new();
		let mut weights = Vec::new();
		let mut indices = Vec::new();
		let mut zone_map: std::collections::BTreeMap<String, Vec<[usize; 2]>> =
			std::collections::BTreeMap::new();

		for sm in &self.submeshes {
			let v_off = positions.len() as u32;
			let t_off = indices.len();
			let n = sm.positions.len();
			positions.extend_from_slice(&sm.positions);
			if any_normals {
				if sm.normals.len() == n {
					normals.extend_from_slice(&sm.normals);
				} else if !sm.indices.is_empty() {
					normals.extend(Self::compute_smooth_normals(&sm.positions, &sm.indices));
				} else {
					normals.resize(normals.len() + n, [0.0, 1.0, 0.0]);
				}
			}
			if any_tangents {
				if sm.tangents.len() == n {
					tangents.extend_from_slice(&sm.tangents);
				} else {
					tangents.resize(tangents.len() + n, [1.0, 0.0, 0.0, 1.0]);
				}
			}
			if any_colors {
				if sm.colors.len() == n {
					colors.extend_from_slice(&sm.colors);
				} else {
					colors.resize(colors.len() + n, [1.0, 1.0, 1.0]);
				}
			}
			if any_uvs {
				if sm.uvs.len() == n {
					uvs.extend_from_slice(&sm.uvs);
				} else {
					uvs.resize(uvs.len() + n, [0.0, 0.0]);
				}
			}
			if any_biomes {
				if sm.biome_weights.len() == n {
					biome_weights.extend_from_slice(&sm.biome_weights);
				} else {
					biome_weights.resize(biome_weights.len() + n, 0.0);
				}
			}
			if any_joints {
				if sm.joints.len() == n {
					joints.extend_from_slice(&sm.joints);
				} else {
					joints.resize(joints.len() + n, [0, 0, 0, 0]);
				}
			}
			if any_weights {
				if sm.weights.len() == n {
					weights.extend_from_slice(&sm.weights);
				} else {
					weights.resize(weights.len() + n, [0.0, 0.0, 0.0, 0.0]);
				}
			}
			for tri in &sm.indices {
				indices.push([tri[0] + v_off, tri[1] + v_off, tri[2] + v_off]);
			}
			if !sm.zones.is_empty() {
				for z in &sm.zones {
					let entry = zone_map.entry(z.name.clone()).or_default();
					for r in &z.ranges {
						entry.push([r[0] + t_off, r[1] + t_off]);
					}
				}
			} else if let Some(ref sm_name) = sm.material.name {
				if !sm.indices.is_empty() {
					zone_map
						.entry(sm_name.clone())
						.or_default()
						.push([t_off, t_off + sm.indices.len()]);
				}
			}
		}

		let zones = zone_map
			.into_iter()
			.map(|(zname, ranges)| ZoneRange { name: zname, ranges })
			.collect();
		let mut material = first.material.clone();
		if let Some(n) = name.filter(|s| !s.is_empty()) {
			material.name = Some(n);
		}
		Self {
			submeshes: vec![SubMesh {
				positions,
				normals,
				tangents,
				colors,
				uvs,
				biome_weights,
				joints,
				weights,
				skin_index: first.skin_index,
				indices,
				material,
				texture: first.texture.clone(),
				sdf_info: first.sdf_info,
				instance_transforms: first.instance_transforms.clone(),
				instance_colors: first.instance_colors.clone(),
				instance_normals: first.instance_normals.clone(),
				instance_joints: first.instance_joints.clone(),
				instance_weights: first.instance_weights.clone(),
				zones,
			}],
			joints: self.joints.clone(),
			skins: self.skins.clone(),
			placements: self.placements.clone(),
		}
	}

	/// Offsets open boundary vertices of each submesh inward along the surface tangent plane
	/// by `distance` (negative values push outward). Inward displacements are clamped safely
	/// against adjacent edge lengths so sharp corners stay non-inverted.
	pub fn inset_surface(&self, distance: f32) -> Self {
		let mut out = self.clone();
		if distance.abs() <= 1e-8 {
			return out;
		}
		for sm in &mut out.submeshes {
			let n_verts = sm.positions.len();
			if n_verts == 0 || sm.indices.is_empty() {
				continue;
			}
			let mut edge_counts: std::collections::HashMap<(u32, u32), (usize, u32, u32, [f32; 3])> =
				std::collections::HashMap::new();
			let mut min_edge = vec![f32::INFINITY; n_verts];

			for tri in &sm.indices {
				let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
				if i0 >= n_verts || i1 >= n_verts || i2 >= n_verts {
					continue;
				}
				let p0 = sm.positions[i0];
				let p1 = sm.positions[i1];
				let p2 = sm.positions[i2];
				let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
				let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
				let fnx = e1[1] * e2[2] - e1[2] * e2[1];
				let fny = e1[2] * e2[0] - e1[0] * e2[2];
				let fnz = e1[0] * e2[1] - e1[1] * e2[0];
				let flen = (fnx * fnx + fny * fny + fnz * fnz).sqrt();
				let fnorm = if flen > 1e-10 {
					[fnx / flen, fny / flen, fnz / flen]
				} else {
					[0.0, 1.0, 0.0]
				};
				let pairs = [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])];
				for (a, b) in pairs {
					let pa = sm.positions[a as usize];
					let pb = sm.positions[b as usize];
					let d = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
					let elen = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
					if elen > 1e-8 {
						min_edge[a as usize] = min_edge[a as usize].min(elen);
						min_edge[b as usize] = min_edge[b as usize].min(elen);
					}
					let key = if a < b { (a, b) } else { (b, a) };
					edge_counts
						.entry(key)
						.and_modify(|e| e.0 += 1)
						.or_insert((1, a, b, fnorm));
				}
			}

			let mut push = vec![[0.0f32; 3]; n_verts];
			let mut counts = vec![0usize; n_verts];
			for (_, (count, a, b, fnorm)) in edge_counts {
				if count != 1 {
					continue;
				}
				let pa = sm.positions[a as usize];
				let pb = sm.positions[b as usize];
				let ed = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
				// CCW outward-facing winding: `fnorm x edge_dir` points into the triangle interior.
				let ix = fnorm[1] * ed[2] - fnorm[2] * ed[1];
				let iy = fnorm[2] * ed[0] - fnorm[0] * ed[2];
				let iz = fnorm[0] * ed[1] - fnorm[1] * ed[0];
				let ilen = (ix * ix + iy * iy + iz * iz).sqrt();
				if ilen > 1e-8 {
					let u = [ix / ilen, iy / ilen, iz / ilen];
					for vi in [a as usize, b as usize] {
						push[vi][0] += u[0];
						push[vi][1] += u[1];
						push[vi][2] += u[2];
						counts[vi] += 1;
					}
				}
			}

			for i in 0..n_verts {
				if counts[i] == 0 {
					continue;
				}
				let px = push[i][0];
				let py = push[i][1];
				let pz = push[i][2];
				let plen = (px * px + py * py + pz * pz).sqrt();
				if plen <= 1e-8 {
					continue;
				}
				let max_step = if distance > 0.0 && min_edge[i].is_finite() {
					distance.min(min_edge[i] * 0.45)
				} else {
					distance
				};
				let s = max_step / plen;
				sm.positions[i][0] += px * s;
				sm.positions[i][1] += py * s;
				sm.positions[i][2] += pz * s;
			}
			sm.tangents.clear();
		}
		out.recompute_smooth_normals();
		out
	}

	/// Computes exact Euclidean distance from each vertex in `sm` to the nearest open
	/// boundary or zone-seam edge (`1000.0` when the submesh is closed and unzoned).
	/// Uses a segment BVH so large meshes run in O(V log E) instead of O(V * E).
	pub fn submesh_border_distances(sm: &SubMesh) -> Vec<f32> {
		let n_verts = sm.positions.len();
		if n_verts == 0 || sm.indices.is_empty() {
			return vec![1000.0; n_verts];
		}
		let mut tri_zones = vec![""; sm.indices.len()];
		for zr in &sm.zones {
			for &[start, end] in &zr.ranges {
				let s = start.min(tri_zones.len());
				let e = end.min(tri_zones.len());
				for ti in s..e {
					tri_zones[ti] = zr.name.as_str();
				}
			}
		}
		let mut edge_map: std::collections::HashMap<(u32, u32), (usize, &str)> =
			std::collections::HashMap::new();
		for (ti, tri) in sm.indices.iter().enumerate() {
			let zname = tri_zones[ti];
			for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
				let key = if a < b { (a, b) } else { (b, a) };
				edge_map
					.entry(key)
					.and_modify(|e| {
						if e.1 != zname {
							e.0 = usize::MAX;
						} else if e.0 != usize::MAX {
							e.0 += 1;
						}
					})
					.or_insert((1, zname));
			}
		}
		let mut border_edges: Vec<([f32; 3], [f32; 3])> = edge_map
			.into_iter()
			.filter(|(_, (count, _))| *count == 1 || *count == usize::MAX)
			.map(|((a, b), _)| (sm.positions[a as usize], sm.positions[b as usize]))
			.collect();
		if border_edges.is_empty() {
			return vec![1000.0; n_verts];
		}

		struct EdgeBvhNode {
			min: [f32; 3],
			max: [f32; 3],
			left_or_start: usize,
			right_or_count: usize,
			is_leaf: bool,
		}
		fn build_edge_bvh(
			edges: &mut [([f32; 3], [f32; 3])],
			start: usize,
			end: usize,
			nodes: &mut Vec<EdgeBvhNode>,
		) -> usize {
			let mut min = [f32::INFINITY; 3];
			let mut max = [f32::NEG_INFINITY; 3];
			for &(a, b) in &edges[start..end] {
				for k in 0..3 {
					min[k] = min[k].min(a[k]).min(b[k]);
					max[k] = max[k].max(a[k]).max(b[k]);
				}
			}
			let node_idx = nodes.len();
			let count = end - start;
			if count <= 8 {
				nodes.push(EdgeBvhNode {
					min,
					max,
					left_or_start: start,
					right_or_count: count,
					is_leaf: true,
				});
				return node_idx;
			}
			let extents = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
			let axis = if extents[0] >= extents[1] && extents[0] >= extents[2] {
				0
			} else if extents[1] >= extents[2] {
				1
			} else {
				2
			};
			let mid = start + count / 2;
			edges[start..end].select_nth_unstable_by(mid - start, |ea, eb| {
				let ca = ea.0[axis] + ea.1[axis];
				let cb = eb.0[axis] + eb.1[axis];
				ca.partial_cmp(&cb).unwrap_or(std::cmp::Ordering::Equal)
			});
			nodes.push(EdgeBvhNode {
				min,
				max,
				left_or_start: 0,
				right_or_count: 0,
				is_leaf: false,
			});
			let left = build_edge_bvh(edges, start, mid, nodes);
			let right = build_edge_bvh(edges, mid, end, nodes);
			nodes[node_idx].left_or_start = left;
			nodes[node_idx].right_or_count = right;
			node_idx
		}
		#[inline]
		fn point_aabb_dist_sq(p: [f32; 3], min: [f32; 3], max: [f32; 3]) -> f32 {
			let dx = if p[0] < min[0] {
				min[0] - p[0]
			} else if p[0] > max[0] {
				p[0] - max[0]
			} else {
				0.0
			};
			let dy = if p[1] < min[1] {
				min[1] - p[1]
			} else if p[1] > max[1] {
				p[1] - max[1]
			} else {
				0.0
			};
			let dz = if p[2] < min[2] {
				min[2] - p[2]
			} else if p[2] > max[2] {
				p[2] - max[2]
			} else {
				0.0
			};
			dx * dx + dy * dy + dz * dz
		}
		#[inline]
		fn point_segment_dist_sq(p: [f32; 3], a: [f32; 3], b: [f32; 3]) -> f32 {
			let abx = b[0] - a[0];
			let aby = b[1] - a[1];
			let abz = b[2] - a[2];
			let denom = abx * abx + aby * aby + abz * abz;
			let t = if denom > 1e-12 {
				(((p[0] - a[0]) * abx + (p[1] - a[1]) * aby + (p[2] - a[2]) * abz) / denom)
					.clamp(0.0, 1.0)
			} else {
				0.0
			};
			let dx = p[0] - (a[0] + abx * t);
			let dy = p[1] - (a[1] + aby * t);
			let dz = p[2] - (a[2] + abz * t);
			dx * dx + dy * dy + dz * dz
		}

		let edge_count = border_edges.len();
		let mut bvh_nodes: Vec<EdgeBvhNode> = Vec::with_capacity(edge_count);
		let root = build_edge_bvh(&mut border_edges, 0, edge_count, &mut bvh_nodes);

		let mut stack: Vec<usize> = Vec::with_capacity(64);
		sm.positions
			.iter()
			.map(|&p| {
				let mut best_sq = f32::INFINITY;
				stack.clear();
				stack.push(root);
				while let Some(ni) = stack.pop() {
					let node = &bvh_nodes[ni];
					if point_aabb_dist_sq(p, node.min, node.max) >= best_sq {
						continue;
					}
					if node.is_leaf {
						let end = node.left_or_start + node.right_or_count;
						for &(a, b) in &border_edges[node.left_or_start..end] {
							let d2 = point_segment_dist_sq(p, a, b);
							if d2 < best_sq {
								best_sq = d2;
							}
						}
					} else {
						let l = node.left_or_start;
						let r = node.right_or_count;
						let dl = point_aabb_dist_sq(p, bvh_nodes[l].min, bvh_nodes[l].max);
						let dr = point_aabb_dist_sq(p, bvh_nodes[r].min, bvh_nodes[r].max);
						if dl < dr {
							if dr < best_sq {
								stack.push(r);
							}
							if dl < best_sq {
								stack.push(l);
							}
						} else {
							if dl < best_sq {
								stack.push(l);
							}
							if dr < best_sq {
								stack.push(r);
							}
						}
					}
				}
				best_sq.sqrt()
			})
			.collect()
	}

	/// Splits each submesh into separate named submeshes by evaluating `region_fn` at each
	/// triangle's centroid `(position[, normal[, uv]])`, preserving original smooth welded
	/// normals, tangents, colors, UVs, and skin weights across the region boundaries.
	pub fn split_by_region(
		&self,
		mut region_fn: impl FnMut([f32; 3], [f32; 3], [f32; 2]) -> std::result::Result<String, String>,
	) -> std::result::Result<Self, String> {
		let mut out_submeshes = Vec::new();
		for sm in &self.submeshes {
			if sm.positions.is_empty() || sm.indices.is_empty() {
				out_submeshes.push(sm.clone());
				continue;
			}
			let has_normals = sm.normals.len() == sm.positions.len();
			let has_uvs = sm.uvs.len() == sm.positions.len();
			let mut groups: std::collections::BTreeMap<String, Vec<[u32; 3]>> =
				std::collections::BTreeMap::new();
			for tri in &sm.indices {
				let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
				if i0 >= sm.positions.len() || i1 >= sm.positions.len() || i2 >= sm.positions.len() {
					continue;
				}
				let p0 = sm.positions[i0];
				let p1 = sm.positions[i1];
				let p2 = sm.positions[i2];
				let centroid = [
					(p0[0] + p1[0] + p2[0]) / 3.0,
					(p0[1] + p1[1] + p2[1]) / 3.0,
					(p0[2] + p1[2] + p2[2]) / 3.0,
				];
				let norm = if has_normals {
					let n0 = sm.normals[i0];
					let n1 = sm.normals[i1];
					let n2 = sm.normals[i2];
					let avg = [
						(n0[0] + n1[0] + n2[0]) / 3.0,
						(n0[1] + n1[1] + n2[1]) / 3.0,
						(n0[2] + n1[2] + n2[2]) / 3.0,
					];
					let len = (avg[0] * avg[0] + avg[1] * avg[1] + avg[2] * avg[2]).sqrt();
					if len > 1e-8 {
						[avg[0] / len, avg[1] / len, avg[2] / len]
					} else {
						[0.0, 1.0, 0.0]
					}
				} else {
					[0.0, 1.0, 0.0]
				};
				let uv = if has_uvs {
					let u0 = sm.uvs[i0];
					let u1 = sm.uvs[i1];
					let u2 = sm.uvs[i2];
					[(u0[0] + u1[0] + u2[0]) / 3.0, (u0[1] + u1[1] + u2[1]) / 3.0]
				} else {
					[0.0, 0.0]
				};
				let region_name = region_fn(centroid, norm, uv)?;
				groups.entry(region_name).or_default().push(*tri);
			}
			for (region_name, tris) in groups {
				let mut remap: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
				let mut positions = Vec::new();
				let mut normals = Vec::new();
				let mut tangents = Vec::new();
				let mut colors = Vec::new();
				let mut uvs = Vec::new();
				let mut biome_weights = Vec::new();
				let mut joints = Vec::new();
				let mut weights = Vec::new();
				let has_normals = sm.normals.len() == sm.positions.len();
				let has_tangents = sm.tangents.len() == sm.positions.len();
				let has_colors = sm.colors.len() == sm.positions.len();
				let has_uvs = sm.uvs.len() == sm.positions.len();
				let has_biomes = sm.biome_weights.len() == sm.positions.len();
				let has_joints = sm.joints.len() == sm.positions.len();
				let has_weights = sm.weights.len() == sm.positions.len();
				let mut new_indices = Vec::with_capacity(tris.len());
				for tri in tris {
					let mut out_tri = [0u32; 3];
					for k in 0..3 {
						let old_idx = tri[k];
						let new_idx = *remap.entry(old_idx).or_insert_with(|| {
							let idx = positions.len() as u32;
							let oi = old_idx as usize;
							positions.push(sm.positions[oi]);
							if has_normals {
								normals.push(sm.normals[oi]);
							}
							if has_tangents {
								tangents.push(sm.tangents[oi]);
							}
							if has_colors {
								colors.push(sm.colors[oi]);
							}
							if has_uvs {
								uvs.push(sm.uvs[oi]);
							}
							if has_biomes {
								biome_weights.push(sm.biome_weights[oi]);
							}
							if has_joints {
								joints.push(sm.joints[oi]);
							}
							if has_weights {
								weights.push(sm.weights[oi]);
							}
							idx
						});
						out_tri[k] = new_idx;
					}
					new_indices.push(out_tri);
				}
				let mut mat = sm.material.clone();
				mat.name = Some(region_name);
				out_submeshes.push(SubMesh {
					positions,
					normals,
					tangents,
					colors,
					uvs,
					biome_weights,
					joints,
					weights,
					skin_index: sm.skin_index,
					indices: new_indices,
					material: mat,
					texture: sm.texture.clone(),
					sdf_info: sm.sdf_info,
					instance_transforms: sm.instance_transforms.clone(),
					instance_colors: sm.instance_colors.clone(),
					instance_normals: sm.instance_normals.clone(),
					instance_joints: sm.instance_joints.clone(),
					instance_weights: sm.instance_weights.clone(),
					zones: sm.zones.clone(),
				});
			}
		}
		Ok(Self {
			submeshes: out_submeshes,
			joints: self.joints.clone(),
			skins: self.skins.clone(),
			placements: self.placements.clone(),
		})
	}

	/// Area-weighted triangle sampling returning enriched surface samples containing
	/// all `Frame` fields (`tangent` = outward surface normal, matching `snap_to` and `place`)
	/// plus barycentrically interpolated `uv` and `color`.
	pub fn sample_surface<'t, C>(
		&self,
		count: usize,
		seed: i64,
		min_spacing: f32,
		context: &mut C,
		mut density: Option<&mut (dyn FnMut(&mut C, [f32; 3], [f32; 3]) -> Result<'t, f32> + '_)>,
		mut flow: Option<&mut (dyn FnMut(&mut C, [f32; 3], [f32; 3]) -> Result<'t, [f32; 3]> + '_)>,
	) -> Result<'t, Vec<SurfaceSample>> {
		use std::collections::HashMap;
		if count == 0 {
			return Ok(Vec::new());
		}
		let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
		let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
		let cross = |a: [f32; 3], b: [f32; 3]| {
			[
				a[1] * b[2] - a[2] * b[1],
				a[2] * b[0] - a[0] * b[2],
				a[0] * b[1] - a[1] * b[0],
			]
		};
		struct SampleTri {
			a: [f32; 3],
			b: [f32; 3],
			c: [f32; 3],
			normal: [f32; 3],
			uv0: [f32; 2],
			uv1: [f32; 2],
			uv2: [f32; 2],
			color0: [f32; 3],
			color1: [f32; 3],
			color2: [f32; 3],
		}
		let mut tris: Vec<SampleTri> = Vec::new();
		let mut cdf: Vec<f32> = Vec::new();
		let mut total_area = 0.0f32;
		for sm in &self.submeshes {
			let has_uvs = sm.uvs.len() == sm.positions.len();
			let has_colors = sm.colors.len() == sm.positions.len();
			for tri in &sm.indices {
				let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
				if i0 >= sm.positions.len() || i1 >= sm.positions.len() || i2 >= sm.positions.len() {
					continue;
				}
				let (a, b, c) = (sm.positions[i0], sm.positions[i1], sm.positions[i2]);
				let n = cross(sub(b, a), sub(c, a));
				let len = dot(n, n).sqrt();
				if len <= 1e-10 {
					continue;
				}
				let area = 0.5 * len;
				total_area += area;
				tris.push(SampleTri {
					a,
					b,
					c,
					normal: [n[0] / len, n[1] / len, n[2] / len],
					uv0: if has_uvs { sm.uvs[i0] } else { [0.0, 0.0] },
					uv1: if has_uvs { sm.uvs[i1] } else { [0.0, 0.0] },
					uv2: if has_uvs { sm.uvs[i2] } else { [0.0, 0.0] },
					color0: if has_colors { sm.colors[i0] } else { [1.0, 1.0, 1.0] },
					color1: if has_colors { sm.colors[i1] } else { [1.0, 1.0, 1.0] },
					color2: if has_colors { sm.colors[i2] } else { [1.0, 1.0, 1.0] },
				});
				cdf.push(total_area);
			}
		}
		if tris.is_empty() || total_area <= 0.0 {
			return Ok(Vec::new());
		}

		// Simple deterministic SplitMix64 PRNG.
		let mut rng_state = (seed as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
		let mut next_u64 = || -> u64 {
			rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
			let mut z = rng_state;
			z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
			z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
			z ^ (z >> 31)
		};
		let mut next_f32 = || -> f32 { ((next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32)) };

		let use_spacing = min_spacing > 1e-5;
		let has_density = density.is_some();
		let inv_cell = if use_spacing { 1.0 / min_spacing } else { 0.0 };
		let min_dist_sq = min_spacing * min_spacing;
		let mut grid: HashMap<(i32, i32, i32), Vec<[f32; 3]>> = HashMap::new();
		let mut out = Vec::with_capacity(count);
		let attempt_multiplier = if use_spacing || has_density { 32 } else { 1 };
		let max_attempts = count.saturating_mul(attempt_multiplier).max(count);

		for _ in 0..max_attempts {
			if out.len() >= count {
				break;
			}
			let target = next_f32() * total_area;
			let idx = match cdf.binary_search_by(|area| area.total_cmp(&target)) {
				Ok(i) => i.min(tris.len() - 1),
				Err(i) => i.min(tris.len() - 1),
			};
			let tri = &tris[idx];
			let r1 = next_f32().sqrt();
			let r2 = next_f32();
			let w0 = 1.0 - r1;
			let w1 = r1 * (1.0 - r2);
			let w2 = r1 * r2;
			let pos = [
				tri.a[0] * w0 + tri.b[0] * w1 + tri.c[0] * w2,
				tri.a[1] * w0 + tri.b[1] * w1 + tri.c[1] * w2,
				tri.a[2] * w0 + tri.b[2] * w1 + tri.c[2] * w2,
			];
			if let Some(ref mut density_fn) = density {
				let keep_probability = density_fn(context, pos, tri.normal)?.clamp(0.0, 1.0);
				if next_f32() > keep_probability {
					continue;
				}
			}
			if use_spacing {
				let cell = (
					(pos[0] * inv_cell).floor() as i32,
					(pos[1] * inv_cell).floor() as i32,
					(pos[2] * inv_cell).floor() as i32,
				);
				let mut too_close = false;
				'neighbors: for dz in -1..=1 {
					for dy in -1..=1 {
						for dx in -1..=1 {
							if let Some(pts) = grid.get(&(cell.0 + dx, cell.1 + dy, cell.2 + dz)) {
								for q in pts {
									let ddx = pos[0] - q[0];
									let ddy = pos[1] - q[1];
									let ddz = pos[2] - q[2];
									if ddx * ddx + ddy * ddy + ddz * ddz < min_dist_sq {
										too_close = true;
										break 'neighbors;
									}
								}
							}
						}
					}
				}
				if too_close {
					continue;
				}
				grid.entry(cell).or_default().push(pos);
			}
			let uv = [
				tri.uv0[0] * w0 + tri.uv1[0] * w1 + tri.uv2[0] * w2,
				tri.uv0[1] * w0 + tri.uv1[1] * w1 + tri.uv2[1] * w2,
			];
			let color = [
				tri.color0[0] * w0 + tri.color1[0] * w1 + tri.color2[0] * w2,
				tri.color0[1] * w0 + tri.color1[1] * w1 + tri.color2[1] * w2,
				tri.color0[2] * w0 + tri.color1[2] * w1 + tri.color2[2] * w2,
			];
			let mut frame = crate::frame::Frame::from_tangent(pos, tri.normal, [1.0, 1.0, 1.0]);
			if let Some(ref mut flow_fn) = flow {
				let raw_flow = flow_fn(context, pos, tri.normal)?;
				let normal_dot = dot(raw_flow, tri.normal);
				let projected = [
					raw_flow[0] - tri.normal[0] * normal_dot,
					raw_flow[1] - tri.normal[1] * normal_dot,
					raw_flow[2] - tri.normal[2] * normal_dot,
				];
				let proj_len = dot(projected, projected).sqrt();
				if proj_len > 1e-6 {
					let flow_normal = [
						projected[0] / proj_len,
						projected[1] / proj_len,
						projected[2] / proj_len,
					];
					let binormal_raw = cross(tri.normal, flow_normal);
					let binormal_len = dot(binormal_raw, binormal_raw).sqrt().max(1e-8);
					frame.right = flow_normal;
					frame.forward = [
						binormal_raw[0] / binormal_len,
						binormal_raw[1] / binormal_len,
						binormal_raw[2] / binormal_len,
					];
				}
			}
			out.push(SurfaceSample { frame, uv, color });
		}
		Ok(out)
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

	#[cfg(not(feature = "full"))]
	pub fn simplify(
		&self,
		_target_ratio: f32,
		_target_tris: usize,
		_max_error: f32,
		_lock_border: bool,
	) -> std::result::Result<Self, String> {
		Err("`simplify` is not available in `scene`-only builds".to_string())
	}

	/// Simplifies each submesh using `meshoptimizer-rs`, preserving all vertex attributes
	/// (`normals`, `tangents`, `colors`, `uvs`, `biome_weights`, `joints`, `weights`) by
	/// compacting only the surviving referenced vertices.
	#[cfg(feature = "full")]
	pub fn simplify(
		&self,
		target_ratio: f32,
		target_tris: usize,
		max_error: f32,
		lock_border: bool,
	) -> std::result::Result<Self, String> {
		use meshoptimizer_rs::{
			Positions, SimplifyOptions, SimplifySettings, Workspace, simplify as meshopt_simplify,
		};
		let mut workspace = Workspace::default();
		let mut out_submeshes = Vec::with_capacity(self.submeshes.len());
		let options = if lock_border {
			SimplifyOptions::LOCK_BORDER
		} else {
			SimplifyOptions::EMPTY
		};
		let ratio = target_ratio.clamp(0.0, 1.0);
		let error_limit = max_error.max(0.0);

		for sm in &self.submeshes {
			if sm.indices.is_empty() || sm.positions.is_empty() {
				out_submeshes.push(sm.clone());
				continue;
			}
			let flat_indices: Vec<u32> = sm.indices.iter().flat_map(|tri| *tri).collect();
			let target_index_count = if target_tris > 0 {
				(target_tris.saturating_mul(3)).min(flat_indices.len())
			} else {
				let desired_tris = ((sm.indices.len() as f32) * ratio).round() as usize;
				(desired_tris.max(1).saturating_mul(3)).min(flat_indices.len())
			};
			if target_index_count >= flat_indices.len() {
				out_submeshes.push(sm.clone());
				continue;
			}
			let settings = SimplifySettings {
				target_index_count,
				target_error: error_limit,
				options,
			};
			let simplified = meshopt_simplify(
				&flat_indices,
				Positions::from_packed(&sm.positions),
				settings,
				&mut workspace,
			)
			.map_err(|err| format!("meshoptimizer-rs simplify failed: {err:?}"))?;

			let mut remap = vec![u32::MAX; sm.positions.len()];
			let mut new_positions = Vec::new();
			let has_normals = sm.normals.len() == sm.positions.len();
			let has_tangents = sm.tangents.len() == sm.positions.len();
			let has_colors = sm.colors.len() == sm.positions.len();
			let has_uvs = sm.uvs.len() == sm.positions.len();
			let has_biome = sm.biome_weights.len() == sm.positions.len();
			let has_joints = sm.joints.len() == sm.positions.len();
			let has_weights = sm.weights.len() == sm.positions.len();
			let mut new_normals = Vec::new();
			let mut new_tangents = Vec::new();
			let mut new_colors = Vec::new();
			let mut new_uvs = Vec::new();
			let mut new_biome = Vec::new();
			let mut new_joints = Vec::new();
			let mut new_weights = Vec::new();
			let mut new_indices = Vec::with_capacity(simplified.indices.len() / 3);

			for tri in simplified.indices.chunks_exact(3) {
				let mut out_tri = [0u32; 3];
				for k in 0..3 {
					let old_idx = tri[k] as usize;
					if remap[old_idx] == u32::MAX {
						let new_idx = new_positions.len() as u32;
						remap[old_idx] = new_idx;
						new_positions.push(sm.positions[old_idx]);
						if has_normals {
							new_normals.push(sm.normals[old_idx]);
						}
						if has_tangents {
							new_tangents.push(sm.tangents[old_idx]);
						}
						if has_colors {
							new_colors.push(sm.colors[old_idx]);
						}
						if has_uvs {
							new_uvs.push(sm.uvs[old_idx]);
						}
						if has_biome {
							new_biome.push(sm.biome_weights[old_idx]);
						}
						if has_joints {
							new_joints.push(sm.joints[old_idx]);
						}
						if has_weights {
							new_weights.push(sm.weights[old_idx]);
						}
					}
					out_tri[k] = remap[old_idx];
				}
				new_indices.push(out_tri);
			}

			out_submeshes.push(SubMesh {
				positions: new_positions,
				normals: new_normals,
				tangents: new_tangents,
				colors: new_colors,
				uvs: new_uvs,
				biome_weights: new_biome,
				joints: new_joints,
				weights: new_weights,
				skin_index: sm.skin_index,
				indices: new_indices,
				material: sm.material.clone(),
				texture: sm.texture.clone(),
				sdf_info: None,
				instance_transforms: sm.instance_transforms.clone(),
				instance_colors: sm.instance_colors.clone(),
				instance_normals: sm.instance_normals.clone(),
				instance_joints: sm.instance_joints.clone(),
				instance_weights: sm.instance_weights.clone(),
				zones: sm.zones.clone(),
			});
		}

		Ok(Self {
			submeshes: out_submeshes,
			joints: self.joints.clone(),
			skins: self.skins.clone(),
			placements: self.placements.clone(),
		})
	}

	/// Unified baker combining ambient occlusion (from `against` occluders and optionally `self`
	/// in a single BVH and ray-casting pass) and optional `shade(world_pos, world_norm[, uv[, color[, zone[, border_distance[, texel_world_size]]]]])`
	/// evaluation, targeting either vertex attributes or `TextureData` channels.
	#[allow(clippy::too_many_arguments)]
	pub fn bake(
		&self,
		against: &[&Surface],
		self_occlude: bool,
		rays: usize,
		radius: f32,
		strength: f32,
		bias: f32,
		target: AoTarget,
		resolution: usize,
		curvature: f32,
		shade_samples: usize,
		mut shade: Option<&mut dyn FnMut([f32; 3], [f32; 3], [f32; 2], [f32; 3], &str, f32, f32) -> std::result::Result<ShadeSample, String>>,
		want_border_distance: bool,
	) -> std::result::Result<Self, String> {
		use rayon::prelude::*;
		let do_ao = rays > 0 && radius > 0.0 && strength > 0.0;
		let do_curvature = curvature.abs() > 1e-6;
		if !do_ao && !do_curvature && shade.is_none() {
			return Ok(self.clone());
		}

		#[derive(Clone, Copy)]
		struct Tri {
			a: [f32; 3],
			e1: [f32; 3],
			e2: [f32; 3],
			bmin: [f32; 3],
			bmax: [f32; 3],
			center: [f32; 3],
		}
		struct BvhNode {
			bmin: [f32; 3],
			bmax: [f32; 3],
			left_or_start: usize,
			right: usize,
			count: usize, // 0 => internal node (children: left_or_start, right)
		}

		let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
		let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
		let cross = |a: [f32; 3], b: [f32; 3]| {
			[
				a[1] * b[2] - a[2] * b[1],
				a[2] * b[0] - a[0] * b[2],
				a[0] * b[1] - a[1] * b[0],
			]
		};
		let normalize3 = |v: [f32; 3], fallback: [f32; 3]| -> [f32; 3] {
			let len = dot(v, v).sqrt();
			if len > 1e-8 {
				[v[0] / len, v[1] / len, v[2] / len]
			} else {
				fallback
			}
		};
		let linear_to_srgb_u8 = |c: f32| -> u8 {
			let c = c.clamp(0.0, 1.0);
			let s = if c <= 0.003_130_8 {
				c * 12.92
			} else {
				1.055 * c.powf(1.0 / 2.4) - 0.055
			};
			(s * 255.0).round().clamp(0.0, 255.0) as u8
		};

		let mut tris = Vec::new();
		if do_ao {
			let push_surface_tris = |surface: &Surface, out_tris: &mut Vec<Tri>| {
				for sm in &surface.submeshes {
					for tri in &sm.indices {
						let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
						if i0 >= sm.positions.len()
							|| i1 >= sm.positions.len()
							|| i2 >= sm.positions.len()
						{
							continue;
						}
						let (a, b, c) = (sm.positions[i0], sm.positions[i1], sm.positions[i2]);
						let bmin = [
							a[0].min(b[0]).min(c[0]),
							a[1].min(b[1]).min(c[1]),
							a[2].min(b[2]).min(c[2]),
						];
						let bmax = [
							a[0].max(b[0]).max(c[0]),
							a[1].max(b[1]).max(c[1]),
							a[2].max(b[2]).max(c[2]),
						];
						let center = [
							(bmin[0] + bmax[0]) * 0.5,
							(bmin[1] + bmax[1]) * 0.5,
							(bmin[2] + bmax[2]) * 0.5,
						];
						out_tris.push(Tri {
							a,
							e1: sub(b, a),
							e2: sub(c, a),
							bmin,
							bmax,
							center,
						});
					}
				}
			};
			if self_occlude {
				push_surface_tris(self, &mut tris);
			}
			for occluder in against {
				push_surface_tris(occluder, &mut tris);
			}
		}
		let has_ao_bvh = do_ao && !tris.is_empty();
		if !has_ao_bvh && shade.is_none() {
			return Ok(self.clone());
		}

		fn build_bvh(tris: &mut [Tri], start: usize, end: usize, nodes: &mut Vec<BvhNode>) -> usize {
			let mut bmin = [f32::INFINITY; 3];
			let mut bmax = [f32::NEG_INFINITY; 3];
			for t in &tris[start..end] {
				for k in 0..3 {
					bmin[k] = bmin[k].min(t.bmin[k]);
					bmax[k] = bmax[k].max(t.bmax[k]);
				}
			}
			let node_idx = nodes.len();
			let count = end - start;
			if count <= 8 {
				nodes.push(BvhNode {
					bmin,
					bmax,
					left_or_start: start,
					right: 0,
					count,
				});
				return node_idx;
			}
			let ext = [bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]];
			let axis = if ext[1] > ext[0] && ext[1] >= ext[2] {
				1
			} else if ext[2] > ext[0] && ext[2] > ext[1] {
				2
			} else {
				0
			};
			let mid = start + count / 2;
			tris[start..end].select_nth_unstable_by(mid - start, |x, y| {
				x.center[axis].total_cmp(&y.center[axis])
			});
			nodes.push(BvhNode {
				bmin,
				bmax,
				left_or_start: 0,
				right: 0,
				count: 0,
			});
			let left = build_bvh(tris, start, mid, nodes);
			let right = build_bvh(tris, mid, end, nodes);
			nodes[node_idx].left_or_start = left;
			nodes[node_idx].right = right;
			node_idx
		}

		let mut nodes = Vec::new();
		if has_ao_bvh {
			nodes.reserve(tris.len());
			let total_tris = tris.len();
			build_bvh(&mut tris, 0, total_tris, &mut nodes);
		}

		let ray_hits_aabb = |orig: [f32; 3], inv_dir: [f32; 3], bmin: [f32; 3], bmax: [f32; 3], t_max: f32| -> bool {
			let mut t0 = 0.0f32;
			let mut t1 = t_max;
			for k in 0..3 {
				let near = (bmin[k] - orig[k]) * inv_dir[k];
				let far = (bmax[k] - orig[k]) * inv_dir[k];
				let (mn, mx) = if near <= far { (near, far) } else { (far, near) };
				t0 = t0.max(mn);
				t1 = t1.min(mx);
				if t1 < t0 {
					return false;
				}
			}
			true
		};

		let ray_hits_any = |orig: [f32; 3], dir: [f32; 3], t_min: f32, t_max: f32| -> bool {
			if nodes.is_empty() {
				return false;
			}
			let inv_dir = [
				if dir[0].abs() > 1e-12 { 1.0 / dir[0] } else { 1e12 },
				if dir[1].abs() > 1e-12 { 1.0 / dir[1] } else { 1e12 },
				if dir[2].abs() > 1e-12 { 1.0 / dir[2] } else { 1e12 },
			];
			let mut stack = [0usize; 64];
			let mut sp = 1usize;
			while sp > 0 {
				sp -= 1;
				let node = &nodes[stack[sp]];
				if !ray_hits_aabb(orig, inv_dir, node.bmin, node.bmax, t_max) {
					continue;
				}
				if node.count > 0 {
					for t in &tris[node.left_or_start..node.left_or_start + node.count] {
						let pvec = cross(dir, t.e2);
						let det = dot(t.e1, pvec);
						if det.abs() < 1e-9 {
							continue;
						}
						let inv_det = 1.0 / det;
						let tvec = sub(orig, t.a);
						let u = dot(tvec, pvec) * inv_det;
						if !(0.0..=1.0).contains(&u) {
							continue;
						}
						let qvec = cross(tvec, t.e1);
						let v = dot(dir, qvec) * inv_det;
						if v < 0.0 || u + v > 1.0 {
							continue;
						}
						let dist = dot(t.e2, qvec) * inv_det;
						if dist > t_min && dist < t_max {
							return true;
						}
					}
				} else if sp + 2 <= stack.len() {
					stack[sp] = node.left_or_start;
					stack[sp + 1] = node.right;
					sp += 2;
				}
			}
			false
		};

		let effective_bias = if bias > 0.0 {
			bias
		} else {
			(radius * 0.008).max(1e-4)
		};
		let golden_angle = 2.399_963_2_f32;
		let cast_ao_at = |position: [f32; 3], normal: [f32; 3], phase_seed: usize| -> f32 {
			let nn = normalize3(normal, [0.0, 1.0, 0.0]);
			let up = if nn[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
			let t1 = normalize3(cross(up, nn), [1.0, 0.0, 0.0]);
			let t2 = cross(nn, t1);
			let orig = [
				position[0] + nn[0] * effective_bias,
				position[1] + nn[1] * effective_bias,
				position[2] + nn[2] * effective_bias,
			];
			let phase = (phase_seed as f32) * 1.618_034;
			let mut hits = 0u32;
			for r in 0..rays {
				let f = (r as f32 + 0.5) / rays as f32;
				let sin_theta = f.sqrt();
				let cos_theta = (1.0 - f).max(0.0).sqrt();
				let phi = (r as f32) * golden_angle + phase;
				let lx = sin_theta * phi.cos();
				let ly = sin_theta * phi.sin();
				let lz = cos_theta;
				let dir = [
					t1[0] * lx + t2[0] * ly + nn[0] * lz,
					t1[1] * lx + t2[1] * ly + nn[1] * lz,
					t1[2] * lx + t2[2] * ly + nn[2] * lz,
				];
				if ray_hits_any(orig, dir, effective_bias * 0.5, radius) {
					hits += 1;
				}
			}
			let occ = (hits as f32) / (rays as f32);
			(1.0 - occ * strength).clamp(0.0, 1.0)
		};

		let mut out_submeshes = Vec::with_capacity(self.submeshes.len());
		for sm in &self.submeshes {
			let normals = if sm.normals.len() == sm.positions.len() {
				sm.normals.clone()
			} else {
				Self::compute_smooth_normals(&sm.positions, &sm.indices)
			};
			let mut tri_zones: Vec<&str> = vec![""; sm.indices.len()];
			for zr in &sm.zones {
				for &[start, end] in &zr.ranges {
					let s = start.min(tri_zones.len());
					let e = end.min(tri_zones.len());
					for tz in &mut tri_zones[s..e] {
						*tz = zr.name.as_str();
					}
				}
			}

			match target {
				AoTarget::Vertex => {
					let mut colors = if sm.colors.len() == sm.positions.len() {
						sm.colors.clone()
					} else {
						vec![[1.0f32, 1.0, 1.0]; sm.positions.len()]
					};
					let mut out_normals = sm.normals.clone();
					let mut out_material = sm.material.clone();
					if let Some(ref mut shade_fn) = shade {
						let mut vert_zones: Vec<&str> = vec![""; sm.positions.len()];
						for (ti, tri) in sm.indices.iter().enumerate() {
							let tz = tri_zones[ti];
							if tz.is_empty() {
								continue;
							}
							for &vi in tri {
								let idx = vi as usize;
								if idx < vert_zones.len() && vert_zones[idx].is_empty() {
									vert_zones[idx] = tz;
								}
							}
						}
						let mut rough_sum = 0.0f32;
						let mut rough_count = 0usize;
						let mut metal_sum = 0.0f32;
						let mut metal_count = 0usize;
						let mut has_custom_normals = false;
						for (vi, (&pos, &norm)) in sm.positions.iter().zip(normals.iter()).enumerate() {
							let uv = sm.uvs.get(vi).copied().unwrap_or([0.0, 0.0]);
							let vcol = sm.colors.get(vi).copied().unwrap_or([1.0, 1.0, 1.0]);
							let s = shade_fn(pos, norm, uv, vcol, vert_zones[vi], 1000.0, 0.0)?;
							if let Some(c) = s.color {
								colors[vi] = c;
							}
							if let Some(n) = s.normal {
								if !has_custom_normals {
									has_custom_normals = true;
									if out_normals.len() != sm.positions.len() {
										out_normals = normals.clone();
									}
								}
								out_normals[vi] = normalize3(n, norm);
							}
							if let Some(r) = s.roughness {
								rough_sum += r.clamp(0.0, 1.0);
								rough_count += 1;
							}
							if let Some(m) = s.metallic {
								metal_sum += m.clamp(0.0, 1.0);
								metal_count += 1;
							}
						}
						if rough_count > 0 {
							out_material.roughness = rough_sum / rough_count as f32;
						}
						if metal_count > 0 {
							out_material.metallic = metal_sum / metal_count as f32;
						}
					}
					if has_ao_bvh {
						let positions = sm.positions.as_slice();
						let normals_slice = normals.as_slice();
						colors.par_iter_mut().enumerate().for_each(|(vi, col)| {
							let ao = cast_ao_at(positions[vi], normals_slice[vi], vi);
							col[0] *= ao;
							col[1] *= ao;
							col[2] *= ao;
						});
					}
					if do_curvature && !sm.indices.is_empty() {
						let n_verts = sm.positions.len();
						let mut accum = vec![[0.0f32; 3]; n_verts];
						let mut counts = vec![0u32; n_verts];
						let mut edge_len_sum = vec![0.0f32; n_verts];
						for tri in &sm.indices {
							let edges = [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])];
							for (a, b) in edges {
								let ai = a as usize;
								let bi = b as usize;
								let pa = sm.positions[ai];
								let pb = sm.positions[bi];
								let d = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
								let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
								accum[ai][0] += pb[0];
								accum[ai][1] += pb[1];
								accum[ai][2] += pb[2];
								counts[ai] += 1;
								edge_len_sum[ai] += len;
								accum[bi][0] += pa[0];
								accum[bi][1] += pa[1];
								accum[bi][2] += pa[2];
								counts[bi] += 1;
								edge_len_sum[bi] += len;
							}
						}
						let strength_c = curvature;
						for vi in 0..n_verts {
							if counts[vi] == 0 {
								continue;
							}
							let inv = 1.0 / counts[vi] as f32;
							let avg_p = [accum[vi][0] * inv, accum[vi][1] * inv, accum[vi][2] * inv];
							let avg_len = (edge_len_sum[vi] * inv).max(1e-6);
							let p = sm.positions[vi];
							let n = normals[vi];
							// Positive when vertex juts outward relative to neighbors (convex ridge),
							// negative in crevices (concave cavity).
							let lap = [p[0] - avg_p[0], p[1] - avg_p[1], p[2] - avg_p[2]];
							let signed_curv = ((lap[0] * n[0] + lap[1] * n[1] + lap[2] * n[2]) / avg_len)
								.clamp(-1.0, 1.0);
							let mult = (1.0 + signed_curv * strength_c).clamp(0.15, 2.0);
							colors[vi][0] = (colors[vi][0] * mult).clamp(0.0, 1.0);
							colors[vi][1] = (colors[vi][1] * mult).clamp(0.0, 1.0);
							colors[vi][2] = (colors[vi][2] * mult).clamp(0.0, 1.0);
						}
					}
					out_submeshes.push(SubMesh {
						positions: sm.positions.clone(),
						normals: out_normals,
						tangents: sm.tangents.clone(),
						colors,
						uvs: sm.uvs.clone(),
						biome_weights: sm.biome_weights.clone(),
						joints: sm.joints.clone(),
						weights: sm.weights.clone(),
						skin_index: sm.skin_index,
						indices: sm.indices.clone(),
						material: out_material,
						texture: sm.texture.clone(),
						sdf_info: sm.sdf_info,
						instance_transforms: sm.instance_transforms.clone(),
						instance_colors: sm.instance_colors.clone(),
						instance_normals: sm.instance_normals.clone(),
						instance_joints: sm.instance_joints.clone(),
						instance_weights: sm.instance_weights.clone(),
						zones: sm.zones.clone(),
					});
				},
				AoTarget::Texture => {
					if sm.uvs.len() != sm.positions.len() || sm.indices.is_empty() {
						return Err(
							"bake with target \"texture\" requires a UV-mapped mesh".to_string(),
						);
					}
					let (width, height) = if resolution > 0 {
						(resolution, resolution)
					} else {
						match &sm.texture {
							Some(tex) => (tex.width.max(1) as usize, tex.height.max(1) as usize),
							None => (256, 256),
						}
					};
					let texel_count = width * height;
					let has_tangents = sm.tangents.len() == sm.positions.len();
					let mut samples: Vec<Option<(usize, [f32; 3], [f32; 3], [f32; 4], [f32; 2], [f32; 3])>> = vec![None; texel_count];
					let has_colors = sm.colors.len() == sm.positions.len();

					for (tri_idx, tri) in sm.indices.iter().enumerate() {
						let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
						if i0 >= sm.positions.len() || i1 >= sm.positions.len() || i2 >= sm.positions.len() {
							continue;
						}
						let uv0 = [sm.uvs[i0][0] * width as f32, sm.uvs[i0][1] * height as f32];
						let uv1 = [sm.uvs[i1][0] * width as f32, sm.uvs[i1][1] * height as f32];
						let uv2 = [sm.uvs[i2][0] * width as f32, sm.uvs[i2][1] * height as f32];
						let min_x = uv0[0].min(uv1[0]).min(uv2[0]).floor().max(0.0) as usize;
						let max_x = uv0[0].max(uv1[0]).max(uv2[0]).ceil().min((width - 1) as f32) as usize;
						let min_y = uv0[1].min(uv1[1]).min(uv2[1]).floor().max(0.0) as usize;
						let max_y = uv0[1].max(uv1[1]).max(uv2[1]).ceil().min((height - 1) as f32) as usize;
						let denom = (uv1[1] - uv2[1]) * (uv0[0] - uv2[0])
							+ (uv2[0] - uv1[0]) * (uv0[1] - uv2[1]);
						if denom.abs() < 1e-8 {
							continue;
						}
						let inv_denom = 1.0 / denom;
						let (p0, p1, p2) = (sm.positions[i0], sm.positions[i1], sm.positions[i2]);
						let (n0, n1, n2) = (normals[i0], normals[i1], normals[i2]);
						let tri_tan = if !has_tangents {
							let e1 = sub(p1, p0);
							let e2 = sub(p2, p0);
							let du1 = sm.uvs[i1][0] - sm.uvs[i0][0];
							let dv1 = sm.uvs[i1][1] - sm.uvs[i0][1];
							let du2 = sm.uvs[i2][0] - sm.uvs[i0][0];
							let dv2 = sm.uvs[i2][1] - sm.uvs[i0][1];
							let r_det = du1 * dv2 - du2 * dv1;
							if r_det.abs() > 1e-8 {
								let inv_r = 1.0 / r_det;
								let raw_t = [
									(e1[0] * dv2 - e2[0] * dv1) * inv_r,
									(e1[1] * dv2 - e2[1] * dv1) * inv_r,
									(e1[2] * dv2 - e2[2] * dv1) * inv_r,
								];
								let raw_b = [
									(e2[0] * du1 - e1[0] * du2) * inv_r,
									(e2[1] * du1 - e1[1] * du2) * inv_r,
									(e2[2] * du1 - e1[2] * du2) * inv_r,
								];
								let avg_n = normalize3(
									[n0[0] + n1[0] + n2[0], n0[1] + n1[1] + n2[1], n0[2] + n1[2] + n2[2]],
									[0.0, 1.0, 0.0],
								);
								let handed = if dot(cross(avg_n, raw_t), raw_b) < 0.0 {
									-1.0
								} else {
									1.0
								};
								let unit_t = normalize3(raw_t, [1.0, 0.0, 0.0]);
								[unit_t[0], unit_t[1], unit_t[2], handed]
							} else {
								[1.0, 0.0, 0.0, 1.0]
							}
						} else {
							[1.0, 0.0, 0.0, 1.0]
						};
						for py in min_y..=max_y {
							let cy = py as f32 + 0.5;
							for px in min_x..=max_x {
								let cx = px as f32 + 0.5;
								let w0 = ((uv1[1] - uv2[1]) * (cx - uv2[0])
									+ (uv2[0] - uv1[0]) * (cy - uv2[1]))
									* inv_denom;
								let w1 = ((uv2[1] - uv0[1]) * (cx - uv2[0])
									+ (uv0[0] - uv2[0]) * (cy - uv2[1]))
									* inv_denom;
								let w2 = 1.0 - w0 - w1;
								if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
									let pos = [
										p0[0] * w0 + p1[0] * w1 + p2[0] * w2,
										p0[1] * w0 + p1[1] * w1 + p2[1] * w2,
										p0[2] * w0 + p1[2] * w1 + p2[2] * w2,
									];
									let norm = [
										n0[0] * w0 + n1[0] * w1 + n2[0] * w2,
										n0[1] * w0 + n1[1] * w1 + n2[1] * w2,
										n0[2] * w0 + n1[2] * w1 + n2[2] * w2,
									];
									let tan = if has_tangents {
										let (t0, t1, t2) = (sm.tangents[i0], sm.tangents[i1], sm.tangents[i2]);
										[
											t0[0] * w0 + t1[0] * w1 + t2[0] * w2,
											t0[1] * w0 + t1[1] * w1 + t2[1] * w2,
											t0[2] * w0 + t1[2] * w1 + t2[2] * w2,
											if t0[3] < 0.0 { -1.0 } else { 1.0 },
										]
									} else {
										tri_tan
									};
									let uv = [
										sm.uvs[i0][0] * w0 + sm.uvs[i1][0] * w1 + sm.uvs[i2][0] * w2,
										sm.uvs[i0][1] * w0 + sm.uvs[i1][1] * w1 + sm.uvs[i2][1] * w2,
									];
									let vcol = if has_colors {
										let (c0, c1, c2) = (sm.colors[i0], sm.colors[i1], sm.colors[i2]);
										[
											c0[0] * w0 + c1[0] * w1 + c2[0] * w2,
											c0[1] * w0 + c1[1] * w1 + c2[1] * w2,
											c0[2] * w0 + c1[2] * w1 + c2[2] * w2,
										]
									} else {
										[1.0, 1.0, 1.0]
									};
									samples[py * width + px] = Some((tri_idx, pos, norm, tan, uv, vcol));
								}
							}
						}
					}

					if samples.iter().all(|s| s.is_none()) {
						return Err(
							"bake with target \"texture\" found no rasterizable UV area (all UV triangles are degenerate or outside [0, 1]); call unwrap_box_uvs(...) first".to_string(),
						);
					}

					let same_size_existing = sm.texture.as_deref().filter(|t| {
						t.width as usize == width && t.height as usize == height
					});

					let mut baked_occlusion: Option<Vec<u8>> = if has_ao_bvh {
						let mut occlusion: Vec<u8> = samples
							.par_iter()
							.enumerate()
							.map(|(texel_index, sample)| match sample {
								Some((_, pos, norm, _, _, _)) => {
									let ao = cast_ao_at(*pos, *norm, texel_index);
									(ao * 255.0 + 0.5).clamp(0.0, 255.0) as u8
								},
								None => 255,
							})
							.collect();

						// Multi-pass 8-neighbor gutter dilation so bilinear filtering and mipmaps
						// never bleed unhit background texels across UV chart seams.
						let mut occ_filled: Vec<bool> = samples.iter().map(|s| s.is_some()).collect();
						for _ in 0..4 {
							let snapshot = occlusion.clone();
							let filled_snap = occ_filled.clone();
							let mut changed = false;
							for py in 0..height {
								for px in 0..width {
									let idx = py * width + px;
									if filled_snap[idx] {
										continue;
									}
									let mut sum = 0u32;
									let mut count = 0u32;
									for dy in -1isize..=1 {
										for dx in -1isize..=1 {
											if dx == 0 && dy == 0 {
												continue;
											}
											let nx = px as isize + dx;
											let ny = py as isize + dy;
											if nx >= 0 && nx < width as isize && ny >= 0 && ny < height as isize {
												let n_idx = ny as usize * width + nx as usize;
												if filled_snap[n_idx] {
													sum += snapshot[n_idx] as u32;
													count += 1;
												}
											}
										}
									}
									if count > 0 {
										occlusion[idx] = (sum / count) as u8;
										occ_filled[idx] = true;
										changed = true;
									}
								}
							}
							if !changed {
								break;
							}
						}
						Some(occlusion)
					} else {
						None
					};

					let mut baked_rgb: Option<Vec<u8>> = None;
					let mut baked_mr: Option<Vec<u8>> = None;
					let mut baked_normal: Option<Vec<u8>> = None;
					let mut baked_emissive: Option<Vec<u8>> = None;

					if let Some(ref mut shade_fn) = shade {
						let mut rgb_buf = same_size_existing
							.and_then(|t| t.rgb.clone())
							.unwrap_or_else(|| vec![255u8; texel_count * 3]);
						let mut emissive_buf = same_size_existing
							.and_then(|t| t.emissive_rgb.clone())
							.unwrap_or_else(|| vec![0u8; texel_count * 3]);
						let default_r = (sm.material.roughness.clamp(0.0, 1.0) * 255.0).round() as u8;
						let default_m = (sm.material.metallic.clamp(0.0, 1.0) * 255.0).round() as u8;
						let mut mr_buf = same_size_existing
							.and_then(|t| t.metallic_roughness_rgb.clone())
							.unwrap_or_else(|| {
								let mut buf = vec![0u8; texel_count * 3];
								for i in 0..texel_count {
									buf[i * 3 + 1] = default_r;
									buf[i * 3 + 2] = default_m;
								}
								buf
							});
						let mut normal_buf = same_size_existing
							.and_then(|t| t.normal_rgb.clone())
							.unwrap_or_else(|| {
								let mut buf = vec![128u8; texel_count * 3];
								for i in 0..texel_count {
									buf[i * 3 + 2] = 255;
								}
								buf
							});
						let mut has_color = false;
						let mut has_mr = false;
						let mut has_normal = false;
						let mut has_emissive = false;

						let grid_n = if shade_samples <= 1 {
							1usize
						} else {
							(shade_samples as f32).sqrt().ceil().clamp(2.0, 4.0) as usize
						};
						let mut sub_offsets: Vec<[f32; 2]> = Vec::with_capacity(grid_n * grid_n);
						for gy in 0..grid_n {
							for gx in 0..grid_n {
								sub_offsets.push([
									(gx as f32 + 0.5) / grid_n as f32,
									(gy as f32 + 0.5) / grid_n as f32,
								]);
							}
						}

						// Precompute vertex border distances once per submesh (BVH-accelerated)
						// and barycentrically interpolate per sample inside the texel loop.
						let vertex_border_dists: Vec<f32> = if want_border_distance {
							Self::submesh_border_distances(sm)
						} else {
							Vec::new()
						};

						for (idx, sample) in samples.iter().enumerate() {
							let Some((tri_idx, pos, norm, tan, uv, vcol)) = sample else {
								continue;
							};
							let zone = tri_zones[*tri_idx];
							let unit_n = normalize3(*norm, [0.0, 1.0, 0.0]);

							let raw_t = [
								tan[0] - unit_n[0] * dot([tan[0], tan[1], tan[2]], unit_n),
								tan[1] - unit_n[1] * dot([tan[0], tan[1], tan[2]], unit_n),
								tan[2] - unit_n[2] * dot([tan[0], tan[1], tan[2]], unit_n),
							];
							let up = if unit_n[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
							let fallback_t = normalize3(cross(up, unit_n), [1.0, 0.0, 0.0]);
							let t_vec = normalize3(raw_t, fallback_t);
							let handed = if tan[3] < 0.0 { -1.0 } else { 1.0 };
							let b_vec = [
								(unit_n[1] * t_vec[2] - unit_n[2] * t_vec[1]) * handed,
								(unit_n[2] * t_vec[0] - unit_n[0] * t_vec[2]) * handed,
								(unit_n[0] * t_vec[1] - unit_n[1] * t_vec[0]) * handed,
							];

							let mut c_sum = [0.0f32; 3];
							let mut c_cnt = 0u32;
							let mut e_sum = [0.0f32; 3];
							let mut e_cnt = 0u32;
							let mut r_sum = 0.0f32;
							let mut r_cnt = 0u32;
							let mut m_sum = 0.0f32;
							let mut m_cnt = 0u32;
							let mut n_sum = [0.0f32; 3];
							let mut n_cnt = 0u32;

							let mut accumulate = |s: ShadeSample, sn_base: [f32; 3]| {
								if let Some(c) = s.color {
									c_sum[0] += c[0];
									c_sum[1] += c[1];
									c_sum[2] += c[2];
									c_cnt += 1;
								}
								if let Some(e) = s.emissive {
									e_sum[0] += e[0];
									e_sum[1] += e[1];
									e_sum[2] += e[2];
									e_cnt += 1;
								}
								if let Some(r) = s.roughness {
									r_sum += r.clamp(0.0, 1.0);
									r_cnt += 1;
								}
								if let Some(m) = s.metallic {
									m_sum += m.clamp(0.0, 1.0);
									m_cnt += 1;
								}
								if let Some(sn) = s.normal {
									let world_sn = normalize3(sn, sn_base);
									n_sum[0] += world_sn[0];
									n_sum[1] += world_sn[1];
									n_sum[2] += world_sn[2];
									n_cnt += 1;
								}
							};

							let tri_texel = sm.indices[*tri_idx];
							let (ti0, ti1, ti2) = (tri_texel[0] as usize, tri_texel[1] as usize, tri_texel[2] as usize);
							let (tp0, tp1, tp2) = (sm.positions[ti0], sm.positions[ti1], sm.positions[ti2]);
							let interp_border_dist = |w0: f32, w1: f32, w2: f32| -> f32 {
								if vertex_border_dists.is_empty() {
									1000.0
								} else {
									vertex_border_dists[ti0] * w0
										+ vertex_border_dists[ti1] * w1
										+ vertex_border_dists[ti2] * w2
								}
							};
							let center_border_dist = if vertex_border_dists.is_empty() {
								1000.0
							} else {
								let e0 = [tp1[0] - tp0[0], tp1[1] - tp0[1], tp1[2] - tp0[2]];
								let e1 = [tp2[0] - tp0[0], tp2[1] - tp0[1], tp2[2] - tp0[2]];
								let e2 = [pos[0] - tp0[0], pos[1] - tp0[1], pos[2] - tp0[2]];
								let d00 = dot(e0, e0);
								let d01 = dot(e0, e1);
								let d11 = dot(e1, e1);
								let d20 = dot(e2, e0);
								let d21 = dot(e2, e1);
								let denom = d00 * d11 - d01 * d01;
								if denom.abs() > 1e-12 {
									let inv = 1.0 / denom;
									let v = ((d11 * d20 - d01 * d21) * inv).clamp(0.0, 1.0);
									let w = ((d00 * d21 - d01 * d20) * inv).clamp(0.0, 1.0);
									let u = (1.0 - v - w).clamp(0.0, 1.0);
									let s = (u + v + w).max(1e-6);
									interp_border_dist(u / s, v / s, w / s)
								} else {
									(vertex_border_dists[ti0] + vertex_border_dists[ti1] + vertex_border_dists[ti2])
										/ 3.0
								}
							};
							// Approximate world-space width of one texel on this triangle so
							// procedural shaders can keep hairline edges anti-aliased at any UV scale.
							let e1 = [tp1[0] - tp0[0], tp1[1] - tp0[1], tp1[2] - tp0[2]];
							let e2 = [tp2[0] - tp0[0], tp2[1] - tp0[1], tp2[2] - tp0[2]];
							let cx = e1[1] * e2[2] - e1[2] * e2[1];
							let cy = e1[2] * e2[0] - e1[0] * e2[2];
							let cz = e1[0] * e2[1] - e1[1] * e2[0];
							let world_area = 0.5 * (cx * cx + cy * cy + cz * cz).sqrt();
							let (tu0, tu1, tu2) = (sm.uvs[ti0], sm.uvs[ti1], sm.uvs[ti2]);
							let uv_px_area = 0.5
								* ((tu1[0] - tu0[0]) * (tu2[1] - tu0[1]) - (tu2[0] - tu0[0]) * (tu1[1] - tu0[1])).abs()
								* (width as f32 * height as f32);
							let texel_world_size = if uv_px_area > 1e-8 && world_area > 1e-12 {
								(world_area / uv_px_area).sqrt()
							} else {
								0.0
							};
							if grid_n == 1 {
								let s = shade_fn(*pos, unit_n, *uv, *vcol, zone, center_border_dist, texel_world_size)?;
								accumulate(s, unit_n);
							} else {
								let tri = sm.indices[*tri_idx];
								let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
								let uv0 = [sm.uvs[i0][0] * width as f32, sm.uvs[i0][1] * height as f32];
								let uv1 = [sm.uvs[i1][0] * width as f32, sm.uvs[i1][1] * height as f32];
								let uv2 = [sm.uvs[i2][0] * width as f32, sm.uvs[i2][1] * height as f32];
								let denom = (uv1[1] - uv2[1]) * (uv0[0] - uv2[0])
									+ (uv2[0] - uv1[0]) * (uv0[1] - uv2[1]);
								let px = idx % width;
								let py = idx / width;
								let mut hits = 0u32;
								if denom.abs() >= 1e-8 {
									let inv_denom = 1.0 / denom;
									let (p0, p1, p2) = (sm.positions[i0], sm.positions[i1], sm.positions[i2]);
									let (n0, n1, n2) = (normals[i0], normals[i1], normals[i2]);
									for &[ox, oy] in &sub_offsets {
										let cx = px as f32 + ox;
										let cy = py as f32 + oy;
										let w0 = ((uv1[1] - uv2[1]) * (cx - uv2[0])
											+ (uv2[0] - uv1[0]) * (cy - uv2[1]))
											* inv_denom;
										let w1 = ((uv2[1] - uv0[1]) * (cx - uv2[0])
											+ (uv0[0] - uv2[0]) * (cy - uv2[1]))
											* inv_denom;
										let w2 = 1.0 - w0 - w1;
										if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
											let spos = [
												p0[0] * w0 + p1[0] * w1 + p2[0] * w2,
												p0[1] * w0 + p1[1] * w1 + p2[1] * w2,
												p0[2] * w0 + p1[2] * w1 + p2[2] * w2,
											];
											let snorm = normalize3(
												[
													n0[0] * w0 + n1[0] * w1 + n2[0] * w2,
													n0[1] * w0 + n1[1] * w1 + n2[1] * w2,
													n0[2] * w0 + n1[2] * w1 + n2[2] * w2,
												],
												unit_n,
											);
											let suv = [
												sm.uvs[i0][0] * w0 + sm.uvs[i1][0] * w1 + sm.uvs[i2][0] * w2,
												sm.uvs[i0][1] * w0 + sm.uvs[i1][1] * w1 + sm.uvs[i2][1] * w2,
											];
											let svcol = if has_colors {
												let (c0, c1, c2) = (sm.colors[i0], sm.colors[i1], sm.colors[i2]);
												[
													c0[0] * w0 + c1[0] * w1 + c2[0] * w2,
													c0[1] * w0 + c1[1] * w1 + c2[1] * w2,
													c0[2] * w0 + c1[2] * w1 + c2[2] * w2,
												]
											} else {
												*vcol
											};
											let s = shade_fn(spos, snorm, suv, svcol, zone, interp_border_dist(w0, w1, w2), texel_world_size)?;
											accumulate(s, snorm);
											hits += 1;
										}
									}
								}
								if hits == 0 {
									let s = shade_fn(*pos, unit_n, *uv, *vcol, zone, center_border_dist, texel_world_size)?;
									accumulate(s, unit_n);
								}
							}

							if c_cnt > 0 {
								let inv = 1.0 / c_cnt as f32;
								rgb_buf[idx * 3] = linear_to_srgb_u8(c_sum[0] * inv);
								rgb_buf[idx * 3 + 1] = linear_to_srgb_u8(c_sum[1] * inv);
								rgb_buf[idx * 3 + 2] = linear_to_srgb_u8(c_sum[2] * inv);
								has_color = true;
							}
							if e_cnt > 0 {
								let inv = 1.0 / e_cnt as f32;
								emissive_buf[idx * 3] = linear_to_srgb_u8(e_sum[0] * inv);
								emissive_buf[idx * 3 + 1] = linear_to_srgb_u8(e_sum[1] * inv);
								emissive_buf[idx * 3 + 2] = linear_to_srgb_u8(e_sum[2] * inv);
								has_emissive = true;
							}
							if r_cnt > 0 || m_cnt > 0 {
								if r_cnt > 0 {
									mr_buf[idx * 3 + 1] = ((r_sum / r_cnt as f32).clamp(0.0, 1.0) * 255.0).round() as u8;
								}
								if m_cnt > 0 {
									mr_buf[idx * 3 + 2] = ((m_sum / m_cnt as f32).clamp(0.0, 1.0) * 255.0).round() as u8;
								}
								has_mr = true;
							}
							if n_cnt > 0 {
								let world_sn = normalize3(n_sum, unit_n);
								let tx = dot(world_sn, t_vec);
								let ty = dot(world_sn, b_vec);
								let tz = dot(world_sn, unit_n);
								normal_buf[idx * 3] = ((tx * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
								normal_buf[idx * 3 + 1] = ((ty * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
								normal_buf[idx * 3 + 2] = ((tz * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
								has_normal = true;
							}
						}

						let dilate_rgb = |buf: &mut Vec<u8>| {
							let mut filled: Vec<bool> = samples.iter().map(|s| s.is_some()).collect();
							for _ in 0..4 {
								let snapshot = buf.clone();
								let filled_snap = filled.clone();
								let mut changed = false;
								for py in 0..height {
									for px in 0..width {
										let idx = py * width + px;
										if filled_snap[idx] {
											continue;
										}
										let mut sum = [0u32; 3];
										let mut count = 0u32;
										for dy in -1isize..=1 {
											for dx in -1isize..=1 {
												if dx == 0 && dy == 0 {
													continue;
												}
												let nx = px as isize + dx;
												let ny = py as isize + dy;
												if nx >= 0 && nx < width as isize && ny >= 0 && ny < height as isize {
													let n_idx = ny as usize * width + nx as usize;
													if filled_snap[n_idx] {
														sum[0] += snapshot[n_idx * 3] as u32;
														sum[1] += snapshot[n_idx * 3 + 1] as u32;
														sum[2] += snapshot[n_idx * 3 + 2] as u32;
														count += 1;
													}
												}
											}
										}
										if count > 0 {
											buf[idx * 3] = (sum[0] / count) as u8;
											buf[idx * 3 + 1] = (sum[1] / count) as u8;
											buf[idx * 3 + 2] = (sum[2] / count) as u8;
											filled[idx] = true;
											changed = true;
										}
									}
								}
								if !changed {
									break;
								}
							}
						};

						if has_color {
							dilate_rgb(&mut rgb_buf);
							baked_rgb = Some(rgb_buf);
						}
						if has_mr {
							dilate_rgb(&mut mr_buf);
							baked_mr = Some(mr_buf);
						}
						if has_normal {
							dilate_rgb(&mut normal_buf);
							baked_normal = Some(normal_buf);
						}
						if has_emissive {
							dilate_rgb(&mut emissive_buf);
							baked_emissive = Some(emissive_buf);
						}
					}

					let baked_has_rgb = baked_rgb.is_some();
					let new_tex = match same_size_existing {
						Some(existing) => {
							let mut cloned = existing.clone();
							if let Some(occ) = baked_occlusion.take() {
								cloned.occlusion = Some(occ);
							}
							if let Some(rgb) = baked_rgb {
								cloned.rgb = Some(rgb);
							}
							if let Some(mr) = baked_mr {
								cloned.metallic_roughness_rgb = Some(mr);
							}
							if let Some(nrm) = baked_normal {
								cloned.normal_rgb = Some(nrm);
							}
							if let Some(em) = baked_emissive {
								cloned.emissive_rgb = Some(em);
							}
							Rc::new(cloned)
						},
						None => Rc::new(TextureData {
							width: width as u32,
							height: height as u32,
							rgb: baked_rgb,
							alpha: None,
							normal_rgb: baked_normal,
							metallic_roughness_rgb: baked_mr,
							biome_mask: None,
							occlusion: baked_occlusion,
							emissive_rgb: baked_emissive,
						}),
					};

					// Avoid double-multiplying vertex COLOR_0 * baseColorTexture when albedo is baked into the texture.
					let out_colors = if baked_has_rgb {
						Vec::new()
					} else {
						sm.colors.clone()
					};

					out_submeshes.push(SubMesh {
						positions: sm.positions.clone(),
						normals: sm.normals.clone(),
						tangents: sm.tangents.clone(),
						colors: out_colors,
						uvs: sm.uvs.clone(),
						biome_weights: sm.biome_weights.clone(),
						joints: sm.joints.clone(),
						weights: sm.weights.clone(),
						skin_index: sm.skin_index,
						indices: sm.indices.clone(),
						material: sm.material.clone(),
						texture: Some(new_tex),
						sdf_info: sm.sdf_info,
						instance_transforms: sm.instance_transforms.clone(),
						instance_colors: sm.instance_colors.clone(),
						instance_normals: sm.instance_normals.clone(),
						instance_joints: sm.instance_joints.clone(),
						instance_weights: sm.instance_weights.clone(),
						zones: sm.zones.clone(),
					});
				},
			}
		}

		Ok(Self {
			submeshes: out_submeshes,
			joints: self.joints.clone(),
			skins: self.skins.clone(),
			placements: self.placements.clone(),
		})
	}

	pub fn with_material(
		&self,
		roughness: f32,
		metallic: f32,
		name: Option<String>,
		alpha_cutoff: Option<f32>,
		alpha_mode: Option<AlphaMode>,
	) -> Self {
		self.with_material_ext(
			roughness,
			metallic,
			name,
			alpha_cutoff,
			alpha_mode,
			None,
			None,
			None,
			None,
			None,
			None,
			None,
			None,
			None,
			None,
			None,
			None,
			None,
			None,
			None,
			None,
		)
	}

	#[allow(clippy::too_many_arguments)]
	pub fn with_material_ext(
		&self,
		roughness: f32,
		metallic: f32,
		name: Option<String>,
		alpha_cutoff: Option<f32>,
		alpha_mode: Option<AlphaMode>,
		sheen_color: Option<[f32; 3]>,
		sheen_roughness: Option<f32>,
		anisotropy_strength: Option<f32>,
		anisotropy_rotation: Option<f32>,
		clearcoat: Option<f32>,
		clearcoat_roughness: Option<f32>,
		emissive: Option<[f32; 3]>,
		emissive_strength: Option<f32>,
		normal_scale: Option<f32>,
		transmission: Option<f32>,
		ior: Option<f32>,
		thickness: Option<f32>,
		attenuation_color: Option<[f32; 3]>,
		attenuation_distance: Option<f32>,
		iridescence: Option<f32>,
		iridescence_ior: Option<f32>,
	) -> Self {
		let r = roughness.clamp(0.0, 1.0);
		let m = metallic.clamp(0.0, 1.0);
		let ac = alpha_cutoff.map(|c| c.clamp(0.0, 1.0));
		let sc = sheen_color.map(|c| [c[0].clamp(0.0, 1.0), c[1].clamp(0.0, 1.0), c[2].clamp(0.0, 1.0)]);
		let sr = sheen_roughness.map(|v| v.clamp(0.0, 1.0));
		let aniso_s = anisotropy_strength.map(|v| v.clamp(0.0, 1.0));
		let cc = clearcoat.map(|v| v.clamp(0.0, 1.0));
		let cc_r = clearcoat_roughness.map(|v| v.clamp(0.0, 1.0));
		let em = emissive.map(|c| [c[0].clamp(0.0, 1.0), c[1].clamp(0.0, 1.0), c[2].clamp(0.0, 1.0)]);
		let em_s = emissive_strength.map(|v| v.max(0.0));
		let ns = normal_scale.map(|v| v.max(0.0));
		let tr = transmission.map(|v| v.clamp(0.0, 1.0));
		let ior_v = ior.map(|v| v.max(1.0));
		let thick = thickness.map(|v| v.max(0.0));
		let att_c = attenuation_color.map(|c| [c[0].clamp(0.0, 1.0), c[1].clamp(0.0, 1.0), c[2].clamp(0.0, 1.0)]);
		let att_d = attenuation_distance.map(|v| v.max(1e-4));
		let irid = iridescence.map(|v| v.clamp(0.0, 1.0));
		let irid_ior = iridescence_ior.map(|v| v.max(1.0));
		Self {
			submeshes: self
				.submeshes
				.iter()
				.map(|sm| SubMesh {
					positions: sm.positions.clone(),
					normals: sm.normals.clone(),
					tangents: sm.tangents.clone(),
					colors: sm.colors.clone(),
					uvs: sm.uvs.clone(),
					biome_weights: sm.biome_weights.clone(),
					joints: sm.joints.clone(),
					weights: sm.weights.clone(),
					skin_index: sm.skin_index,
					indices: sm.indices.clone(),
					material: PbrMaterial {
						name: name.clone(),
						roughness: r,
						metallic: m,
						alpha_cutoff: ac,
						alpha_mode,
						sheen_color: sc.or(sm.material.sheen_color),
						sheen_roughness: sr.or(sm.material.sheen_roughness),
						anisotropy_strength: aniso_s.or(sm.material.anisotropy_strength),
						anisotropy_rotation: anisotropy_rotation.or(sm.material.anisotropy_rotation),
						clearcoat: cc.or(sm.material.clearcoat),
						clearcoat_roughness: cc_r.or(sm.material.clearcoat_roughness),
						emissive: em.or(sm.material.emissive),
						emissive_strength: em_s.or(sm.material.emissive_strength),
						normal_scale: ns.or(sm.material.normal_scale),
						transmission: tr.or(sm.material.transmission),
						ior: ior_v.or(sm.material.ior),
						thickness: thick.or(sm.material.thickness),
						attenuation_color: att_c.or(sm.material.attenuation_color),
						attenuation_distance: att_d.or(sm.material.attenuation_distance),
						iridescence: irid.or(sm.material.iridescence),
						iridescence_ior: irid_ior.or(sm.material.iridescence_ior),
						transferred_normals: sm.material.transferred_normals,
						allowed_contacts: sm.material.allowed_contacts.clone(),
					},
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

	/// Blends vertices of `self` within `radius` of `base` by flaring a smooth fillet
	/// along `base`'s tangent plane and blending vertex colors toward `base`.
	pub fn blend_seam(&self, base: &Surface, radius: f32, flare: f32) -> Self {
		if radius <= 0.0 {
			return self.clone();
		}
		let (bmin, bmax) = base.bounds();
		if bmin[0] > bmax[0] {
			return self.clone();
		}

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

		let r_sq = radius * radius;
		let new_submeshes = self
			.submeshes
			.iter()
			.map(|sm| {
				let mut out = sm.clone();
				let mut v_normals = vec![[0.0f32; 3]; sm.positions.len()];
				for tri in &sm.indices {
					let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
					if i0 >= sm.positions.len() || i1 >= sm.positions.len() || i2 >= sm.positions.len() {
						continue;
					}
					let fn_dir = cross(
						sub(sm.positions[i1], sm.positions[i0]),
						sub(sm.positions[i2], sm.positions[i0]),
					);
					for idx in [i0, i1, i2] {
						v_normals[idx] = add(v_normals[idx], fn_dir);
					}
				}
				for n in &mut v_normals {
					let len = dot(*n, *n).sqrt();
					if len > 1e-8 {
						*n = mul(*n, 1.0 / len);
					}
				}

				for (vi, p) in sm.positions.iter().copied().enumerate() {
					if p[0] < bmin[0] - radius
						|| p[0] > bmax[0] + radius
						|| p[1] < bmin[1] - radius
						|| p[1] > bmax[1] + radius
						|| p[2] < bmin[2] - radius
						|| p[2] > bmax[2] + radius
					{
						continue;
					}

					let mut best_dist_sq = r_sq;
					let mut best_pt = p;
					let mut best_normal = [0.0, 1.0, 0.0];
					let mut best_col: Option<[f32; 3]> = None;

					for bsm in &base.submeshes {
						let has_cols = bsm.colors.len() == bsm.positions.len();
						for tri in &bsm.indices {
							let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
							if i0 >= bsm.positions.len() || i1 >= bsm.positions.len() || i2 >= bsm.positions.len() {
								continue;
							}
							let (a, b, c) = (bsm.positions[i0], bsm.positions[i1], bsm.positions[i2]);
							// Quick triangle AABB reject
							let tmin_x = a[0].min(b[0]).min(c[0]) - radius;
							let tmax_x = a[0].max(b[0]).max(c[0]) + radius;
							if p[0] < tmin_x || p[0] > tmax_x {
								continue;
							}
							let tmin_y = a[1].min(b[1]).min(c[1]) - radius;
							let tmax_y = a[1].max(b[1]).max(c[1]) + radius;
							if p[1] < tmin_y || p[1] > tmax_y {
								continue;
							}
							let tmin_z = a[2].min(b[2]).min(c[2]) - radius;
							let tmax_z = a[2].max(b[2]).max(c[2]) + radius;
							if p[2] < tmin_z || p[2] > tmax_z {
								continue;
							}

							// Closest point on triangle (barycentric via snap_to logic)
							let ab = sub(b, a);
							let ac = sub(c, a);
							let ap = sub(p, a);
							let d1 = dot(ab, ap);
							let d2 = dot(ac, ap);
							let (q, b0, b1, b2) = if d1 <= 0.0 && d2 <= 0.0 {
								(a, 1.0, 0.0, 0.0)
							} else {
								let bp = sub(p, b);
								let d3 = dot(ab, bp);
								let d4 = dot(ac, bp);
								if d3 >= 0.0 && d4 <= d3 {
									(b, 0.0, 1.0, 0.0)
								} else {
									let vc = d1 * d4 - d3 * d2;
									if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
										let v = d1 / (d1 - d3);
										(add(a, mul(ab, v)), 1.0 - v, v, 0.0)
									} else {
										let cp = sub(p, c);
										let d5 = dot(ab, cp);
										let d6 = dot(ac, cp);
										if d6 >= 0.0 && d5 <= d6 {
											(c, 0.0, 0.0, 1.0)
										} else {
											let vb = d5 * d2 - d1 * d6;
											if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
												let w = d2 / (d2 - d6);
												(add(a, mul(ac, w)), 1.0 - w, 0.0, w)
											} else {
												let va = d3 * d6 - d5 * d4;
												if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
													let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
													(add(b, mul(sub(c, b), w)), 0.0, 1.0 - w, w)
												} else {
													let denom = 1.0 / (va + vb + vc);
													let v = vb * denom;
													let w = vc * denom;
													(add(a, add(mul(ab, v), mul(ac, w))), 1.0 - v - w, v, w)
												}
											}
										}
									}
								}
							};

							let delta = sub(q, p);
							let dist_sq = dot(delta, delta);
							if dist_sq < best_dist_sq {
								best_dist_sq = dist_sq;
								best_pt = q;
								let n = cross(ab, ac);
								let len = dot(n, n).sqrt();
								if len > 1e-8 {
									best_normal = mul(n, 1.0 / len);
								}
								if has_cols {
									let ca = bsm.colors[i0];
									let cb = bsm.colors[i1];
									let cc = bsm.colors[i2];
									best_col = Some([
										ca[0] * b0 + cb[0] * b1 + cc[0] * b2,
										ca[1] * b0 + cb[1] * b1 + cc[1] * b2,
										ca[2] * b0 + cb[2] * b1 + cc[2] * b2,
									]);
								}
							}
						}
					}

					if best_dist_sq < r_sq {
						let d = best_dist_sq.sqrt();
						let t = (d / radius).clamp(0.0, 1.0);
						let w = 1.0 - (t * t * (3.0 - 2.0 * t));

						if vi < out.colors.len()
							&& let Some(bc) = best_col
						{
							let cw = w * 0.85;
							let oc = out.colors[vi];
							out.colors[vi] = [
								oc[0] + (bc[0] - oc[0]) * cw,
								oc[1] + (bc[1] - oc[1]) * cw,
								oc[2] + (bc[2] - oc[2]) * cw,
							];
						}

						if flare != 0.0 && dot(sub(p, best_pt), best_normal) > -radius * 0.25 {
							let vn = v_normals[vi];
							let tang = sub(vn, mul(best_normal, dot(vn, best_normal)));
							let tlen = dot(tang, tang).sqrt();
							if tlen > 1e-6 {
								let tang_dir = mul(tang, 1.0 / tlen);
								out.positions[vi] = add(p, mul(tang_dir, w * w * flare));
							}
						}
					}
				}
				out
			})
			.collect();

		Self { submeshes: new_submeshes, joints: self.joints.clone(), skins: self.skins.clone(), placements: self.placements.clone() }
	}

	/// Computes area-weighted smooth vertex normals for a triangle mesh.
	pub fn compute_smooth_normals(positions: &[[f32; 3]], indices: &[[u32; 3]]) -> Vec<[f32; 3]> {
		let mut normals = vec![[0.0f32; 3]; positions.len()];
		for tri in indices {
			let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
			if i0 >= positions.len() || i1 >= positions.len() || i2 >= positions.len() {
				continue;
			}
			let a = positions[i0];
			let b = positions[i1];
			let c = positions[i2];
			let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
			let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
			let fn_dir = [
				ab[1] * ac[2] - ab[2] * ac[1],
				ab[2] * ac[0] - ab[0] * ac[2],
				ab[0] * ac[1] - ab[1] * ac[0],
			];
			for idx in [i0, i1, i2] {
				normals[idx][0] += fn_dir[0];
				normals[idx][1] += fn_dir[1];
				normals[idx][2] += fn_dir[2];
			}
		}
		for n in &mut normals {
			let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
			if len > 1e-8 {
				n[0] /= len;
				n[1] /= len;
				n[2] /= len;
			} else {
				*n = [0.0, 1.0, 0.0];
			}
		}
		normals
	}

	/// Result of a directional ray-surface intersection query.
	pub fn raycast(&self, origin: [f32; 3], dir: [f32; 3], max_dist: f32) -> Option<RaycastHit> {
		self.raycast_filtered(origin, dir, max_dist, None)
	}

	/// Casts a directional ray against triangles of `self`, optionally restricted to a named
	/// material/part (`part_filter`). Returns the closest hit within `max_dist`.
	pub fn raycast_filtered(
		&self,
		origin: [f32; 3],
		dir: [f32; 3],
		max_dist: f32,
		part_filter: Option<&str>,
	) -> Option<RaycastHit> {
		let dir_len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
		if dir_len <= 1e-8 || !dir_len.is_finite() {
			return None;
		}
		let d = [dir[0] / dir_len, dir[1] / dir_len, dir[2] / dir_len];
		let mut best_t = max_dist.max(0.0);
		let mut best: Option<RaycastHit> = None;

		let cross = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] {
			[
				a[1] * b[2] - a[2] * b[1],
				a[2] * b[0] - a[0] * b[2],
				a[0] * b[1] - a[1] * b[0],
			]
		};
		let dot = |a: [f32; 3], b: [f32; 3]| -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] };
		let sub = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] };
		let norm = |a: [f32; 3]| -> [f32; 3] {
			let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
			if l > 1e-8 { [a[0] / l, a[1] / l, a[2] / l] } else { [0.0, 1.0, 0.0] }
		};

		for mesh in &self.submeshes {
			let part_name = mesh.material.name.as_deref().unwrap_or("");
			if let Some(filter) = part_filter && !filter.is_empty() && part_name != filter {
				continue;
			}
			let has_normals = mesh.normals.len() == mesh.positions.len();
			let has_uvs = mesh.uvs.len() == mesh.positions.len();
			for tri in &mesh.indices {
				let i0 = tri[0] as usize;
				let i1 = tri[1] as usize;
				let i2 = tri[2] as usize;
				let v0 = mesh.positions[i0];
				let v1 = mesh.positions[i1];
				let v2 = mesh.positions[i2];
				let e1 = sub(v1, v0);
				let e2 = sub(v2, v0);
				let h = cross(d, e2);
				let a = dot(e1, h);
				if a.abs() < 1e-8 {
					continue;
				}
				let f = 1.0 / a;
				let s = sub(origin, v0);
				let u = f * dot(s, h);
				if !(0.0..=1.0).contains(&u) {
					continue;
				}
				let q = cross(s, e1);
				let v = f * dot(d, q);
				if v < 0.0 || u + v > 1.0 {
					continue;
				}
				let t = f * dot(e2, q);
				if t > 1e-6 && t < best_t {
					best_t = t;
					let w = 1.0 - u - v;
					let position = [
						origin[0] + d[0] * t,
						origin[1] + d[1] * t,
						origin[2] + d[2] * t,
					];
					let normal = if has_normals {
						let n0 = mesh.normals[i0];
						let n1 = mesh.normals[i1];
						let n2 = mesh.normals[i2];
						norm([
							n0[0] * w + n1[0] * u + n2[0] * v,
							n0[1] * w + n1[1] * u + n2[1] * v,
							n0[2] * w + n1[2] * u + n2[2] * v,
						])
					} else {
						norm(cross(e1, e2))
					};
					let uv = if has_uvs {
						let t0 = mesh.uvs[i0];
						let t1 = mesh.uvs[i1];
						let t2 = mesh.uvs[i2];
						[t0[0] * w + t1[0] * u + t2[0] * v, t0[1] * w + t1[1] * u + t2[1] * v]
					} else {
						[0.0, 0.0]
					};
					best = Some(RaycastHit {
						position,
						normal,
						uv,
						distance: t,
						part: part_name.to_string(),
					});
				}
			}
		}
		best
	}

	/// Casts a directional ray against triangles of `self` and returns all hits within `max_dist`,
	/// sorted by increasing distance. Optionally filters by material/part name.
	pub fn raycast_all(
		&self,
		origin: [f32; 3],
		dir: [f32; 3],
		max_dist: f32,
		part_filter: Option<&str>,
	) -> Vec<RaycastHit> {
		let dir_len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
		if dir_len <= 1e-8 || !dir_len.is_finite() {
			return Vec::new();
		}
		let d = [dir[0] / dir_len, dir[1] / dir_len, dir[2] / dir_len];
		let limit = max_dist.max(0.0);
		let mut hits = Vec::new();

		let cross = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] {
			[
				a[1] * b[2] - a[2] * b[1],
				a[2] * b[0] - a[0] * b[2],
				a[0] * b[1] - a[1] * b[0],
			]
		};
		let dot = |a: [f32; 3], b: [f32; 3]| -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] };
		let sub = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] };
		let norm = |a: [f32; 3]| -> [f32; 3] {
			let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
			if l > 1e-8 { [a[0] / l, a[1] / l, a[2] / l] } else { [0.0, 1.0, 0.0] }
		};

		for mesh in &self.submeshes {
			let part_name = mesh.material.name.as_deref().unwrap_or("");
			if let Some(filter) = part_filter && !filter.is_empty() && part_name != filter {
				continue;
			}
			let has_normals = mesh.normals.len() == mesh.positions.len();
			let has_uvs = mesh.uvs.len() == mesh.positions.len();
			for tri in &mesh.indices {
				let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
				let (v0, v1, v2) = (mesh.positions[i0], mesh.positions[i1], mesh.positions[i2]);
				let e1 = sub(v1, v0);
				let e2 = sub(v2, v0);
				let h = cross(d, e2);
				let a = dot(e1, h);
				if a.abs() < 1e-8 {
					continue;
				}
				let f = 1.0 / a;
				let s = sub(origin, v0);
				let u = f * dot(s, h);
				if !(0.0..=1.0).contains(&u) {
					continue;
				}
				let q = cross(s, e1);
				let v = f * dot(d, q);
				if v < 0.0 || u + v > 1.0 {
					continue;
				}
				let t = f * dot(e2, q);
				if t > 1e-6 && t <= limit {
					let w = 1.0 - u - v;
					let position = [
						origin[0] + d[0] * t,
						origin[1] + d[1] * t,
						origin[2] + d[2] * t,
					];
					let normal = if has_normals {
						let (n0, n1, n2) = (mesh.normals[i0], mesh.normals[i1], mesh.normals[i2]);
						norm([
							n0[0] * w + n1[0] * u + n2[0] * v,
							n0[1] * w + n1[1] * u + n2[1] * v,
							n0[2] * w + n1[2] * u + n2[2] * v,
						])
					} else {
						norm(cross(e1, e2))
					};
					let uv = if has_uvs {
						let (t0, t1, t2) = (mesh.uvs[i0], mesh.uvs[i1], mesh.uvs[i2]);
						[t0[0] * w + t1[0] * u + t2[0] * v, t0[1] * w + t1[1] * u + t2[1] * v]
					} else {
						[0.0, 0.0]
					};
					hits.push(RaycastHit {
						position,
						normal,
						uv,
						distance: t,
						part: part_name.to_string(),
					});
				}
			}
		}
		hits.sort_by(|a, b| a.distance.total_cmp(&b.distance));
		hits
	}

	/// Finds the closest point on any triangle of `self` to `point` within `max_dist`,
	/// optionally restricted to a named material/part (`part_filter`).
	pub fn closest_point(
		&self,
		point: [f32; 3],
		max_dist: f32,
		part_filter: Option<&str>,
	) -> Option<RaycastHit> {
		let dot = |a: [f32; 3], b: [f32; 3]| -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] };
		let sub = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] };
		let cross = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] {
			[
				a[1] * b[2] - a[2] * b[1],
				a[2] * b[0] - a[0] * b[2],
				a[0] * b[1] - a[1] * b[0],
			]
		};
		let norm = |a: [f32; 3]| -> [f32; 3] {
			let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
			if l > 1e-8 { [a[0] / l, a[1] / l, a[2] / l] } else { [0.0, 1.0, 0.0] }
		};

		// Exact point-to-triangle barycentric coordinates (Ericson, Real-Time Collision Detection).
		let closest_bary = |p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]| -> [f32; 3] {
			let ab = sub(b, a);
			let ac = sub(c, a);
			let ap = sub(p, a);
			let d1 = dot(ab, ap);
			let d2 = dot(ac, ap);
			if d1 <= 0.0 && d2 <= 0.0 {
				return [1.0, 0.0, 0.0];
			}
			let bp = sub(p, b);
			let d3 = dot(ab, bp);
			let d4 = dot(ac, bp);
			if d3 >= 0.0 && d4 <= d3 {
				return [0.0, 1.0, 0.0];
			}
			let vc = d1 * d4 - d3 * d2;
			if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
				let v = d1 / (d1 - d3);
				return [1.0 - v, v, 0.0];
			}
			let cp = sub(p, c);
			let d5 = dot(ab, cp);
			let d6 = dot(ac, cp);
			if d6 >= 0.0 && d5 <= d6 {
				return [0.0, 0.0, 1.0];
			}
			let vb = d5 * d2 - d1 * d6;
			if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
				let w = d2 / (d2 - d6);
				return [1.0 - w, 0.0, w];
			}
			let va = d3 * d6 - d5 * d4;
			if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
				let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
				return [0.0, 1.0 - w, w];
			}
			let denom = 1.0 / (va + vb + vc);
			let v = vb * denom;
			let w = vc * denom;
			[1.0 - v - w, v, w]
		};

		let mut best_dist_sq = max_dist.max(0.0) * max_dist.max(0.0);
		let mut best: Option<RaycastHit> = None;

		for mesh in &self.submeshes {
			let part_name = mesh.material.name.as_deref().unwrap_or("");
			if let Some(filter) = part_filter && !filter.is_empty() && part_name != filter {
				continue;
			}
			let has_normals = mesh.normals.len() == mesh.positions.len();
			let has_uvs = mesh.uvs.len() == mesh.positions.len();
			for tri in &mesh.indices {
				let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
				let (a, b, c) = (mesh.positions[i0], mesh.positions[i1], mesh.positions[i2]);
				let bary = closest_bary(point, a, b, c);
				let pos = [
					a[0] * bary[0] + b[0] * bary[1] + c[0] * bary[2],
					a[1] * bary[0] + b[1] * bary[1] + c[1] * bary[2],
					a[2] * bary[0] + b[2] * bary[1] + c[2] * bary[2],
				];
				let diff = sub(point, pos);
				let dist_sq = dot(diff, diff);
				if dist_sq < best_dist_sq {
					best_dist_sq = dist_sq;
					let normal = if has_normals {
						let (n0, n1, n2) = (mesh.normals[i0], mesh.normals[i1], mesh.normals[i2]);
						norm([
							n0[0] * bary[0] + n1[0] * bary[1] + n2[0] * bary[2],
							n0[1] * bary[0] + n1[1] * bary[1] + n2[1] * bary[2],
							n0[2] * bary[0] + n1[2] * bary[1] + n2[2] * bary[2],
						])
					} else {
						norm(cross(sub(b, a), sub(c, a)))
					};
					let uv = if has_uvs {
						let (t0, t1, t2) = (mesh.uvs[i0], mesh.uvs[i1], mesh.uvs[i2]);
						[
							t0[0] * bary[0] + t1[0] * bary[1] + t2[0] * bary[2],
							t0[1] * bary[0] + t1[1] * bary[1] + t2[1] * bary[2],
						]
					} else {
						[0.0, 0.0]
					};
					best = Some(RaycastHit {
						position: pos,
						normal,
						uv,
						distance: dist_sq.sqrt(),
						part: part_name.to_string(),
					});
				}
			}
		}
		best
	}

	/// Thickens open sheet submeshes along their vertex normals into closed solid shells
	/// with crisp-normal side walls and optional chamfered bevel rims along boundary edges.
	///
	/// - `thickness`: wall thickness (clamped to `>= 0.0`).
	/// - `bevel`: chamfer fraction of `thickness` along boundary edges (`0.0` = flat rim).
	/// - `center`: midline placement in `[0.0, 1.0]` (`0.0` = extrude inward from original
	///   surface, `0.5` = centered symmetrically, `1.0` = extrude outward from original surface).
	pub fn solidify(&self, thickness: f32, bevel: f32, center: f32) -> Self {
		use std::collections::HashMap;
		let t = thickness.max(0.0);
		if t <= 1e-7 {
			return self.clone();
		}
		let c = center.clamp(0.0, 1.0);
		let front_off = t * c;
		let back_off = -t * (1.0 - c);
		let bevel_frac = bevel.clamp(0.0, 0.49);
		let bevel_dist = t * bevel_frac;

		let sub = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] };
		let add = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] };
		let scale = |a: [f32; 3], s: f32| -> [f32; 3] { [a[0] * s, a[1] * s, a[2] * s] };
		let cross = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] {
			[
				a[1] * b[2] - a[2] * b[1],
				a[2] * b[0] - a[0] * b[2],
				a[0] * b[1] - a[1] * b[0],
			]
		};
		let norm = |a: [f32; 3]| -> [f32; 3] {
			let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
			if l > 1e-8 { [a[0] / l, a[1] / l, a[2] / l] } else { [0.0, 1.0, 0.0] }
		};

		let mut out_submeshes = Vec::with_capacity(self.submeshes.len());
		for sm in &self.submeshes {
			let n_verts = sm.positions.len();
			if n_verts == 0 || sm.indices.is_empty() {
				out_submeshes.push(sm.clone());
				continue;
			}

			// Ensure smooth outward vertex normals exist.
			let base_normals = if sm.normals.len() == n_verts {
				sm.normals.clone()
			} else {
				let mut acc = vec![[0.0f32; 3]; n_verts];
				for tri in &sm.indices {
					let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
					if i0 >= n_verts || i1 >= n_verts || i2 >= n_verts {
						continue;
					}
					let fnrm = cross(sub(sm.positions[i1], sm.positions[i0]), sub(sm.positions[i2], sm.positions[i0]));
					acc[i0] = add(acc[i0], fnrm);
					acc[i1] = add(acc[i1], fnrm);
					acc[i2] = add(acc[i2], fnrm);
				}
				acc.into_iter().map(norm).collect()
			};

			// Quantize vertex positions so split-normal seams (e.g. from `facet_by_region` or
			// `crease_normals`) are treated as connected interior edges during extrusion and
			// boundary detection, preserving sharp shading normals without cracks or inner walls.
			let pos_key = |p: [f32; 3]| -> (i64, i64, i64) {
				(
					(p[0] as f64 * 1e5).round() as i64,
					(p[1] as f64 * 1e5).round() as i64,
					(p[2] as f64 * 1e5).round() as i64,
				)
			};
			let mut extrude_normal_acc: HashMap<(i64, i64, i64), [f32; 3]> = HashMap::with_capacity(n_verts);
			for i in 0..n_verts {
				let key = pos_key(sm.positions[i]);
				let n = norm(base_normals[i]);
				extrude_normal_acc
					.entry(key)
					.and_modify(|acc| *acc = add(*acc, n))
					.or_insert(n);
			}
			let extrude_normals: Vec<[f32; 3]> = (0..n_verts)
				.map(|i| {
					let key = pos_key(sm.positions[i]);
					extrude_normal_acc
						.get(&key)
						.map(|&acc| norm(acc))
						.unwrap_or_else(|| norm(base_normals[i]))
				})
				.collect();

			// Count undirected edges by quantized 3D position and preserve front-face directed
			// vertex-index orientation for true outer boundary edges.
			let mut edge_counts: HashMap<((i64, i64, i64), (i64, i64, i64)), (usize, (u32, u32))> =
				HashMap::new();
			for tri in &sm.indices {
				for &(a, b) in &[(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
					let (ia, ib) = (a as usize, b as usize);
					if ia >= n_verts || ib >= n_verts {
						continue;
					}
					let ka = pos_key(sm.positions[ia]);
					let kb = pos_key(sm.positions[ib]);
					if ka == kb {
						continue;
					}
					let key = if ka <= kb { (ka, kb) } else { (kb, ka) };
					edge_counts
						.entry(key)
						.and_modify(|entry| entry.0 += 1)
						.or_insert((1, (a, b)));
				}
			}
			let boundary_edges: Vec<(u32, u32)> = edge_counts
				.into_values()
				.filter_map(|(count, dir_edge)| if count == 1 { Some(dir_edge) } else { None })
				.collect();

			let has_colors = sm.colors.len() == n_verts;
			let has_uvs = sm.uvs.len() == n_verts;
			let has_joints = sm.joints.len() == n_verts;
			let has_weights = sm.weights.len() == n_verts;
			let has_biome = sm.biome_weights.len() == n_verts;

			let mut positions = Vec::with_capacity(n_verts * 2 + boundary_edges.len() * 8);
			let mut normals = Vec::with_capacity(n_verts * 2 + boundary_edges.len() * 8);
			let mut colors = if has_colors { Vec::with_capacity(n_verts * 2 + boundary_edges.len() * 8) } else { Vec::new() };
			let mut uvs = if has_uvs { Vec::with_capacity(n_verts * 2 + boundary_edges.len() * 8) } else { Vec::new() };
			let mut joints = if has_joints { Vec::with_capacity(n_verts * 2 + boundary_edges.len() * 8) } else { Vec::new() };
			let mut weights = if has_weights { Vec::with_capacity(n_verts * 2 + boundary_edges.len() * 8) } else { Vec::new() };
			let mut biome_weights = if has_biome { Vec::with_capacity(n_verts * 2 + boundary_edges.len() * 8) } else { Vec::new() };

			// 1. Front shell vertices (offset by welded extrusion normal; keep split shading normal).
			for i in 0..n_verts {
				let n = norm(base_normals[i]);
				let en = extrude_normals[i];
				positions.push(add(sm.positions[i], scale(en, front_off)));
				normals.push(n);
			}
			if has_colors { colors.extend_from_slice(&sm.colors); }
			if has_uvs { uvs.extend_from_slice(&sm.uvs); }
			if has_joints { joints.extend_from_slice(&sm.joints); }
			if has_weights { weights.extend_from_slice(&sm.weights); }
			if has_biome { biome_weights.extend_from_slice(&sm.biome_weights); }

			// 2. Back shell vertices.
			let back_base = n_verts as u32;
			for i in 0..n_verts {
				let n = norm(base_normals[i]);
				let en = extrude_normals[i];
				positions.push(add(sm.positions[i], scale(en, back_off)));
				normals.push(scale(n, -1.0));
			}
			if has_colors { colors.extend_from_slice(&sm.colors); }
			if has_uvs { uvs.extend_from_slice(&sm.uvs); }
			if has_joints { joints.extend_from_slice(&sm.joints); }
			if has_weights { weights.extend_from_slice(&sm.weights); }
			if has_biome { biome_weights.extend_from_slice(&sm.biome_weights); }

			// Front + flipped back triangles.
			let mut indices = Vec::with_capacity(sm.indices.len() * 2 + boundary_edges.len() * 4);
			for tri in &sm.indices {
				indices.push(*tri);
			}
			for tri in &sm.indices {
				indices.push([back_base + tri[0], back_base + tri[2], back_base + tri[1]]);
			}

			// Helper to append a split-normal rim vertex copying attributes from source vertex `src`.
			let push_rim_vert = |positions: &mut Vec<[f32; 3]>,
			                     normals: &mut Vec<[f32; 3]>,
			                     colors: &mut Vec<[f32; 3]>,
			                     uvs: &mut Vec<[f32; 2]>,
			                     joints: &mut Vec<[u16; 4]>,
			                     weights: &mut Vec<[f32; 4]>,
			                     biome_weights: &mut Vec<f32>,
			                     pos: [f32; 3],
			                     nrm: [f32; 3],
			                     src: usize| -> u32 {
				let idx = positions.len() as u32;
				positions.push(pos);
				normals.push(nrm);
				if has_colors { colors.push(sm.colors[src]); }
				if has_uvs { uvs.push(sm.uvs[src]); }
				if has_joints { joints.push(sm.joints[src]); }
				if has_weights { weights.push(sm.weights[src]); }
				if has_biome { biome_weights.push(sm.biome_weights[src]); }
				idx
			};

			let len_sq = |a: [f32; 3]| -> f32 { a[0] * a[0] + a[1] * a[1] + a[2] * a[2] };
			// Compute smoothed outward direction and shortest adjacent edge per boundary vertex
			// position when beveling so corners stay watertight without overshooting sharp cusps.
			let mut outward_acc: HashMap<(i64, i64, i64), [f32; 3]> = HashMap::new();
			let mut min_adj_edge: HashMap<(i64, i64, i64), f32> = HashMap::new();
			if bevel_dist > 1e-6 && !boundary_edges.is_empty() {
				for &(a, b) in &boundary_edges {
					let (ia, ib) = (a as usize, b as usize);
					let edge = sub(positions[ib], positions[ia]);
					let elen_sq = len_sq(edge);
					if elen_sq <= 1e-16 {
						continue;
					}
					let elen = elen_sq.sqrt();
					let ka = pos_key(sm.positions[ia]);
					let kb = pos_key(sm.positions[ib]);
					min_adj_edge.entry(ka).and_modify(|m| *m = m.min(elen)).or_insert(elen);
					min_adj_edge.entry(kb).and_modify(|m| *m = m.min(elen)).or_insert(elen);
					let avg_n = norm(add(extrude_normals[ia], extrude_normals[ib]));
					let out_raw = cross(edge, avg_n);
					if len_sq(out_raw) <= 1e-16 {
						continue;
					}
					let out_dir = norm(out_raw);
					outward_acc.entry(ka).and_modify(|v| *v = add(*v, out_dir)).or_insert(out_dir);
					outward_acc.entry(kb).and_modify(|v| *v = add(*v, out_dir)).or_insert(out_dir);
				}
			}

			// 3. Emit welded rim side walls (and optional 45° bevel strip).
			// Share corner vertices across adjacent boundary edges along smooth curves so
			// `uvunwrap` sees continuous ribbon strips instead of thousands of 2-triangle quad charts.
			let dot = |u: [f32; 3], v: [f32; 3]| -> f32 { u[0] * v[0] + u[1] * v[1] + u[2] * v[2] };
			// Average bevel/wall normals at each boundary corner so adjacent edges share vertices cleanly.
			let mut bevel_nrm_acc: HashMap<(i64, i64, i64), [f32; 3]> = HashMap::new();
			let mut wall_nrm_acc: HashMap<(i64, i64, i64), [f32; 3]> = HashMap::new();
			struct BoundaryEdgeGeom {
				ia: usize,
				ib: usize,
				ka: (i64, i64, i64),
				kb: (i64, i64, i64),
				fa: [f32; 3],
				fb: [f32; 3],
				ba: [f32; 3],
				bb: [f32; 3],
				ma: [f32; 3],
				mb: [f32; 3],
				bnrm: [f32; 3],
				wnrm: [f32; 3],
			}
			let mut edge_geoms: Vec<BoundaryEdgeGeom> = Vec::with_capacity(boundary_edges.len());
			for &(a, b) in &boundary_edges {
				let (ia, ib) = (a as usize, b as usize);
				let fa = positions[ia];
				let fb = positions[ib];
				let edge = sub(fb, fa);
				if len_sq(edge) <= 1e-16 {
					continue;
				}
				let ba = positions[back_base as usize + ia];
				let bb = positions[back_base as usize + ib];
				let ka = pos_key(sm.positions[ia]);
				let kb = pos_key(sm.positions[ib]);
				if bevel_dist > 1e-6 {
					let avg_n = norm(add(extrude_normals[ia], extrude_normals[ib]));
					let edge_out = norm(cross(edge, avg_n));
					let pick_out = |v_idx: usize| -> ([f32; 3], f32) {
						let key = pos_key(sm.positions[v_idx]);
						let dir = match outward_acc.get(&key) {
							Some(&acc) if len_sq(acc) > 1e-12 => {
								let candidate = norm(acc);
								if dot(candidate, edge_out) > 0.0 { candidate } else { edge_out }
							},
							_ => edge_out,
						};
						let max_push = min_adj_edge
							.get(&key)
							.map(|&elen| elen * 0.35)
							.unwrap_or(bevel_dist * 0.5);
						(dir, (bevel_dist * 0.5).min(max_push))
					};
					let (oa, push_a) = pick_out(ia);
					let (ob, push_b) = pick_out(ib);
					let na = extrude_normals[ia];
					let nb = extrude_normals[ib];
					let ma = add(fa, add(scale(oa, push_a), scale(na, -bevel_dist)));
					let mb = add(fb, add(scale(ob, push_b), scale(nb, -bevel_dist)));
					let bnrm = norm(cross(sub(ma, fa), sub(mb, fa)));
					let wnrm = norm(cross(sub(ba, ma), sub(bb, ma)));
					bevel_nrm_acc.entry(ka).and_modify(|v| *v = add(*v, bnrm)).or_insert(bnrm);
					bevel_nrm_acc.entry(kb).and_modify(|v| *v = add(*v, bnrm)).or_insert(bnrm);
					wall_nrm_acc.entry(ka).and_modify(|v| *v = add(*v, wnrm)).or_insert(wnrm);
					wall_nrm_acc.entry(kb).and_modify(|v| *v = add(*v, wnrm)).or_insert(wnrm);
					edge_geoms.push(BoundaryEdgeGeom { ia, ib, ka, kb, fa, fb, ba, bb, ma, mb, bnrm, wnrm });
				} else {
					let wnrm = norm(cross(sub(ba, fa), sub(bb, fa)));
					wall_nrm_acc.entry(ka).and_modify(|v| *v = add(*v, wnrm)).or_insert(wnrm);
					wall_nrm_acc.entry(kb).and_modify(|v| *v = add(*v, wnrm)).or_insert(wnrm);
					edge_geoms.push(BoundaryEdgeGeom { ia, ib, ka, kb, fa, fb, ba, bb, ma: fa, mb: fb, bnrm: wnrm, wnrm });
				}
			}

			// Share corner vertices across adjacent edges unless the local crease exceeds ~60°.
			let crease_cos = 0.5_f32;
			let mut bevel_corner_cache: HashMap<(i64, i64, i64), (u32, u32)> = HashMap::new();
			let mut wall_corner_cache: HashMap<(i64, i64, i64), (u32, u32)> = HashMap::new();
			for g in &edge_geoms {
				if bevel_dist > 1e-6 {
					let bavg_a = norm(bevel_nrm_acc[&g.ka]);
					let bavg_b = norm(bevel_nrm_acc[&g.kb]);
					let (v_fa, v_ma) = if dot(bavg_a, g.bnrm) >= crease_cos {
						*bevel_corner_cache.entry(g.ka).or_insert_with(|| {
							let vf = push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.fa, bavg_a, g.ia);
							let vm = push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.ma, bavg_a, g.ia);
							(vf, vm)
						})
					} else {
						(
							push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.fa, g.bnrm, g.ia),
							push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.ma, g.bnrm, g.ia),
						)
					};
					let (v_fb, v_mb) = if dot(bavg_b, g.bnrm) >= crease_cos {
						*bevel_corner_cache.entry(g.kb).or_insert_with(|| {
							let vf = push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.fb, bavg_b, g.ib);
							let vm = push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.mb, bavg_b, g.ib);
							(vf, vm)
						})
					} else {
						(
							push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.fb, g.bnrm, g.ib),
							push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.mb, g.bnrm, g.ib),
						)
					};
					indices.push([v_fa, v_ma, v_mb]);
					indices.push([v_fa, v_mb, v_fb]);

					let wavg_a = norm(wall_nrm_acc[&g.ka]);
					let wavg_b = norm(wall_nrm_acc[&g.kb]);
					let (w_ma, w_ba) = if dot(wavg_a, g.wnrm) >= crease_cos {
						*wall_corner_cache.entry(g.ka).or_insert_with(|| {
							let wm = push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.ma, wavg_a, g.ia);
							let wb = push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.ba, wavg_a, g.ia);
							(wm, wb)
						})
					} else {
						(
							push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.ma, g.wnrm, g.ia),
							push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.ba, g.wnrm, g.ia),
						)
					};
					let (w_mb, w_bb) = if dot(wavg_b, g.wnrm) >= crease_cos {
						*wall_corner_cache.entry(g.kb).or_insert_with(|| {
							let wm = push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.mb, wavg_b, g.ib);
							let wb = push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.bb, wavg_b, g.ib);
							(wm, wb)
						})
					} else {
						(
							push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.mb, g.wnrm, g.ib),
							push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.bb, g.wnrm, g.ib),
						)
					};
					indices.push([w_ma, w_ba, w_bb]);
					indices.push([w_ma, w_bb, w_mb]);
				} else {
					let wavg_a = norm(wall_nrm_acc[&g.ka]);
					let wavg_b = norm(wall_nrm_acc[&g.kb]);
					let (v_fa, v_ba) = if dot(wavg_a, g.wnrm) >= crease_cos {
						*wall_corner_cache.entry(g.ka).or_insert_with(|| {
							let vf = push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.fa, wavg_a, g.ia);
							let vb = push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.ba, wavg_a, g.ia);
							(vf, vb)
						})
					} else {
						(
							push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.fa, g.wnrm, g.ia),
							push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.ba, g.wnrm, g.ia),
						)
					};
					let (v_fb, v_bb) = if dot(wavg_b, g.wnrm) >= crease_cos {
						*wall_corner_cache.entry(g.kb).or_insert_with(|| {
							let vf = push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.fb, wavg_b, g.ib);
							let vb = push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.bb, wavg_b, g.ib);
							(vf, vb)
						})
					} else {
						(
							push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.fb, g.wnrm, g.ib),
							push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.bb, g.wnrm, g.ib),
						)
					};
					indices.push([v_fa, v_ba, v_bb]);
					indices.push([v_fa, v_bb, v_fb]);
				}
			}

			let n_total = indices.len();
			out_submeshes.push(SubMesh {
				positions,
				normals,
				tangents: Vec::new(),
				colors,
				uvs,
				biome_weights,
				joints,
				weights,
				skin_index: sm.skin_index,
				indices,
				material: sm.material.clone(),
				texture: sm.texture.clone(),
				sdf_info: None,
				instance_transforms: sm.instance_transforms.clone(),
				instance_colors: sm.instance_colors.clone(),
				instance_normals: sm.instance_normals.clone(),
				instance_joints: sm.instance_joints.clone(),
				instance_weights: sm.instance_weights.clone(),
				zones: {
					let n_front = sm.indices.len();
					if sm.zones.len() == 1 {
						vec![ZoneRange {
							name: sm.zones[0].name.clone(),
							ranges: vec![[0, n_total]],
						}]
					} else {
						sm.zones
							.iter()
							.map(|zr| {
								let mut ranges = zr.ranges.clone();
								ranges.extend(zr.ranges.iter().map(|&[s, e]| [s + n_front, e + n_front]));
								ZoneRange {
									name: zr.name.clone(),
									ranges,
								}
							})
							.collect()
					}
				},
			});
		}

		Surface {
			submeshes: out_submeshes,
			joints: self.joints.clone(),
			skins: self.skins.clone(),
			placements: self.placements.clone(),
		}
	}

	/// Pushes any vertex of `self` that lies inside or closer than `clearance` along the
	/// closest triangle normal of `base` (within `max_dist`) outward to `hit_pos + normal * clearance`.
	/// Optionally restricts `base` triangles to a named material/part (`part_filter`).
	pub fn ensure_clearance(
		&self,
		base: &Surface,
		clearance: f32,
		max_dist: f32,
		part_filter: Option<&str>,
	) -> Self {
		self.ensure_clearance_against(&[base], clearance, max_dist, part_filter, false, None, false, false).0
	}

	/// Recomputes vertex normals per submesh, splitting vertices across edges whose
	/// dihedral angle exceeds `angle_deg` degrees (`0.0` produces fully flat-faceted shading).
	pub fn crease_normals(&self, angle_deg: f32) -> Self {
		let angle = angle_deg.clamp(0.0, 180.0);
		let cos_thresh = angle.to_radians().cos();
		let fully_flat = angle <= 1e-4;

		let submeshes = self
			.submeshes
			.iter()
			.map(|sm| {
				if sm.positions.is_empty() || sm.indices.is_empty() {
					return sm.clone();
				}
				let tri_count = sm.indices.len();
				let mut weighted_normals = Vec::with_capacity(tri_count);
				let mut unit_normals = Vec::with_capacity(tri_count);
				for tri in &sm.indices {
					let p0 = sm.positions[tri[0] as usize];
					let p1 = sm.positions[tri[1] as usize];
					let p2 = sm.positions[tri[2] as usize];
					let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
					let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
					let wn = [
						e1[1] * e2[2] - e1[2] * e2[1],
						e1[2] * e2[0] - e1[0] * e2[2],
						e1[0] * e2[1] - e1[1] * e2[0],
					];
					let len = (wn[0] * wn[0] + wn[1] * wn[1] + wn[2] * wn[2]).sqrt();
					let un = if len > 1e-10 {
						[wn[0] / len, wn[1] / len, wn[2] / len]
					} else {
						[0.0, 1.0, 0.0]
					};
					weighted_normals.push(wn);
					unit_normals.push(un);
				}

				let mut incident: Vec<Vec<usize>> = vec![Vec::new(); sm.positions.len()];
				if !fully_flat {
					for (ti, tri) in sm.indices.iter().enumerate() {
						for &vi in tri {
							incident[vi as usize].push(ti);
						}
					}
				}

				let has_colors = sm.colors.len() == sm.positions.len();
				let has_uvs = sm.uvs.len() == sm.positions.len();
				let has_biome = sm.biome_weights.len() == sm.positions.len();
				let has_joints = sm.joints.len() == sm.positions.len();
				let has_weights = sm.weights.len() == sm.positions.len();

				let mut new_positions = Vec::with_capacity(tri_count * 3);
				let mut new_normals = Vec::with_capacity(tri_count * 3);
				let mut new_colors = if has_colors { Vec::with_capacity(tri_count * 3) } else { Vec::new() };
				let mut new_uvs = if has_uvs { Vec::with_capacity(tri_count * 3) } else { Vec::new() };
				let mut new_biome = if has_biome { Vec::with_capacity(tri_count * 3) } else { Vec::new() };
				let mut new_joints = if has_joints { Vec::with_capacity(tri_count * 3) } else { Vec::new() };
				let mut new_weights = if has_weights { Vec::with_capacity(tri_count * 3) } else { Vec::new() };
				let mut new_indices = Vec::with_capacity(tri_count);

				let mut dedup: std::collections::HashMap<(u32, i32, i32, i32), u32> =
					std::collections::HashMap::new();

				let mut push_corner = |orig_v: u32, n: [f32; 3]| -> u32 {
					let key = (
						orig_v,
						(n[0] * 1000.0).round() as i32,
						(n[1] * 1000.0).round() as i32,
						(n[2] * 1000.0).round() as i32,
					);
					if let Some(&existing) = dedup.get(&key) {
						return existing;
					}
					let idx = new_positions.len() as u32;
					let vi = orig_v as usize;
					new_positions.push(sm.positions[vi]);
					new_normals.push(n);
					if has_colors {
						new_colors.push(sm.colors[vi]);
					}
					if has_uvs {
						new_uvs.push(sm.uvs[vi]);
					}
					if has_biome {
						new_biome.push(sm.biome_weights[vi]);
					}
					if has_joints {
						new_joints.push(sm.joints[vi]);
					}
					if has_weights {
						new_weights.push(sm.weights[vi]);
					}
					dedup.insert(key, idx);
					idx
				};

				for (ti, tri) in sm.indices.iter().enumerate() {
					let un_i = unit_normals[ti];
					let mut out_tri = [0u32; 3];
					for (k, &orig_v) in tri.iter().enumerate() {
						let n = if fully_flat {
							un_i
						} else {
							let mut acc = [0.0f32; 3];
							for &tj in &incident[orig_v as usize] {
								let un_j = unit_normals[tj];
								let dot = un_i[0] * un_j[0] + un_i[1] * un_j[1] + un_i[2] * un_j[2];
								if dot >= cos_thresh {
									let wn_j = weighted_normals[tj];
									acc[0] += wn_j[0];
									acc[1] += wn_j[1];
									acc[2] += wn_j[2];
								}
							}
							let len = (acc[0] * acc[0] + acc[1] * acc[1] + acc[2] * acc[2]).sqrt();
							if len > 1e-10 {
								[acc[0] / len, acc[1] / len, acc[2] / len]
							} else {
								un_i
							}
						};
						out_tri[k] = push_corner(orig_v, n);
					}
					new_indices.push(out_tri);
				}

				SubMesh {
					positions: new_positions,
					normals: new_normals,
					tangents: Vec::new(),
					colors: new_colors,
					uvs: new_uvs,
					biome_weights: new_biome,
					joints: new_joints,
					weights: new_weights,
					skin_index: sm.skin_index,
					indices: new_indices,
					material: sm.material.clone(),
					texture: sm.texture.clone(),
					sdf_info: sm.sdf_info,
					instance_transforms: sm.instance_transforms.clone(),
					instance_colors: sm.instance_colors.clone(),
					instance_normals: sm.instance_normals.clone(),
					instance_joints: sm.instance_joints.clone(),
					instance_weights: sm.instance_weights.clone(),
					zones: sm.zones.clone(),
				}
			})
			.collect();

		Self {
			submeshes,
			skins: self.skins.clone(),
			joints: self.joints.clone(),
			placements: self.placements.clone(),
		}
	}

	/// Recomputes area-weighted smooth vertex normals per submesh and clears stale tangents.
	pub fn recompute_smooth_normals(&mut self) {
		for sm in &mut self.submeshes {
			if sm.positions.is_empty() || sm.indices.is_empty() {
				continue;
			}
			sm.normals = Self::compute_smooth_normals(&sm.positions, &sm.indices);
			sm.tangents.clear();
		}
	}

	/// Pushes any vertex of `self` that lies inside or closer than `clearance` along the
	/// closest triangle normal across `bases` (within `max_dist`) outward to `hit_pos + normal * clearance`.
	/// Optionally restricts base triangles to a named material/part (`part_filter`).
	/// Returns the adjusted surface together with `(total_vertices, moved_vertices, max_push)`.
	pub fn with_allowed_contact(
		&self,
		partner: String,
		max_depth: Option<f32>,
		reason: Option<String>,
	) -> Self {
		let mut out = self.clone();
		for sm in &mut out.submeshes {
			if let Some(existing) = sm.material.allowed_contacts.iter_mut().find(|c| c.partner == partner) {
				existing.max_depth = max_depth;
				existing.reason = reason.clone();
			} else {
				sm.material.allowed_contacts.push(AllowedContact {
					partner: partner.clone(),
					max_depth,
					reason: reason.clone(),
				});
			}
		}
		out
	}

	pub fn ensure_clearance_against(
		&self,
		bases: &[&Surface],
		clearance: f32,
		max_dist: f32,
		part_filter: Option<&str>,
		rigid: bool,
		hinge: Option<([f32; 3], [f32; 3])>,
		inside: bool,
		front_only: bool,
	) -> (Self, (usize, usize, f32)) {
		let total_vertices: usize = self.submeshes.iter().map(|sm| sm.positions.len()).sum();
		let max_d = max_dist.max(0.0);
		if max_d <= 1e-7 || bases.is_empty() {
			return (self.clone(), (total_vertices, 0, 0.0));
		}
		let max_d_sq = max_d * max_d;
		let dot = |a: [f32; 3], b: [f32; 3]| -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] };
		let sub = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] };
		let add = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] };
		let scale = |a: [f32; 3], s: f32| -> [f32; 3] { [a[0] * s, a[1] * s, a[2] * s] };
		let cross = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] {
			[
				a[1] * b[2] - a[2] * b[1],
				a[2] * b[0] - a[0] * b[2],
				a[0] * b[1] - a[1] * b[0],
			]
		};
		let norm = |a: [f32; 3]| -> [f32; 3] {
			let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
			if l > 1e-8 { [a[0] / l, a[1] / l, a[2] / l] } else { [0.0, 1.0, 0.0] }
		};
		let closest_bary = |p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]| -> [f32; 3] {
			let ab = sub(b, a);
			let ac = sub(c, a);
			let ap = sub(p, a);
			let d1 = dot(ab, ap);
			let d2 = dot(ac, ap);
			if d1 <= 0.0 && d2 <= 0.0 {
				return [1.0, 0.0, 0.0];
			}
			let bp = sub(p, b);
			let d3 = dot(ab, bp);
			let d4 = dot(ac, bp);
			if d3 >= 0.0 && d4 <= d3 {
				return [0.0, 1.0, 0.0];
			}
			let vc = d1 * d4 - d3 * d2;
			if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
				let v = d1 / (d1 - d3);
				return [1.0 - v, v, 0.0];
			}
			let cp = sub(p, c);
			let d5 = dot(ab, cp);
			let d6 = dot(ac, cp);
			if d6 >= 0.0 && d5 <= d6 {
				return [0.0, 0.0, 1.0];
			}
			let vb = d5 * d2 - d1 * d6;
			if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
				let w = d2 / (d2 - d6);
				return [1.0 - w, 0.0, w];
			}
			let va = d3 * d6 - d5 * d4;
			if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
				let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
				return [0.0, 1.0 - w, w];
			}
			let denom = 1.0 / (va + vb + vc);
			let v = vb * denom;
			let w = vc * denom;
			[1.0 - v - w, v, w]
		};

		struct BaseTri {
			min: [f32; 3],
			max: [f32; 3],
			a: [f32; 3],
			b: [f32; 3],
			c: [f32; 3],
			na: [f32; 3],
			nb: [f32; 3],
			nc: [f32; 3],
		}
		let mut base_tris: Vec<BaseTri> = Vec::new();
		for base in bases {
			for sm in &base.submeshes {
				if let Some(filter) = part_filter {
					if sm.material.name.as_deref() != Some(filter) {
						continue;
					}
				}
				let has_n = sm.normals.len() == sm.positions.len();
				for tri in &sm.indices {
					let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
					if i0 >= sm.positions.len() || i1 >= sm.positions.len() || i2 >= sm.positions.len() {
						continue;
					}
					let (a, b, c) = (sm.positions[i0], sm.positions[i1], sm.positions[i2]);
					let face_n = norm(cross(sub(b, a), sub(c, a)));
					let (na, nb, nc) = if has_n {
						(norm(sm.normals[i0]), norm(sm.normals[i1]), norm(sm.normals[i2]))
					} else {
						(face_n, face_n, face_n)
					};
					let min = [
						a[0].min(b[0]).min(c[0]),
						a[1].min(b[1]).min(c[1]),
						a[2].min(b[2]).min(c[2]),
					];
					let max = [
						a[0].max(b[0]).max(c[0]),
						a[1].max(b[1]).max(c[1]),
						a[2].max(b[2]).max(c[2]),
					];
					base_tris.push(BaseTri { min, max, a, b, c, na, nb, nc });
				}
			}
		}
		if base_tris.is_empty() {
			return (self.clone(), (total_vertices, 0, 0.0));
		}

		struct BvhNode {
			min: [f32; 3],
			max: [f32; 3],
			left: u32,
			right: u32,
			tri_start: u32,
			tri_count: u32,
		}
		let aabb_dist_sq = |p: [f32; 3], min: [f32; 3], max: [f32; 3]| -> f32 {
			let dx = if p[0] < min[0] { min[0] - p[0] } else if p[0] > max[0] { p[0] - max[0] } else { 0.0 };
			let dy = if p[1] < min[1] { min[1] - p[1] } else if p[1] > max[1] { p[1] - max[1] } else { 0.0 };
			let dz = if p[2] < min[2] { min[2] - p[2] } else if p[2] > max[2] { p[2] - max[2] } else { 0.0 };
			dx * dx + dy * dy + dz * dz
		};

		let mut order: Vec<u32> = (0..base_tris.len() as u32).collect();
		let mut nodes: Vec<BvhNode> = Vec::with_capacity(base_tris.len() / 2 + 1);
		fn build_bvh(
			tris: &[BaseTri],
			order: &mut [u32],
			start: usize,
			end: usize,
			nodes: &mut Vec<BvhNode>,
		) -> u32 {
			let mut min = [f32::INFINITY; 3];
			let mut max = [f32::NEG_INFINITY; 3];
			for &idx in &order[start..end] {
				let bt = &tris[idx as usize];
				for k in 0..3 {
					min[k] = min[k].min(bt.min[k]);
					max[k] = max[k].max(bt.max[k]);
				}
			}
			let node_idx = nodes.len() as u32;
			nodes.push(BvhNode { min, max, left: 0, right: 0, tri_start: start as u32, tri_count: 0 });
			let count = end - start;
			if count <= 8 {
				nodes[node_idx as usize].tri_count = count as u32;
				return node_idx;
			}
			let ext = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
			let axis = if ext[1] > ext[0] && ext[1] >= ext[2] { 1 } else if ext[2] > ext[0] { 2 } else { 0 };
			let mid = start + count / 2;
			order[start..end].select_nth_unstable_by(mid - start, |&ia, &ib| {
				let ca = tris[ia as usize].min[axis] + tris[ia as usize].max[axis];
				let cb = tris[ib as usize].min[axis] + tris[ib as usize].max[axis];
				ca.total_cmp(&cb)
			});
			let left = build_bvh(tris, order, start, mid, nodes);
			let right = build_bvh(tris, order, mid, end, nodes);
			nodes[node_idx as usize].left = left;
			nodes[node_idx as usize].right = right;
			node_idx
		}
		let root = build_bvh(&base_tris, &mut order, 0, base_tris.len(), &mut nodes);

		let mut out_submeshes = Vec::with_capacity(self.submeshes.len());
		let mut stack: Vec<u32> = Vec::with_capacity(64);
		let mut moved_vertices: usize = 0;
		let mut max_push: f32 = 0.0;
		let mut rigid_deltas: Vec<[f32; 3]> = Vec::new();
		let mut rigid_sum = [0.0f32; 3];
		let mut hinge_hits: Vec<([f32; 3], [f32; 3], f32)> = Vec::new();
		let hinge_axis = hinge.map(|(o, a)| (o, norm(a)));
		let use_hinge = hinge_axis.is_some();
		for sm in &self.submeshes {
			let mut positions = sm.positions.clone();
			let has_sm_normals = sm.normals.len() == sm.positions.len();
			for (vi, p) in positions.iter_mut().enumerate() {
				let vert_n = if front_only && has_sm_normals {
					Some(norm(sm.normals[vi]))
				} else {
					None
				};
				let mut best_sq = max_d_sq;
				let mut best_hit: Option<([f32; 3], [f32; 3])> = None;
				stack.clear();
				if aabb_dist_sq(*p, nodes[root as usize].min, nodes[root as usize].max) <= best_sq {
					stack.push(root);
				}
				while let Some(node_idx) = stack.pop() {
					let node = &nodes[node_idx as usize];
					if node.tri_count > 0 {
						let start = node.tri_start as usize;
						let end = start + node.tri_count as usize;
						for &tri_idx in &order[start..end] {
							let bt = &base_tris[tri_idx as usize];
							if aabb_dist_sq(*p, bt.min, bt.max) > best_sq {
								continue;
							}
							let bary = closest_bary(*p, bt.a, bt.b, bt.c);
							let q = [
								bt.a[0] * bary[0] + bt.b[0] * bary[1] + bt.c[0] * bary[2],
								bt.a[1] * bary[0] + bt.b[1] * bary[1] + bt.c[1] * bary[2],
								bt.a[2] * bary[0] + bt.b[2] * bary[1] + bt.c[2] * bary[2],
							];
							let diff = sub(*p, q);
							let d_sq = dot(diff, diff);
							if d_sq < best_sq {
								let n = norm([
									bt.na[0] * bary[0] + bt.nb[0] * bary[1] + bt.nc[0] * bary[2],
									bt.na[1] * bary[0] + bt.nb[1] * bary[1] + bt.nc[1] * bary[2],
									bt.na[2] * bary[0] + bt.nb[2] * bary[1] + bt.nc[2] * bary[2],
								]);
								if let Some(vn) = vert_n {
									if dot(vn, n) <= 0.0 {
										continue;
									}
								}
								best_sq = d_sq;
								best_hit = Some((q, n));
							}
						}
					} else {
						let dl = aabb_dist_sq(*p, nodes[node.left as usize].min, nodes[node.left as usize].max);
						let dr = aabb_dist_sq(*p, nodes[node.right as usize].min, nodes[node.right as usize].max);
						// Push farther child first so the nearer child is explored and tightens `best_sq` first.
						if dl <= dr {
							if dr <= best_sq { stack.push(node.right); }
							if dl <= best_sq { stack.push(node.left); }
						} else {
							if dl <= best_sq { stack.push(node.left); }
							if dr <= best_sq { stack.push(node.right); }
						}
					}
				}
				if let Some((q, n)) = best_hit {
					let eff_n = if inside { scale(n, -1.0) } else { n };
					let signed_dist = dot(sub(*p, q), eff_n);
					if signed_dist < clearance {
						let next_p = add(q, scale(eff_n, clearance));
						let delta = sub(next_p, *p);
						if use_hinge {
							let needed = clearance - signed_dist;
							hinge_hits.push((*p, eff_n, needed));
						} else if rigid {
							rigid_sum = add(rigid_sum, delta);
							rigid_deltas.push(delta);
						} else {
							let push = dot(delta, delta).sqrt();
							if push > max_push {
								max_push = push;
							}
							moved_vertices += 1;
							*p = next_p;
						}
					}
				}
			}
			let mut next = sm.clone();
			next.positions = positions;
			out_submeshes.push(next);
		}

		if let Some((origin, axis)) = hinge_axis {
			if !hinge_hits.is_empty() {
				let vote: f32 = hinge_hits
					.iter()
					.map(|(p, n, needed)| dot(cross(axis, sub(*p, origin)), *n) * *needed)
					.sum();
				let sign = if vote >= 0.0 { 1.0f32 } else { -1.0f32 };
				let mut max_angle = 0.0f32;
				for (p, n, needed) in &hinge_hits {
					let r = sub(*p, origin);
					let rate = sign * dot(cross(axis, r), *n);
					if rate > 0.02 {
						let angle = (*needed / rate).clamp(0.0, 0.15);
						if angle > max_angle {
							max_angle = angle;
						}
					}
				}
				if max_angle > 1e-6 {
					let theta = sign * max_angle;
					let cos_t = theta.cos();
					let sin_t = theta.sin();
					let rotate = |v: [f32; 3]| -> [f32; 3] {
						let k_dot_v = dot(axis, v);
						let k_cross_v = cross(axis, v);
						add(
							add(scale(v, cos_t), scale(k_cross_v, sin_t)),
							scale(axis, k_dot_v * (1.0 - cos_t)),
						)
					};
					for sm in &mut out_submeshes {
						for p in &mut sm.positions {
							let next_p = add(origin, rotate(sub(*p, origin)));
							let d = sub(next_p, *p);
							let push = dot(d, d).sqrt();
							if push > max_push {
								max_push = push;
							}
							*p = next_p;
						}
						for n in &mut sm.normals {
							*n = norm(rotate(*n));
						}
						for t in &mut sm.tangents {
							let r = rotate([t[0], t[1], t[2]]);
							*t = [r[0], r[1], r[2], t[3]];
						}
					}
					moved_vertices = total_vertices;
				}
			}
		} else if rigid && !rigid_deltas.is_empty() {
			let dir = norm(rigid_sum);
			let shift_mag = rigid_deltas
				.iter()
				.map(|d| dot(*d, dir))
				.fold(0.0f32, f32::max);
			if shift_mag > 1e-8 {
				let shift = scale(dir, shift_mag);
				for sm in &mut out_submeshes {
					for p in &mut sm.positions {
						*p = add(*p, shift);
					}
				}
				moved_vertices = total_vertices;
				max_push = shift_mag;
			}
		}

		(
			Surface {
				submeshes: out_submeshes,
				joints: self.joints.clone(),
				skins: self.skins.clone(),
				placements: self.placements.clone(),
			},
			(total_vertices, moved_vertices, max_push),
		)
	}

	/// Blends each vertex normal and/or vertex color of `self` toward the closest interpolated
	/// attributes on `base` using a single nearest-triangle projection pass.
	pub fn transfer_attributes(&self, base: &Surface, normal_weight: f32, color_weight: f32) -> Self {
		let nw = normal_weight.clamp(0.0, 1.0);
		let cw = color_weight.clamp(0.0, 1.0);
		if (nw <= 0.0 && cw <= 0.0) || base.submeshes.is_empty() {
			return self.clone();
		}

		let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
		let add = |a: [f32; 3], b: [f32; 3]| [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
		let mul = |a: [f32; 3], s: f32| [a[0] * s, a[1] * s, a[2] * s];
		let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
		let norm = |v: [f32; 3]| {
			let len = dot(v, v).sqrt();
			if len > 1e-8 { mul(v, 1.0 / len) } else { [0.0, 1.0, 0.0] }
		};

		let base_normals: Vec<Vec<[f32; 3]>> = base
			.submeshes
			.iter()
			.map(|bsm| {
				if bsm.normals.len() == bsm.positions.len() {
					bsm.normals.clone()
				} else {
					Self::compute_smooth_normals(&bsm.positions, &bsm.indices)
				}
			})
			.collect();

		// Warn if the donor surface has predominantly inward-pointing normals (inverted winding).
		if nw > 0.0 {
			let mut sum = [0.0f64; 3];
			let mut total_verts = 0usize;
			for bsm in &base.submeshes {
				for p in &bsm.positions {
					sum[0] += p[0] as f64;
					sum[1] += p[1] as f64;
					sum[2] += p[2] as f64;
					total_verts += 1;
				}
			}
			if total_verts > 0 {
				let center = [
					(sum[0] / total_verts as f64) as f32,
					(sum[1] / total_verts as f64) as f32,
					(sum[2] / total_verts as f64) as f32,
				];
				let mut inward = 0usize;
				let mut checked = 0usize;
				for (bsm_idx, bsm) in base.submeshes.iter().enumerate() {
					let bnorms = &base_normals[bsm_idx];
					for (p, n) in bsm.positions.iter().zip(bnorms.iter()) {
						let to_p = sub(*p, center);
						if dot(to_p, to_p) > 1e-8 {
							checked += 1;
							if dot(*n, to_p) < 0.0 {
								inward += 1;
							}
						}
					}
				}
				if checked > 0 && inward * 2 > checked {
					eprintln!(
						"warning: transfer_attributes donor surface has {:.0}% inward-pointing normals ({}/{}); check donor winding or orientation",
						100.0 * (inward as f32) / (checked as f32),
						inward,
						checked
					);
				}
			}
		}

		let merge_barycentric_skin = |j0: [u16; 4], w0: [f32; 4], j1: [u16; 4], w1: [f32; 4], j2: [u16; 4], w2: [f32; 4], b0: f32, b1: f32, b2: f32| -> ([u16; 4], [f32; 4]) {
			let mut accum: Vec<(u16, f32)> = Vec::with_capacity(12);
			for (js, ws, b) in [(j0, w0, b0), (j1, w1, b1), (j2, w2, b2)] {
				if b <= 1e-6 {
					continue;
				}
				for (&j, &w) in js.iter().zip(ws.iter()) {
					let contrib = w * b;
					if contrib <= 1e-6 {
						continue;
					}
					if let Some(entry) = accum.iter_mut().find(|(aj, _)| *aj == j) {
						entry.1 += contrib;
					} else {
						accum.push((j, contrib));
					}
				}
			}
			accum.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
			let mut out_j = [0u16; 4];
			let mut out_w = [0.0f32; 4];
			let mut sum = 0.0f32;
			for (slot, &(j, w)) in accum.iter().take(4).enumerate() {
				out_j[slot] = j;
				out_w[slot] = w;
				sum += w;
			}
			if sum > 1e-6 {
				let inv = 1.0 / sum;
				for w in &mut out_w {
					*w *= inv;
				}
			} else {
				out_w[0] = 1.0;
			}
			(out_j, out_w)
		};

		let base_has_skin = base.submeshes.iter().any(|bsm| {
			bsm.joints.len() == bsm.positions.len()
				&& bsm.weights.len() == bsm.positions.len()
				&& !bsm.positions.is_empty()
		});

		let closest_attrs = |p: [f32; 3], fallback_n: [f32; 3], fallback_c: [f32; 3]| -> ([f32; 3], [f32; 3], Option<([u16; 4], [f32; 4])>) {
			let mut best_dist_sq = f32::INFINITY;
			let mut best_normal = fallback_n;
			let mut best_color = fallback_c;
			let mut best_skin: Option<([u16; 4], [f32; 4])> = None;

			for (bsm_idx, bsm) in base.submeshes.iter().enumerate() {
				let bnorms = &base_normals[bsm_idx];
				let has_colors = bsm.colors.len() == bsm.positions.len();
				let has_skin = bsm.joints.len() == bsm.positions.len() && bsm.weights.len() == bsm.positions.len();
				for tri in &bsm.indices {
					let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
					if i0 >= bsm.positions.len() || i1 >= bsm.positions.len() || i2 >= bsm.positions.len() {
						continue;
					}
					let (a, b, c) = (bsm.positions[i0], bsm.positions[i1], bsm.positions[i2]);
					// Quick AABB lower bound reject
					let dx = if p[0] < a[0].min(b[0]).min(c[0]) {
						a[0].min(b[0]).min(c[0]) - p[0]
					} else if p[0] > a[0].max(b[0]).max(c[0]) {
						p[0] - a[0].max(b[0]).max(c[0])
					} else {
						0.0
					};
					if dx * dx >= best_dist_sq {
						continue;
					}
					let dy = if p[1] < a[1].min(b[1]).min(c[1]) {
						a[1].min(b[1]).min(c[1]) - p[1]
					} else if p[1] > a[1].max(b[1]).max(c[1]) {
						p[1] - a[1].max(b[1]).max(c[1])
					} else {
						0.0
					};
					if dx * dx + dy * dy >= best_dist_sq {
						continue;
					}

					let ab = sub(b, a);
					let ac = sub(c, a);
					let ap = sub(p, a);
					let d1 = dot(ab, ap);
					let d2 = dot(ac, ap);
					let (q, b0, b1, b2) = if d1 <= 0.0 && d2 <= 0.0 {
						(a, 1.0, 0.0, 0.0)
					} else {
						let bp = sub(p, b);
						let d3 = dot(ab, bp);
						let d4 = dot(ac, bp);
						if d3 >= 0.0 && d4 <= d3 {
							(b, 0.0, 1.0, 0.0)
						} else {
							let vc = d1 * d4 - d3 * d2;
							if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
								let v = d1 / (d1 - d3);
								(add(a, mul(ab, v)), 1.0 - v, v, 0.0)
							} else {
								let cp = sub(p, c);
								let d5 = dot(ab, cp);
								let d6 = dot(ac, cp);
								if d6 >= 0.0 && d5 <= d6 {
									(c, 0.0, 0.0, 1.0)
								} else {
									let vb = d5 * d2 - d1 * d6;
									if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
										let u = d2 / (d2 - d6);
										(add(a, mul(ac, u)), 1.0 - u, 0.0, u)
									} else {
										let va = d3 * d6 - d5 * d4;
										if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
											let u = (d4 - d3) / ((d4 - d3) + (d5 - d6));
											(add(b, mul(sub(c, b), u)), 0.0, 1.0 - u, u)
										} else {
											let denom = 1.0 / (va + vb + vc);
											let v = vb * denom;
											let u = vc * denom;
											(add(a, add(mul(ab, v), mul(ac, u))), 1.0 - v - u, v, u)
										}
									}
								}
							}
						}
					};

					let delta = sub(q, p);
					let dist_sq = dot(delta, delta);
					if dist_sq < best_dist_sq {
						best_dist_sq = dist_sq;
						let na = bnorms[i0];
						let nb = bnorms[i1];
						let nc = bnorms[i2];
						best_normal = norm(add(mul(na, b0), add(mul(nb, b1), mul(nc, b2))));
						if has_colors {
							let ca = bsm.colors[i0];
							let cb = bsm.colors[i1];
							let cc = bsm.colors[i2];
							best_color = add(mul(ca, b0), add(mul(cb, b1), mul(cc, b2)));
						}
						if has_skin {
							best_skin = Some(merge_barycentric_skin(
								bsm.joints[i0],
								bsm.weights[i0],
								bsm.joints[i1],
								bsm.weights[i1],
								bsm.joints[i2],
								bsm.weights[i2],
								b0,
								b1,
								b2,
							));
						} else {
							best_skin = None;
						}
					}
				}
			}

			(best_normal, best_color, best_skin)
		};

		let new_submeshes = self
			.submeshes
			.iter()
			.map(|sm| {
				let mut out = sm.clone();
				if !sm.instance_transforms.is_empty() {
					let has_existing_n = sm.instance_normals.len() == sm.instance_transforms.len();
					let has_existing_c = sm.instance_colors.len() == sm.instance_transforms.len();
					let mut out_inst_normals = if nw > 0.0 {
						Vec::with_capacity(sm.instance_transforms.len())
					} else {
						sm.instance_normals.clone()
					};
					let mut out_inst_colors = if cw > 0.0 {
						Vec::with_capacity(sm.instance_transforms.len())
					} else {
						sm.instance_colors.clone()
					};
					for (idx, transform) in sm.instance_transforms.iter().enumerate() {
						let m = &transform.0;
						// `Mat4` is row-major: translation is column 3, `Frame.tangent` (outward normal) is column 1.
						let p = [m[3], m[7], m[11]];
						let cur_n = if has_existing_n {
							norm(sm.instance_normals[idx])
						} else {
							norm([m[1], m[5], m[9]])
						};
						let cur_c = if has_existing_c {
							sm.instance_colors[idx]
						} else {
							[1.0, 1.0, 1.0]
						};
						let (best_normal, best_color, _) = closest_attrs(p, cur_n, cur_c);
						if nw > 0.0 {
							out_inst_normals.push(norm(add(mul(cur_n, 1.0 - nw), mul(best_normal, nw))));
						}
						if cw > 0.0 {
							out_inst_colors.push(add(mul(cur_c, 1.0 - cw), mul(best_color, cw)));
						}
					}
					out.instance_normals = out_inst_normals;
					out.instance_colors = out_inst_colors;
				} else {
					let mut out_normals = if sm.normals.len() == sm.positions.len() {
						sm.normals.clone()
					} else {
						Self::compute_smooth_normals(&sm.positions, &sm.indices)
					};
					let mut out_colors = if sm.colors.len() == sm.positions.len() {
						sm.colors.clone()
					} else {
						vec![[1.0, 1.0, 1.0]; sm.positions.len()]
					};

					let transfer_skin = base_has_skin && sm.joints.is_empty();
					let mut out_joints = if transfer_skin {
						vec![[0u16; 4]; sm.positions.len()]
					} else {
						Vec::new()
					};
					let mut out_weights = if transfer_skin {
						vec![[1.0f32, 0.0, 0.0, 0.0]; sm.positions.len()]
					} else {
						Vec::new()
					};
					let mut any_skin_transferred = false;

					for (vi, p) in sm.positions.iter().copied().enumerate() {
						let cur_n = out_normals[vi];
						let cur_c = out_colors[vi];
						let (best_normal, best_color, best_skin) = closest_attrs(p, cur_n, cur_c);
						if nw > 0.0 {
							out_normals[vi] = norm(add(mul(cur_n, 1.0 - nw), mul(best_normal, nw)));
						}
						if cw > 0.0 {
							out_colors[vi] = add(mul(cur_c, 1.0 - cw), mul(best_color, cw));
						}
						if transfer_skin {
							if let Some((js, ws)) = best_skin {
								out_joints[vi] = js;
								out_weights[vi] = ws;
								any_skin_transferred = true;
							}
						}
					}

					if nw > 0.0 {
						out.normals = out_normals;
						out.material.transferred_normals = true;
					}
					if cw > 0.0 {
						out.colors = out_colors;
					}
					if transfer_skin && any_skin_transferred {
						out.joints = out_joints;
						out.weights = out_weights;
					}
				}
				if nw > 0.0 {
					out.material.transferred_normals = true;
				}
				out
			})
			.collect();

		Self { submeshes: new_submeshes, joints: self.joints.clone(), skins: self.skins.clone(), placements: self.placements.clone() }
	}

	fn auto_skin_vertex(p: [f32; 3], joints: &[JointDef], sharp: f32) -> ([u16; 4], [f32; 4]) {
		let mut best = [(0u16, 0.0f32); 4];
		for (ji, j) in joints.iter().enumerate() {
			let a = if j.parent >= 0 && (j.parent as usize) < joints.len() {
				joints[j.parent as usize].position
			} else {
				j.position
			};
			let ab = [j.position[0] - a[0], j.position[1] - a[1], j.position[2] - a[2]];
			let ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
			let len_sq = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
			let t = if len_sq > 1e-10 {
				((ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / len_sq).clamp(0.0, 1.0)
			} else {
				0.0
			};
			let dx = ap[0] - ab[0] * t;
			let dy = ap[1] - ab[1] * t;
			let dz = ap[2] - ab[2] * t;
			let d2 = dx * dx + dy * dy + dz * dz;
			let r = j.radius.max(0.04);
			let w = (-sharp * d2 / (r * r)).exp();
			if w > best[3].1 {
				best[3] = (ji as u16, w);
				for k in (0..3).rev() {
					if best[k + 1].1 > best[k].1 {
						best.swap(k, k + 1);
					}
				}
			}
		}
		let sum = best[0].1 + best[1].1 + best[2].1 + best[3].1;
		if sum > 1e-8 {
			(
				[best[0].0, best[1].0, best[2].0, best[3].0],
				[best[0].1 / sum, best[1].1 / sum, best[2].1 / sum, best[3].1 / sum],
			)
		} else {
			([0, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
		}
	}

	/// Binds `joints` to `self`, preserving any explicit per-vertex joint weights and
	/// auto-skinning any unskinned submeshes via distance to each bone segment.
	pub fn skin(&self, joints: &[JointDef], sharpness: f32) -> Self {
		if joints.is_empty() {
			return self.clone();
		}
		let max_j = joints.len().saturating_sub(1) as u16;
		let sharp = sharpness.max(0.01);

		let new_submeshes = self
			.submeshes
			.iter()
			.map(|sm| {
				let mut out = sm.clone();
				if sm.joints.len() == sm.positions.len() && sm.weights.len() == sm.positions.len() {
					for (js, ws) in out.joints.iter_mut().zip(out.weights.iter_mut()) {
						for k in 0..4 {
							js[k] = js[k].min(max_j);
							if !ws[k].is_finite() || ws[k] < 0.0 {
								ws[k] = 0.0;
							}
						}
						let sum = ws[0] + ws[1] + ws[2] + ws[3];
						if sum > 1e-8 {
							for w in ws.iter_mut() {
								*w /= sum;
							}
						} else {
							*ws = [1.0, 0.0, 0.0, 0.0];
						}
					}
					out.skin_index = Some(0);
					return out;
				}

				let mut out_joints = Vec::with_capacity(sm.positions.len());
				let mut out_weights = Vec::with_capacity(sm.positions.len());
				for &p in &sm.positions {
					let (js, ws) = Self::auto_skin_vertex(p, joints, sharp);
					out_joints.push(js);
					out_weights.push(ws);
				}
				out.joints = out_joints;
				out.weights = out_weights;
				out.skin_index = Some(0);
				out
			})
			.collect();

		Self {
			submeshes: new_submeshes,
			joints: joints.to_vec(),
			skins: vec![SkinDef {
				name: None,
				joints: joints.to_vec(),
				poses: Vec::new(),
				bind_transform: Mat4::identity(),
			}],
			placements: self.placements.clone(),
		}
	}

	/// Assigns explicit per-vertex skin weights via `resolve(position, part_name, zone_name)`.
	/// Returning an empty `Vec` falls back to automatic distance-based skinning for that vertex.
	pub fn skin_with_weights<F, E>(&self, joints: &[JointDef], sharpness: f32, mut resolve: F) -> std::result::Result<Self, E>
	where
		F: FnMut([f32; 3], &str, &str) -> std::result::Result<Vec<(u16, f32)>, E>,
	{
		if joints.is_empty() {
			return Ok(self.clone());
		}
		let max_j = joints.len().saturating_sub(1) as u16;
		let sharp = sharpness.max(0.01);

		let mut new_submeshes = Vec::with_capacity(self.submeshes.len());
		for sm in &self.submeshes {
			let mut out = sm.clone();
			let part_name = sm.material.name.as_deref().unwrap_or("");
			let mut vert_zones: Vec<&str> = vec![""; sm.positions.len()];
			if !sm.zones.is_empty() {
				for zr in &sm.zones {
					for &[start, end] in &zr.ranges {
						let start = start.min(sm.indices.len());
						let end = end.min(sm.indices.len());
						for tri in &sm.indices[start..end] {
							for &vi in tri {
								let idx = vi as usize;
								if idx < vert_zones.len() && vert_zones[idx].is_empty() {
									vert_zones[idx] = zr.name.as_str();
								}
							}
						}
					}
				}
			}
			let mut out_joints = Vec::with_capacity(sm.positions.len());
			let mut out_weights = Vec::with_capacity(sm.positions.len());
			for (vi, &p) in sm.positions.iter().enumerate() {
				let entries = resolve(p, part_name, vert_zones[vi])?;
				if entries.is_empty() {
					let (js, ws) = Self::auto_skin_vertex(p, joints, sharp);
					out_joints.push(js);
					out_weights.push(ws);
					continue;
				}
				let mut best = [(0u16, 0.0f32); 4];
				for (j_idx, w) in entries {
					if !w.is_finite() || w <= 0.0 {
						continue;
					}
					let j_clamped = j_idx.min(max_j);
					if w > best[3].1 {
						best[3] = (j_clamped, w);
						for k in (0..3).rev() {
							if best[k + 1].1 > best[k].1 {
								best.swap(k, k + 1);
							}
						}
					}
				}
				let sum = best[0].1 + best[1].1 + best[2].1 + best[3].1;
				if sum > 1e-8 {
					out_joints.push([best[0].0, best[1].0, best[2].0, best[3].0]);
					out_weights.push([best[0].1 / sum, best[1].1 / sum, best[2].1 / sum, best[3].1 / sum]);
				} else {
					let (js, ws) = Self::auto_skin_vertex(p, joints, sharp);
					out_joints.push(js);
					out_weights.push(ws);
				}
			}
			out.joints = out_joints;
			out.weights = out_weights;
			out.skin_index = Some(0);
			new_submeshes.push(out);
		}

		Ok(Self {
			submeshes: new_submeshes,
			joints: joints.to_vec(),
			skins: vec![SkinDef {
				name: None,
				joints: joints.to_vec(),
				poses: Vec::new(),
				bind_transform: Mat4::identity(),
			}],
			placements: self.placements.clone(),
		})
	}

	/// Appends joint pose overrides to every skin attached to this surface.
	pub fn with_pose(&self, poses: &[JointPoseOverride]) -> Self {
		if poses.is_empty() {
			return self.clone();
		}
		let mut skins = if !self.skins.is_empty() {
			self.skins.clone()
		} else if !self.joints.is_empty() {
			vec![SkinDef {
				name: None,
				joints: self.joints.clone(),
				poses: Vec::new(),
				bind_transform: Mat4::identity(),
			}]
		} else {
			Vec::new()
		};
		for skin in &mut skins {
			skin.poses.extend(poses.iter().cloned());
		}
		let mut placements = self.placements.clone();
		for placement in &mut placements {
			placement.poses.extend(poses.iter().cloned());
		}
		Self {
			submeshes: self.submeshes.clone(),
			joints: self.joints.clone(),
			skins,
			placements,
		}
	}

	/// Solves analytical 2-bone inverse kinematics for each `(joint, target, pole)` entry
	/// on every skin attached to this surface, appending the resulting intrinsic YXZ
	/// `JointPoseOverride` rotations so they compose cleanly with `pose(...)` and `place(...)`.
	pub fn with_ik(&self, targets: &[JointIkTarget]) -> Self {
		if targets.is_empty() {
			return self.clone();
		}
		let mut skins = if !self.skins.is_empty() {
			self.skins.clone()
		} else if !self.joints.is_empty() {
			vec![SkinDef {
				name: None,
				joints: self.joints.clone(),
				poses: Vec::new(),
				bind_transform: Mat4::identity(),
			}]
		} else {
			Vec::new()
		};
		for skin in &mut skins {
			for ik_target in targets {
				let overrides = solve_two_bone_ik(&skin.joints, &skin.poses, ik_target);
				skin.poses.extend(overrides);
			}
		}
		let mut placements = self.placements.clone();
		for placement in &mut placements {
			placement.ik_targets.extend(targets.iter().cloned());
		}
		Self {
			submeshes: self.submeshes.clone(),
			joints: self.joints.clone(),
			skins,
			placements,
		}
	}

	/// Assigns a name to this surface's skins (if unnamed), typically from an `@asset` function.
	pub fn with_skin_name(&self, name: &str) -> Self {
		let mut out = self.clone();
		if out.skins.is_empty() && !out.joints.is_empty() {
			out.skins.push(SkinDef {
				name: Some(name.to_string()),
				joints: out.joints.clone(),
				poses: Vec::new(),
				bind_transform: Mat4::identity(),
			});
			for sm in &mut out.submeshes {
				if !sm.joints.is_empty() && sm.skin_index.is_none() {
					sm.skin_index = Some(0);
				}
			}
		} else {
			for skin in &mut out.skins {
				if skin.name.is_none() {
					skin.name = Some(name.to_string());
				}
			}
		}
		out
	}

	/// Generates layered concentric shell geometry extruded from `self`.
	///
	/// Uses per-layer height culling so variable-thickness surfaces (for example,
	/// short body fur smoothly ramping into a long mane) automatically emit fewer
	/// layers in thin regions and zero triangles where thickness stays below
	/// `options.prune_threshold`.
	pub fn extrude_shells<'t, C>(
		&self,
		options: &ShellOptions,
		context: &mut C,
		mut thickness_callback: Option<&mut (dyn FnMut(&mut C, [f32; 3], [f32; 3]) -> Result<'t, f32> + '_)>,
		mut deform_callback: Option<
			&mut (dyn FnMut(
				&mut C,
				[f32; 3],
				[f32; 3],
				[f32; 2],
				f32,
				f32,
			) -> Result<'t, ShellVertexSample> + '_),
		>,
	) -> Result<'t, Self> {
		let layer_count = options.layers;
		if layer_count == 0 || self.submeshes.is_empty() {
			return Ok(Self {
				submeshes: Vec::new(),
				joints: self.joints.clone(),
				skins: self.skins.clone(),
				placements: self.placements.clone(),
			});
		}

		let add3 = |a: [f32; 3], b: [f32; 3]| [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
		let mul3 = |a: [f32; 3], s: f32| [a[0] * s, a[1] * s, a[2] * s];
		let dot3 = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
		let normalize3 = |v: [f32; 3]| {
			let len = dot3(v, v).sqrt();
			if len > 1e-8 { mul3(v, 1.0 / len) } else { [0.0, 1.0, 0.0] }
		};
		let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
		let normal_blend = options.normal_transfer.clamp(0.0, 1.0);
		let prune_threshold = options.prune_threshold.max(0.0);

		let mut out_submeshes = Vec::new();

		for base_submesh in &self.submeshes {
			let vertex_count = base_submesh.positions.len();
			if vertex_count == 0 || base_submesh.indices.is_empty() {
				continue;
			}

			let base_normals = if base_submesh.normals.len() == vertex_count {
				base_submesh.normals.iter().map(|n| normalize3(*n)).collect::<Vec<_>>()
			} else {
				Self::compute_smooth_normals(&base_submesh.positions, &base_submesh.indices)
			};

			// Evaluate local shell height once per base vertex.
			let mut vertex_heights = Vec::with_capacity(vertex_count);
			let mut max_height = 0.0f32;
			if let Some(callback) = thickness_callback.as_deref_mut() {
				for vertex_index in 0..vertex_count {
					let height = callback(context, base_submesh.positions[vertex_index], base_normals[vertex_index])?;
					let clamped = height.max(0.0);
					if clamped > max_height {
						max_height = clamped;
					}
					vertex_heights.push(clamped);
				}
			} else {
				let uniform_height = options.thickness.max(0.0);
				max_height = uniform_height;
				vertex_heights.resize(vertex_count, uniform_height);
			}

			if max_height <= prune_threshold && deform_callback.is_none() {
				continue;
			}

			let has_uvs = base_submesh.uvs.len() == vertex_count;
			let has_colors = base_submesh.colors.len() == vertex_count;
			let has_color_texture = base_submesh
				.texture
				.as_ref()
				.is_some_and(|texture| texture.rgb.is_some());
			let has_tangents = base_submesh.tangents.len() == vertex_count;
			let has_biome = base_submesh.biome_weights.len() == vertex_count;
			let has_joints = base_submesh.joints.len() == vertex_count;
			let has_weights = base_submesh.weights.len() == vertex_count;

			for layer_index in 0..layer_count {
				let layer_t = (layer_index + 1) as f32 / layer_count as f32;
				let prev_layer_t = layer_index as f32 / layer_count as f32;
				let layer_height = layer_t * max_height;
				let prev_layer_height = prev_layer_t * max_height;

				// Filter triangles whose local height reaches this layer.
				let mut kept_triangles = Vec::new();
				for triangle in &base_submesh.indices {
					let i0 = triangle[0] as usize;
					let i1 = triangle[1] as usize;
					let i2 = triangle[2] as usize;
					if i0 >= vertex_count || i1 >= vertex_count || i2 >= vertex_count {
						continue;
					}
					let max_triangle_height = vertex_heights[i0].max(vertex_heights[i1]).max(vertex_heights[i2]);
					if max_triangle_height > prune_threshold && max_triangle_height > prev_layer_height {
						kept_triangles.push(*triangle);
					}
				}
				if kept_triangles.is_empty() {
					continue;
				}

				// Compact only vertices referenced by kept triangles.
				let mut remap = vec![u32::MAX; vertex_count];
				let mut positions = Vec::new();
				let mut normals = Vec::new();
				let mut tangents = if has_tangents { Vec::new() } else { Vec::new() };
				let mut colors = Vec::new();
				let mut uvs = if has_uvs { Vec::new() } else { Vec::new() };
				let mut biome_weights = if has_biome { Vec::new() } else { Vec::new() };
				let mut joints = if has_joints { Vec::new() } else { Vec::new() };
				let mut weights = if has_weights { Vec::new() } else { Vec::new() };
				let mut indices = Vec::with_capacity(kept_triangles.len());
				let mut source_indices = Vec::new();

				let ao_multiplier = lerp(options.ao_start, options.ao_end, layer_t);

				for triangle in &kept_triangles {
					let mut out_triangle = [0u32; 3];
					for corner in 0..3 {
						let base_index = triangle[corner] as usize;
						let existing = remap[base_index];
						if existing != u32::MAX {
							out_triangle[corner] = existing;
							continue;
						}

						let new_index = positions.len() as u32;
						remap[base_index] = new_index;
						out_triangle[corner] = new_index;
						source_indices.push(base_index);

						let base_position = base_submesh.positions[base_index];
						let base_normal = base_normals[base_index];
						let base_uv = if has_uvs { base_submesh.uvs[base_index] } else { [0.0, 0.0] };
						let base_color = if has_colors && !has_color_texture {
							base_submesh.colors[base_index]
						} else {
							[1.0, 1.0, 1.0]
						};
						let local_max_height = vertex_heights[base_index];
						let clamped_height = local_max_height.min(layer_height);
						let height_ratio = if max_height > 1e-6 {
							(clamped_height / max_height).clamp(0.0, 1.0)
						} else {
							0.0
						};
						let local_t = if local_max_height > 1e-6 {
							(clamped_height / local_max_height).clamp(0.0, 1.0)
						} else {
							0.0
						};

						let mut position = add3(
							add3(base_position, mul3(base_normal, clamped_height)),
							mul3(options.bias, height_ratio * height_ratio),
						);
						let mut normal = base_normal;
						let mut color = mul3(base_color, ao_multiplier);

						if let Some(callback) = deform_callback.as_deref_mut() {
							let sample = callback(context, position, base_normal, base_uv, layer_t, local_t)?;
							if let Some(sample_position) = sample.position {
								position = sample_position;
							}
							if let Some(sample_normal) = sample.normal {
								normal = normalize3(sample_normal);
							}
							if let Some(sample_color) = sample.color {
								color = mul3(sample_color, ao_multiplier);
							}
						}

						positions.push(position);
						normals.push(normal);
						colors.push(color);
						if has_uvs {
							uvs.push(base_uv);
						}
						if has_tangents {
							tangents.push(base_submesh.tangents[base_index]);
						}
						if has_biome {
							biome_weights.push(base_submesh.biome_weights[base_index]);
						}
						if has_joints {
							joints.push(base_submesh.joints[base_index]);
						}
						if has_weights {
							weights.push(base_submesh.weights[base_index]);
						}
					}
					if options.flip_winding {
						indices.push([out_triangle[0], out_triangle[2], out_triangle[1]]);
					} else {
						indices.push(out_triangle);
					}
				}

				if normal_blend > 0.0 {
					let shell_normals = Self::compute_smooth_normals(&positions, &indices);
					for (vertex_index, shell_normal) in shell_normals.into_iter().enumerate() {
						let target_normal = base_normals[source_indices[vertex_index]];
						let blended = add3(
							mul3(shell_normal, 1.0 - normal_blend),
							mul3(target_normal, normal_blend),
						);
						normals[vertex_index] = normalize3(blended);
					}
				}

				if options.flip_winding {
					for normal in &mut normals {
						*normal = mul3(*normal, -1.0);
					}
				}

				let mut material = base_submesh.material.clone();
				material.name = Some(format!("{}_{:02}", options.name_prefix, layer_index));
				if let Some(alpha_mode) = options.alpha_mode {
					material.alpha_mode = Some(alpha_mode);
				}
				if let (Some(cutoff_start), Some(cutoff_end)) = (options.cutoff_start, options.cutoff_end) {
					material.alpha_cutoff = Some(lerp(cutoff_start, cutoff_end, layer_t).clamp(0.0, 1.0));
				}

				out_submeshes.push(SubMesh {
					positions,
					normals,
					tangents,
					colors,
					uvs,
					biome_weights,
					joints,
					weights,
					skin_index: base_submesh.skin_index,
					indices,
					material,
					texture: base_submesh.texture.clone(),
					sdf_info: None,
					instance_transforms: Vec::new(),
					instance_colors: Vec::new(),
					instance_normals: Vec::new(),
					instance_joints: Vec::new(),
					instance_weights: Vec::new(),
					zones: Vec::new(),
				});
			}
		}

		Ok(Self {
			submeshes: out_submeshes,
			joints: self.joints.clone(),
			skins: self.skins.clone(),
			placements: self.placements.clone(),
		})
	}
}

#[derive(Debug, Clone)]
pub struct ShellOptions {
	pub layers: usize,
	pub thickness: f32,
	pub alpha_mode: Option<AlphaMode>,
	pub cutoff_start: Option<f32>,
	pub cutoff_end: Option<f32>,
	pub ao_start: f32,
	pub ao_end: f32,
	pub normal_transfer: f32,
	pub bias: [f32; 3],
	pub flip_winding: bool,
	pub name_prefix: String,
	pub prune_threshold: f32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ShellVertexSample {
	pub position: Option<[f32; 3]>,
	pub normal: Option<[f32; 3]>,
	pub color: Option<[f32; 3]>,
}

#[cfg(test)]
mod extrude_shells_tests {
	use super::*;

	fn two_quad_surface() -> Surface {
		// Two disjoint triangles: left at x < 0, right at x > 1
		let positions = vec![
			[-1.0, 0.0, 0.0],
			[-0.5, 0.0, 0.0],
			[-0.75, 0.0, 0.5],
			[1.0, 0.0, 0.0],
			[1.5, 0.0, 0.0],
			[1.25, 0.0, 0.5],
		];
		let colors = vec![[1.0, 1.0, 1.0]; 6];
		let indices = vec![[0, 1, 2], [3, 4, 5]];
		let mut surface = Surface::from_mesh(positions, colors, indices);
		surface.submeshes[0].normals = vec![[0.0, 1.0, 0.0]; 6];
		surface.submeshes[0].uvs = vec![[0.0, 0.0]; 6];
		surface
	}

	#[test]
	fn uniform_extrusion_sets_material_and_offsets() {
		let base = two_quad_surface();
		let options = ShellOptions {
			layers: 4,
			thickness: 0.2,
			alpha_mode: Some(AlphaMode::Mask),
			cutoff_start: Some(0.2),
			cutoff_end: Some(0.8),
			ao_start: 0.5,
			ao_end: 1.0,
			normal_transfer: 0.0,
			bias: [0.0, -0.04, 0.0],
			flip_winding: false,
			name_prefix: "fur_layer".to_string(),
			prune_threshold: 0.0,
		};
		let result = base.extrude_shells(&options, &mut (), None, None).expect("extrude should succeed");
		assert_eq!(result.submeshes.len(), 4);
		assert_eq!(result.submeshes[0].material.name.as_deref(), Some("fur_layer_00"));
		assert_eq!(result.submeshes[3].material.name.as_deref(), Some("fur_layer_03"));
		assert_eq!(result.submeshes[0].material.alpha_mode, Some(AlphaMode::Mask));
		// layer_t = 0.25 -> offset 0.05 + bias * 0.0625 = 0.0475
		assert!((result.submeshes[0].positions[0][1] - 0.0475).abs() < 1e-5);
		// layer_t = 1.0 -> offset 0.20 + bias * 1.0 = 0.16
		assert!((result.submeshes[3].positions[0][1] - 0.16).abs() < 1e-5);
		assert!((result.submeshes[0].material.alpha_cutoff.unwrap() - 0.35).abs() < 1e-5);
		assert!((result.submeshes[3].material.alpha_cutoff.unwrap() - 0.80).abs() < 1e-5);
	}

	#[test]
	fn per_layer_height_culling_reduces_thin_region_layers() {
		let base = two_quad_surface();
		let options = ShellOptions {
			layers: 4,
			thickness: 0.0,
			alpha_mode: Some(AlphaMode::Mask),
			cutoff_start: Some(0.1),
			cutoff_end: Some(0.9),
			ao_start: 1.0,
			ao_end: 1.0,
			normal_transfer: 0.0,
			bias: [0.0, 0.0, 0.0],
			flip_winding: false,
			name_prefix: "coat".to_string(),
			prune_threshold: 0.001,
		};
		// Left triangle height = 0.04 (1st layer reaches 0.05 -> emitted only on layer 0).
		// Right triangle height = 0.20 (emitted on all 4 layers).
		let mut height_fn = |_: &mut (), pos: [f32; 3], _normal: [f32; 3]| -> Result<'_, f32> {
			Ok(if pos[0] < 0.0 { 0.04 } else { 0.20 })
		};
		let result = base
			.extrude_shells(&options, &mut (), Some(&mut height_fn), None)
			.expect("extrude with thickness_map should succeed");
		assert_eq!(result.submeshes.len(), 4);
		assert_eq!(result.submeshes[0].indices.len(), 2);
		assert_eq!(result.submeshes[0].positions.len(), 6);
		// Layers 1..3 only contain the right triangle and compact down to 3 vertices.
		assert_eq!(result.submeshes[1].indices.len(), 1);
		assert_eq!(result.submeshes[1].positions.len(), 3);
		assert_eq!(result.submeshes[3].indices.len(), 1);
		assert_eq!(result.submeshes[3].positions.len(), 3);
	}

	#[test]
	fn flip_winding_inverts_triangles_and_normals_for_outlines() {
		let base = two_quad_surface();
		let options = ShellOptions {
			layers: 1,
			thickness: 0.02,
			alpha_mode: None,
			cutoff_start: None,
			cutoff_end: None,
			ao_start: 1.0,
			ao_end: 1.0,
			normal_transfer: 0.0,
			bias: [0.0, 0.0, 0.0],
			flip_winding: true,
			name_prefix: "outline".to_string(),
			prune_threshold: 0.0,
		};
		let result = base.extrude_shells(&options, &mut (), None, None).expect("outline should succeed");
		assert_eq!(result.submeshes[0].indices[0], [0, 2, 1]);
		assert!((result.submeshes[0].normals[0][1] + 1.0).abs() < 1e-5);
	}

	#[test]
	fn two_bone_ik_reaches_reachable_target() {
		let joints = vec![
			JointDef { name: "hip".to_string(), parent: -1, position: [0.0, 0.2, 0.0], radius: 0.1 },
			JointDef { name: "knee".to_string(), parent: 0, position: [0.2, 0.2, -0.1], radius: 0.1 },
			JointDef { name: "ankle".to_string(), parent: 1, position: [0.2, 0.1, -0.3], radius: 0.1 },
		];
		let target = [0.18, 0.02, -0.05];
		let pole = [0.45, 0.25, 0.05];
		let overrides = solve_two_bone_ik(
			&joints,
			&[],
			&JointIkTarget {
				joint: "ankle".to_string(),
				target,
				pole,
				aim: None,
				up: None,
			},
		);
		assert_eq!(overrides.len(), 2);
		let (fk_pos, _) = eval_fk_joints(&joints, &overrides);
		let err = vec3_len(vec3_sub(fk_pos[2], target));
		assert!(err < 1e-3, "IK end-effector error too large: {err} (got {:?})", fk_pos[2]);
	}

	#[test]
	fn two_bone_ik_frog_trace_exact_fk_positions() {
		let joints = vec![
			JointDef { name: "root".into(), parent: -1, position: [0.00, 0.17, 0.00], radius: 0.12 },
			JointDef { name: "pelvis".into(), parent: 0, position: [0.00, 0.165, -0.15], radius: 0.14 },
			JointDef { name: "spine".into(), parent: 1, position: [0.00, 0.19, 0.04], radius: 0.14 },
			JointDef { name: "head".into(), parent: 2, position: [0.00, 0.22, 0.20], radius: 0.24 },
			JointDef { name: "l_shoulder".into(), parent: 2, position: [0.135, 0.185, 0.13], radius: 0.085 },
			JointDef { name: "l_elbow".into(), parent: 4, position: [0.265, 0.140, 0.16], radius: 0.075 },
			JointDef { name: "l_hand".into(), parent: 5, position: [0.325, 0.095, 0.27], radius: 0.145 },
			JointDef { name: "l_hip".into(), parent: 1, position: [0.115, 0.160, -0.15], radius: 0.105 },
			JointDef { name: "l_knee".into(), parent: 7, position: [0.285, 0.145, -0.25], radius: 0.090 },
			JointDef { name: "l_ankle".into(), parent: 8, position: [0.235, 0.095, -0.45], radius: 0.080 },
			JointDef { name: "l_foot".into(), parent: 9, position: [0.325, 0.060, -0.58], radius: 0.185 },
		];
		let mut poses = vec![
			JointPoseOverride { joint: "spine".into(), yaw_deg: 0.0, pitch_deg: -10.0, roll_deg: 0.0 },
			JointPoseOverride { joint: "head".into(), yaw_deg: 12.0, pitch_deg: 4.0, roll_deg: 0.0 },
		];
		let hand_target = [0.17, 0.028, 0.24];
		let hand_pole = [0.38, 0.18, 0.14];
		let ankle_target = [0.19, 0.042, -0.22];
		let ankle_pole = [0.44, 0.25, 0.04];
		let foot_aim = [0.26, 0.028, -0.06];
		let o1 = solve_two_bone_ik(&joints, &poses, &JointIkTarget { joint: "l_hand".into(), target: hand_target, pole: hand_pole, aim: None, up: None });
		poses.extend(o1);
		let o2 = solve_two_bone_ik(&joints, &poses, &JointIkTarget { joint: "l_ankle".into(), target: ankle_target, pole: ankle_pole, aim: Some(foot_aim), up: Some([0.0, 1.0, 0.0]) });
		poses.extend(o2);
		let (fk_pos, _) = eval_fk_joints(&joints, &poses);
		for (j, p) in joints.iter().zip(fk_pos.iter()) {
			eprintln!("  {:<12} -> ({:.4}, {:.4}, {:.4})", j.name, p[0], p[1], p[2]);
		}
		let hand_err = vec3_len(vec3_sub(fk_pos[6], hand_target));
		let ankle_err = vec3_len(vec3_sub(fk_pos[9], ankle_target));
		let aim_dir_want = vec3_norm(vec3_sub(foot_aim, ankle_target));
		let aim_dir_got = vec3_norm(vec3_sub(fk_pos[10], fk_pos[9]));
		let aim_dot = vec3_dot(aim_dir_want, aim_dir_got);
		eprintln!("hand_err={hand_err:.6}  ankle_err={ankle_err:.6}  aim_dot={aim_dot:.6}  l_foot_y={:.4}", fk_pos[10][1]);
		assert!(hand_err < 1e-3, "hand_err={hand_err}");
		assert!(ankle_err < 1e-3, "ankle_err={ankle_err}");
		assert!(aim_dot > 0.999, "aim_dot={aim_dot}");
	}
}

fn vec3_add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
	[a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn vec3_sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
	[a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn vec3_scale(v: [f32; 3], s: f32) -> [f32; 3] {
	[v[0] * s, v[1] * s, v[2] * s]
}

fn vec3_dot(a: [f32; 3], b: [f32; 3]) -> f32 {
	a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn vec3_cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
	[
		a[1] * b[2] - a[2] * b[1],
		a[2] * b[0] - a[0] * b[2],
		a[0] * b[1] - a[1] * b[0],
	]
}

fn vec3_len(v: [f32; 3]) -> f32 {
	vec3_dot(v, v).sqrt()
}

fn vec3_norm(v: [f32; 3]) -> [f32; 3] {
	let l = vec3_len(v);
	if l > 1e-7 {
		vec3_scale(v, 1.0 / l)
	} else {
		[0.0, 0.0, 0.0]
	}
}

fn quat_mul_xyzw(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
	[
		a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
		a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
		a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
		a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
	]
}

fn quat_conj_xyzw(q: [f32; 4]) -> [f32; 4] {
	[-q[0], -q[1], -q[2], q[3]]
}

fn quat_norm_xyzw(q: [f32; 4]) -> [f32; 4] {
	let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
	if l > 1e-7 {
		[q[0] / l, q[1] / l, q[2] / l, q[3] / l]
	} else {
		[0.0, 0.0, 0.0, 1.0]
	}
}

fn quat_rotate_vec3(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
	let qv = [q[0], q[1], q[2]];
	let t = vec3_scale(vec3_cross(qv, v), 2.0);
	vec3_add(vec3_add(v, vec3_scale(t, q[3])), vec3_cross(qv, t))
}

fn quat_from_yxz_deg(yaw_deg: f32, pitch_deg: f32, roll_deg: f32) -> [f32; 4] {
	let (sy, cy) = (yaw_deg.to_radians() * 0.5).sin_cos();
	let (sp, cp) = (pitch_deg.to_radians() * 0.5).sin_cos();
	let (sr, cr) = (roll_deg.to_radians() * 0.5).sin_cos();
	let qy = [0.0, sy, 0.0, cy];
	let qx = [sp, 0.0, 0.0, cp];
	let qz = [0.0, 0.0, sr, cr];
	quat_norm_xyzw(quat_mul_xyzw(quat_mul_xyzw(qy, qx), qz))
}

/// Converts a unit `[x, y, z, w]` quaternion to intrinsic YXZ Euler angles `(yaw, pitch, roll)` in degrees.
fn yxz_deg_from_quat(q: [f32; 4]) -> (f32, f32, f32) {
	let [x, y, z, w] = quat_norm_xyzw(q);
	// Rotation matrix entries for R = Ry(yaw) * Rx(pitch) * Rz(roll)
	let m02 = 2.0 * (x * z + w * y);
	let m10 = 2.0 * (x * y + w * z);
	let m11 = 1.0 - 2.0 * (x * x + z * z);
	let m12 = 2.0 * (y * z - w * x);
	let m22 = 1.0 - 2.0 * (x * x + y * y);
	let m00 = 1.0 - 2.0 * (y * y + z * z);
	let m01 = 2.0 * (x * y - w * z);
	let sp = (-m12).clamp(-1.0, 1.0);
	let pitch = sp.asin();
	let (yaw, roll) = if sp.abs() < 0.99999 {
		(m02.atan2(m22), m10.atan2(m11))
	} else {
		((-m01).atan2(m00), 0.0)
	};
	(yaw.to_degrees(), pitch.to_degrees(), roll.to_degrees())
}

fn quat_from_to(from: [f32; 3], to: [f32; 3]) -> [f32; 4] {
	let f = vec3_norm(from);
	let t = vec3_norm(to);
	let d = vec3_dot(f, t).clamp(-1.0, 1.0);
	if d > 0.999999 {
		return [0.0, 0.0, 0.0, 1.0];
	}
	if d < -0.999999 {
		let fallback = if f[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
		let axis = vec3_norm(vec3_cross(f, fallback));
		return [axis[0], axis[1], axis[2], 0.0];
	}
	let c = vec3_cross(f, t);
	quat_norm_xyzw([c[0], c[1], c[2], 1.0 + d])
}

/// Evaluates forward kinematics for `joints` under `poses` in skin-local space.
fn eval_fk_joints(joints: &[JointDef], poses: &[JointPoseOverride]) -> (Vec<[f32; 3]>, Vec<[f32; 4]>) {
	let n = joints.len();
	let mut local_rot = vec![[0.0f32, 0.0, 0.0, 1.0]; n];
	for pose in poses {
		let key = pose.joint.to_ascii_lowercase();
		for (i, j) in joints.iter().enumerate() {
			if j.name.to_ascii_lowercase() == key {
				let q = quat_from_yxz_deg(pose.yaw_deg, pose.pitch_deg, pose.roll_deg);
				local_rot[i] = quat_norm_xyzw(quat_mul_xyzw(local_rot[i], q));
			}
		}
	}
	let mut world_pos = vec![[0.0f32; 3]; n];
	let mut world_rot = vec![[0.0f32, 0.0, 0.0, 1.0]; n];
	let mut computed = vec![false; n];
	for _ in 0..n {
		let mut progressed = false;
		for i in 0..n {
			if computed[i] {
				continue;
			}
			let parent = joints[i].parent;
			if parent < 0 || parent as usize >= n {
				world_pos[i] = joints[i].position;
				world_rot[i] = local_rot[i];
				computed[i] = true;
				progressed = true;
			} else if computed[parent as usize] {
				let p = parent as usize;
				let local_offset = vec3_sub(joints[i].position, joints[p].position);
				world_pos[i] = vec3_add(world_pos[p], quat_rotate_vec3(world_rot[p], local_offset));
				world_rot[i] = quat_norm_xyzw(quat_mul_xyzw(world_rot[p], local_rot[i]));
				computed[i] = true;
				progressed = true;
			}
		}
		if !progressed {
			break;
		}
	}
	(world_pos, world_rot)
}

/// Closed-form analytical 2-bone IK solver returning root and middle `JointPoseOverride` deltas.
pub fn solve_two_bone_ik(
	joints: &[JointDef],
	poses: &[JointPoseOverride],
	ik_target: &JointIkTarget,
) -> Vec<JointPoseOverride> {
	let target_key = ik_target.joint.to_ascii_lowercase();
	let Some(end_idx) = joints.iter().position(|j| j.name.to_ascii_lowercase() == target_key) else {
		return Vec::new();
	};
	let mid_parent = joints[end_idx].parent;
	if mid_parent < 0 || mid_parent as usize >= joints.len() {
		return Vec::new();
	}
	let mid_idx = mid_parent as usize;
	let root_parent = joints[mid_idx].parent;
	if root_parent < 0 || root_parent as usize >= joints.len() {
		return Vec::new();
	}
	let root_idx = root_parent as usize;

	let (world_pos, world_rot) = eval_fk_joints(joints, poses);
	let p_root = world_pos[root_idx];
	let p_mid = world_pos[mid_idx];
	let p_end = world_pos[end_idx];

	let bone1 = vec3_sub(p_mid, p_root);
	let bone2 = vec3_sub(p_end, p_mid);
	let len1 = vec3_len(bone1);
	let len2 = vec3_len(bone2);
	if len1 < 1e-5 || len2 < 1e-5 {
		return Vec::new();
	}

	let to_target = vec3_sub(ik_target.target, p_root);
	let raw_dist = vec3_len(to_target);
	if raw_dist < 1e-5 {
		return Vec::new();
	}
	let dir = vec3_scale(to_target, 1.0 / raw_dist);
	let min_reach = (len1 - len2).abs() + 1e-4;
	let max_reach = (len1 + len2) - 1e-4;
	let dist = raw_dist.clamp(min_reach, max_reach);

	let cos_alpha = ((len1 * len1 + dist * dist - len2 * len2) / (2.0 * len1 * dist)).clamp(-1.0, 1.0);
	let sin_alpha = (1.0 - cos_alpha * cos_alpha).max(0.0).sqrt();

	let pole_vec = vec3_sub(ik_target.pole, p_root);
	let mut perp = vec3_sub(pole_vec, vec3_scale(dir, vec3_dot(pole_vec, dir)));
	if vec3_len(perp) < 1e-5 {
		perp = vec3_sub(bone1, vec3_scale(dir, vec3_dot(bone1, dir)));
	}
	let bend_axis = vec3_norm(perp);
	if vec3_len(bend_axis) < 1e-5 {
		return Vec::new();
	}

	let p_mid_new = vec3_add(p_root, vec3_scale(vec3_add(vec3_scale(dir, cos_alpha), vec3_scale(bend_axis, sin_alpha)), len1));
	let p_end_new = vec3_add(p_root, vec3_scale(dir, dist));

	let d1_old = vec3_norm(bone1);
	let d1_new = vec3_norm(vec3_sub(p_mid_new, p_root));
	let dq_root_world = quat_from_to(d1_old, d1_new);
	// `eval_fk_joints` right-multiplies pose overrides onto `local_rot[i]`, so the
	// local delta that produces `dq_root_world * world_rot[root]` is:
	//   conj(world_rot[root]) * dq_root_world * world_rot[root]
	let q_root_old = world_rot[root_idx];
	let dq_root_local = quat_norm_xyzw(quat_mul_xyzw(
		quat_conj_xyzw(q_root_old),
		quat_mul_xyzw(dq_root_world, q_root_old),
	));

	let d2_after_root = quat_rotate_vec3(dq_root_world, vec3_norm(bone2));
	let d2_new = vec3_norm(vec3_sub(p_end_new, p_mid_new));
	let dq_mid_world = quat_from_to(d2_after_root, d2_new);
	// After applying `dq_root_world`, `mid` sits at `dq_root_world * world_rot[mid]`.
	let q_mid_after_root = quat_norm_xyzw(quat_mul_xyzw(dq_root_world, world_rot[mid_idx]));
	let dq_mid_local = quat_norm_xyzw(quat_mul_xyzw(
		quat_conj_xyzw(q_mid_after_root),
		quat_mul_xyzw(dq_mid_world, q_mid_after_root),
	));

	let (ry, rp, rr) = yxz_deg_from_quat(dq_root_local);
	let (my, mp, mr) = yxz_deg_from_quat(dq_mid_local);
	let mut out = vec![
		JointPoseOverride {
			joint: joints[root_idx].name.clone(),
			yaw_deg: ry,
			pitch_deg: rp,
			roll_deg: rr,
		},
		JointPoseOverride {
			joint: joints[mid_idx].name.clone(),
			yaw_deg: my,
			pitch_deg: mp,
			roll_deg: mr,
		},
	];

	if let Some(aim_target) = ik_target.aim {
		if let Some(child_idx) = joints.iter().position(|j| j.parent == end_idx as i32) {
			let mut next_poses = poses.to_vec();
			next_poses.extend(out.iter().cloned());
			let (pos_after, rot_after) = eval_fk_joints(joints, &next_poses);
			let child_vec = vec3_sub(pos_after[child_idx], pos_after[end_idx]);
			let aim_vec = vec3_sub(aim_target, pos_after[end_idx]);
			if vec3_len(child_vec) > 1e-5 && vec3_len(aim_vec) > 1e-5 {
				let aim_dir = vec3_norm(aim_vec);
				let mut dq_end_world = quat_from_to(vec3_norm(child_vec), aim_dir);
				let q_end_old = rot_after[end_idx];
				if let Some(want_up) = ik_target.up {
					let q_aimed = quat_norm_xyzw(quat_mul_xyzw(dq_end_world, q_end_old));
					let cur_up = quat_rotate_vec3(q_aimed, [0.0, 1.0, 0.0]);
					let cur_perp = vec3_sub(cur_up, vec3_scale(aim_dir, vec3_dot(cur_up, aim_dir)));
					let want_perp = vec3_sub(want_up, vec3_scale(aim_dir, vec3_dot(want_up, aim_dir)));
					if vec3_len(cur_perp) > 1e-5 && vec3_len(want_perp) > 1e-5 {
						let dq_twist = quat_from_to(vec3_norm(cur_perp), vec3_norm(want_perp));
						dq_end_world = quat_norm_xyzw(quat_mul_xyzw(dq_twist, dq_end_world));
					}
				}
				let dq_end_local = quat_norm_xyzw(quat_mul_xyzw(
					quat_conj_xyzw(q_end_old),
					quat_mul_xyzw(dq_end_world, q_end_old),
				));
				let (ey, ep, er) = yxz_deg_from_quat(dq_end_local);
				out.push(JointPoseOverride {
					joint: joints[end_idx].name.clone(),
					yaw_deg: ey,
					pitch_deg: ep,
					roll_deg: er,
				});
			}
		}
	}

	out
}

/// Minimal zero-dependency GLB triangle loader used by `Surface::snap_to` when a surface
/// is an `@asset` placement handle (empty `submeshes` in `glbviewer` scene mode).
fn load_placement_glb_triangles(path: &std::path::Path, transform: &Mat4) -> Vec<[[f32; 3]; 3]> {
	let Ok(data) = std::fs::read(path) else {
		return Vec::new();
	};
	let u32_le = |off: usize| -> Option<u32> {
		let s = data.get(off..off + 4)?;
		Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
	};
	if data.len() < 12 || u32_le(0) != Some(0x46546C67) || u32_le(4) != Some(2) {
		return Vec::new();
	}
	let mut off = 12usize;
	let mut json_slice: Option<&str> = None;
	let mut bin: &[u8] = &[];
	while off + 8 <= data.len() {
		let len = u32_le(off).unwrap_or(0) as usize;
		let kind = u32_le(off + 4).unwrap_or(0);
		off += 8;
		let end = (off + len).min(data.len());
		if kind == 0x4E4F534A {
			json_slice = std::str::from_utf8(&data[off..end]).ok();
		} else if kind == 0x004E4942 {
			bin = &data[off..end];
		}
		off = end;
	}
	let Some(json) = json_slice else {
		return Vec::new();
	};
	// Extract the first mesh primitive's POSITION and optional indices accessors directly.
	let find_usize = |hay: &str, key: &str| -> Option<usize> {
		let idx = hay.find(key)?;
		let rest = hay[idx + key.len()..].trim_start();
		let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
		digits.parse().ok()
	};
	let Some(pos_acc) = find_usize(json, "\"POSITION\":") else {
		return Vec::new();
	};
	let indices_acc = json
		.find("\"primitives\"")
		.and_then(|i| find_usize(&json[i..], "\"indices\":"));
	let Some(acc_start) = json.find("\"accessors\":[") else {
		return Vec::new();
	};
	let Some(bv_start) = json.find("\"bufferViews\":[") else {
		return Vec::new();
	};
	let split_objects = |s: &str| -> Vec<String> {
		let mut out = Vec::new();
		let mut depth = 0i32;
		let mut obj_start = None;
		for (i, ch) in s.char_indices() {
			match ch {
				'{' => {
					if depth == 0 {
						obj_start = Some(i);
					}
					depth += 1;
				},
				'}' => {
					depth -= 1;
					if depth == 0 {
						if let Some(st) = obj_start {
							out.push(s[st..=i].to_string());
						}
						obj_start = None;
					}
				},
				']' if depth == 0 => break,
				_ => {},
			}
		}
		out
	};
	let accessors = split_objects(&json[acc_start + "\"accessors\":[".len()..]);
	let buffer_views = split_objects(&json[bv_start + "\"bufferViews\":[".len()..]);
	let read_acc_span = |acc_idx: usize| -> Option<(usize, usize, usize, usize)> {
		let acc = accessors.get(acc_idx)?;
		let bv_idx = find_usize(acc, "\"bufferView\":")?;
		let bv = buffer_views.get(bv_idx)?;
		let count = find_usize(acc, "\"count\":")?;
		let comp_ty = find_usize(acc, "\"componentType\":").unwrap_or(5126);
		let base = find_usize(bv, "\"byteOffset\":").unwrap_or(0)
			+ find_usize(acc, "\"byteOffset\":").unwrap_or(0);
		let stride = find_usize(bv, "\"byteStride\":").unwrap_or(0);
		Some((base, count, comp_ty, stride))
	};
	let Some((p_base, p_count, _, p_stride_raw)) = read_acc_span(pos_acc) else {
		return Vec::new();
	};
	let p_stride = if p_stride_raw == 0 { 12 } else { p_stride_raw };
	let f32_le = |o: usize| -> Option<f32> {
		let s = bin.get(o..o + 4)?;
		Some(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
	};
	let mut positions = Vec::with_capacity(p_count);
	for i in 0..p_count {
		let o = p_base + i * p_stride;
		let (Some(x), Some(y), Some(z)) = (f32_le(o), f32_le(o + 4), f32_le(o + 8)) else {
			return Vec::new();
		};
		positions.push(transform.transform_point([x, y, z]));
	}
	let indices: Vec<usize> = match indices_acc.and_then(read_acc_span) {
		Some((i_base, i_count, comp_ty, _)) => {
			let mut out = Vec::with_capacity(i_count);
			match comp_ty {
				5123 => {
					for i in 0..i_count {
						let o = i_base + i * 2;
						if let Some(s) = bin.get(o..o + 2) {
							out.push(u16::from_le_bytes([s[0], s[1]]) as usize);
						}
					}
				},
				5125 => {
					for i in 0..i_count {
						let o = i_base + i * 4;
						if let Some(s) = bin.get(o..o + 4) {
							out.push(u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as usize);
						}
					}
				},
				_ => return Vec::new(),
			}
			out
		},
		None => (0..positions.len()).collect(),
	};
	let mut tris = Vec::with_capacity(indices.len() / 3);
	for chunk in indices.chunks_exact(3) {
		if chunk[0] < positions.len() && chunk[1] < positions.len() && chunk[2] < positions.len() {
			tris.push([positions[chunk[0]], positions[chunk[1]], positions[chunk[2]]]);
		}
	}
	tris
}

struct MeshSdfNode {
	min: [f32; 3],
	max: [f32; 3],
	/// For internal nodes: index of left child (`right = left + 1`)? We store explicit indices.
	left: usize,
	right: usize,
	tri_start: usize,
	tri_end: usize,
}

/// BVH-accelerated signed distance field over a closed triangle `Surface`.
pub struct MeshSdf {
	tris: Vec<[[f32; 3]; 3]>,
	nodes: Vec<MeshSdfNode>,
	pub bounds_min: [f32; 3],
	pub bounds_max: [f32; 3],
	pub representative_color: [f32; 3],
}

impl MeshSdf {
	/// Builds a BVH-backed `MeshSdf` over all submesh triangles of `surface`.
	pub fn from_surface(surface: &Surface) -> Option<Self> {
		let mut tris = Vec::new();
		let mut color_sum = [0.0f64; 3];
		let mut color_count = 0usize;
		for sm in &surface.submeshes {
			for col in &sm.colors {
				color_sum[0] += col[0] as f64;
				color_sum[1] += col[1] as f64;
				color_sum[2] += col[2] as f64;
				color_count += 1;
			}
			for tri in &sm.indices {
				let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
				if i0 >= sm.positions.len() || i1 >= sm.positions.len() || i2 >= sm.positions.len() {
					continue;
				}
				tris.push([sm.positions[i0], sm.positions[i1], sm.positions[i2]]);
			}
		}
		if tris.is_empty() {
			return None;
		}
		let representative_color = if color_count > 0 {
			let inv = 1.0 / color_count as f64;
			[(color_sum[0] * inv) as f32, (color_sum[1] * inv) as f32, (color_sum[2] * inv) as f32]
		} else {
			[0.8, 0.8, 0.8]
		};

		let mut nodes = Vec::with_capacity(tris.len().max(1));
		let tri_count = tris.len();
		Self::build_node(&mut tris, &mut nodes, 0, tri_count);
		let bounds_min = nodes[0].min;
		let bounds_max = nodes[0].max;
		Some(Self {
			tris,
			nodes,
			bounds_min,
			bounds_max,
			representative_color,
		})
	}

	fn tri_bounds(tri: &[[f32; 3]; 3]) -> ([f32; 3], [f32; 3]) {
		let mut mn = tri[0];
		let mut mx = tri[0];
		for p in &tri[1..] {
			for axis in 0..3 {
				mn[axis] = mn[axis].min(p[axis]);
				mx[axis] = mx[axis].max(p[axis]);
			}
		}
		(mn, mx)
	}

	fn build_node(tris: &mut [[[f32; 3]; 3]], nodes: &mut Vec<MeshSdfNode>, start: usize, end: usize) -> usize {
		let mut mn = [f32::INFINITY; 3];
		let mut mx = [f32::NEG_INFINITY; 3];
		for tri in &tris[start..end] {
			let (tmin, tmax) = Self::tri_bounds(tri);
			for axis in 0..3 {
				mn[axis] = mn[axis].min(tmin[axis]);
				mx[axis] = mx[axis].max(tmax[axis]);
			}
		}
		let node_idx = nodes.len();
		nodes.push(MeshSdfNode {
			min: mn,
			max: mx,
			left: 0,
			right: 0,
			tri_start: start,
			tri_end: end,
		});
		if end - start <= 8 {
			return node_idx;
		}
		let extents = [mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]];
		let axis = if extents[0] >= extents[1] && extents[0] >= extents[2] {
			0
		} else if extents[1] >= extents[2] {
			1
		} else {
			2
		};
		let mid = (start + end) / 2;
		tris[start..end].select_nth_unstable_by(mid - start, |a, b| {
			let ca = (a[0][axis] + a[1][axis] + a[2][axis]) * (1.0 / 3.0);
			let cb = (b[0][axis] + b[1][axis] + b[2][axis]) * (1.0 / 3.0);
			ca.total_cmp(&cb)
		});
		let left = Self::build_node(tris, nodes, start, mid);
		let right = Self::build_node(tris, nodes, mid, end);
		nodes[node_idx].left = left;
		nodes[node_idx].right = right;
		node_idx
	}

	#[inline]
	fn aabb_dist_sq(p: [f32; 3], mn: [f32; 3], mx: [f32; 3]) -> f32 {
		let dx = (mn[0] - p[0]).max(0.0).max(p[0] - mx[0]);
		let dy = (mn[1] - p[1]).max(0.0).max(p[1] - mx[1]);
		let dz = (mn[2] - p[2]).max(0.0).max(p[2] - mx[2]);
		dx * dx + dy * dy + dz * dz
	}

	#[inline]
	fn point_tri_closest(p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> (f32, [f32; 3]) {
		let sub = |u: [f32; 3], v: [f32; 3]| [u[0] - v[0], u[1] - v[1], u[2] - v[2]];
		let dot = |u: [f32; 3], v: [f32; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
		let ab = sub(b, a);
		let ac = sub(c, a);
		let ap = sub(p, a);
		let d1 = dot(ab, ap);
		let d2 = dot(ac, ap);
		let (b0, b1, b2) = if d1 <= 0.0 && d2 <= 0.0 {
			(1.0, 0.0, 0.0)
		} else {
			let bp = sub(p, b);
			let d3 = dot(ab, bp);
			let d4 = dot(ac, bp);
			if d3 >= 0.0 && d4 <= d3 {
				(0.0, 1.0, 0.0)
			} else {
				let vc = d1 * d4 - d3 * d2;
				if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
					let v = d1 / (d1 - d3);
					(1.0 - v, v, 0.0)
				} else {
					let cp = sub(p, c);
					let d5 = dot(ab, cp);
					let d6 = dot(ac, cp);
					if d6 >= 0.0 && d5 <= d6 {
						(0.0, 0.0, 1.0)
					} else {
						let vb = d5 * d2 - d1 * d6;
						if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
							let w = d2 / (d2 - d6);
							(1.0 - w, 0.0, w)
						} else {
							let va = d3 * d6 - d5 * d4;
							if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
								let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
								(0.0, 1.0 - w, w)
							} else {
								let denom = 1.0 / (va + vb + vc);
								let v = vb * denom;
								let w = vc * denom;
								(1.0 - v - w, v, w)
							}
						}
					}
				}
			}
		};
		let q = [
			a[0] * b0 + b[0] * b1 + c[0] * b2,
			a[1] * b0 + b[1] * b1 + c[1] * b2,
			a[2] * b0 + b[2] * b1 + c[2] * b2,
		];
		let dx = q[0] - p[0];
		let dy = q[1] - p[1];
		let dz = q[2] - p[2];
		(dx * dx + dy * dy + dz * dz, q)
	}

	#[inline]
	fn point_tri_dist_sq(p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f32 {
		Self::point_tri_closest(p, a, b, c).0
	}

	/// Finds the closest point `(position, face_normal, distance)` on any triangle of the mesh.
	pub fn closest_point(&self, p: [f32; 3]) -> ([f32; 3], [f32; 3], f32) {
		let mut best_sq = f32::INFINITY;
		let mut best_pt = p;
		let mut best_n = [0.0f32, 1.0, 0.0];
		let mut stack = [0usize; 64];
		let mut sp = 1usize;
		while sp > 0 {
			sp -= 1;
			let node = &self.nodes[stack[sp]];
			if Self::aabb_dist_sq(p, node.min, node.max) >= best_sq {
				continue;
			}
			if node.left == 0 && node.right == 0 {
				for tri in &self.tris[node.tri_start..node.tri_end] {
					let (d_sq, q) = Self::point_tri_closest(p, tri[0], tri[1], tri[2]);
					if d_sq < best_sq {
						best_sq = d_sq;
						best_pt = q;
						let e1 = [tri[1][0] - tri[0][0], tri[1][1] - tri[0][1], tri[1][2] - tri[0][2]];
						let e2 = [tri[2][0] - tri[0][0], tri[2][1] - tri[0][1], tri[2][2] - tri[0][2]];
						let nx = e1[1] * e2[2] - e1[2] * e2[1];
						let ny = e1[2] * e2[0] - e1[0] * e2[2];
						let nz = e1[0] * e2[1] - e1[1] * e2[0];
						let len = (nx * nx + ny * ny + nz * nz).sqrt();
						if len > 1e-8 {
							best_n = [nx / len, ny / len, nz / len];
						}
					}
				}
			} else {
				let dl = Self::aabb_dist_sq(p, self.nodes[node.left].min, self.nodes[node.left].max);
				let dr = Self::aabb_dist_sq(p, self.nodes[node.right].min, self.nodes[node.right].max);
				if dl < dr {
					if dr < best_sq && sp < stack.len() {
						stack[sp] = node.right;
						sp += 1;
					}
					if dl < best_sq && sp < stack.len() {
						stack[sp] = node.left;
						sp += 1;
					}
				} else {
					if dl < best_sq && sp < stack.len() {
						stack[sp] = node.left;
						sp += 1;
					}
					if dr < best_sq && sp < stack.len() {
						stack[sp] = node.right;
						sp += 1;
					}
				}
			}
		}
		(best_pt, best_n, best_sq.sqrt())
	}

	/// Computes exact unsigned Euclidean distance from `p` to the closest triangle.
	pub fn unsigned_distance(&self, p: [f32; 3]) -> f32 {
		let mut best_sq = f32::INFINITY;
		let mut stack = [0usize; 64];
		let mut sp = 1usize;
		while sp > 0 {
			sp -= 1;
			let node = &self.nodes[stack[sp]];
			if Self::aabb_dist_sq(p, node.min, node.max) >= best_sq {
				continue;
			}
			if node.left == 0 && node.right == 0 {
				for tri in &self.tris[node.tri_start..node.tri_end] {
					let d_sq = Self::point_tri_dist_sq(p, tri[0], tri[1], tri[2]);
					if d_sq < best_sq {
						best_sq = d_sq;
					}
				}
			} else {
				let dl = Self::aabb_dist_sq(p, self.nodes[node.left].min, self.nodes[node.left].max);
				let dr = Self::aabb_dist_sq(p, self.nodes[node.right].min, self.nodes[node.right].max);
				// Push farther child first so closer child is popped next for tighter pruning.
				if dl < dr {
					if dr < best_sq && sp < stack.len() {
						stack[sp] = node.right;
						sp += 1;
					}
					if dl < best_sq && sp < stack.len() {
						stack[sp] = node.left;
						sp += 1;
					}
				} else {
					if dl < best_sq && sp < stack.len() {
						stack[sp] = node.left;
						sp += 1;
					}
					if dr < best_sq && sp < stack.len() {
						stack[sp] = node.right;
						sp += 1;
					}
				}
			}
		}
		best_sq.sqrt()
	}

	#[inline]
	fn ray_aabb_hit(o: [f32; 3], inv_d: [f32; 3], mn: [f32; 3], mx: [f32; 3]) -> bool {
		let tx1 = (mn[0] - o[0]) * inv_d[0];
		let tx2 = (mx[0] - o[0]) * inv_d[0];
		let mut tmin = tx1.min(tx2);
		let mut tmax = tx1.max(tx2);
		let ty1 = (mn[1] - o[1]) * inv_d[1];
		let ty2 = (mx[1] - o[1]) * inv_d[1];
		tmin = tmin.max(ty1.min(ty2));
		tmax = tmax.min(ty1.max(ty2));
		let tz1 = (mn[2] - o[2]) * inv_d[2];
		let tz2 = (mx[2] - o[2]) * inv_d[2];
		tmin = tmin.max(tz1.min(tz2));
		tmax = tmax.min(tz1.max(tz2));
		tmax >= tmin.max(0.0)
	}

	fn count_ray_hits(&self, o: [f32; 3], dir: [f32; 3]) -> usize {
		let inv_d = [1.0 / dir[0], 1.0 / dir[1], 1.0 / dir[2]];
		let sub = |u: [f32; 3], v: [f32; 3]| [u[0] - v[0], u[1] - v[1], u[2] - v[2]];
		let dot = |u: [f32; 3], v: [f32; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
		let cross = |u: [f32; 3], v: [f32; 3]| [
			u[1] * v[2] - u[2] * v[1],
			u[2] * v[0] - u[0] * v[2],
			u[0] * v[1] - u[1] * v[0],
		];
		let mut hits = 0usize;
		let mut stack = [0usize; 64];
		let mut sp = 1usize;
		while sp > 0 {
			sp -= 1;
			let node = &self.nodes[stack[sp]];
			if !Self::ray_aabb_hit(o, inv_d, node.min, node.max) {
				continue;
			}
			if node.left == 0 && node.right == 0 {
				for tri in &self.tris[node.tri_start..node.tri_end] {
					let e1 = sub(tri[1], tri[0]);
					let e2 = sub(tri[2], tri[0]);
					let h = cross(dir, e2);
					let a = dot(e1, h);
					if a.abs() < 1e-8 {
						continue;
					}
					let f = 1.0 / a;
					let s = sub(o, tri[0]);
					let u = f * dot(s, h);
					if !(0.0..=1.0).contains(&u) {
						continue;
					}
					let q = cross(s, e1);
					let v = f * dot(dir, q);
					if v < 0.0 || u + v > 1.0 {
						continue;
					}
					let t = f * dot(e2, q);
					if t > 1e-6 {
						hits += 1;
					}
				}
			} else if sp + 2 <= stack.len() {
				stack[sp] = node.left;
				stack[sp + 1] = node.right;
				sp += 2;
			}
		}
		hits
	}

	/// Tests whether `p` lies inside the mesh using a 3-ray slightly-tilted parity majority vote.
	pub fn is_inside(&self, p: [f32; 3]) -> bool {
		if p[0] < self.bounds_min[0]
			|| p[0] > self.bounds_max[0]
			|| p[1] < self.bounds_min[1]
			|| p[1] > self.bounds_max[1]
			|| p[2] < self.bounds_min[2]
			|| p[2] > self.bounds_max[2]
		{
			return false;
		}
		let dirs = [
			[0.9999999, 0.0003713, 0.0002317],
			[0.0003119, 0.9999999, 0.0001931],
			[0.0002917, 0.0001733, 0.9999999],
		];
		let mut odd = 0usize;
		for d in dirs {
			if self.count_ray_hits(p, d) % 2 == 1 {
				odd += 1;
			}
		}
		odd >= 2
	}

	/// Evaluates the signed Euclidean distance from `p` (negative inside, positive outside).
	pub fn signed_distance(&self, p: [f32; 3]) -> f32 {
		let d = self.unsigned_distance(p);
		if self.is_inside(p) { -d } else { d }
	}
}

#[cfg(test)]
mod mesh_sdf_tests {
	use super::*;

	#[test]
	fn box_mesh_sdf_sign_and_distance() {
		// Closed axis-aligned box [-1, 1]^3 built from 12 triangles with outward winding.
		let v = [
			[-1.0, -1.0, -1.0],
			[1.0, -1.0, -1.0],
			[1.0, 1.0, -1.0],
			[-1.0, 1.0, -1.0],
			[-1.0, -1.0, 1.0],
			[1.0, -1.0, 1.0],
			[1.0, 1.0, 1.0],
			[-1.0, 1.0, 1.0],
		];
		let idx = [
			[4, 5, 6], [4, 6, 7],
			[1, 0, 3], [1, 3, 2],
			[5, 1, 2], [5, 2, 6],
			[0, 4, 7], [0, 7, 3],
			[7, 6, 2], [7, 2, 3],
			[0, 1, 5], [0, 5, 4],
		];
		let surf = Surface::from_mesh(v.to_vec(), vec![[0.5, 0.5, 0.5]; 8], idx.to_vec());
		let sdf = MeshSdf::from_surface(&surf).expect("MeshSdf builds");
		assert!((sdf.signed_distance([0.0, 0.0, 0.0]) + 1.0).abs() < 1e-4);
		assert!((sdf.signed_distance([1.5, 0.0, 0.0]) - 0.5).abs() < 1e-4);
		assert!(sdf.signed_distance([1.0, 0.0, 0.0]).abs() < 1e-4);
		assert!(sdf.signed_distance([0.2, -0.3, 0.4]) < 0.0);

		let (pt, n, dist) = sdf.closest_point([1.5, 0.1, -0.2]);
		assert!((dist - 0.5).abs() < 1e-4);
		assert!((pt[0] - 1.0).abs() < 1e-4);
		assert!((pt[1] - 0.1).abs() < 1e-4);
		assert!((pt[2] + 0.2).abs() < 1e-4);
		assert!(n[0] > 0.99);
	}
}

impl Surface {
	/// Extrudes closed open-boundary loops whose centroids fall inside `[min_bound, max_bound]`
	/// inward along `-dir` (where `dir` is `direction` if non-zero, else the loop's average
	/// vertex normal) by `depth`, optionally shrinking toward each loop centroid by `inset`
	/// over `steps` segments, and optionally capping the innermost ring.
	#[allow(clippy::too_many_arguments)]
	pub fn extrude_loop(
		&self,
		depth: f32,
		inset: f32,
		steps: usize,
		direction: [f32; 3],
		cap: bool,
		min_bound: [f32; 3],
		max_bound: [f32; 3],
	) -> Surface {
		let steps = steps.max(1);
		let dir_len = (direction[0] * direction[0]
			+ direction[1] * direction[1]
			+ direction[2] * direction[2])
			.sqrt();
		let fixed_dir = if dir_len > 1e-6 {
			Some([
				direction[0] / dir_len,
				direction[1] / dir_len,
				direction[2] / dir_len,
			])
		} else {
			None
		};

		let out_submeshes = self
			.submeshes
			.iter()
			.map(|sm| {
				if sm.positions.is_empty() || sm.indices.is_empty() {
					return sm.clone();
				}
				let nv = sm.positions.len();
				let has_normals = sm.normals.len() == nv;
				let has_tangents = sm.tangents.len() == nv;
				let has_colors = sm.colors.len() == nv;
				let has_uvs = sm.uvs.len() == nv;
				let has_biome = sm.biome_weights.len() == nv;
				let has_joints = sm.joints.len() == nv;
				let has_weights = sm.weights.len() == nv;

				// Collect directed boundary edges (u -> v where v -> u is absent).
				let mut directed: std::collections::HashSet<(u32, u32)> =
					std::collections::HashSet::with_capacity(sm.indices.len() * 3);
				for &[a, b, c] in &sm.indices {
					directed.insert((a, b));
					directed.insert((b, c));
					directed.insert((c, a));
				}
				let mut next_map: std::collections::HashMap<u32, Vec<u32>> =
					std::collections::HashMap::new();
				for &(u, v) in &directed {
					if !directed.contains(&(v, u)) {
						next_map.entry(u).or_default().push(v);
					}
				}
				if next_map.is_empty() {
					return sm.clone();
				}

				// Trace ordered boundary loops.
				let mut visited: std::collections::HashSet<(u32, u32)> =
					std::collections::HashSet::new();
				let mut loops: Vec<Vec<u32>> = Vec::new();
				let mut start_keys: Vec<u32> = next_map.keys().copied().collect();
				start_keys.sort_unstable();
				for start in start_keys {
					let targets = next_map[&start].clone();
					for first_next in targets {
						if visited.contains(&(start, first_next)) {
							continue;
						}
						let mut ring = vec![start];
						let mut cur = start;
						let mut nxt = first_next;
						let mut guard = 0usize;
						while guard < nv + 4 {
							guard += 1;
							visited.insert((cur, nxt));
							if nxt == start {
								break;
							}
							ring.push(nxt);
							let Some(cands) = next_map.get(&nxt) else {
								break;
							};
							let next_opt = cands
								.iter()
								.copied()
								.find(|&cand| !visited.contains(&(nxt, cand)));
							let Some(nn) = next_opt else {
								break;
							};
							cur = nxt;
							nxt = nn;
						}
						if ring.len() >= 3 {
							loops.push(ring);
						}
					}
				}

				let mut positions = sm.positions.clone();
				let mut normals = sm.normals.clone();
				let mut tangents = sm.tangents.clone();
				let mut colors = sm.colors.clone();
				let mut uvs = sm.uvs.clone();
				let mut biome_weights = sm.biome_weights.clone();
				let mut joints = sm.joints.clone();
				let mut weights = sm.weights.clone();
				let mut indices = sm.indices.clone();

				for ring in loops {
					let k = ring.len();
					let mut center = [0.0f32; 3];
					let mut avg_n = [0.0f32; 3];
					for &vi in &ring {
						let p = sm.positions[vi as usize];
						center[0] += p[0];
						center[1] += p[1];
						center[2] += p[2];
						if has_normals {
							let n = sm.normals[vi as usize];
							avg_n[0] += n[0];
							avg_n[1] += n[1];
							avg_n[2] += n[2];
						}
					}
					let inv_k = 1.0 / k as f32;
					center[0] *= inv_k;
					center[1] *= inv_k;
					center[2] *= inv_k;
					if center[0] < min_bound[0]
						|| center[0] > max_bound[0]
						|| center[1] < min_bound[1]
						|| center[1] > max_bound[1]
						|| center[2] < min_bound[2]
						|| center[2] > max_bound[2]
					{
						continue;
					}
					let dir = if let Some(fd) = fixed_dir {
						fd
					} else {
						let n_len = (avg_n[0] * avg_n[0]
							+ avg_n[1] * avg_n[1]
							+ avg_n[2] * avg_n[2])
							.sqrt();
						if n_len > 1e-6 {
							[avg_n[0] / n_len, avg_n[1] / n_len, avg_n[2] / n_len]
						} else {
							[0.0, 0.0, 1.0]
						}
					};

					let mut prev_ring = ring.clone();
					for step in 1..=steps {
						let t = step as f32 / steps as f32;
						let shrink = (1.0 - inset * t).max(0.05);
						let push = -depth * t;
						let mut next_ring = Vec::with_capacity(k);
						for &orig_vi in &ring {
							let p0 = sm.positions[orig_vi as usize];
							let px = center[0] + (p0[0] - center[0]) * shrink + dir[0] * push;
							let py = center[1] + (p0[1] - center[1]) * shrink + dir[1] * push;
							let pz = center[2] + (p0[2] - center[2]) * shrink + dir[2] * push;
							let new_vi = positions.len() as u32;
							positions.push([px, py, pz]);
							if has_normals {
								// Point collar normals gently inward toward the loop centroid.
								let dx = center[0] - p0[0];
								let dy = center[1] - p0[1];
								let dz = center[2] - p0[2];
								let dl = (dx * dx + dy * dy + dz * dz).sqrt();
								if dl > 1e-6 {
									let n0 = sm.normals[orig_vi as usize];
									let bx = n0[0] * 0.35 + (dx / dl) * 0.65;
									let by = n0[1] * 0.35 + (dy / dl) * 0.65;
									let bz = n0[2] * 0.35 + (dz / dl) * 0.65;
									let bl = (bx * bx + by * by + bz * bz).sqrt().max(1e-6);
									normals.push([bx / bl, by / bl, bz / bl]);
								} else {
									normals.push(sm.normals[orig_vi as usize]);
								}
							}
							if has_tangents {
								tangents.push(sm.tangents[orig_vi as usize]);
							}
							if has_colors {
								colors.push(sm.colors[orig_vi as usize]);
							}
							if has_uvs {
								uvs.push(sm.uvs[orig_vi as usize]);
							}
							if has_biome {
								biome_weights.push(sm.biome_weights[orig_vi as usize]);
							}
							if has_joints {
								joints.push(sm.joints[orig_vi as usize]);
							}
							if has_weights {
								weights.push(sm.weights[orig_vi as usize]);
							}
							next_ring.push(new_vi);
						}

						// Stitch watertight quad collar preserving boundary winding (v -> u).
						for i in 0..k {
							let i_next = (i + 1) % k;
							let u0 = prev_ring[i];
							let v0 = prev_ring[i_next];
							let u1 = next_ring[i];
							let v1 = next_ring[i_next];
							indices.push([v0, u0, u1]);
							indices.push([v0, u1, v1]);
						}
						prev_ring = next_ring;
					}

					if cap {
						let cap_vi = positions.len() as u32;
						let cap_pos = [
							center[0] - dir[0] * depth,
							center[1] - dir[1] * depth,
							center[2] - dir[2] * depth,
						];
						positions.push(cap_pos);
						if has_normals {
							normals.push(dir);
						}
						if has_tangents {
							tangents.push([1.0, 0.0, 0.0, 1.0]);
						}
						if has_colors {
							colors.push(sm.colors[ring[0] as usize]);
						}
						if has_uvs {
							uvs.push(sm.uvs[ring[0] as usize]);
						}
						if has_biome {
							biome_weights.push(sm.biome_weights[ring[0] as usize]);
						}
						if has_joints {
							joints.push(sm.joints[ring[0] as usize]);
						}
						if has_weights {
							weights.push(sm.weights[ring[0] as usize]);
						}
						for i in 0..k {
							let i_next = (i + 1) % k;
							indices.push([prev_ring[i_next], prev_ring[i], cap_vi]);
						}
					}
				}

				SubMesh {
					positions,
					normals,
					tangents,
					colors,
					uvs,
					biome_weights,
					joints,
					weights,
					skin_index: sm.skin_index,
					indices,
					material: sm.material.clone(),
					texture: sm.texture.clone(),
					sdf_info: sm.sdf_info,
					instance_transforms: sm.instance_transforms.clone(),
					instance_colors: sm.instance_colors.clone(),
					instance_normals: sm.instance_normals.clone(),
					instance_joints: sm.instance_joints.clone(),
					instance_weights: sm.instance_weights.clone(),
					zones: sm.zones.clone(),
				}
			})
			.collect();

		Surface {
			submeshes: out_submeshes,
			joints: self.joints.clone(),
			skins: self.skins.clone(),
			placements: self.placements.clone(),
		}
	}

	/// Assigns non-overlapping 3x2 box-projected UVs per submesh based on each triangle's
	/// dominant face normal, splitting only UV seam vertices while preserving smooth normals
	/// and all other vertex attributes.
	pub fn unwrap_box_uvs(&self, gutter: f32) -> Surface {
		let pad = gutter.clamp(0.0, 0.25);
		let out_submeshes = self
			.submeshes
			.iter()
			.map(|sm| {
				if sm.positions.is_empty() || sm.indices.is_empty() {
					return sm.clone();
				}
				let mut min_p = [f32::INFINITY; 3];
				let mut max_p = [f32::NEG_INFINITY; 3];
				for p in &sm.positions {
					for axis in 0..3 {
						if p[axis] < min_p[axis] {
							min_p[axis] = p[axis];
						}
						if p[axis] > max_p[axis] {
							max_p[axis] = p[axis];
						}
					}
				}
				let ext = [
					(max_p[0] - min_p[0]).max(1e-6),
					(max_p[1] - min_p[1]).max(1e-6),
					(max_p[2] - min_p[2]).max(1e-6),
				];
				let cell_w = 1.0 / 3.0;
				let cell_h = 1.0 / 2.0;
				let has_normals = sm.normals.len() == sm.positions.len();
				let has_tangents = sm.tangents.len() == sm.positions.len();
				let has_colors = sm.colors.len() == sm.positions.len();
				let has_biome = sm.biome_weights.len() == sm.positions.len();
				let has_joints = sm.joints.len() == sm.positions.len();
				let has_weights = sm.weights.len() == sm.positions.len();

				let mut remap: std::collections::HashMap<(usize, u8), u32> =
					std::collections::HashMap::with_capacity(sm.positions.len());
				let mut positions = Vec::with_capacity(sm.positions.len());
				let mut normals = if has_normals { Vec::with_capacity(sm.positions.len()) } else { Vec::new() };
				let mut tangents = if has_tangents { Vec::with_capacity(sm.positions.len()) } else { Vec::new() };
				let mut colors = if has_colors { Vec::with_capacity(sm.positions.len()) } else { Vec::new() };
				let mut uvs = Vec::with_capacity(sm.positions.len());
				let mut biome_weights = if has_biome { Vec::with_capacity(sm.positions.len()) } else { Vec::new() };
				let mut joints = if has_joints { Vec::with_capacity(sm.positions.len()) } else { Vec::new() };
				let mut weights = if has_weights { Vec::with_capacity(sm.positions.len()) } else { Vec::new() };
				let mut indices = Vec::with_capacity(sm.indices.len());

				for tri in &sm.indices {
					let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
					if i0 >= sm.positions.len() || i1 >= sm.positions.len() || i2 >= sm.positions.len() {
						continue;
					}
					let a = sm.positions[i0];
					let b = sm.positions[i1];
					let c = sm.positions[i2];
					let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
					let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
					let fn_raw = [
						e1[1] * e2[2] - e1[2] * e2[1],
						e1[2] * e2[0] - e1[0] * e2[2],
						e1[0] * e2[1] - e1[1] * e2[0],
					];
					let ax = fn_raw[0].abs();
					let ay = fn_raw[1].abs();
					let az = fn_raw[2].abs();
					let face_id: u8 = if ax >= ay && ax >= az {
						if fn_raw[0] >= 0.0 { 0 } else { 1 }
					} else if ay >= ax && ay >= az {
						if fn_raw[1] >= 0.0 { 2 } else { 3 }
					} else if fn_raw[2] >= 0.0 {
						4
					} else {
						5
					};
					let (col, row) = ((face_id % 3) as f32, (face_id / 3) as f32);
					let mut out_tri = [0u32; 3];
					for (corner, &orig_vi) in [i0, i1, i2].iter().enumerate() {
						let new_vi = if let Some(&existing) = remap.get(&(orig_vi, face_id)) {
							existing
						} else {
							let p = sm.positions[orig_vi];
							let nx = (p[0] - min_p[0]) / ext[0];
							let ny = (p[1] - min_p[1]) / ext[1];
							let nz = (p[2] - min_p[2]) / ext[2];
							let (lu, lv) = match face_id {
								0 => (nz, ny),
								1 => (1.0 - nz, ny),
								2 => (nx, nz),
								3 => (nx, 1.0 - nz),
								4 => (nx, ny),
								_ => (1.0 - nx, ny),
							};
							let su = pad + lu.clamp(0.0, 1.0) * (1.0 - 2.0 * pad);
							let sv = pad + lv.clamp(0.0, 1.0) * (1.0 - 2.0 * pad);
							let u = (col + su) * cell_w;
							let v = (row + sv) * cell_h;
							let id = positions.len() as u32;
							positions.push(p);
							if has_normals {
								normals.push(sm.normals[orig_vi]);
							}
							if has_tangents {
								tangents.push(sm.tangents[orig_vi]);
							}
							if has_colors {
								colors.push(sm.colors[orig_vi]);
							}
							uvs.push([u, v]);
							if has_biome {
								biome_weights.push(sm.biome_weights[orig_vi]);
							}
							if has_joints {
								joints.push(sm.joints[orig_vi]);
							}
							if has_weights {
								weights.push(sm.weights[orig_vi]);
							}
							remap.insert((orig_vi, face_id), id);
							id
						};
						out_tri[corner] = new_vi;
					}
					indices.push(out_tri);
				}

				SubMesh {
					positions,
					normals,
					tangents,
					colors,
					uvs,
					biome_weights,
					joints,
					weights,
					skin_index: sm.skin_index,
					indices,
					material: sm.material.clone(),
					texture: sm.texture.clone(),
					sdf_info: sm.sdf_info,
					instance_transforms: sm.instance_transforms.clone(),
					instance_colors: sm.instance_colors.clone(),
					instance_normals: sm.instance_normals.clone(),
					instance_joints: sm.instance_joints.clone(),
					instance_weights: sm.instance_weights.clone(),
					zones: sm.zones.clone(),
				}
			})
			.collect();

		Surface {
			submeshes: out_submeshes,
			joints: self.joints.clone(),
			skins: self.skins.clone(),
			placements: self.placements.clone(),
		}
	}
}

#[cfg(test)]
mod cut_by_field_tests {
	use super::*;

	#[test]
	fn cuts_straddling_triangle_into_three_with_interpolated_attrs() {
		let surf = Surface::from_mesh(
			vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
			vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
			vec![[0, 1, 2]],
		);
		let cut = surf.cut_by_field(1.0, |p| Ok(p[0])).expect("cut succeeds");
		let sm = &cut.submeshes[0];
		assert_eq!(sm.indices.len(), 3);
		assert_eq!(sm.positions.len(), 5);
		// Midpoint on edge (0, 1) at x = 1.0, y = 0.0 should have color (0.5, 0.5, 0.0).
		let mid_01 = (3..5)
			.find(|&i| (sm.positions[i][1] - 0.0).abs() < 1e-6)
			.expect("edge (0, 1) midpoint present");
		assert!((sm.positions[mid_01][0] - 1.0).abs() < 1e-6);
		assert!((sm.colors[mid_01][0] - 0.5).abs() < 1e-6);
		assert!((sm.colors[mid_01][1] - 0.5).abs() < 1e-6);
	}

	#[test]
	fn unwrap_box_uvs_produces_valid_atlas_and_enables_texture_bake() {
		let v = [
			[-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [1.0, 1.0, -1.0], [-1.0, 1.0, -1.0],
			[-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0],
		];
		let idx = [
			[0, 2, 1], [0, 3, 2],
			[4, 5, 6], [4, 6, 7],
			[0, 4, 7], [0, 7, 3],
			[1, 2, 6], [1, 6, 5],
			[3, 7, 6], [3, 6, 2],
			[0, 1, 5], [0, 5, 4],
		];
		let mut surf = Surface::from_mesh(v.to_vec(), vec![[0.5, 0.5, 0.5]; 8], idx.to_vec());
		surf.recompute_smooth_normals();
		// Zero-area UVs must fail texture bake cleanly instead of silently emitting no texture.
		let err = surf.bake(&[], true, 4, 0.25, 1.0, 0.002, AoTarget::Texture, 32, 0.0, 1, None, false);
		assert!(err.is_err());

		let unwrapped = surf.unwrap_box_uvs(0.02);
		let sm = &unwrapped.submeshes[0];
		assert_eq!(sm.uvs.len(), sm.positions.len());
		assert_eq!(sm.normals.len(), sm.positions.len());
		assert!(sm.uvs.iter().all(|uv| uv[0] >= 0.0 && uv[0] <= 1.0 && uv[1] >= 0.0 && uv[1] <= 1.0));
		let u_span = sm.uvs.iter().map(|uv| uv[0]).fold(f32::NEG_INFINITY, f32::max)
			- sm.uvs.iter().map(|uv| uv[0]).fold(f32::INFINITY, f32::min);
		assert!(u_span > 0.8);
	}

	#[test]
	fn extrude_loop_closes_open_quad_with_watertight_cap_and_respects_bounds() {
		// Flat quad in XY plane facing +Z with 4 open boundary edges.
		let mut surf = Surface::from_mesh(
			vec![
				[-1.0, -1.0, 0.0],
				[1.0, -1.0, 0.0],
				[1.0, 1.0, 0.0],
				[-1.0, 1.0, 0.0],
			],
			vec![[0.5, 0.5, 0.5]; 4],
			vec![[0, 1, 2], [0, 2, 3]],
		);
		surf.recompute_smooth_normals();

		// Bounding box excluding loop centroid leaves mesh untouched.
		let untouched = surf.extrude_loop(0.5, 0.0, 1, [0.0, 0.0, 1.0], false, [10.0, 10.0, 10.0], [20.0, 20.0, 20.0]);
		assert_eq!(untouched.submeshes[0].positions.len(), 4);
		assert_eq!(untouched.submeshes[0].indices.len(), 2);

		// Extrude inward along -Z by 0.5 in 2 steps with a cap.
		let extruded = surf.extrude_loop(0.5, 0.2, 2, [0.0, 0.0, 1.0], true, [-5.0, -5.0, -5.0], [5.0, 5.0, 5.0]);
		let sm = &extruded.submeshes[0];
		// 4 original + 2*4 ring verts + 1 cap vert = 13 verts
		assert_eq!(sm.positions.len(), 13);
		// 2 original + 2*8 collar tris + 4 cap tris = 22 tris
		assert_eq!(sm.indices.len(), 22);
		let min_z = sm.positions.iter().map(|p| p[2]).fold(f32::INFINITY, f32::min);
		assert!((min_z + 0.5).abs() < 1e-5);
	}
}
