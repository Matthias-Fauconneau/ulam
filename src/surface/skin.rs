use super::*;

impl Surface {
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

#[cfg(test)]
mod ik_tests {
	use super::*;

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
