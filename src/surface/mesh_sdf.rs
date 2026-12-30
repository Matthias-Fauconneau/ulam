use super::*;

struct MeshSdfNode {
	min: [f32; 3],
	max: [f32; 3],
	left: u32,
	right: u32,
	tri_start: u32,
	tri_end: u32,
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
			tri_start: start as u32,
			tri_end: end as u32,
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
		let left = Self::build_node(tris, nodes, start, mid) as u32;
		let right = Self::build_node(tris, nodes, mid, end) as u32;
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
		let sub = |u: [f32; 3], v: [f32; 3]| [u[0] - v[0], u[1] - v[1], u[2] - v[2]];
		let dot = |u: [f32; 3], v: [f32; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
		let ab = sub(b, a);
		let ac = sub(c, a);
		let ap = sub(p, a);
		let d1 = dot(ab, ap);
		let d2 = dot(ac, ap);
		if d1 <= 0.0 && d2 <= 0.0 {
			return dot(ap, ap);
		}
		let bp = sub(p, b);
		let d3 = dot(ab, bp);
		let d4 = dot(ac, bp);
		if d3 >= 0.0 && d4 <= d3 {
			return dot(bp, bp);
		}
		let vc = d1 * d4 - d3 * d2;
		if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
			let v = d1 / (d1 - d3);
			let dx = ab[0] * v - ap[0];
			let dy = ab[1] * v - ap[1];
			let dz = ab[2] * v - ap[2];
			return dx * dx + dy * dy + dz * dz;
		}
		let cp = sub(p, c);
		let d5 = dot(ab, cp);
		let d6 = dot(ac, cp);
		if d6 >= 0.0 && d5 <= d6 {
			return dot(cp, cp);
		}
		let vb = d5 * d2 - d1 * d6;
		if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
			let w = d2 / (d2 - d6);
			let dx = ac[0] * w - ap[0];
			let dy = ac[1] * w - ap[1];
			let dz = ac[2] * w - ap[2];
			return dx * dx + dy * dy + dz * dz;
		}
		let va = d3 * d6 - d5 * d4;
		if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
			let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
			let dx = (c[0] - b[0]) * w - bp[0];
			let dy = (c[1] - b[1]) * w - bp[1];
			let dz = (c[2] - b[2]) * w - bp[2];
			return dx * dx + dy * dy + dz * dz;
		}
		let denom = 1.0 / (va + vb + vc);
		let v = vb * denom;
		let w = vc * denom;
		let dx = ab[0] * v + ac[0] * w - ap[0];
		let dy = ab[1] * v + ac[1] * w - ap[1];
		let dz = ab[2] * v + ac[2] * w - ap[2];
		dx * dx + dy * dy + dz * dz
	}

	/// Finds the closest point `(position, face_normal, distance)` on any triangle of the mesh.
	pub fn closest_point(&self, p: [f32; 3]) -> ([f32; 3], [f32; 3], f32) {
		let mut best_sq = f32::INFINITY;
		let mut best_pt = p;
		let mut best_n = [0.0f32, 1.0, 0.0];
		let root_d = Self::aabb_dist_sq(p, self.nodes[0].min, self.nodes[0].max);
		let mut stack = [(0u32, root_d); 64];
		let mut sp = 1usize;
		while sp > 0 {
			sp -= 1;
			let (idx, node_d) = stack[sp];
			if node_d >= best_sq {
				continue;
			}
			let node = &self.nodes[idx as usize];
			if node.left == 0 && node.right == 0 {
				for tri in &self.tris[node.tri_start as usize..node.tri_end as usize] {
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
				let dl = Self::aabb_dist_sq(p, self.nodes[node.left as usize].min, self.nodes[node.left as usize].max);
				let dr = Self::aabb_dist_sq(p, self.nodes[node.right as usize].min, self.nodes[node.right as usize].max);
				if dl < dr {
					if dr < best_sq && sp < stack.len() {
						stack[sp] = (node.right, dr);
						sp += 1;
					}
					if dl < best_sq && sp < stack.len() {
						stack[sp] = (node.left, dl);
						sp += 1;
					}
				} else {
					if dl < best_sq && sp < stack.len() {
						stack[sp] = (node.left, dl);
						sp += 1;
					}
					if dr < best_sq && sp < stack.len() {
						stack[sp] = (node.right, dr);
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
		let root_d = Self::aabb_dist_sq(p, self.nodes[0].min, self.nodes[0].max);
		let mut stack = [(0u32, root_d); 64];
		let mut sp = 1usize;
		while sp > 0 {
			sp -= 1;
			let (idx, node_d) = stack[sp];
			if node_d >= best_sq {
				continue;
			}
			let node = &self.nodes[idx as usize];
			if node.left == 0 && node.right == 0 {
				for tri in &self.tris[node.tri_start as usize..node.tri_end as usize] {
					let d_sq = Self::point_tri_dist_sq(p, tri[0], tri[1], tri[2]);
					if d_sq < best_sq {
						best_sq = d_sq;
					}
				}
			} else {
				let dl = Self::aabb_dist_sq(p, self.nodes[node.left as usize].min, self.nodes[node.left as usize].max);
				let dr = Self::aabb_dist_sq(p, self.nodes[node.right as usize].min, self.nodes[node.right as usize].max);
				// Push farther child first so closer child is popped next for tighter pruning.
				if dl < dr {
					if dr < best_sq && sp < stack.len() {
						stack[sp] = (node.right, dr);
						sp += 1;
					}
					if dl < best_sq && sp < stack.len() {
						stack[sp] = (node.left, dl);
						sp += 1;
					}
				} else {
					if dl < best_sq && sp < stack.len() {
						stack[sp] = (node.left, dl);
						sp += 1;
					}
					if dr < best_sq && sp < stack.len() {
						stack[sp] = (node.right, dr);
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
		let mut stack = [0u32; 64];
		let mut sp = 1usize;
		while sp > 0 {
			sp -= 1;
			let node = &self.nodes[stack[sp] as usize];
			if !Self::ray_aabb_hit(o, inv_d, node.min, node.max) {
				continue;
			}
			if node.left == 0 && node.right == 0 {
				for tri in &self.tris[node.tri_start as usize..node.tri_end as usize] {
					let e1 = sub(tri[1], tri[0]);
					let e2 = sub(tri[2], tri[0]);
					let h = cross(dir, e2);
					let a = dot(e1, h);
					if a.abs() < 1e-8 {
						continue;
					}
					// Defer `1.0 / a` division until after barycentric bounds pass.
					let s = sub(o, tri[0]);
					let u_raw = dot(s, h);
					if a > 0.0 {
						if u_raw < 0.0 || u_raw > a {
							continue;
						}
						let q = cross(s, e1);
						let v_raw = dot(dir, q);
						if v_raw < 0.0 || u_raw + v_raw > a {
							continue;
						}
						if dot(e2, q) > 1e-6 * a {
							hits += 1;
						}
					} else {
						if u_raw > 0.0 || u_raw < a {
							continue;
						}
						let q = cross(s, e1);
						let v_raw = dot(dir, q);
						if v_raw > 0.0 || u_raw + v_raw < a {
							continue;
						}
						if dot(e2, q) < 1e-6 * a {
							hits += 1;
						}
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
		if self.count_ray_hits(p, dirs[0]) % 2 == 1 {
			odd += 1;
		}
		if self.count_ray_hits(p, dirs[1]) % 2 == 1 {
			odd += 1;
		}
		// Majority of 3 rays is already decided if the first two agree.
		if odd == 2 {
			return true;
		}
		if odd == 0 {
			return false;
		}
		self.count_ray_hits(p, dirs[2]) % 2 == 1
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
