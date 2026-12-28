use super::*;

enum RegionCell {
	EmptyPos,
	SolidNeg,
	Active(usize),
}

/// Coarse 3D macro-region grid holding region-specialized JIT SDF evaluators.
pub struct SdfRegionGrid {
	pub min: [f32; 3],
	pub max: [f32; 3],
	pub dims: [usize; 3],
	regions: Vec<RegionCell>,
	_keepalive: Option<Rc<MultiCompiledFn>>,
}

unsafe impl Send for SdfRegionGrid {}
unsafe impl Sync for SdfRegionGrid {}

impl SdfRegionGrid {
	/// Evaluates the SDF at `p` using the region-specialized JIT if active,
	/// or returns a conservative constant (`+1.0` / `-1.0`) if `p` lies in a
	/// provably empty or solid macro-region.
	#[inline]
	pub fn eval_at(&self, p: [f32; 3]) -> f32 {
		let idx = self.region_index(p);
		match self.regions[idx] {
			RegionCell::EmptyPos => 1.0,
			RegionCell::SolidNeg => -1.0,
			RegionCell::Active(fn_idx) => {
				let addr = self._keepalive.as_ref().unwrap().addrs[fn_idx];
				let mut slots = [p[0].to_bits() as u64, p[1].to_bits() as u64, p[2].to_bits() as u64, 0];
				let call_fn: unsafe extern "C" fn(i64, i64) -> i64 = unsafe { std::mem::transmute(addr) };
				unsafe {
					call_fn(slots.as_ptr() as i64, slots.as_mut_ptr() as i64);
				}
				f32::from_bits(slots[0] as u32)
			},
		}
	}

	/// Returns `true` if any macro-region overlapping `[bmin, bmax]` is active.
	#[inline]
	pub fn box_has_active_region(&self, bmin: [f32; 3], bmax: [f32; 3]) -> bool {
		let axis_range = |v0: f32, v1: f32, lo: f32, hi: f32, n: usize| -> (usize, usize) {
			if n <= 1 || hi <= lo {
				return (0, 0);
			}
			let i0 = (((v0 - lo) / (hi - lo)).clamp(0.0, 0.999999) * n as f32) as usize;
			let i1 = (((v1 - lo) / (hi - lo)).clamp(0.0, 0.999999) * n as f32) as usize;
			(i0.min(n - 1), i1.min(n - 1))
		};
		let (rx0, rx1) = axis_range(bmin[0], bmax[0], self.min[0], self.max[0], self.dims[0]);
		let (ry0, ry1) = axis_range(bmin[1], bmax[1], self.min[1], self.max[1], self.dims[1]);
		let (rz0, rz1) = axis_range(bmin[2], bmax[2], self.min[2], self.max[2], self.dims[2]);
		for rx in rx0..=rx1 {
			for ry in ry0..=ry1 {
				for rz in rz0..=rz1 {
					let idx = (rx * self.dims[1] + ry) * self.dims[2] + rz;
					if matches!(self.regions[idx], RegionCell::Active(_)) {
						return true;
					}
				}
			}
		}
		false
	}

	#[inline]
	fn region_index(&self, p: [f32; 3]) -> usize {
		let axis_idx = |v: f32, lo: f32, hi: f32, n: usize| -> usize {
			if n <= 1 || hi <= lo {
				return 0;
			}
			let t = ((v - lo) / (hi - lo)).clamp(0.0, 0.999999);
			((t * n as f32) as usize).min(n - 1)
		};
		let rx = axis_idx(p[0], self.min[0], self.max[0], self.dims[0]);
		let ry = axis_idx(p[1], self.min[1], self.max[1], self.dims[1]);
		let rz = axis_idx(p[2], self.min[2], self.max[2], self.dims[2]);
		(rx * self.dims[1] + ry) * self.dims[2] + rz
	}
}

/// Builds a coarse `SdfRegionGrid` over `[min, max]` by evaluating affine
/// interval bounds and compiling pruned per-region JITs only where the SDF
/// can straddle `0`.
pub fn compile_sdf_regions<'t>(
	callee: &Value<'t>,
	min: [f32; 3],
	max: [f32; 3],
	res: [usize; 3],
) -> Option<SdfRegionGrid> {
	if crate::eval::jit::disabled() {
		return None;
	}
	let (parameters, return_type, body, captured) = match callee {
		Value::Function { name, parameters, return_type, body, captured_env, .. } => {
			if let Some(n) = name {
				if excluded(n) {
					return None;
				}
			}
			(parameters.clone(), (**return_type).clone(), body.clone(), captured_env.clone())
		},
		_ => return None,
	};

	let body_key = Rc::as_ptr(&body) as usize;
	let entry_key = format!("#entry#{body_key:x}");
	let mut infos: HashMap<String, FnInfo<'t>> = HashMap::new();
	let mut stack = vec![entry_key.clone()];
	collect_fn_inner(&entry_key, &parameters, &return_type, body, &captured, &mut stack, &mut infos)?;
	let entry_info = infos.get(&entry_key)?.clone();
	if entry_info.params.len() != 1 || entry_info.ret != JType::Float {
		return None;
	}
	let (param_name, JType::Record(ref p_fields)) = entry_info.params[0] else {
		return None;
	};
	if p_fields.len() != 3 {
		return None;
	}

	let dims = [
		(res[0] / 16).clamp(3, 6),
		(res[1] / 16).clamp(3, 6),
		(res[2] / 16).clamp(4, 8),
	];
	let pad = [
		((max[0] - min[0]) / res[0].max(1) as f32) * 0.25,
		((max[1] - min[1]) / res[1].max(1) as f32) * 0.25,
		((max[2] - min[2]) / res[2].max(1) as f32) * 0.25,
	];

	let mut regions = Vec::with_capacity(dims[0] * dims[1] * dims[2]);
	let mut entries: Vec<(String, FnInfo<'t>)> = Vec::new();
	let mut dedup: HashMap<String, usize> = HashMap::new();
	let mut first_bounds = (0.0f32, 0.0f32);
	for rx in 0..dims[0] {
		let x0 = min[0] + (max[0] - min[0]) * (rx as f32 / dims[0] as f32) - pad[0];
		let x1 = min[0] + (max[0] - min[0]) * ((rx + 1) as f32 / dims[0] as f32) + pad[0];
		let ax = Aff { c: 0.5 * (x0 + x1), dx: 0.5 * (x1 - x0), dy: 0.0, dz: 0.0, err: 0.0 };
		for ry in 0..dims[1] {
			let y0 = min[1] + (max[1] - min[1]) * (ry as f32 / dims[1] as f32) - pad[1];
			let y1 = min[1] + (max[1] - min[1]) * ((ry + 1) as f32 / dims[1] as f32) + pad[1];
			let ay = Aff { c: 0.5 * (y0 + y1), dx: 0.0, dy: 0.5 * (y1 - y0), dz: 0.0, err: 0.0 };
			for rz in 0..dims[2] {
				let z0 = min[2] + (max[2] - min[2]) * (rz as f32 / dims[2] as f32) - pad[2];
				let z1 = min[2] + (max[2] - min[2]) * ((rz + 1) as f32 / dims[2] as f32) + pad[2];
				let az = Aff { c: 0.5 * (z0 + z1), dx: 0.0, dy: 0.0, dz: 0.5 * (z1 - z0), err: 0.0 };

				let p_val = AVal::Record(vec![
					("x", AVal::Float(ax)),
					("y", AVal::Float(ay)),
					("z", AVal::Float(az)),
				]);
				let mut env = vec![HashMap::new()];
				env[0].insert(param_name, p_val);
				let mut spline_globals = HashMap::new();
				let mut pruner = Pruner {
					infos: &infos,
					spline_globals: &mut spline_globals,
					inline_depth: 0,
				};
				let (ret_av, pruned_body) = pruner.prune_expr(&entry_info.body, &mut env, &entry_info);
				let (lo, hi) = match ret_av.to_float_aff() {
					Some(a) => (a.lo(), a.hi()),
					None => (f32::NEG_INFINITY, f32::INFINITY),
				};
				if rx == 0 && ry == 0 && rz == 0 {
					first_bounds = (lo, hi);
				}
				if lo > 0.0 {
					regions.push(RegionCell::EmptyPos);
					continue;
				}
				if hi < 0.0 {
					regions.push(RegionCell::SolidNeg);
					continue;
				}
				let key = format!("{pruned_body:?}");
				let fn_idx = if let Some(&existing) = dedup.get(&key) {
					existing
				} else {
					let id = entries.len();
					dedup.insert(key, id);
					entries.push((
						format!("{entry_key}_r{id}"),
						FnInfo {
							params: entry_info.params.clone(),
							defaults: entry_info.defaults.clone(),
							ret: entry_info.ret.clone(),
							body: Rc::new(pruned_body),
							globals: entry_info.globals.clone(),
							spline_globals,
							list_globals: entry_info.list_globals.clone(),
							packed_lists: entry_info.packed_lists.clone(),
							field_callee_keys: entry_info.field_callee_keys.clone(),
							fn_globals: entry_info.fn_globals.clone(),
						},
					));
					id
				};
				regions.push(RegionCell::Active(fn_idx));
			}
		}
	}

	let nodes_after = entries.first().map_or(0, |(_, f)| crate::eval::jit::count_exprs_capped(&f.body, 10000));
	let unique_fns = entries.len();
	let keepalive = if entries.is_empty() {
		None
	} else {
		Some(compile_multi_module(&infos, entries)?)
	};

	if crate::eval::jit::trace_jit_enabled() {
		let empty = regions.iter().filter(|r| matches!(r, RegionCell::EmptyPos)).count();
		let solid = regions.iter().filter(|r| matches!(r, RegionCell::SolidNeg)).count();
		let active = regions.iter().filter(|r| matches!(r, RegionCell::Active(_))).count();
		eprintln!(
			"[sdf-regions] dims={dims:?} empty={empty} solid={solid} active={active} unique={unique_fns} r0={first_bounds:?} nodes_before={} nodes_after={nodes_after}",
			crate::eval::jit::count_exprs_capped(&entry_info.body, 10000),
		);
	}

	Some(SdfRegionGrid {
		min,
		max,
		dims,
		regions,
		_keepalive: keepalive,
	})
}
