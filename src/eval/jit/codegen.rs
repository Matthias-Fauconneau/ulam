use super::*;

// ---------------------------------------------------------------------------
// IR generation

pub(super) type GenResult<T> = Option<T>;
pub(super) type CVal = cranelift_codegen::ir::Value;
type Locals<'t> = Vec<HashMap<&'t str, (JType<'t>, Vec<CVal>)>>;

pub(super) struct CodeGen<'f, 'i, 't> {
	pub(super) fb: FunctionBuilder<'f>,
	pub(super) infos: &'i HashMap<String, FnInfo<'t>>,
	pub(super) func_ids: &'i HashMap<String, cranelift_module::FuncId>,
	pub(super) module_ptr_ty: CType,
	pub(super) slot_bytes: u32,
	pub(super) imports: HashMap<String, cranelift_codegen::ir::FuncRef>,
	pub(super) leak_stack: Vec<HashSet<&'t str>>,
	pub(super) leak_bail: HashSet<&'t str>,
	pub(super) sealed_blocks: HashSet<CBlock>,
	pub(super) spline_buffers: &'i mut Vec<Box<[[f32; 3]]>>,
	pub(super) cubic_paths: &'i mut Vec<Rc<crate::cubic_path::CubicPath>>,
	pub(super) list_buffers: &'i mut Vec<Box<[u64]>>,
	pub(super) list_global_slices: HashMap<&'t str, (i64, i64)>,
	pub(super) packed_list_slices: HashMap<(usize, usize), (i64, i64)>,
	pub(super) inline_stack: Vec<String>,
}

impl<'f, 'i, 't> CodeGen<'f, 'i, 't> {
	fn seal_once(&mut self, block: CBlock) {
		if self.sealed_blocks.insert(block) {
			self.fb.seal_block(block);
		}
	}

	fn import(&mut self, name: &str, sig: &Signature, module: &mut JITModule) -> GenResult<cranelift_codegen::ir::FuncRef> {
		if let Some(existing) = self.imports.get(name) {
			return Some(*existing);
		}
		let id = module.declare_function(name, Linkage::Import, sig).ok()?;
		let func_ref = module.declare_func_in_func(id, &mut self.fb.func);
		self.imports.insert(name.to_string(), func_ref);
		Some(func_ref)
	}

	pub(super) fn gen_function(&mut self, info: &FnInfo<'t>, is_entry: bool, module: &mut JITModule) -> GenResult<JType<'t>> {
		let entry = self.fb.create_block();
		self.fb.append_block_param(entry, self.module_ptr_ty);
		self.fb.append_block_param(entry, self.module_ptr_ty);
		self.fb.switch_to_block(entry);
		self.seal_once(entry);
		let params = self.fb.block_params(entry).to_vec();
		let (args_ptr, rets_ptr) = (params[0], params[1]);

		let mut flat_values: Vec<CVal> = Vec::new();
		let mut flat_idx = 0usize;
		for (_, ty) in &info.params {
			let mut kinds = Vec::new();
			ty.flat_kinds(&mut kinds);
			for kind in kinds {
				let addr = self.fb.ins().iadd_imm_s(args_ptr, (flat_idx * 8) as i64);
				flat_values.push(self.fb.ins().load(kind.ctype(), MemFlagsData::new(), addr, 0));
				flat_idx += 1;
			}
		}

		let mut frames: Locals<'t> = vec![HashMap::new()];
		let mut offset = 0usize;
		for (param_name, ty) in &info.params {
			let arity = ty.flat_arity();
			frames[0].insert(param_name, (ty.clone(), flat_values[offset..offset + arity].to_vec()));
			offset += arity;
		}

		// Automatic conservative AABB early-out guard for pure union/intersection SDF functions.
		if info.ret == JType::Float {
			if let Some((p_name, px, py, pz)) = first_vec3_param(&info.params, &frames[0]) {
				let mut local_consts = HashMap::new();
				let mut local_aabbs = HashMap::new();
				if let Some((aabb, count)) = extract_sdf_aabb(&info.body, p_name, &info.globals, &mut local_consts, &mut local_aabbs) {
					if count >= 2 {
						let (lo, hi) = aabb;
						let lo_vals = [
							self.fb.ins().f32const(lo[0]),
							self.fb.ins().f32const(lo[1]),
							self.fb.ins().f32const(lo[2]),
						];
						let hi_vals = [
							self.fb.ins().f32const(hi[0]),
							self.fb.ins().f32const(hi[1]),
							self.fb.ins().f32const(hi[2]),
						];
						let d_box = self.emit_aabb_distance([px, py, pz], lo_vals, hi_vals);
						let margin = self.fb.ins().f32const(0.08);
						let outside = self.fb.ins().fcmp(FloatCC::GreaterThan, d_box, margin);
						let fast_bb = self.fb.create_block();
						let slow_bb = self.fb.create_block();
						self.fb.ins().brif(outside, fast_bb, &[], slow_bb, &[]);

						self.fb.switch_to_block(fast_bb);
						let addr = self.fb.ins().iadd_imm_s(rets_ptr, 0);
						self.fb.ins().store(MemFlagsData::new(), d_box, addr, 0);
						let zero = self.fb.ins().iconst(ct::I64, 0);
						self.fb.ins().return_(&[zero]);
						self.seal_once(fast_bb);

						self.fb.switch_to_block(slow_bb);
						self.seal_once(slow_bb);
					}
				}
			}
		}

		let (ret_ty, ret_vals) = self.gen_expr(&info.body, &mut frames, info, module)?;
		let (actual_ret, ret_vals) = if ret_ty != info.ret {
			if types_equal_modulo_order(&ret_ty, &info.ret) {
				match permute_to_match(&ret_ty, ret_vals, &info.ret) {
					Some(permuted) => (info.ret.clone(), permuted),
					None => {
						if trace_jit_enabled() {
							eprintln!("[jit-bail] return type mismatch: got {ret_ty:?} want {:?}", info.ret);
						}
						return None;
					},
				}
			} else if is_entry && is_record_superset(&ret_ty, &info.ret) {
				// Preserve superset fields (e.g. Vertex + alpha/bump/roughness)
				// for the entry boundary so consumers like bandmesh receive them.
				(ret_ty, ret_vals)
			} else {
				if trace_jit_enabled() {
					eprintln!("[jit-bail] return type is strict superset/subset of declared: got {ret_ty:?} want {:?}", info.ret);
				}
				return None;
			}
		} else {
			(info.ret.clone(), ret_vals)
		};
		let mut ret_kinds = Vec::new();
		actual_ret.flat_kinds(&mut ret_kinds);
		for (idx, (val, _kind)) in ret_vals.iter().zip(ret_kinds.iter()).enumerate() {
			let addr = self.fb.ins().iadd_imm_s(rets_ptr, (idx * 8) as i64);
			self.fb.ins().store(MemFlagsData::new(), *val, addr, 0);
		}
		let zero = self.fb.ins().iconst(ct::I64, 0);
		self.fb.ins().return_(&[zero]);
		Some(actual_ret)
	}

	fn lookup_local(&self, frames: &Locals<'t>, name: &str) -> GenResult<(JType<'t>, Vec<CVal>)> {
		for frame in frames.iter().rev() {
			if let Some(found) = frame.get(name) {
				return Some(found.clone());
			}
		}
		None
	}

	fn materialize_global(
		&mut self,
		ty: &JType<'t>,
		svals: &[SVal],
		cursor: &mut usize,
		info: &FnInfo<'t>,
	) -> Option<Vec<CVal>> {
		match ty {
			JType::List(_) => {
				let SVal::I(list_id_i64) = *svals.get(*cursor)? else {
					return None;
				};
				*cursor += 2;
				let list_id = usize::try_from(list_id_i64).ok()?;
				let cache_key = (info as *const FnInfo<'t> as usize, list_id);
				let (ptr_bits, len_bits) = if let Some(&cached) = self.packed_list_slices.get(&cache_key) {
					cached
				} else {
					let (count, packed) = info.packed_lists.get(list_id)?;
					let buf: Box<[u64]> = packed.clone().into_boxed_slice();
					let pair = (buf.as_ptr() as i64, *count as i64);
					self.list_buffers.push(buf);
					self.packed_list_slices.insert(cache_key, pair);
					pair
				};
				let ptr_val = self.fb.ins().iconst(ct::I64, ptr_bits);
				let len_val = self.fb.ins().iconst(ct::I64, len_bits);
				Some(vec![ptr_val, len_val])
			},
			JType::Record(fields) => {
				let mut out = Vec::new();
				for (_, field_ty) in fields {
					out.append(&mut self.materialize_global(field_ty, svals, cursor, info)?);
				}
				Some(out)
			},
			_ => {
				let sv = *svals.get(*cursor)?;
				*cursor += 1;
				Some(vec![self.const_sval(sv)])
			},
		}
	}

	fn const_sval(&mut self, sv: SVal) -> CVal {
		match sv {
			SVal::F(v) => self.fb.ins().f32const(v),
			SVal::I(v) => self.fb.ins().iconst(ct::I64, v),
			SVal::B(b) => self.fb.ins().iconst(ct::I32, if b { 1 } else { 0 }),
		}
	}

	fn to_float(&mut self, ty: &JType<'t>, vals: &[CVal]) -> GenResult<CVal> {
		match ty {
			JType::Float => Some(vals[0]),
			JType::Int => Some(self.fb.ins().fcvt_from_sint(ct::F32, vals[0])),
			_ => None,
		}
	}

	fn bool_from_b1(&mut self, b1: CVal) -> CVal {
		let one = self.fb.ins().iconst(ct::I32, 1);
		let zero = self.fb.ins().iconst(ct::I32, 0);
		self.fb.ins().select(b1, one, zero)
	}

	fn gen_block(
		&mut self,
		block: &Block<'t>,
		frames: &mut Locals<'t>,
		info: &FnInfo<'t>,
		module: &mut JITModule,
	) -> GenResult<(JType<'t>, Vec<CVal>)> {
		let base_depth = frames.len();
		frames.push(HashMap::new());
		self.leak_stack.push(HashSet::new());
		let mut failure = false;
		for stmt in &block.statements {
			match stmt {
				Statement::Binding { name, expr } => {
					let value = match self.gen_expr(expr, frames, info, module) {
						Some(value) => value,
						None => {
							failure = true;
							break;
						},
					};
					let target_idx = if frames.len() >= 2 { frames.len() - 2 } else { 0 };
					frames[target_idx].insert(*name, value);
					if target_idx < base_depth {
						for set in self.leak_stack.iter_mut() {
							set.insert(*name);
						}
					}
				},
				Statement::Expr(e) => {
					if self.gen_expr(e, frames, info, module).is_none() {
						failure = true;
						break;
					}
				},
			}
		}
		let result = if failure { None } else { self.gen_expr(&block.tail_expression, frames, info, module) };
		frames.pop();
		self.leak_stack.pop();
		result
	}

	fn gen_expr(
		&mut self,
		expr: &Spanned<Expr<'t>>,
		frames: &mut Locals<'t>,
		info: &FnInfo<'t>,
		module: &mut JITModule,
	) -> GenResult<(JType<'t>, Vec<CVal>)> {
		match &expr.inner {
			Expr::Bool(b) => {
				let v = self.fb.ins().iconst(ct::I32, *b as i64);
				Some((JType::Bool, vec![v]))
			},
			Expr::Integer(i) => {
				let v = self.fb.ins().iconst(ct::I64, *i);
				Some((JType::Int, vec![v]))
			},
			Expr::Float(f) => {
				let v = self.fb.ins().f32const(*f);
				Some((JType::Float, vec![v]))
			},
			Expr::String(s) => {
				let id = intern_string(s);
				let v = self.fb.ins().iconst(ct::I64, id);
				Some((JType::String, vec![v]))
			},
			Expr::Ident(name) => {
				if let Some(found) = self.lookup_local(frames, name) {
					return Some(found);
				}
				if self.leak_bail.contains(name) {
					return None;
				}
				if let Some(key) = info.fn_globals.get(name) {
					let dep = self.infos.get(key)?;
					let fn_ty = JType::Function {
						params: dep.params.iter().map(|(_, ty)| ty.clone()).collect(),
						ret: Box::new(dep.ret.clone()),
					};
					let func_ref = module.declare_func_in_func(self.func_ids[key], &mut self.fb.func);
					let addr = self.fb.ins().func_addr(self.module_ptr_ty, func_ref);
					return Some((fn_ty, vec![addr]));
				}
				if let Some(spline) = info.spline_globals.get(name) {
					let ptr_bits = Rc::as_ptr(spline) as i64;
					self.cubic_paths.push(Rc::clone(spline));
					let ptr_val = self.fb.ins().iconst(self.module_ptr_ty, ptr_bits);
					return Some((JType::CubicPath, vec![ptr_val]));
				}
				if let Some((elem_ty, count, packed)) = info.list_globals.get(name) {
					let (ptr_bits, len_bits) = if let Some(&cached) = self.list_global_slices.get(name) {
						cached
					} else {
						let buf: Box<[u64]> = packed.clone().into_boxed_slice();
						let pair = (buf.as_ptr() as i64, *count as i64);
						self.list_buffers.push(buf);
						self.list_global_slices.insert(name, pair);
						pair
					};
					let ptr_val = self.fb.ins().iconst(ct::I64, ptr_bits);
					let len_val = self.fb.ins().iconst(ct::I64, len_bits);
					return Some((JType::List(Box::new(elem_ty.clone())), vec![ptr_val, len_val]));
				}
				let (ty, svals) = match info.globals.get(name) {
					Some(v) => v,
					None => {
						if trace_jit_enabled() {
							eprintln!("[jit-bail] unresolved ident {name}");
						}
						return None;
					},
				};
				let mut cursor = 0usize;
				let vals = self.materialize_global(ty, svals, &mut cursor, info)?;
				Some((ty.clone(), vals))
			},
			Expr::Block(block) => self.gen_block(block, frames, info, module),
			Expr::If { cond, then_branch, else_branch } => self.gen_if(cond, then_branch, else_branch, frames, info, module),
			Expr::Unary { op, operand } => {
				let (ty, vals) = self.gen_expr(operand, frames, info, module)?;
				match op {
					UnaryOp::Neg => match ty {
						JType::Int => Some((JType::Int, vec![self.fb.ins().ineg(vals[0])])),
						JType::Float => Some((JType::Float, vec![self.fb.ins().fneg(vals[0])])),
						_ => None,
					},
					UnaryOp::Not => {
						if ty != JType::Bool {
							return None;
						}
						let b1 = self.fb.ins().icmp_imm_s(IntCC::Equal, vals[0], 0);
						Some((JType::Bool, vec![self.bool_from_b1(b1)]))
					},
				}
			},
			Expr::Binary { op, lhs, rhs } => self.gen_binary(*op, lhs, rhs, frames, info, module),
			Expr::Call { callee, args } => self.gen_call(callee, args, frames, info, module),
			Expr::FieldAccess { base, field } => {
				let (base_ty, base_vals) = self.gen_expr(base, frames, info, module)?;
				let JType::Record(fields) = &base_ty else {
					return None;
				};
				let mut offset = 0usize;
				for (field_name, field_ty) in fields {
					let arity = field_ty.flat_arity();
					if *field_name == field.inner {
						return Some((field_ty.clone(), base_vals[offset..offset + arity].to_vec()));
					}
					offset += arity;
				}
				None
			},
			Expr::Index { base, index } => {
				let (base_ty, base_vals) = self.gen_expr(base, frames, info, module)?;
				let JType::List(elem_ty) = base_ty else {
					return None;
				};
				let (idx_ty, idx_vals) = self.gen_expr(index, frames, info, module)?;
				let idx_i64 = match idx_ty {
					JType::Int => idx_vals[0],
					_ => return None,
				};
				let mut kinds = Vec::new();
				elem_ty.flat_kinds(&mut kinds);
				let elem_bytes = (kinds.len() * 8) as i64;
				let ptr = base_vals[0];
				let len = base_vals[1];
				let zero_i64 = self.fb.ins().iconst(ct::I64, 0);
				let one_i64 = self.fb.ins().iconst(ct::I64, 1);
				let last_idx = self.fb.ins().isub(len, one_i64);
				let clamped_low = self.fb.ins().smax(idx_i64, zero_i64);
				let clamped = self.fb.ins().smin(clamped_low, last_idx);
				let byte_off = self.fb.ins().imul_imm_s(clamped, elem_bytes);
				let elem_addr = self.fb.ins().iadd(ptr, byte_off);
				let mut out = Vec::with_capacity(kinds.len());
				for (slot, kind) in kinds.into_iter().enumerate() {
					let loaded = self.fb.ins().load(
						kind.ctype(),
						MemFlagsData::new(),
						elem_addr,
						(slot * 8) as i32,
					);
					out.push(loaded);
				}
				Some((*elem_ty, out))
			},
			Expr::List(elements) => {
				if elements.is_empty() {
					if trace_jit_enabled() {
						eprintln!("[jit-bail] empty list literal in JIT");
					}
					return None;
				}
				let (first_ty, first_vals) = self.gen_expr(&elements[0], frames, info, module)?;
				let elem_ty = sort_jtype_records(&first_ty);
				let mut kinds = Vec::new();
				elem_ty.flat_kinds(&mut kinds);
				let elem_arity = kinds.len();
				let mut elem_vals_list: Vec<Vec<CVal>> = Vec::with_capacity(elements.len());
				elem_vals_list.push(if first_ty == elem_ty {
					first_vals
				} else {
					permute_to_match(&first_ty, first_vals, &elem_ty)?
				});
				for element in &elements[1..] {
					let (ty, vals) = self.gen_expr(element, frames, info, module)?;
					let vals = if ty == elem_ty {
						vals
					} else if types_equal_modulo_order(&ty, &elem_ty) {
						permute_to_match(&ty, vals, &elem_ty)?
					} else {
						if trace_jit_enabled() {
							eprintln!("[jit-bail] heterogeneous list literal elements: got {ty:?} want {elem_ty:?}");
						}
						return None;
					};
					elem_vals_list.push(vals);
				}
				let total_words = (elements.len() * elem_arity) as i64;
				let mut sig = Signature::new(module.target_config().default_call_conv);
				sig.params.push(AbiParam::new(ct::I64));
				sig.returns.push(AbiParam::new(ct::I64));
				let alloc_ref = self.import("ulam_jit_alloc_list", &sig, module)?;
				let words_val = self.fb.ins().iconst(ct::I64, total_words);
				let inst = self.fb.ins().call(alloc_ref, &[words_val]);
				let ptr_val = self.fb.inst_results(inst)[0];
				for (elem_idx, vals) in elem_vals_list.iter().enumerate() {
					let base_off = (elem_idx * elem_arity * 8) as i32;
					for (slot, val) in vals.iter().enumerate() {
						let off = base_off + (slot * 8) as i32;
						self.fb.ins().store(MemFlagsData::new(), *val, ptr_val, off);
					}
				}
				let len_val = self.fb.ins().iconst(ct::I64, elements.len() as i64);
				Some((JType::List(Box::new(elem_ty)), vec![ptr_val, len_val]))
			},
			Expr::Record(fields) => {
				let mut tys = Vec::with_capacity(fields.len());
				let mut vals = Vec::new();
				for (field_name, field_expr) in fields {
					let (field_ty, mut field_vals) = self.gen_expr(field_expr, frames, info, module)?;
					tys.push((*field_name, field_ty));
					vals.append(&mut field_vals);
				}
				Some((JType::Record(tys), vals))
			},
			other => {
				if trace_jit_enabled() {
					let kind = match other {
						Expr::Bool(_) => "Bool",
						Expr::Integer(_) => "Integer",
						Expr::Float(_) => "Float",
						Expr::String(_) => "String",
						Expr::Ident(_) => "Ident",
						Expr::Block(_) => "Block",
						Expr::If { .. } => "If",
						Expr::Unary { .. } => "Unary",
						Expr::Binary { .. } => "Binary",
						Expr::Call { .. } => "Call",
						Expr::FieldAccess { .. } => "FieldAccess",
						Expr::Index { .. } => "Index",
						Expr::Record(_) => "Record",
						Expr::List(_) => "List",
						Expr::Closure { .. } => "Closure",
					};
					eprintln!("[jit-bail] unsupported expr kind {kind}");
				}
				None
			},
		}
	}

	fn gen_if(
		&mut self,
		cond: &Spanned<Expr<'t>>,
		then_branch: &Spanned<Block<'t>>,
		else_branch: &Spanned<Block<'t>>,
		frames: &mut Locals<'t>,
		info: &FnInfo<'t>,
		module: &mut JITModule,
	) -> GenResult<(JType<'t>, Vec<CVal>)> {
		let (cond_ty, cond_vals) = self.gen_expr(cond, frames, info, module)?;
		if cond_ty != JType::Bool {
			return None;
		}
		let b1 = self.fb.ins().icmp_imm_s(IntCC::NotEqual, cond_vals[0], 0);
		let then_bb = self.fb.create_block();
		let else_bb = self.fb.create_block();
		let merge_bb = self.fb.create_block();
		self.fb.ins().brif(b1, then_bb, &[], else_bb, &[]);

		let snapshot: Locals<'t> = frames.clone();
		self.leak_stack.push(HashSet::new());
		self.fb.switch_to_block(then_bb);
		let then_result = self.gen_block(&then_branch.inner, frames, info, module);
		let then_leaks = self.leak_stack.pop().unwrap_or_default();
		let (then_ty, then_vals) = then_result?;
		let mut flat_kinds = Vec::new();
		then_ty.flat_kinds(&mut flat_kinds);
		let merge_vars: Vec<Variable> = flat_kinds.iter().map(|kind| self.fb.declare_var(kind.ctype())).collect();
		for (var, val) in merge_vars.iter().zip(then_vals.iter()) {
			self.fb.def_var(*var, *val);
		}
		self.fb.ins().jump(merge_bb, &[]);
		self.seal_once(then_bb);

		*frames = snapshot.clone();
		self.leak_stack.push(HashSet::new());
		self.fb.switch_to_block(else_bb);
		let else_result = self.gen_block(&else_branch.inner, frames, info, module);
		let else_leaks = self.leak_stack.pop().unwrap_or_default();
		let (else_ty, else_vals) = else_result?;
		let else_vals = if else_ty != then_ty {
			match permute_to_match(&else_ty, else_vals, &then_ty) {
				Some(permuted) => permuted,
				None => {
					if trace_jit_enabled() {
						eprintln!("[jit-bail] if branch type mismatch: {then_ty:?} vs {else_ty:?}");
					}
					return None;
				},
			}
		} else {
			else_vals
		};
		for (var, val) in merge_vars.iter().zip(else_vals.iter()) {
			self.fb.def_var(*var, *val);
		}
		self.fb.ins().jump(merge_bb, &[]);
		self.seal_once(else_bb);

		self.fb.switch_to_block(merge_bb);
		let merged_vals: Vec<CVal> = merge_vars.iter().map(|var| self.fb.use_var(*var)).collect();
		self.seal_once(merge_bb);

		*frames = snapshot;
		for name in then_leaks.iter().chain(else_leaks.iter()) {
			for frame in frames.iter_mut() {
				frame.remove(name);
			}
			self.leak_bail.insert(name);
		}
		Some((then_ty, merged_vals))
	}

	fn gen_binary(
		&mut self,
		op: BinaryOp,
		lhs: &Spanned<Expr<'t>>,
		rhs: &Spanned<Expr<'t>>,
		frames: &mut Locals<'t>,
		info: &FnInfo<'t>,
		module: &mut JITModule,
	) -> GenResult<(JType<'t>, Vec<CVal>)> {
		if op == BinaryOp::PipeMap {
			if let Some((start_expr, stop_expr, param_name, body_expr)) =
				match_range_pipe_map_unbounded(lhs, rhs)
			{
				let range_shadowed = frames.iter().rev().any(|frame| frame.contains_key("range"));
				if !range_shadowed {
					return self.gen_range_map(
						start_expr,
						stop_expr,
						param_name,
						body_expr,
						frames,
						info,
						module,
					);
				}
			}
			return None;
		}
		let (left_ty, left_vals) = self.gen_expr(lhs, frames, info, module)?;
		let (right_ty, right_vals) = self.gen_expr(rhs, frames, info, module)?;
		match op {
			BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul => {
				if left_ty == JType::Int && right_ty == JType::Int {
					let v = match op {
						BinaryOp::Add => self.fb.ins().iadd(left_vals[0], right_vals[0]),
						BinaryOp::Sub => self.fb.ins().isub(left_vals[0], right_vals[0]),
						_ => self.fb.ins().imul(left_vals[0], right_vals[0]),
					};
					Some((JType::Int, vec![v]))
				} else {
					let a = self.to_float(&left_ty, &left_vals)?;
					let b = self.to_float(&right_ty, &right_vals)?;
					let v = match op {
						BinaryOp::Add => self.fb.ins().fadd(a, b),
						BinaryOp::Sub => self.fb.ins().fsub(a, b),
						_ => self.fb.ins().fmul(a, b),
					};
					Some((JType::Float, vec![v]))
				}
			},
			BinaryOp::Div => {
				let a = self.to_float(&left_ty, &left_vals)?;
				let b = self.to_float(&right_ty, &right_vals)?;
				Some((JType::Float, vec![self.fb.ins().fdiv(a, b)]))
			},
			BinaryOp::Mod => {
				if left_ty != JType::Int || right_ty != JType::Int {
					return None;
				}
				Some((JType::Int, vec![self.fb.ins().srem(left_vals[0], right_vals[0])]))
			},
			BinaryOp::Eq | BinaryOp::NotEq => {
				let eq = self.gen_numeric_eq(&left_ty, &left_vals, &right_ty, &right_vals)?;
				let b1 = if op == BinaryOp::Eq { eq } else { self.fb.ins().icmp_imm_s(IntCC::Equal, eq, 0) };
				Some((JType::Bool, vec![self.bool_from_b1(b1)]))
			},
			BinaryOp::Lt | BinaryOp::Lte | BinaryOp::Gt | BinaryOp::Gte => {
				let a = self.to_float(&left_ty, &left_vals)?;
				let b = self.to_float(&right_ty, &right_vals)?;
				let cc = match op {
					BinaryOp::Lt => FloatCC::LessThan,
					BinaryOp::Lte => FloatCC::LessThanOrEqual,
					BinaryOp::Gt => FloatCC::GreaterThan,
					_ => FloatCC::GreaterThanOrEqual,
				};
				let b1 = self.fb.ins().fcmp(cc, a, b);
				Some((JType::Bool, vec![self.bool_from_b1(b1)]))
			},
			BinaryOp::And | BinaryOp::Or => {
				if left_ty != JType::Bool || right_ty != JType::Bool {
					return None;
				}
				let v = match op {
					BinaryOp::And => self.fb.ins().band(left_vals[0], right_vals[0]),
					_ => self.fb.ins().bor(left_vals[0], right_vals[0]),
				};
				Some((JType::Bool, vec![v]))
			},
			BinaryOp::Pipe | BinaryOp::PipeMap => None,
		}
	}

	fn gen_range_map(
		&mut self,
		start_expr: &Spanned<Expr<'t>>,
		stop_expr: &Spanned<Expr<'t>>,
		param_name: &'t str,
		body_expr: &Spanned<Expr<'t>>,
		frames: &mut Locals<'t>,
		info: &FnInfo<'t>,
		module: &mut JITModule,
	) -> GenResult<(JType<'t>, Vec<CVal>)> {
		let (start_ty, start_vals) = self.gen_expr(start_expr, frames, info, module)?;
		let (stop_ty, stop_vals) = self.gen_expr(stop_expr, frames, info, module)?;
		if start_ty != JType::Int || stop_ty != JType::Int {
			return None;
		}
		let start_val = start_vals[0];
		let stop_val = stop_vals[0];
		let raw_len = self.fb.ins().isub(stop_val, start_val);
		let zero = self.fb.ins().iconst(ct::I64, 0);
		let has_items = self.fb.ins().icmp(IntCC::SignedGreaterThan, raw_len, zero);
		let len_val = self.fb.ins().select(has_items, raw_len, zero);

		let first_bb = self.fb.create_block();
		let empty_bb = self.fb.create_block();
		let loop_hdr_bb = self.fb.create_block();
		let loop_body_bb = self.fb.create_block();
		let merge_bb = self.fb.create_block();
		self.fb.ins().brif(has_items, first_bb, &[], empty_bb, &[]);

		// Allocate variables to hold the merged `(ptr, len)` result and loop counter.
		let ptr_var = self.fb.declare_var(ct::I64);
		let idx_var = self.fb.declare_var(ct::I64);

		// Snapshot frames so inner closure bindings never leak outside.
		let snapshot: Locals<'t> = frames.clone();

		// 1. Empty branch: return `(0, 0)`.
		self.fb.switch_to_block(empty_bb);
		self.seal_once(empty_bb);
		self.fb.def_var(ptr_var, zero);
		self.fb.ins().jump(merge_bb, &[]);

		// 2. First iteration (`idx = 0`): evaluates element 0, establishes `elem_ty`,
		//    allocates `len * elem_arity` words, stores element 0, and branches to the
		//    loop header starting at `idx = 1` (or straight to `merge_bb` if `len == 1`).
		self.fb.switch_to_block(first_bb);
		self.seal_once(first_bb);
		let mut first_scope = HashMap::new();
		first_scope.insert(param_name, (JType::Int, vec![start_val]));
		frames.push(first_scope);
		self.leak_stack.push(HashSet::new());
		let (first_ty, first_vals) = self.gen_expr(body_expr, frames, info, module)?;
		let _ = self.leak_stack.pop();
		*frames = snapshot.clone();

		let elem_ty = sort_jtype_records(&first_ty);
		let mut kinds = Vec::new();
		elem_ty.flat_kinds(&mut kinds);
		let elem_arity = kinds.len();
		let first_sorted = if first_ty == elem_ty {
			first_vals
		} else {
			permute_to_match(&first_ty, first_vals, &elem_ty)?
		};

		let total_words = self.fb.ins().imul_imm_s(len_val, elem_arity as i64);
		let mut sig = Signature::new(module.target_config().default_call_conv);
		sig.params.push(AbiParam::new(ct::I64));
		sig.returns.push(AbiParam::new(ct::I64));
		let alloc_ref = self.import("ulam_jit_alloc_list", &sig, module)?;
		let inst = self.fb.ins().call(alloc_ref, &[total_words]);
		let ptr_val = self.fb.inst_results(inst)[0];
		self.fb.def_var(ptr_var, ptr_val);

		for (slot, val) in first_sorted.iter().enumerate() {
			let off = (slot * 8) as i32;
			self.fb.ins().store(MemFlagsData::new(), *val, ptr_val, off);
		}
		let one = self.fb.ins().iconst(ct::I64, 1);
		self.fb.def_var(idx_var, one);
		self.fb.ins().jump(loop_hdr_bb, &[]);

		// 3. Loop header: `while idx < len`.
		self.fb.switch_to_block(loop_hdr_bb);
		let cur_idx = self.fb.use_var(idx_var);
		let cont = self.fb.ins().icmp(IntCC::SignedLessThan, cur_idx, len_val);
		self.fb.ins().brif(cont, loop_body_bb, &[], merge_bb, &[]);

		// 4. Loop body: evaluate `body(start + cur_idx)` and store into `ptr + cur_idx * elem_arity * 8`.
		self.fb.switch_to_block(loop_body_bb);
		self.seal_once(loop_body_bb);
		let cur_i = self.fb.ins().iadd(start_val, cur_idx);
		let mut body_scope = HashMap::new();
		body_scope.insert(param_name, (JType::Int, vec![cur_i]));
		frames.push(body_scope);
		self.leak_stack.push(HashSet::new());
		let (body_ty, body_vals) = self.gen_expr(body_expr, frames, info, module)?;
		let _ = self.leak_stack.pop();
		*frames = snapshot;

		let body_sorted = if body_ty == elem_ty {
			body_vals
		} else if types_equal_modulo_order(&body_ty, &elem_ty) {
			permute_to_match(&body_ty, body_vals, &elem_ty)?
		} else {
			return None;
		};
		let stride_bytes = (elem_arity * 8) as i64;
		let byte_off = self.fb.ins().imul_imm_s(cur_idx, stride_bytes);
		let elem_ptr = self.fb.ins().iadd(ptr_val, byte_off);
		for (slot, val) in body_sorted.iter().enumerate() {
			let off = (slot * 8) as i32;
			self.fb.ins().store(MemFlagsData::new(), *val, elem_ptr, off);
		}
		let next_idx = self.fb.ins().iadd_imm_s(cur_idx, 1);
		self.fb.def_var(idx_var, next_idx);
		self.fb.ins().jump(loop_hdr_bb, &[]);
		self.seal_once(loop_hdr_bb);

		// 5. Merge block: return `(ptr, len)` as `JType::List(elem_ty)`.
		self.fb.switch_to_block(merge_bb);
		self.seal_once(merge_bb);
		let merged_ptr = self.fb.use_var(ptr_var);
		Some((JType::List(Box::new(elem_ty)), vec![merged_ptr, len_val]))
	}

	fn gen_numeric_eq(
		&mut self,
		left_ty: &JType<'t>,
		left_vals: &[CVal],
		right_ty: &JType<'t>,
		right_vals: &[CVal],
	) -> GenResult<CVal> {
		match (left_ty, right_ty) {
			(JType::Int, JType::Int) | (JType::String, JType::String) => {
				Some(self.fb.ins().icmp(IntCC::Equal, left_vals[0], right_vals[0]))
			},
			(JType::Bool, JType::Bool) => Some(self.fb.ins().icmp(IntCC::Equal, left_vals[0], right_vals[0])),
			(JType::Float | JType::Int, JType::Float | JType::Int) => {
				let a = self.to_float(left_ty, left_vals)?;
				let b = self.to_float(right_ty, right_vals)?;
				Some(self.fb.ins().fcmp(FloatCC::Equal, a, b))
			},
			_ => None,
		}
	}

	fn gen_call(
		&mut self,
		callee: &Spanned<Expr<'t>>,
		args: &[CallArg<'t>],
		frames: &mut Locals<'t>,
		info: &FnInfo<'t>,
		module: &mut JITModule,
	) -> GenResult<(JType<'t>, Vec<CVal>)> {
		if let Expr::FieldAccess { base, field } = &callee.inner {
			if let Expr::Ident(base_name) = &base.inner {
				let dep_name = info
					.field_callee_keys
					.get(&(*base_name, field.inner))
					.cloned()
					.unwrap_or_else(|| format!("{base_name}.{}", field.inner));
				if let Some(dep) = self.infos.get(&dep_name) {
					let dep_params: Vec<(&'t str, JType<'t>)> = dep.params.clone();
					let dep_ret = dep.ret.clone();
					return self.gen_call_user(&dep_name, &dep_params, &dep_ret, args, frames, info, module);
				}
			}
			return None;
		}
		let Expr::Ident(callee_name) = &callee.inner else {
			return None;
		};
		if let Some((ty, vals)) = self.lookup_local(frames, callee_name) {
			let JType::Function { params, ret } = ty else {
				return None;
			};
			return self.gen_call_indirect(vals[0], &params, &ret, args, frames, info, module);
		}
		if let Some(key) = info.fn_globals.get(*callee_name) {
			let dep_name = key.clone();
			let dep = self.infos.get(&dep_name)?;
			let dep_params: Vec<(&'t str, JType<'t>)> = dep.params.clone();
			let dep_ret = dep.ret.clone();
			return self.gen_call_user(&dep_name, &dep_params, &dep_ret, args, frames, info, module);
		}
		if self.infos.contains_key(*callee_name) {
			let dep_name = (*callee_name).to_string();
			let dep = &self.infos[&dep_name];
			// Clone the small descriptor pieces we need so the borrow of
			// self.infos does not conflict with mutable gen state below.
			let dep_params: Vec<(&'t str, JType<'t>)> = dep.params.clone();
			let dep_ret = dep.ret.clone();
			return self.gen_call_user(&dep_name, &dep_params, &dep_ret, args, frames, info, module);
		}
		match *callee_name {
			"sin" | "cos" | "tan" | "asin" | "acos" | "exp" | "ln" | "floor" | "ceil" | "round" => {
				self.gen_libm1(callee_name, args, frames, info, module)
			},
			"sqrt" => {
				let (arg_ty, arg_vals) = self.gen_single_arg(args, frames, info, module)?;
				let f = self.to_float(&arg_ty, &arg_vals)?;
				Some((JType::Float, vec![self.fb.ins().sqrt(f)]))
			},
			"abs" => {
				let (arg_ty, arg_vals) = self.gen_single_arg(args, frames, info, module)?;
				let f = self.to_float(&arg_ty, &arg_vals)?;
				Some((JType::Float, vec![self.fb.ins().fabs(f)]))
			},
			"len" => {
				let (arg_ty, arg_vals) = self.gen_single_arg(args, frames, info, module)?;
				if matches!(arg_ty, JType::List(_)) {
					Some((JType::Int, vec![arg_vals[1]]))
				} else {
					None
				}
			},
			"fract" => {
				let (arg_ty, arg_vals) = self.gen_single_arg(args, frames, info, module)?;
				let f = self.to_float(&arg_ty, &arg_vals)?;
				let t = self.fb.ins().trunc(f);
				Some((JType::Float, vec![self.fb.ins().fsub(f, t)]))
			},
			"atan2" => self.gen_atan2(args, frames, info, module),
			"int" => {
				let (arg_ty, arg_vals) = self.gen_single_arg(args, frames, info, module)?;
				let f = self.to_float(&arg_ty, &arg_vals)?;
				let mut sig = Signature::new(module.target_config().default_call_conv);
				sig.params.push(AbiParam::new(ct::F32));
				sig.returns.push(AbiParam::new(ct::I64));
				let func_ref = self.import("ulam_float_to_int", &sig, module)?;
				Some((JType::Int, { let inst = self.fb.ins().call(func_ref, &[f]); vec![self.fb.inst_results(inst)[0]] }))
			},
			"worley" => self.gen_worley(args, frames, info, module),
			"noise" => self.gen_noise(args, frames, info, module),
			"rand" => self.gen_rand(args, frames, info, module),
			"sdf_tube" => self.gen_sdf_spline(args, frames, info, module),
			"sdf_bounded" => self.gen_sdf_bounded(args, frames, info, module),
			"sdf_bounded_box" => self.gen_sdf_bounded_box(args, frames, info, module),
			"eval_frame" => self.gen_eval_frame(args, frames, info, module, false),
			"eval_tangent_frame" => self.gen_eval_frame(args, frames, info, module, true),
			_ => {
				if trace_jit_enabled() {
					eprintln!("[jit-bail] unknown callee {callee_name}");
				}
				None
			},
		}
	}

	fn gen_single_arg(
		&mut self,
		args: &[CallArg<'t>],
		frames: &mut Locals<'t>,
		info: &FnInfo<'t>,
		module: &mut JITModule,
	) -> GenResult<(JType<'t>, Vec<CVal>)> {
		if args.len() != 1 || args[0].name.is_some() {
			return None;
		}
		self.gen_expr(&args[0].expr, frames, info, module)
	}

	fn gen_libm1(
		&mut self,
		name: &str,
		args: &[CallArg<'t>],
		frames: &mut Locals<'t>,
		info: &FnInfo<'t>,
		module: &mut JITModule,
	) -> GenResult<(JType<'t>, Vec<CVal>)> {
		let (arg_ty, arg_vals) = self.gen_single_arg(args, frames, info, module)?;
		let f = self.to_float(&arg_ty, &arg_vals)?;
		let libm_name = match name {
			"ln" => "logf",
			"sin" => "sinf",
			"cos" => "cosf",
			"tan" => "tanf",
			"asin" => "asinf",
			"acos" => "acosf",
			"exp" => "expf",
			"floor" => "floorf",
			"ceil" => "ceilf",
			"round" => "roundf",
			_ => return None,
		};
		let mut sig = Signature::new(module.target_config().default_call_conv);
		sig.params.push(AbiParam::new(ct::F32));
		sig.returns.push(AbiParam::new(ct::F32));
		let func_ref = self.import(libm_name, &sig, module)?;
		Some((JType::Float, { let inst = self.fb.ins().call(func_ref, &[f]); vec![self.fb.inst_results(inst)[0]] }))
	}

	fn gen_atan2(
		&mut self,
		args: &[CallArg<'t>],
		frames: &mut Locals<'t>,
		info: &FnInfo<'t>,
		module: &mut JITModule,
	) -> GenResult<(JType<'t>, Vec<CVal>)> {
		if args.len() != 2 {
			return None;
		}
		let mut by_name: HashMap<&'t str, &CallArg<'t>> = HashMap::new();
		let mut positional: Vec<&CallArg<'t>> = Vec::new();
		for arg in args {
			match &arg.name {
				Some(name) => {
					by_name.insert(name.inner, arg);
				},
				None => positional.push(arg),
			}
		}
		let y_arg = by_name.get("y").copied().or_else(|| positional.first().copied())?;
		let x_arg = by_name.get("x").copied().or_else(|| positional.get(1).copied())?;
		let (y_ty, y_vals) = self.gen_expr(&y_arg.expr, frames, info, module)?;
		let y = self.to_float(&y_ty, &y_vals)?;
		let (x_ty, x_vals) = self.gen_expr(&x_arg.expr, frames, info, module)?;
		let x = self.to_float(&x_ty, &x_vals)?;
		let mut sig = Signature::new(module.target_config().default_call_conv);
		sig.params.push(AbiParam::new(ct::F32));
		sig.params.push(AbiParam::new(ct::F32));
		sig.returns.push(AbiParam::new(ct::F32));
		let func_ref = self.import("atan2f", &sig, module)?;
		Some((JType::Float, { let inst = self.fb.ins().call(func_ref, &[y, x]); vec![self.fb.inst_results(inst)[0]] }))
	}

	fn gen_spatial_noise_args(
		&mut self,
		args: &[CallArg<'t>],
		frames: &mut Locals<'t>,
		info: &FnInfo<'t>,
		module: &mut JITModule,
	) -> GenResult<(CVal, CVal, CVal, CVal, CVal)> {
		let mut by_name: HashMap<&'t str, &CallArg<'t>> = HashMap::new();
		let mut positional: Vec<&CallArg<'t>> = Vec::new();
		for arg in args {
			match &arg.name {
				Some(name) => {
					by_name.insert(name.inner, arg);
				},
				None => positional.push(arg),
			}
		}
		let pick = |idx: usize, param_name: &'t str| by_name.get(param_name).copied().or_else(|| positional.get(idx).copied());
		let seed_arg = pick(0, "seed")?;
		let x_arg = pick(1, "x")?;
		let y_arg = pick(2, "y")?;
		let z_arg = pick(3, "z");

		let (seed_ty, seed_vals) = self.gen_expr(&seed_arg.expr, frames, info, module)?;
		if seed_ty != JType::Int {
			return None;
		}
		let (x_ty, x_vals) = self.gen_expr(&x_arg.expr, frames, info, module)?;
		let x = self.to_float(&x_ty, &x_vals)?;
		let (y_ty, y_vals) = self.gen_expr(&y_arg.expr, frames, info, module)?;
		let y = self.to_float(&y_ty, &y_vals)?;
		let (z_val, has_z) = match z_arg {
			Some(z_arg) => {
				let (z_ty, z_vals) = self.gen_expr(&z_arg.expr, frames, info, module)?;
				(self.to_float(&z_ty, &z_vals)?, 1i64)
			},
			None => (self.fb.ins().f32const(0.0), 0i64),
		};
		let has_z_val = self.fb.ins().iconst(ct::I32, has_z);
		Some((seed_vals[0], x, y, z_val, has_z_val))
	}

	fn gen_noise(
		&mut self,
		args: &[CallArg<'t>],
		frames: &mut Locals<'t>,
		info: &FnInfo<'t>,
		module: &mut JITModule,
	) -> GenResult<(JType<'t>, Vec<CVal>)> {
		let (seed, x, y, z_val, has_z_val) = self.gen_spatial_noise_args(args, frames, info, module)?;
		let mut sig = Signature::new(module.target_config().default_call_conv);
		sig.params.push(AbiParam::new(ct::I64));
		sig.params.push(AbiParam::new(ct::F32));
		sig.params.push(AbiParam::new(ct::F32));
		sig.params.push(AbiParam::new(ct::F32));
		sig.params.push(AbiParam::new(ct::I32));
		sig.returns.push(AbiParam::new(ct::F32));
		let func_ref = self.import("ulam_noise", &sig, module)?;
		let call_inst = self.fb.ins().call(func_ref, &[seed, x, y, z_val, has_z_val]);
		Some((JType::Float, vec![self.fb.inst_results(call_inst)[0]]))
	}

	fn gen_rand(
		&mut self,
		args: &[CallArg<'t>],
		frames: &mut Locals<'t>,
		info: &FnInfo<'t>,
		module: &mut JITModule,
	) -> GenResult<(JType<'t>, Vec<CVal>)> {
		let mut by_name: HashMap<&'t str, &CallArg<'t>> = HashMap::new();
		let mut positional: Vec<&CallArg<'t>> = Vec::new();
		for arg in args {
			match &arg.name {
				Some(name) => {
					by_name.insert(name.inner, arg);
				},
				None => positional.push(arg),
			}
		}
		let pick = |idx: usize, param_name: &'t str| by_name.get(param_name).copied().or_else(|| positional.get(idx).copied());
		let names = ["seed", "x", "y", "z"];
		let mut vals = Vec::with_capacity(4);
		for (idx, name) in names.iter().enumerate() {
			let arg = pick(idx, name)?;
			let (ty, arg_vals) = self.gen_expr(&arg.expr, frames, info, module)?;
			let v = match ty {
				JType::Int => arg_vals[0],
				JType::Float => {
					let mut sig = Signature::new(module.target_config().default_call_conv);
					sig.params.push(AbiParam::new(ct::F32));
					sig.returns.push(AbiParam::new(ct::I64));
					let func_ref = self.import("ulam_float_to_int", &sig, module)?;
					let inst = self.fb.ins().call(func_ref, &[arg_vals[0]]);
					self.fb.inst_results(inst)[0]
				},
				_ => return None,
			};
			vals.push(v);
		}
		let mut sig = Signature::new(module.target_config().default_call_conv);
		for _ in 0..4 {
			sig.params.push(AbiParam::new(ct::I64));
		}
		sig.returns.push(AbiParam::new(ct::F32));
		let func_ref = self.import("ulam_rand", &sig, module)?;
		let call_inst = self.fb.ins().call(func_ref, &vals);
		Some((JType::Float, vec![self.fb.inst_results(call_inst)[0]]))
	}

	fn gen_sdf_spline(
		&mut self,
		args: &[CallArg<'t>],
		frames: &mut Locals<'t>,
		info: &FnInfo<'t>,
		module: &mut JITModule,
	) -> GenResult<(JType<'t>, Vec<CVal>)> {
		let mut by_name: HashMap<&'t str, &CallArg<'t>> = HashMap::new();
		let mut positional: Vec<&CallArg<'t>> = Vec::new();
		for arg in args {
			match &arg.name {
				Some(name) => {
					by_name.insert(name.inner, arg);
				},
				None => positional.push(arg),
			}
		}
		let pick = |idx: usize, param_name: &'t str| by_name.get(param_name).copied().or_else(|| positional.get(idx).copied());
		let p_arg = pick(0, "p")?;
		let curve_arg = pick(1, "curve")?;
		let radius_arg = pick(2, "radius")?;
		let seg_arg = pick(3, "segments");

		let Expr::Ident(curve_name) = &curve_arg.expr.inner else {
			return None;
		};
		let spline = info.spline_globals.get(*curve_name)?;
		let segments = match seg_arg {
			Some(arg) => match arg.expr.inner {
				Expr::Integer(n) => (n as usize).clamp(1, 128),
				_ => return None,
			},
			None => 8,
		};

		let (p_ty, p_vals) = self.gen_expr(&p_arg.expr, frames, info, module)?;
		let JType::Record(fields) = p_ty else {
			return None;
		};
		let field_val = |target: &str| -> Option<CVal> {
			let mut offset = 0usize;
			for (fname, fty) in &fields {
				if *fname == target && *fty == JType::Float {
					return Some(p_vals[offset]);
				}
				offset += fty.flat_arity();
			}
			None
		};
		let px = field_val("x")?;
		let py = field_val("y")?;
		let pz = field_val("z")?;

		let pts: Box<[[f32; 3]]> = (0..=segments)
			.map(|i| spline.eval(i as f32 / segments as f32).0)
			.collect();
		let pts_ptr = pts.as_ptr() as i64;
		let pts_len = pts.len() as i64;
		self.spline_buffers.push(pts);

		let slot = self.fb.create_sized_stack_slot(cranelift_codegen::ir::StackSlotData::new(
			cranelift_codegen::ir::StackSlotKind::ExplicitSlot,
			((segments + 1) * std::mem::size_of::<f32>()) as u32,
			2,
		));
		for i in 0..=segments {
			let t = i as f32 / segments as f32;
			let r_val = match &radius_arg.expr.inner {
				Expr::Closure { parameters, body, .. } if parameters.len() == 1 => {
					let param_name = parameters[0].name.inner;
					let t_val = self.fb.ins().f32const(t);
					let mut child_scope = HashMap::new();
					child_scope.insert(param_name, (JType::Float, vec![t_val]));
					frames.push(child_scope);
					let res = self.gen_expr(body, frames, info, module);
					frames.pop();
					let (r_ty, r_vals) = res?;
					self.to_float(&r_ty, &r_vals)?
				},
				Expr::Ident(fn_name) => {
					let callee_expr = Spanned::new(Expr::Ident(fn_name), radius_arg.expr.span);
					let t_arg = CallArg {
						name: None,
						expr: Spanned::new(Expr::Float(t), radius_arg.expr.span),
					};
					let (r_ty, r_vals) = self.gen_call(&callee_expr, &[t_arg], frames, info, module)?;
					self.to_float(&r_ty, &r_vals)?
				},
				_ => return None,
			};
			self.fb.ins().stack_store(self.module_ptr_ty, r_val, slot, (i * std::mem::size_of::<f32>()) as i32);
		}
		let radii_ptr = self.fb.ins().stack_addr(self.module_ptr_ty, slot, 0);

		let ptr_val = self.fb.ins().iconst(self.module_ptr_ty, pts_ptr);
		let len_val = self.fb.ins().iconst(self.module_ptr_ty, pts_len);
		let mut sig = Signature::new(module.target_config().default_call_conv);
		sig.params.push(AbiParam::new(ct::F32));
		sig.params.push(AbiParam::new(ct::F32));
		sig.params.push(AbiParam::new(ct::F32));
		sig.params.push(AbiParam::new(self.module_ptr_ty));
		sig.params.push(AbiParam::new(self.module_ptr_ty));
		sig.params.push(AbiParam::new(self.module_ptr_ty));
		sig.returns.push(AbiParam::new(ct::F32));
		let func_ref = self.import("ulam_sdf_capsule_chain", &sig, module)?;
		let call_inst = self.fb.ins().call(func_ref, &[px, py, pz, ptr_val, radii_ptr, len_val]);
		Some((JType::Float, vec![self.fb.inst_results(call_inst)[0]]))
	}

	fn gen_eval_frame(
		&mut self,
		args: &[CallArg<'t>],
		frames: &mut Locals<'t>,
		info: &FnInfo<'t>,
		module: &mut JITModule,
		tangent_only: bool,
	) -> GenResult<(JType<'t>, Vec<CVal>)> {
		let mut by_name: HashMap<&'t str, &CallArg<'t>> = HashMap::new();
		let mut positional: Vec<&CallArg<'t>> = Vec::new();
		for arg in args {
			match &arg.name {
				Some(name) => {
					by_name.insert(name.inner, arg);
				},
				None => positional.push(arg),
			}
		}
		let pick = |idx: usize, param_name: &'t str| by_name.get(param_name).copied().or_else(|| positional.get(idx).copied());
		let curve_arg = pick(0, "curve")?;
		let t_arg = pick(1, "t")?;
		let (curve_ty, curve_vals) = self.gen_expr(&curve_arg.expr, frames, info, module)?;
		if curve_ty != JType::CubicPath {
			return None;
		}
		let path_val = curve_vals[0];
		let (t_ty, t_vals) = self.gen_expr(&t_arg.expr, frames, info, module)?;
		let t_val = self.to_float(&t_ty, &t_vals)?;

		let out_slot = self.fb.create_sized_stack_slot(StackSlotData::new(
			StackSlotKind::ExplicitSlot,
			(15 * std::mem::size_of::<f32>()) as u32,
			2,
		));
		let out_ptr = self.fb.ins().stack_addr(self.module_ptr_ty, out_slot, 0);

		let helper_name = if tangent_only {
			"ulam_eval_tangent_frame"
		} else {
			"ulam_eval_frame"
		};
		let mut sig = Signature::new(module.target_config().default_call_conv);
		sig.params.push(AbiParam::new(self.module_ptr_ty));
		sig.params.push(AbiParam::new(ct::F32));
		sig.params.push(AbiParam::new(self.module_ptr_ty));
		let func_ref = self.import(helper_name, &sig, module)?;
		self.fb.ins().call(func_ref, &[path_val, t_val, out_ptr]);

		let mut flat = Vec::with_capacity(15);
		for idx in 0..15i32 {
			flat.push(self.fb.ins().load(
				ct::F32,
				MemFlagsData::new(),
				out_ptr,
				idx * std::mem::size_of::<f32>() as i32,
			));
		}
		let vec3_ty = || {
			JType::Record(vec![
				("x", JType::Float),
				("y", JType::Float),
				("z", JType::Float),
			])
		};
		let frame_ty = JType::Record(vec![
			("position", vec3_ty()),
			("right", vec3_ty()),
			("up", vec3_ty()),
			("forward", vec3_ty()),
			("scale", vec3_ty()),
		]);
		Some((frame_ty, flat))
	}

	fn extract_vec3_vals(&self, ty: &JType<'t>, vals: &[CVal]) -> Option<[CVal; 3]> {
		let JType::Record(fields) = ty else {
			return None;
		};
		let pick = |target: &str| -> Option<CVal> {
			let mut offset = 0usize;
			for (fname, fty) in fields {
				if *fname == target && *fty == JType::Float {
					return Some(vals[offset]);
				}
				offset += fty.flat_arity();
			}
			None
		};
		Some([pick("x")?, pick("y")?, pick("z")?])
	}

	fn emit_aabb_distance(&mut self, p: [CVal; 3], min_c: [CVal; 3], max_c: [CVal; 3]) -> CVal {
		let zero = self.fb.ins().f32const(0.0);
		let half = self.fb.ins().f32const(0.5);
		let mut q = [zero; 3];
		for axis in 0..3 {
			let lo = self.fb.ins().fmin(min_c[axis], max_c[axis]);
			let hi = self.fb.ins().fmax(min_c[axis], max_c[axis]);
			let sum = self.fb.ins().fadd(lo, hi);
			let center = self.fb.ins().fmul(half, sum);
			let diff = self.fb.ins().fsub(hi, lo);
			let ext = self.fb.ins().fmul(half, diff);
			let rel = self.fb.ins().fsub(p[axis], center);
			let abs_rel = self.fb.ins().fabs(rel);
			q[axis] = self.fb.ins().fsub(abs_rel, ext);
		}
		let ox = self.fb.ins().fmax(q[0], zero);
		let oy = self.fb.ins().fmax(q[1], zero);
		let oz = self.fb.ins().fmax(q[2], zero);
		let ox2 = self.fb.ins().fmul(ox, ox);
		let oy2 = self.fb.ins().fmul(oy, oy);
		let oz2 = self.fb.ins().fmul(oz, oz);
		let sum_xy = self.fb.ins().fadd(ox2, oy2);
		let sum_xyz = self.fb.ins().fadd(sum_xy, oz2);
		let outside = self.fb.ins().sqrt(sum_xyz);
		let max_yz = self.fb.ins().fmax(q[1], q[2]);
		let max_xyz = self.fb.ins().fmax(q[0], max_yz);
		let inside = self.fb.ins().fmin(max_xyz, zero);
		self.fb.ins().fadd(outside, inside)
	}

	fn emit_guarded_eval(
		&mut self,
		d_bound: CVal,
		margin: CVal,
		p_arg: &CallArg<'t>,
		p_ty: JType<'t>,
		p_vals: Vec<CVal>,
		eval_arg: &CallArg<'t>,
		frames: &mut Locals<'t>,
		info: &FnInfo<'t>,
		module: &mut JITModule,
	) -> GenResult<(JType<'t>, Vec<CVal>)> {
		let outside = self.fb.ins().fcmp(FloatCC::GreaterThan, d_bound, margin);
		let then_bb = self.fb.create_block();
		let else_bb = self.fb.create_block();
		let merge_bb = self.fb.create_block();
		self.fb.ins().brif(outside, then_bb, &[], else_bb, &[]);

		let out_var = self.fb.declare_var(ct::F32);
		self.fb.switch_to_block(then_bb);
		self.fb.def_var(out_var, d_bound);
		self.fb.ins().jump(merge_bb, &[]);
		self.seal_once(then_bb);

		let snapshot: Locals<'t> = frames.clone();
		self.fb.switch_to_block(else_bb);
		let eval_val = match &eval_arg.expr.inner {
			Expr::Closure { parameters, body, .. } if parameters.len() == 1 => {
				let mut child_scope = HashMap::new();
				child_scope.insert(parameters[0].name.inner, (p_ty, p_vals));
				frames.push(child_scope);
				let res = self.gen_expr(body, frames, info, module);
				frames.pop();
				let (r_ty, r_vals) = res?;
				self.to_float(&r_ty, &r_vals)?
			},
			Expr::Ident(fn_name) => {
				let callee_expr = Spanned::new(Expr::Ident(fn_name), eval_arg.expr.span);
				let (r_ty, r_vals) = self.gen_call(&callee_expr, std::slice::from_ref(p_arg), frames, info, module)?;
				self.to_float(&r_ty, &r_vals)?
			},
			_ => return None,
		};
		self.fb.def_var(out_var, eval_val);
		self.fb.ins().jump(merge_bb, &[]);
		self.seal_once(else_bb);

		*frames = snapshot;
		self.fb.switch_to_block(merge_bb);
		let merged = self.fb.use_var(out_var);
		self.seal_once(merge_bb);
		Some((JType::Float, vec![merged]))
	}

	fn gen_sdf_bounded(
		&mut self,
		args: &[CallArg<'t>],
		frames: &mut Locals<'t>,
		info: &FnInfo<'t>,
		module: &mut JITModule,
	) -> GenResult<(JType<'t>, Vec<CVal>)> {
		let mut by_name: HashMap<&'t str, &CallArg<'t>> = HashMap::new();
		let mut positional: Vec<&CallArg<'t>> = Vec::new();
		for arg in args {
			match &arg.name {
				Some(name) => {
					by_name.insert(name.inner, arg);
				},
				None => positional.push(arg),
			}
		}
		let pick = |idx: usize, param_name: &'t str| by_name.get(param_name).copied().or_else(|| positional.get(idx).copied());
		let p_arg = pick(0, "p")?;
		let center_arg = pick(1, "center")?;
		let radius_arg = pick(2, "radius")?;
		let eval_arg = pick(3, "eval")?;
		let margin_arg = pick(4, "margin");

		let (p_ty, p_vals) = self.gen_expr(&p_arg.expr, frames, info, module)?;
		let [px, py, pz] = self.extract_vec3_vals(&p_ty, &p_vals)?;
		let (c_ty, c_vals) = self.gen_expr(&center_arg.expr, frames, info, module)?;
		let [cx, cy, cz] = self.extract_vec3_vals(&c_ty, &c_vals)?;
		let (r_ty, r_vals) = self.gen_expr(&radius_arg.expr, frames, info, module)?;
		let radius = self.to_float(&r_ty, &r_vals)?;
		let margin = match margin_arg {
			Some(arg) => {
				let (m_ty, m_vals) = self.gen_expr(&arg.expr, frames, info, module)?;
				self.to_float(&m_ty, &m_vals)?
			},
			None => self.fb.ins().f32const(0.08),
		};

		let dx = self.fb.ins().fsub(px, cx);
		let dy = self.fb.ins().fsub(py, cy);
		let dz = self.fb.ins().fsub(pz, cz);
		let dx2 = self.fb.ins().fmul(dx, dx);
		let dy2 = self.fb.ins().fmul(dy, dy);
		let dz2 = self.fb.ins().fmul(dz, dz);
		let d_xy = self.fb.ins().fadd(dx2, dy2);
		let d_xyz = self.fb.ins().fadd(d_xy, dz2);
		let dist = self.fb.ins().sqrt(d_xyz);
		let d_bound = self.fb.ins().fsub(dist, radius);
		self.emit_guarded_eval(d_bound, margin, p_arg, p_ty, p_vals, eval_arg, frames, info, module)
	}

	fn gen_sdf_bounded_box(
		&mut self,
		args: &[CallArg<'t>],
		frames: &mut Locals<'t>,
		info: &FnInfo<'t>,
		module: &mut JITModule,
	) -> GenResult<(JType<'t>, Vec<CVal>)> {
		let mut by_name: HashMap<&'t str, &CallArg<'t>> = HashMap::new();
		let mut positional: Vec<&CallArg<'t>> = Vec::new();
		for arg in args {
			match &arg.name {
				Some(name) => {
					by_name.insert(name.inner, arg);
				},
				None => positional.push(arg),
			}
		}
		let pick = |idx: usize, param_name: &'t str| by_name.get(param_name).copied().or_else(|| positional.get(idx).copied());
		let p_arg = pick(0, "p")?;
		let min_arg = pick(1, "min_corner")?;
		let max_arg = pick(2, "max_corner")?;
		let eval_arg = pick(3, "eval")?;
		let margin_arg = pick(4, "margin");

		let (p_ty, p_vals) = self.gen_expr(&p_arg.expr, frames, info, module)?;
		let p_vec = self.extract_vec3_vals(&p_ty, &p_vals)?;
		let (min_ty, min_vals) = self.gen_expr(&min_arg.expr, frames, info, module)?;
		let min_vec = self.extract_vec3_vals(&min_ty, &min_vals)?;
		let (max_ty, max_vals) = self.gen_expr(&max_arg.expr, frames, info, module)?;
		let max_vec = self.extract_vec3_vals(&max_ty, &max_vals)?;
		let margin = match margin_arg {
			Some(arg) => {
				let (m_ty, m_vals) = self.gen_expr(&arg.expr, frames, info, module)?;
				self.to_float(&m_ty, &m_vals)?
			},
			None => self.fb.ins().f32const(0.08),
		};

		let d_bound = self.emit_aabb_distance(p_vec, min_vec, max_vec);
		self.emit_guarded_eval(d_bound, margin, p_arg, p_ty, p_vals, eval_arg, frames, info, module)
	}

	fn gen_worley(
		&mut self,
		args: &[CallArg<'t>],
		frames: &mut Locals<'t>,
		info: &FnInfo<'t>,
		module: &mut JITModule,
	) -> GenResult<(JType<'t>, Vec<CVal>)> {
		let (seed, x, y, z_val, has_z_val) = self.gen_spatial_noise_args(args, frames, info, module)?;

		let out_slot = self.fb.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 32, 3));
		let out_addr = self.fb.ins().stack_addr(self.module_ptr_ty, out_slot, 0);
		let mut sig = Signature::new(module.target_config().default_call_conv);
		sig.params.push(AbiParam::new(ct::I64));
		sig.params.push(AbiParam::new(ct::F32));
		sig.params.push(AbiParam::new(ct::F32));
		sig.params.push(AbiParam::new(ct::F32));
		sig.params.push(AbiParam::new(ct::I32));
		sig.params.push(AbiParam::new(self.module_ptr_ty));
		sig.returns.push(AbiParam::new(ct::I64));
		let func_ref = self.import("ulam_worley", &sig, module)?;
		let call_inst = self.fb.ins().call(func_ref, &[seed, x, y, z_val, has_z_val, out_addr]);
		let id = self.fb.inst_results(call_inst)[0];
		let load_f = |codegen: &mut Self, idx: i64| {
			let addr = codegen.fb.ins().iadd_imm_s(out_addr, idx * 4);
			codegen.fb.ins().load(ct::F32, MemFlagsData::new(), addr, 0)
		};
		let d1 = load_f(self, 0);
		let d2 = load_f(self, 1);
		let edge = load_f(self, 2);
		let hash = load_f(self, 3);
		let dx = load_f(self, 4);
		let dy = load_f(self, 5);
		let dz = load_f(self, 6);
		Some((
			JType::Record(vec![
				("d1", JType::Float),
				("d2", JType::Float),
				("edge", JType::Float),
				("hash", JType::Float),
				("id", JType::Int),
				("dx", JType::Float),
				("dy", JType::Float),
				("dz", JType::Float),
			]),
			vec![d1, d2, edge, hash, id, dx, dy, dz],
		))
	}

	fn gen_call_indirect(
		&mut self,
		func_ptr: CVal,
		dep_params: &[JType<'t>],
		dep_ret: &JType<'t>,
		args: &[CallArg<'t>],
		frames: &mut Locals<'t>,
		info: &FnInfo<'t>,
		module: &mut JITModule,
	) -> GenResult<(JType<'t>, Vec<CVal>)> {
		if args.len() != dep_params.len() || args.iter().any(|arg| arg.name.is_some()) {
			return None;
		}
		let param_exprs: Vec<&Spanned<Expr<'t>>> = args.iter().map(|arg| &arg.expr).collect();

		let needed_words = dep_params
			.iter()
			.map(JType::flat_arity)
			.sum::<usize>()
			.max(dep_ret.flat_arity())
			.max(4);
		let slot_bytes = self.slot_bytes.max((needed_words * 8) as u32);
		let args_slot = self.fb.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, slot_bytes, 3));
		let rets_slot = self.fb.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, slot_bytes, 3));
		let args_addr = self.fb.ins().stack_addr(self.module_ptr_ty, args_slot, 0);
		let rets_addr = self.fb.ins().stack_addr(self.module_ptr_ty, rets_slot, 0);

		let mut flat_idx = 0usize;
		for (param_idx, param_ty) in dep_params.iter().enumerate() {
			let expr = param_exprs[param_idx];
			let (arg_ty, arg_vals) = self.gen_expr(expr, frames, info, module)?;
			let arg_vals = if arg_ty != *param_ty {
				match permute_to_match(&arg_ty, arg_vals, param_ty) {
					Some(permuted) => permuted,
					None => {
						if trace_jit_enabled() {
							eprintln!("[jit-bail] indirect call arg type mismatch");
						}
						return None;
					},
				}
			} else {
				arg_vals
			};
			let mut param_kinds = Vec::new();
			param_ty.flat_kinds(&mut param_kinds);
			for (val, _kind) in arg_vals.iter().zip(param_kinds.iter()) {
				let addr = self.fb.ins().iadd_imm_s(args_addr, (flat_idx * 8) as i64);
				self.fb.ins().store(MemFlagsData::new(), *val, addr, 0);
				flat_idx += 1;
			}
		}

		let mut abi_sig = Signature::new(module.target_config().default_call_conv);
		abi_sig.params.push(AbiParam::new(self.module_ptr_ty));
		abi_sig.params.push(AbiParam::new(self.module_ptr_ty));
		abi_sig.returns.push(AbiParam::new(ct::I64));
		let sig_ref = self.fb.func.import_signature(abi_sig);
		self.fb.ins().call_indirect(sig_ref, func_ptr, &[args_addr, rets_addr]);

		let mut ret_kinds = Vec::new();
		dep_ret.flat_kinds(&mut ret_kinds);
		let mut ret_vals = Vec::with_capacity(ret_kinds.len());
		for (idx, kind) in ret_kinds.iter().enumerate() {
			let addr = self.fb.ins().iadd_imm_s(rets_addr, (idx * 8) as i64);
			ret_vals.push(self.fb.ins().load(kind.ctype(), MemFlagsData::new(), addr, 0));
		}
		Some((dep_ret.clone(), ret_vals))
	}

	fn gen_call_user(
		&mut self,
		dep_name: &str,
		dep_params: &[(&'t str, JType<'t>)],
		dep_ret: &JType<'t>,
		args: &[CallArg<'t>],
		frames: &mut Locals<'t>,
		info: &FnInfo<'t>,
		module: &mut JITModule,
	) -> GenResult<(JType<'t>, Vec<CVal>)> {
		if args.len() > dep_params.len() {
			return None;
		}
		let dep_defaults: Vec<Option<Spanned<Expr<'t>>>> = self
			.infos
			.get(dep_name)
			.map(|d| d.defaults.clone())
			.unwrap_or_default();
		let mut param_exprs: Vec<Option<&Spanned<Expr<'t>>>> = vec![None; dep_params.len()];
		let mut positional_idx = 0usize;
		let mut named_seen = false;
		for arg in args {
			let param_idx = match &arg.name {
				Some(name) => {
					named_seen = true;
					dep_params.iter().position(|(param_name, _)| *param_name == name.inner)?
				},
				None => {
					if named_seen {
						return None;
					}
					let idx = positional_idx;
					positional_idx += 1;
					idx
				},
			};
			if param_idx >= dep_params.len() || param_exprs[param_idx].is_some() {
				return None;
			}
			param_exprs[param_idx] = Some(&arg.expr);
		}
		for param_idx in 0..dep_params.len() {
			if param_exprs[param_idx].is_none()
				&& dep_defaults.get(param_idx).and_then(|d| d.as_ref()).is_none()
			{
				return None;
			}
		}
		let param_expr = |idx: usize| -> Option<&Spanned<Expr<'t>>> {
			param_exprs[idx].or_else(|| dep_defaults.get(idx).and_then(|d| d.as_ref()))
		};

		// General SSA-level inlining for small pure functions: eliminates call
		// marshaling overhead and lets Cranelift fold constants and dead fields
		// across call boundaries.
		const MAX_INLINE_EXPRS: usize = 120;
		const MAX_INLINE_DEPTH: usize = 6;
		if let Some(dep_info) = self.infos.get(dep_name) {
			if self.inline_stack.len() < MAX_INLINE_DEPTH
				&& !self.inline_stack.iter().any(|s| s == dep_name)
				&& count_exprs_capped(&dep_info.body, MAX_INLINE_EXPRS + 1) <= MAX_INLINE_EXPRS
			{
				let mut callee_frames: Locals<'t> = vec![HashMap::new()];
				for (param_idx, (param_name, param_ty)) in dep_params.iter().enumerate() {
					let expr = param_expr(param_idx)?;
					let (arg_ty, arg_vals) = self.gen_expr(expr, frames, info, module)?;
					let arg_vals = if arg_ty != *param_ty {
						match permute_to_match(&arg_ty, arg_vals, param_ty) {
							Some(permuted) => permuted,
							None => {
								if trace_jit_enabled() {
									eprintln!("[jit-bail] call arg type mismatch for {}", dep_name);
								}
								return None;
							},
						}
					} else {
						arg_vals
					};
					callee_frames[0].insert(param_name, (param_ty.clone(), arg_vals));
				}

				let saved_leak_stack = std::mem::take(&mut self.leak_stack);
				let saved_leak_bail = std::mem::take(&mut self.leak_bail);
				self.inline_stack.push(dep_name.to_string());
				let body_res = self.gen_expr(&dep_info.body, &mut callee_frames, dep_info, module);
				self.inline_stack.pop();
				self.leak_stack = saved_leak_stack;
				self.leak_bail = saved_leak_bail;

				let (ret_ty, ret_vals) = body_res?;
				let ret_vals = if ret_ty != *dep_ret {
					permute_to_match(&ret_ty, ret_vals, dep_ret)?
				} else {
					ret_vals
				};
				return Some((dep_ret.clone(), ret_vals));
			}
		}

		let args_slot = self.fb.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, self.slot_bytes, 3));
		let rets_slot = self.fb.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, self.slot_bytes, 3));
		let args_addr = self.fb.ins().stack_addr(self.module_ptr_ty, args_slot, 0);
		let rets_addr = self.fb.ins().stack_addr(self.module_ptr_ty, rets_slot, 0);

		let mut flat_idx = 0usize;
		for (param_idx, (_, param_ty)) in dep_params.iter().enumerate() {
			let expr = param_expr(param_idx)?;
			let (arg_ty, arg_vals) = self.gen_expr(expr, frames, info, module)?;
			let arg_vals = if arg_ty != *param_ty {
				match permute_to_match(&arg_ty, arg_vals, param_ty) {
					Some(permuted) => permuted,
					None => {
						if trace_jit_enabled() {
							eprintln!("[jit-bail] call arg type mismatch for {}", dep_name);
						}
						return None;
					},
				}
			} else {
				arg_vals
			};
			let mut param_kinds = Vec::new();
			param_ty.flat_kinds(&mut param_kinds);
			for (val, _kind) in arg_vals.iter().zip(param_kinds.iter()) {
				let addr = self.fb.ins().iadd_imm_s(args_addr, (flat_idx * 8) as i64);
				self.fb.ins().store(MemFlagsData::new(), *val, addr, 0);
				flat_idx += 1;
			}
		}

		let func_ref = module.declare_func_in_func(self.func_ids[dep_name], &mut self.fb.func);
		self.fb.ins().call(func_ref, &[args_addr, rets_addr]);

		let mut ret_kinds = Vec::new();
		dep_ret.flat_kinds(&mut ret_kinds);
		let mut ret_vals = Vec::with_capacity(ret_kinds.len());
		for (idx, kind) in ret_kinds.iter().enumerate() {
			let addr = self.fb.ins().iadd_imm_s(rets_addr, (idx * 8) as i64);
			ret_vals.push(self.fb.ins().load(kind.ctype(), MemFlagsData::new(), addr, 0));
		}
		Some((dep_ret.clone(), ret_vals))
	}
}

