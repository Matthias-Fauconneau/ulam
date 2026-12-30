use super::*;

// ---------------------------------------------------------------------------
// Invocation entry point

fn try_map_args(param_names: &[String], args: &[EvaluatedArg], out: &mut [usize]) -> bool {
	if args.len() != param_names.len() || param_names.len() >= 64 || out.len() < param_names.len() {
		return false;
	}
	for slot in out.iter_mut() {
		*slot = usize::MAX;
	}
	let mut seen_mask: u64 = 0;
	let mut positional_idx = 0usize;
	let mut named_seen = false;
	for (arg_idx, arg) in args.iter().enumerate() {
		let param_idx = match &arg.name {
			Some(name) => {
				named_seen = true;
				match param_names.iter().position(|param_name| param_name == name.inner) {
					Some(idx) => idx,
					None => return false,
				}
			},
			None => {
				if named_seen {
					return false;
				}
				let idx = positional_idx;
				positional_idx += 1;
				idx
			},
		};
		if param_idx >= param_names.len() || seen_mask & (1u64 << param_idx) != 0 {
			return false;
		}
		seen_mask |= 1u64 << param_idx;
		out[param_idx] = arg_idx;
	}
	!out[..param_names.len()].iter().any(|&idx| idx == usize::MAX)
}

/// Counts AST expression nodes, stopping early at `cap`.
pub(crate) fn count_exprs_capped(expr: &Spanned<Expr>, cap: usize) -> usize {
	use std::cell::Cell;
	let count = Cell::new(0usize);
	fn walk(expr: &Spanned<Expr>, count: &Cell<usize>, cap: usize) {
		if count.get() >= cap {
			return;
		}
		count.set(count.get() + 1);
		match &expr.inner {
			Expr::Block(block) => {
				for stmt in &block.statements {
					match stmt {
						Statement::Binding { expr, .. } => walk(expr, count, cap),
						Statement::Expr(e) => walk(e, count, cap),
					}
				}
				walk(&block.tail_expression, count, cap);
			},
			Expr::Call { callee, args } => {
				walk(callee, count, cap);
				for arg in args {
					walk(&arg.expr, count, cap);
				}
			},
			Expr::If { cond, then_branch, else_branch } => {
				walk(cond, count, cap);
				walk_block(&then_branch.inner, count, cap);
				walk_block(&else_branch.inner, count, cap);
			},
			Expr::Closure { body, .. } => walk(body, count, cap),
			Expr::List(elements) => {
				for element in elements {
					walk(element, count, cap);
				}
			},
			Expr::Record(fields) => {
				for (_, field_expr) in fields {
					walk(field_expr, count, cap);
				}
			},
			Expr::Unary { operand, .. } => walk(operand, count, cap),
			Expr::Binary { lhs, rhs, .. } => {
				walk(lhs, count, cap);
				walk(rhs, count, cap);
			},
			Expr::FieldAccess { base, .. } => walk(base, count, cap),
			Expr::Index { base, index } => {
				walk(base, count, cap);
				walk(index, count, cap);
			},
			_ => {},
		}
	}
	fn walk_block(block: &Block, count: &Cell<usize>, cap: usize) {
		if count.get() >= cap {
			return;
		}
		count.set(count.get() + 1);
		for stmt in &block.statements {
			match stmt {
				Statement::Binding { expr, .. } => walk(expr, count, cap),
				Statement::Expr(e) => walk(e, count, cap),
			}
		}
		walk(&block.tail_expression, count, cap);
	}
	walk(expr, &count, cap);
	count.get()
}

/// Attempts to run `callee` (a user function value) via JIT-compiled code.
/// Returns `None` to fall back to the interpreter (ineligible function, or
/// an argument type mismatch the interpreter should diagnose).
pub fn try_invoke<'t>(callee: &Value<'t>, args: &[EvaluatedArg<'t>]) -> Option<Value<'t>> {
	if disabled() {
		return None;
	}
	let (parameters, return_type, body, captured, is_named) = match callee {
		Value::Function { name, parameters, return_type, body, captured_env, .. } => {
			if let Some(n) = name {
				if excluded(n) {
					return None;
				}
			}
			(parameters.clone(), (**return_type).clone(), body.clone(), captured_env.clone(), name.is_some())
		},
		_ => return None,
	};
	let body_key = Rc::as_ptr(&body) as usize;
	let callee_name = match callee {
		Value::Function { name, .. } => name.unwrap_or("<closure>"),
		_ => "?",
	};
	let compiled = JIT_CACHE.with(|cache| {
		let mut cache = cache.borrow_mut();
		if let Some((cached_body, cached)) = cache.get(&body_key) {
			if Rc::as_ptr(cached_body) as usize == body_key {
				return cached.clone();
			}
		}
		// Per-instance anonymous closures (pebble/canopy field callbacks) are tiny
		// and numerous: compiling each costs more than interpreting it. Only
		// substantial closures (bandmesh fields) are worth JIT attempts.
		// Checked after cache lookup so cached/skipped closures never re-walk their AST.
		if !is_named && count_exprs_capped(&body, 40) < 40 {
			if cache.len() >= 4096 {
				cache.clear();
			}
			let owned_body: Rc<Spanned<Expr<'static>>> = unsafe { std::mem::transmute(body.clone()) };
			cache.insert(body_key, (owned_body, None));
			return None;
		}
		let compiled = compile_entry("<jit-entry>", &parameters, &return_type, body.clone(), &captured, body_key);
		if trace_jit_enabled() {
			let status = if compiled.is_some() {
				"OK"
			} else if take_last_bail_expected() {
				"SKIP"
			} else {
				"FAIL"
			};
			eprintln!("[jit-compile] {callee_name}: {status}");
		}
		if cache.len() >= 4096 {
			cache.clear();
		}
		let owned_body: Rc<Spanned<Expr<'static>>> = unsafe { std::mem::transmute(body.clone()) };
		cache.insert(body_key, (owned_body, compiled.clone()));
		compiled
	})?;
	if args.len() != compiled.param_names.len() {
		return None;
	}
	let mut mapping_buf = [usize::MAX; 64];
	if !try_map_args(&compiled.param_names, args, &mut mapping_buf) {
		if trace_jit_enabled() {
			eprintln!("[jit-bail] try_map_args failed, args={} params={}", args.len(), compiled.param_names.len());
		}
		return None;
	}
	let mapping = &mapping_buf[..compiled.param_names.len()];
	let mut flat: Vec<SVal> = Vec::new();
	let mut call_list_buffers: Vec<Box<[u64]>> = Vec::new();
	let mut call_path_keepalive: Vec<Rc<crate::cubic_path::CubicPath>> = Vec::new();
	for (param_idx, &arg_idx) in mapping.iter().enumerate() {
		if OwnedJType::extract(
			&args[arg_idx].value.inner,
			&compiled.param_tys[param_idx],
			&mut flat,
			&mut call_list_buffers,
			&mut call_path_keepalive,
		)
		.is_none()
		{
			if trace_jit_enabled() {
				eprintln!("[jit-bail] extract failed param {param_idx}");
			}
			return None;
		}
	}
	let max_slots = flat.len().max(compiled.flat_ret.len()).max(4);
	if max_slots > 128 {
		return None;
	}
	let mut slots_buf = [0u64; 128];
	let slots = &mut slots_buf[..max_slots];
	for (idx, sval) in flat.iter().enumerate() {
		slots[idx] = sval.pack();
	}
	let _list_arena_guard = JitListArenaGuard::enter();
	let call_fn: CallFn = unsafe { std::mem::transmute(compiled.addr) };
	unsafe {
		call_fn(slots.as_ptr() as i64, slots.as_mut_ptr() as i64);
	}
	let mut ret_svals_buf = [SVal::I(0); 128];
	if compiled.flat_ret.len() > ret_svals_buf.len() {
		return None;
	}
	for (idx, kind) in compiled.flat_ret.iter().enumerate() {
		ret_svals_buf[idx] = SVal::unpack(*kind, slots[idx]);
	}
	let ret_svals = &ret_svals_buf[..compiled.flat_ret.len()];
	let mut cursor = 0usize;
	let built_static: Value<'static> = match OwnedJType::build(ret_svals, &compiled.ret_ty, &mut cursor) {
		Some(v) => v,
		None => {
			if trace_jit_enabled() {
				eprintln!("[jit-bail] build failed for {callee_name}");
			}
			return None;
		},
	};
	// Sound here: the built value contains only owned scalars and leaked
	// &'static field names — no references into the caller's AST lifetime.
	Some(unsafe { std::mem::transmute::<Value<'static>, Value<'t>>(built_static) })
}

/// Thread-safe handle to a JIT-compiled closure for lock-free, multi-threaded
/// execution on worker threads (e.g. via `rayon`).
pub struct CompiledClosure {
	_keepalive: Rc<CompiledFn>,
}

// SAFETY: `CompiledFn` holds an immutable `JITModule` whose compiled machine
// code is read-only and thread-safe when invoked with caller-owned stack slots.
unsafe impl Send for CompiledClosure {}
unsafe impl Sync for CompiledClosure {}

impl CompiledClosure {
	/// Returns the number of flat 64-bit input slots expected by this closure.
	pub fn input_slots(&self) -> usize {
		self._keepalive.param_tys.iter().map(OwnedJType::flat_arity).sum()
	}

	/// Returns the number of flat 64-bit output slots produced by this closure,
	/// or `None` if any output slot is not a `float`.
	pub fn float_output_slots(&self) -> Option<usize> {
		if self._keepalive.flat_ret.iter().all(|k| *k == JKind::Float) {
			Some(self._keepalive.flat_ret.len())
		} else {
			None
		}
	}

	/// Returns the flat slot index for `field` within a flat-float record parameter
	/// at `param_idx`, or `None` if the parameter is not a matching record.
	pub fn record_float_field_slot(&self, param_idx: usize, field: &str) -> Option<usize> {
		let base: usize = self._keepalive.param_tys[..param_idx]
			.iter()
			.map(OwnedJType::flat_arity)
			.sum();
		let OwnedJType::Record(fields) = self._keepalive.param_tys.get(param_idx)? else {
			return None;
		};
		let mut offset = 0usize;
		for (fname, fty) in fields {
			if *fname == field && *fty == OwnedJType::Float {
				return Some(base + offset);
			}
			offset += fty.flat_arity();
		}
		None
	}

	/// Returns the flat slot index for a scalar `float` parameter named `name`.
	pub fn param_float_slot(&self, name: &str) -> Option<usize> {
		let mut offset = 0usize;
		for (pname, pty) in self._keepalive.param_names.iter().zip(&self._keepalive.param_tys) {
			if pname == name && *pty == OwnedJType::Float {
				return Some(offset);
			}
			offset += pty.flat_arity();
		}
		None
	}

	/// Returns the flat slot index for a scalar `float` parameter at `param_idx`.
	pub fn param_float_slot_at(&self, param_idx: usize) -> Option<usize> {
		let mut offset = 0usize;
		for (idx, pty) in self._keepalive.param_tys.iter().enumerate() {
			if idx == param_idx {
				return (*pty == OwnedJType::Float).then_some(offset);
			}
			offset += pty.flat_arity();
		}
		None
	}

	/// Returns the flat slot index for a scalar `string` parameter at `param_idx`.
	pub fn param_string_slot_at(&self, param_idx: usize) -> Option<usize> {
		let mut offset = 0usize;
		for (idx, pty) in self._keepalive.param_tys.iter().enumerate() {
			if idx == param_idx {
				return (*pty == OwnedJType::String).then_some(offset);
			}
			offset += pty.flat_arity();
		}
		None
	}

	fn ret_record_typed_slot(&self, field: &str, subfield: Option<&str>, expected: &OwnedJType) -> Option<usize> {
		let OwnedJType::Record(fields) = &self._keepalive.ret_ty else {
			return None;
		};
		let mut offset = 0usize;
		for (fname, fty) in fields {
			if *fname == field {
				match subfield {
					None if fty == expected => return Some(offset),
					Some(sub) => {
						if let OwnedJType::Record(subfields) = fty {
							let mut sub_off = 0usize;
							for (sname, sfty) in subfields {
								if *sname == sub && sfty == expected {
									return Some(offset + sub_off);
								}
								sub_off += sfty.flat_arity();
							}
						}
						return None;
					},
					_ => return None,
				}
			}
			offset += fty.flat_arity();
		}
		None
	}

	/// Returns the flat output slot index for a top-level `float` field (`subfield == None`)
	/// or a nested `float` field (`subfield == Some(sub)`) in a returned record.
	pub fn ret_record_float_slot(&self, field: &str, subfield: Option<&str>) -> Option<usize> {
		self.ret_record_typed_slot(field, subfield, &OwnedJType::Float)
	}

	/// Returns the flat output slot index for a top-level `int` field (`subfield == None`)
	/// or a nested `int` field (`subfield == Some(sub)`) in a returned record.
	pub fn ret_record_int_slot(&self, field: &str, subfield: Option<&str>) -> Option<usize> {
		self.ret_record_typed_slot(field, subfield, &OwnedJType::Int)
	}

	/// Invokes the compiled closure with caller-supplied 64-bit slot storage.
	#[inline]
	pub fn call_raw(&self, slots: &mut [u64]) {
		let call_fn: CallFn = unsafe { std::mem::transmute(self._keepalive.addr) };
		unsafe {
			call_fn(slots.as_ptr() as i64, slots.as_mut_ptr() as i64);
		}
	}
}

impl OwnedJType {
	pub(super) fn flat_arity(&self) -> usize {
		match self {
			OwnedJType::Float | OwnedJType::Int | OwnedJType::Bool | OwnedJType::String | OwnedJType::CubicPath | OwnedJType::Function => 1,
			OwnedJType::Record(fields) => fields.iter().map(|(_, t)| t.flat_arity()).sum(),
			OwnedJType::List(_) => 2,
		}
	}
}

/// Compiles any JIT-eligible closure for direct multi-threaded execution,
/// bypassing the small-closure AST size threshold used by `try_invoke`.
/// Returns an `Err(reason)` describing why compilation failed (unless
/// `ULAM_NO_JIT=1` is set, in which case callers should skip this function).
pub fn compile_closure_checked<'t>(callee: &Value<'t>) -> Result<CompiledClosure, String> {
	compile_closure_checked_with_opt(callee, false)
}

fn compile_closure_checked_with_opt<'t>(callee: &Value<'t>, fast_compile: bool) -> Result<CompiledClosure, String> {
	if disabled() {
		return Err("JIT disabled by ULAM_NO_JIT".to_string());
	}
	let (parameters, return_type, body, captured) = match callee {
		Value::Function { name, parameters, return_type, body, captured_env, .. } => {
			if let Some(n) = name {
				if excluded(n) {
					return Err(format!("function `{n}` is excluded via ULAM_NO_JIT_NAMES"));
				}
			}
			(parameters.clone(), (**return_type).clone(), body.clone(), captured_env.clone())
		},
		_ => return Err("callback is not a function or closure".to_string()),
	};
	LAST_BAIL_REASON.with(|cell| *cell.borrow_mut() = None);
	let body_key = Rc::as_ptr(&body) as usize;
	let compiled = JIT_CACHE.with(|cache| {
		let mut cache = cache.borrow_mut();
		if let Some((cached_body, cached)) = cache.get(&body_key) {
			if Rc::as_ptr(cached_body) as usize == body_key && cached.is_some() {
				return cached.clone();
			}
		}
		let compiled = compile_entry_with_opt("<jit-closure>", &parameters, &return_type, body.clone(), &captured, body_key, fast_compile);
		if let Some(c) = compiled.clone() {
			if cache.len() >= 4096 {
				cache.clear();
			}
			let owned_body: Rc<Spanned<Expr<'static>>> = unsafe { std::mem::transmute(body.clone()) };
			cache.insert(body_key, (owned_body, Some(c)));
		}
		compiled
	});
	match compiled {
		Some(keepalive) => Ok(CompiledClosure { _keepalive: keepalive }),
		None => Err(take_last_bail()),
	}
}

pub fn compile_closure<'t>(callee: &Value<'t>) -> Option<CompiledClosure> {
	compile_closure_checked(callee).ok()
}

/// Compiles a batch of closures into a single shared Cranelift `JITModule`,
/// compiling shared helper functions once and reusing cached closures.
pub fn compile_closures_checked<'t>(callees: &[&Value<'t>]) -> Result<Vec<CompiledClosure>, String> {
	if disabled() {
		return Err("JIT disabled by ULAM_NO_JIT".to_string());
	}
	if callees.len() <= 1 {
		return callees.iter().map(|c| compile_closure_checked_with_opt(c, true)).collect();
	}
	let mut results: Vec<Option<CompiledClosure>> = (0..callees.len()).map(|_| None).collect();
	let mut uncached_indices: Vec<usize> = Vec::new();
	let mut entry_keys: Vec<String> = Vec::new();
	let mut bodies: Vec<Rc<Spanned<Expr<'t>>>> = Vec::new();
	let mut body_keys: Vec<usize> = Vec::new();
	let mut infos: HashMap<String, FnInfo<'t>> = HashMap::new();

	LAST_BAIL_REASON.with(|cell| *cell.borrow_mut() = None);
	for (idx, callee) in callees.iter().enumerate() {
		let (parameters, return_type, body, captured) = match callee {
			Value::Function { name, parameters, return_type, body, captured_env, .. } => {
				if let Some(n) = name {
					if excluded(n) {
						return Err(format!("function `{n}` is excluded via ULAM_NO_JIT_NAMES"));
					}
				}
				(parameters.clone(), (**return_type).clone(), body.clone(), captured_env.clone())
			},
			_ => return Err("callback is not a function or closure".to_string()),
		};
		let body_key = Rc::as_ptr(&body) as usize;
		let cached = JIT_CACHE.with(|cache| {
			let cache = cache.borrow();
			if let Some((cached_body, Some(c))) = cache.get(&body_key) {
				if Rc::as_ptr(cached_body) as usize == body_key {
					return Some(c.clone());
				}
			}
			None
		});
		if let Some(keepalive) = cached {
			results[idx] = Some(CompiledClosure { _keepalive: keepalive });
			continue;
		}
		let entry_key = format!("#entry#{body_key:x}");
		let mut stack = vec![entry_key.clone()];
		if collect_fn_inner(&entry_key, &parameters, &return_type, body.clone(), &captured, &mut stack, &mut infos).is_none() {
			return Err(take_last_bail());
		}
		uncached_indices.push(idx);
		entry_keys.push(entry_key);
		bodies.push(body);
		body_keys.push(body_key);
	}

	if !entry_keys.is_empty() {
		let Some(compiled_batch) = compile_module_batch(&infos, &entry_keys) else {
			// Fall back individually so any single failure reports accurately.
			return callees.iter().map(|c| compile_closure_checked(c)).collect();
		};
		JIT_CACHE.with(|cache| {
			let mut cache = cache.borrow_mut();
			if cache.len() + compiled_batch.len() >= 4096 {
				cache.clear();
			}
			for (((idx, body), body_key), compiled) in uncached_indices
				.into_iter()
				.zip(bodies.into_iter())
				.zip(body_keys.into_iter())
				.zip(compiled_batch.into_iter())
			{
				let owned_body: Rc<Spanned<Expr<'static>>> = unsafe { std::mem::transmute(body) };
				cache.insert(body_key, (owned_body, Some(compiled.clone())));
				results[idx] = Some(CompiledClosure { _keepalive: compiled });
			}
		});
	}

	Ok(results.into_iter().map(|r| r.expect("all closures compiled")).collect())
}

