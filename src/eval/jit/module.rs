use super::*;

// ---------------------------------------------------------------------------
// Compilation

pub(crate) struct ModuleMemory {
	// Kept alive for the process lifetime: dropping it would unmap the JIT code.
	#[allow(dead_code)]
	module: JITModule,
	#[allow(dead_code)]
	spline_buffers: Vec<Box<[[f32; 3]]>>,
	#[allow(dead_code)]
	cubic_paths: Vec<Rc<crate::cubic_path::CubicPath>>,
	#[allow(dead_code)]
	list_buffers: Vec<Box<[u64]>>,
	#[allow(dead_code)]
	imported_memories: Vec<Rc<ModuleMemory>>,
}

struct CachedHelper {
	body: Rc<Spanned<Expr<'static>>>,
	globals_sig: Vec<(String, Vec<u64>)>,
	sym_name: String,
	pub(super) addr: usize,
	memory: Rc<ModuleMemory>,
}

static NEXT_HELPER_SYM_ID: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);

thread_local! {
	static JIT_HELPER_CACHE: RefCell<HashMap<usize, CachedHelper>> = RefCell::new(HashMap::new());
}

fn is_cacheable_helper<'t>(name: &str, info: &FnInfo<'t>) -> bool {
	!name.starts_with('#')
		&& info.spline_globals.is_empty()
		&& info.list_globals.is_empty()
		&& info.packed_lists.is_empty()
		&& info.field_callee_keys.is_empty()
		&& info.fn_globals.is_empty()
}

fn globals_signature<'t>(info: &FnInfo<'t>) -> Vec<(String, Vec<u64>)> {
	let mut out: Vec<(String, Vec<u64>)> = info
		.globals
		.iter()
		.map(|(k, (_, vals))| {
			let packed: Vec<u64> = vals.iter().map(|v| v.pack()).collect();
			((*k).to_string(), packed)
		})
		.collect();
	out.sort_by(|a, b| a.0.cmp(&b.0));
	out
}

fn lookup_cached_helper<'t>(name: &str, info: &FnInfo<'t>) -> Option<(String, usize, Rc<ModuleMemory>)> {
	if !is_cacheable_helper(name, info) {
		return None;
	}
	let body_key = Rc::as_ptr(&info.body) as usize;
	let sig = globals_signature(info);
	JIT_HELPER_CACHE.with(|cache| {
		let cache = cache.borrow();
		let entry = cache.get(&body_key)?;
		if Rc::as_ptr(&entry.body) as usize == body_key && entry.globals_sig == sig {
			Some((entry.sym_name.clone(), entry.addr, Rc::clone(&entry.memory)))
		} else {
			None
		}
	})
}

fn insert_cached_helper<'t>(
	name: &str,
	info: &FnInfo<'t>,
	sym_name: String,
	addr: usize,
	memory: &Rc<ModuleMemory>,
) {
	if !is_cacheable_helper(name, info) {
		return;
	}
	let body_key = Rc::as_ptr(&info.body) as usize;
	let sig = globals_signature(info);
	let owned_body: Rc<Spanned<Expr<'static>>> = unsafe { std::mem::transmute(Rc::clone(&info.body)) };
	JIT_HELPER_CACHE.with(|cache| {
		let mut cache = cache.borrow_mut();
		if cache.len() >= 4096 {
			cache.clear();
		}
		cache.insert(
			body_key,
			CachedHelper {
				body: owned_body,
				globals_sig: sig,
				sym_name,
				addr,
				memory: Rc::clone(memory),
			},
		);
	});
}

pub(crate) struct CompiledFn {
	#[allow(dead_code)]
	memory: Rc<ModuleMemory>,
	pub(super) addr: usize,
	pub(super) param_names: Vec<String>,
	pub(super) param_tys: Vec<OwnedJType>,
	pub(super) ret_ty: OwnedJType,
	pub(super) flat_ret: Vec<JKind>,
}

thread_local! {
	// Always keep `owned_body` alive alongside both positive (`Some`) and negative (`None`)
	// cache entries so a freed closure's address can never be reused and hit a stale `None`.
	pub(super) static JIT_CACHE: RefCell<HashMap<usize, (Rc<Spanned<Expr<'static>>>, Option<Rc<CompiledFn>>)>> =
		RefCell::new(HashMap::new());
}

pub(super) type CallFn = unsafe extern "C" fn(i64, i64) -> i64;

/// JIT builder targeting a baseline ISA (no native CPU features such as
/// FMA/AVX), ensuring deterministic, contraction-free FP codegen.
fn build_baseline_isa(fast_compile: bool) -> Option<std::sync::Arc<dyn cranelift_codegen::isa::TargetIsa>> {
	let mut flag_builder = cranelift_codegen::settings::builder();
	flag_builder.set("use_colocated_libcalls", "false").ok()?;
	flag_builder.set("is_pic", if cfg!(target_arch = "x86_64") { "true" } else { "false" }).ok()?;
	if !cfg!(debug_assertions) {
		flag_builder.set("enable_verifier", "false").ok()?;
	}
	if fast_compile {
		flag_builder.set("opt_level", "none").ok()?;
	}
	let triple_name = match (std::env::consts::ARCH, std::env::consts::OS) {
		("x86_64", "linux") => "x86_64-unknown-linux-gnu",
		("aarch64", "linux") => "aarch64-unknown-linux-gnu",
		("aarch64", "android") => "aarch64-linux-android",
		("x86_64", "android") => "x86_64-linux-android",
		("x86_64", "macos") => "x86_64-apple-darwin",
		("aarch64", "macos") => "aarch64-apple-darwin",
		("x86_64", "windows") => "x86_64-pc-windows-msvc",
		("aarch64", "windows") => "aarch64-pc-windows-msvc",
		_ => return None,
	};
	let isa_builder = cranelift_codegen::isa::lookup_by_name(triple_name).ok()?;
	isa_builder.finish(cranelift_codegen::settings::Flags::new(flag_builder)).ok()
}

fn jit_builder_baseline() -> Option<JITBuilder> {
	static BASELINE_ISA: OnceLock<Option<std::sync::Arc<dyn cranelift_codegen::isa::TargetIsa>>> = OnceLock::new();
	let isa = BASELINE_ISA.get_or_init(|| build_baseline_isa(false)).clone()?;
	Some(JITBuilder::with_isa(isa, default_libcall_names()))
}

fn jit_builder_baseline_fast_compile() -> Option<JITBuilder> {
	static BASELINE_ISA_FAST: OnceLock<Option<std::sync::Arc<dyn cranelift_codegen::isa::TargetIsa>>> = OnceLock::new();
	let isa = BASELINE_ISA_FAST.get_or_init(|| build_baseline_isa(true)).clone()?;
	Some(JITBuilder::with_isa(isa, default_libcall_names()))
}

fn abi_signature(module: &JITModule) -> Signature {
	let ptr_ty = module.target_config().pointer_type();
	let mut sig = Signature::new(module.target_config().default_call_conv);
	sig.params.push(AbiParam::new(ptr_ty));
	sig.params.push(AbiParam::new(ptr_ty));
	sig.returns.push(AbiParam::new(ct::I64));
	sig
}

fn sanitize_symbol(name: &str) -> String {
	name.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' }).collect()
}

pub(crate) struct MultiCompiledFn {
	_module: JITModule,
	pub(crate) addrs: Vec<usize>,
	_spline_buffers: Vec<Box<[[f32; 3]]>>,
	_cubic_paths: Vec<Rc<crate::cubic_path::CubicPath>>,
	_list_buffers: Vec<Box<[u64]>>,
}

unsafe impl Send for MultiCompiledFn {}
unsafe impl Sync for MultiCompiledFn {}

pub(crate) fn compile_multi_module<'t>(
	base_infos: &HashMap<String, FnInfo<'t>>,
	entries: Vec<(String, FnInfo<'t>)>,
) -> Option<Rc<MultiCompiledFn>> {
	let mut infos = base_infos.clone();
	let mut entry_names = Vec::with_capacity(entries.len());
	for (name, info) in entries {
		entry_names.push(name.clone());
		infos.insert(name, info);
	}

	let mut max_in = 0usize;
	let mut max_out = 0usize;
	for info in infos.values() {
		let mut kinds = Vec::new();
		for (_, ty) in &info.params {
			ty.flat_kinds(&mut kinds);
		}
		max_in = max_in.max(kinds.len());
		let mut ret_kinds = Vec::new();
		info.ret.flat_kinds(&mut ret_kinds);
		max_out = max_out.max(ret_kinds.len());
	}
	let slot_bytes = (max_in.max(max_out).max(4) * 8) as u32;

	let mut builder = jit_builder_baseline()?;
	builder.symbol("ulam_worley", crate::builtins::ulam_worley as *const u8);
	builder.symbol("ulam_noise", crate::builtins::ulam_noise as *const u8);
	builder.symbol("ulam_rand", crate::builtins::ulam_rand as *const u8);
	builder.symbol("ulam_sdf_capsule_chain", crate::builtins::ulam_sdf_capsule_chain as *const u8);
	builder.symbol("ulam_eval_frame", crate::cubic_path::ulam_eval_frame as *const u8);
	builder.symbol("ulam_eval_tangent_frame", crate::cubic_path::ulam_eval_tangent_frame as *const u8);
	builder.symbol("ulam_float_to_int", crate::builtins::ulam_float_to_int as *const u8);
	builder.symbol("ulam_jit_alloc_list", ulam_jit_alloc_list as *const u8);
	let mut module = JITModule::new(builder);
	let sig = abi_signature(&module);

	let mut order: Vec<String> = infos.keys().cloned().collect();
	order.sort();
	let mut func_ids: HashMap<String, cranelift_module::FuncId> = HashMap::new();
	for (idx, name) in order.iter().enumerate() {
		let id = module
			.declare_function(&format!("ulam_jit_r_{idx}_{}", sanitize_symbol(name)), Linkage::Export, &sig)
			.ok()?;
		func_ids.insert(name.clone(), id);
	}

	let ptr_ty = module.target_config().pointer_type();
	let mut spline_buffers: Vec<Box<[[f32; 3]]>> = Vec::new();
	let mut cubic_paths: Vec<Rc<crate::cubic_path::CubicPath>> = Vec::new();
	let mut list_buffers: Vec<Box<[u64]>> = Vec::new();
	for name in order.iter() {
		let info = &infos[name];
		let func_id = func_ids[name];
		let mut ctx = Context::new();
		ctx.func.signature = sig.clone();
		ctx.func.name = cranelift_codegen::ir::UserFuncName::user(0, func_id.as_u32()).into();
		{
			let mut fbc = FunctionBuilderContext::new();
			let fb = FunctionBuilder::new(&mut ctx.func, &mut fbc);
			let result = {
				let mut codegen = CodeGen {
					fb,
					infos: &infos,
					func_ids: &func_ids,
					module_ptr_ty: ptr_ty,
					slot_bytes,
					imports: HashMap::new(),
					leak_stack: Vec::new(),
					leak_bail: HashSet::new(),
					sealed_blocks: HashSet::new(),
					spline_buffers: &mut spline_buffers,
					cubic_paths: &mut cubic_paths,
					list_buffers: &mut list_buffers,
					list_global_slices: HashMap::new(),
					packed_list_slices: HashMap::new(),
					inline_stack: Vec::new(),
				};
				let r = codegen.gen_function(info, false, &mut module);
				if r.is_some() {
					codegen.fb.finalize(module.isa().frontend_config());
				}
				r
			};
			result?;
		}
		module.define_function(func_id, &mut ctx).ok()?;
	}

	module.finalize_definitions().ok()?;
	let addrs = entry_names
		.iter()
		.map(|name| module.get_finalized_function(func_ids[name]) as usize)
		.collect();
	Some(Rc::new(MultiCompiledFn {
		_module: module,
		addrs,
		_spline_buffers: spline_buffers,
		_cubic_paths: cubic_paths,
		_list_buffers: list_buffers,
	}))
}

pub(crate) fn compile_module_with_opt<'t>(
	infos: &HashMap<String, FnInfo<'t>>,
	entry_key: &str,
	fast_compile: bool,
) -> Option<Rc<CompiledFn>> {
	let trace_start = trace_jit_enabled().then(std::time::Instant::now);
	let mut max_in = 0usize;
	let mut max_out = 0usize;
	for info in infos.values() {
		let mut kinds = Vec::new();
		for (_, ty) in &info.params {
			ty.flat_kinds(&mut kinds);
		}
		max_in = max_in.max(kinds.len());
		let mut ret_kinds = Vec::new();
		info.ret.flat_kinds(&mut ret_kinds);
		max_out = max_out.max(ret_kinds.len());
	}
	let slot_bytes = (max_in.max(max_out).max(4) * 8) as u32;

	// Build the ISA from a baseline triple without the native CPU preset:
	// no FMA/AVX means no FP contraction, so JIT arithmetic stays
	// bit-identical to the interpreter's sequential f32 ops on any host.
	let mut builder = match if fast_compile { jit_builder_baseline_fast_compile() } else { jit_builder_baseline() } {
		Some(b) => b,
		None => {
			if trace_jit_enabled() {
				eprintln!("[jit-bail] baseline JITBuilder construction failed");
			}
			return None;
		},
	};
	builder.symbol("ulam_worley", crate::builtins::ulam_worley as *const u8);
	builder.symbol("ulam_noise", crate::builtins::ulam_noise as *const u8);
	builder.symbol("ulam_rand", crate::builtins::ulam_rand as *const u8);
	builder.symbol("ulam_sdf_capsule_chain", crate::builtins::ulam_sdf_capsule_chain as *const u8);
	builder.symbol("ulam_eval_frame", crate::cubic_path::ulam_eval_frame as *const u8);
	builder.symbol("ulam_eval_tangent_frame", crate::cubic_path::ulam_eval_tangent_frame as *const u8);
	builder.symbol("ulam_float_to_int", crate::builtins::ulam_float_to_int as *const u8);
	builder.symbol("ulam_jit_alloc_list", ulam_jit_alloc_list as *const u8);
	let mut order: Vec<String> = infos.keys().cloned().collect();
	order.sort();

	let mut cached_helpers: HashMap<String, (String, usize)> = HashMap::new();
	let mut imported_memories: Vec<Rc<ModuleMemory>> = Vec::new();
	for name in &order {
		if name == entry_key {
			continue;
		}
		if let Some((sym, addr, mem)) = lookup_cached_helper(name, &infos[name]) {
			builder.symbol(&sym, addr as *const u8);
			cached_helpers.insert(name.clone(), (sym, addr));
			imported_memories.push(mem);
		}
	}

	let mut module = JITModule::new(builder);
	let sig = abi_signature(&module);

	let mut func_ids: HashMap<String, cranelift_module::FuncId> = HashMap::new();
	let mut new_helper_syms: Vec<(String, String)> = Vec::new();
	for (idx, name) in order.iter().enumerate() {
		let id = if let Some((sym, _)) = cached_helpers.get(name) {
			match module.declare_function(sym, Linkage::Import, &sig) {
				Ok(id) => id,
				Err(e) => {
					if trace_jit_enabled() {
						eprintln!("[jit-bail] declare imported helper {name} failed: {e:?}");
					}
					return None;
				},
			}
		} else {
			let sym = if name != entry_key && is_cacheable_helper(name, &infos[name]) {
				let sym_id = NEXT_HELPER_SYM_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
				let s = format!("ulam_jit_h_{sym_id}_{}", sanitize_symbol(name));
				new_helper_syms.push((name.clone(), s.clone()));
				s
			} else {
				format!("ulam_jit_{idx}_{}", sanitize_symbol(name))
			};
			match module.declare_function(&sym, Linkage::Export, &sig) {
				Ok(id) => id,
				Err(e) => {
					if trace_jit_enabled() {
						eprintln!("[jit-bail] declare_function failed for {name}: {e:?}");
					}
					return None;
				},
			}
		};
		func_ids.insert(name.clone(), id);
	}

	let ptr_ty = module.target_config().pointer_type();
	let mut spline_buffers: Vec<Box<[[f32; 3]]>> = Vec::new();
	let mut cubic_paths: Vec<Rc<crate::cubic_path::CubicPath>> = Vec::new();
	let mut list_buffers: Vec<Box<[u64]>> = Vec::new();
	let mut entry_actual_ret: Option<JType<'t>> = None;
	for name in order.iter() {
		if cached_helpers.contains_key(name) {
			continue;
		}
		let info = &infos[name];
		let is_entry = name == entry_key;
		let func_id = func_ids[name];
		let mut ctx = Context::new();
		ctx.func.signature = sig.clone();
		ctx.func.name = cranelift_codegen::ir::UserFuncName::user(0, func_id.as_u32()).into();
		{
			let mut fbc = FunctionBuilderContext::new();
			let fb = FunctionBuilder::new(&mut ctx.func, &mut fbc);
			let result = {
				let mut codegen = CodeGen {
					fb,
					infos,
					func_ids: &func_ids,
					module_ptr_ty: ptr_ty,
					slot_bytes,
					imports: HashMap::new(),
					leak_stack: Vec::new(),
					leak_bail: HashSet::new(),
					sealed_blocks: HashSet::new(),
					spline_buffers: &mut spline_buffers,
					cubic_paths: &mut cubic_paths,
					list_buffers: &mut list_buffers,
					list_global_slices: HashMap::new(),
					packed_list_slices: HashMap::new(),
					inline_stack: Vec::new(),
				};
				let r = codegen.gen_function(info, is_entry, &mut module);
				if r.is_some() {
					codegen.fb.finalize(module.isa().frontend_config());
				}
				r
			};
			if result.is_none() && trace_jit_enabled() {
				eprintln!("[jit-bail] codegen failed for fn {name}");
			}
			let actual_ret = result?;
			if is_entry {
				entry_actual_ret = Some(actual_ret);
			}
		}
		if let Err(e) = module.define_function(func_id, &mut ctx) {
			if trace_jit_enabled() {
				eprintln!("[jit-bail] define_function failed for {name}: {e:?}");
			}
			return None;
		}
	}

	if let Err(e) = module.finalize_definitions() {
		if trace_jit_enabled() {
			eprintln!("[jit-bail] finalize_definitions failed: {e:?}");
		}
		return None;
	}
	let addr = module.get_finalized_function(func_ids[entry_key]) as usize;
	let new_helper_addrs: Vec<(String, String, usize)> = new_helper_syms
		.into_iter()
		.map(|(name, sym)| {
			let h_addr = module.get_finalized_function(func_ids[&name]) as usize;
			(name, sym, h_addr)
		})
		.collect();
	let entry = &infos[entry_key];
	let actual_ret = entry_actual_ret.unwrap_or_else(|| entry.ret.clone());
	let param_names: Vec<String> = entry.params.iter().map(|(name, _)| name.to_string()).collect();
	let owned_params: Vec<OwnedJType> = entry.params.iter().map(|(_, ty)| OwnedJType::from_borrowed(ty)).collect();
	let mut flat_ret = Vec::new();
	actual_ret.flat_kinds(&mut flat_ret);
	let memory = Rc::new(ModuleMemory {
		module,
		spline_buffers,
		cubic_paths,
		list_buffers,
		imported_memories,
	});
	for (name, sym, h_addr) in new_helper_addrs {
		insert_cached_helper(&name, &infos[&name], sym, h_addr, &memory);
	}
	if let Some(t0) = trace_start {
		let cached_count = cached_helpers.len();
		let compiled_count = infos.len() - cached_count;
		eprintln!(
			"[jit-time] compile_module {} ({} fns: {} compiled, {} cached) in {:.2}ms",
			entry_key,
			infos.len(),
			compiled_count,
			cached_count,
			t0.elapsed().as_secs_f64() * 1000.0
		);
	}
	Some(Rc::new(CompiledFn {
		memory,
		addr,
		param_names,
		param_tys: owned_params,
		ret_ty: OwnedJType::from_borrowed(&actual_ret),
		flat_ret,
	}))
}

pub(super) fn compile_module_batch<'t>(
	infos: &HashMap<String, FnInfo<'t>>,
	entry_keys: &[String],
) -> Option<Vec<Rc<CompiledFn>>> {
	if entry_keys.is_empty() {
		return Some(Vec::new());
	}
	let trace_start = trace_jit_enabled().then(std::time::Instant::now);
	let mut max_in = 0usize;
	let mut max_out = 0usize;
	for info in infos.values() {
		let mut kinds = Vec::new();
		for (_, ty) in &info.params {
			ty.flat_kinds(&mut kinds);
		}
		max_in = max_in.max(kinds.len());
		let mut ret_kinds = Vec::new();
		info.ret.flat_kinds(&mut ret_kinds);
		max_out = max_out.max(ret_kinds.len());
	}
	let slot_bytes = (max_in.max(max_out).max(4) * 8) as u32;

	let mut builder = jit_builder_baseline()?;
	builder.symbol("ulam_worley", crate::builtins::ulam_worley as *const u8);
	builder.symbol("ulam_noise", crate::builtins::ulam_noise as *const u8);
	builder.symbol("ulam_rand", crate::builtins::ulam_rand as *const u8);
	builder.symbol("ulam_sdf_capsule_chain", crate::builtins::ulam_sdf_capsule_chain as *const u8);
	builder.symbol("ulam_eval_frame", crate::cubic_path::ulam_eval_frame as *const u8);
	builder.symbol("ulam_eval_tangent_frame", crate::cubic_path::ulam_eval_tangent_frame as *const u8);
	builder.symbol("ulam_float_to_int", crate::builtins::ulam_float_to_int as *const u8);
	builder.symbol("ulam_jit_alloc_list", ulam_jit_alloc_list as *const u8);
	let entry_set: HashSet<&str> = entry_keys.iter().map(|s| s.as_str()).collect();
	let mut order: Vec<String> = infos.keys().cloned().collect();
	order.sort();

	let mut cached_helpers: HashMap<String, (String, usize)> = HashMap::new();
	let mut imported_memories: Vec<Rc<ModuleMemory>> = Vec::new();
	for name in &order {
		if entry_set.contains(name.as_str()) {
			continue;
		}
		if let Some((sym, addr, mem)) = lookup_cached_helper(name, &infos[name]) {
			builder.symbol(&sym, addr as *const u8);
			cached_helpers.insert(name.clone(), (sym, addr));
			imported_memories.push(mem);
		}
	}

	let mut module = JITModule::new(builder);
	let sig = abi_signature(&module);

	let mut func_ids: HashMap<String, cranelift_module::FuncId> = HashMap::new();
	let mut new_helper_syms: Vec<(String, String)> = Vec::new();
	for (idx, name) in order.iter().enumerate() {
		let id = if let Some((sym, _)) = cached_helpers.get(name) {
			module.declare_function(sym, Linkage::Import, &sig).ok()?
		} else {
			let sym = if !entry_set.contains(name.as_str()) && is_cacheable_helper(name, &infos[name]) {
				let sym_id = NEXT_HELPER_SYM_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
				let s = format!("ulam_jit_h_{sym_id}_{}", sanitize_symbol(name));
				new_helper_syms.push((name.clone(), s.clone()));
				s
			} else {
				format!("ulam_jit_b_{idx}_{}", sanitize_symbol(name))
			};
			module.declare_function(&sym, Linkage::Export, &sig).ok()?
		};
		func_ids.insert(name.clone(), id);
	}

	let ptr_ty = module.target_config().pointer_type();
	let mut spline_buffers: Vec<Box<[[f32; 3]]>> = Vec::new();
	let mut cubic_paths: Vec<Rc<crate::cubic_path::CubicPath>> = Vec::new();
	let mut list_buffers: Vec<Box<[u64]>> = Vec::new();
	let mut entry_actual_rets: HashMap<String, JType<'t>> = HashMap::new();
	for name in order.iter() {
		if cached_helpers.contains_key(name) {
			continue;
		}
		let info = &infos[name];
		let is_entry = entry_set.contains(name.as_str());
		let func_id = func_ids[name];
		let mut ctx = Context::new();
		ctx.func.signature = sig.clone();
		ctx.func.name = cranelift_codegen::ir::UserFuncName::user(0, func_id.as_u32()).into();
		{
			let mut fbc = FunctionBuilderContext::new();
			let fb = FunctionBuilder::new(&mut ctx.func, &mut fbc);
			let result = {
				let mut codegen = CodeGen {
					fb,
					infos,
					func_ids: &func_ids,
					module_ptr_ty: ptr_ty,
					slot_bytes,
					imports: HashMap::new(),
					leak_stack: Vec::new(),
					leak_bail: HashSet::new(),
					sealed_blocks: HashSet::new(),
					spline_buffers: &mut spline_buffers,
					cubic_paths: &mut cubic_paths,
					list_buffers: &mut list_buffers,
					list_global_slices: HashMap::new(),
					packed_list_slices: HashMap::new(),
					inline_stack: Vec::new(),
				};
				let r = codegen.gen_function(info, is_entry, &mut module);
				if r.is_some() {
					codegen.fb.finalize(module.isa().frontend_config());
				}
				r
			};
			let actual_ret = result?;
			if is_entry {
				entry_actual_rets.insert(name.clone(), actual_ret);
			}
		}
		module.define_function(func_id, &mut ctx).ok()?;
	}

	module.finalize_definitions().ok()?;
	let addrs: Vec<usize> = entry_keys
		.iter()
		.map(|key| module.get_finalized_function(func_ids[key]) as usize)
		.collect();
	let new_helper_addrs: Vec<(String, String, usize)> = new_helper_syms
		.into_iter()
		.map(|(name, sym)| {
			let h_addr = module.get_finalized_function(func_ids[&name]) as usize;
			(name, sym, h_addr)
		})
		.collect();
	let memory = Rc::new(ModuleMemory {
		module,
		spline_buffers,
		cubic_paths,
		list_buffers,
		imported_memories,
	});
	for (name, sym, h_addr) in new_helper_addrs {
		insert_cached_helper(&name, &infos[&name], sym, h_addr, &memory);
	}
	let out = entry_keys
		.iter()
		.zip(addrs)
		.map(|(key, addr)| {
			let entry = &infos[key];
			let actual_ret = entry_actual_rets.get(key).unwrap_or(&entry.ret);
			let param_names: Vec<String> = entry.params.iter().map(|(name, _)| name.to_string()).collect();
			let owned_params: Vec<OwnedJType> = entry.params.iter().map(|(_, ty)| OwnedJType::from_borrowed(ty)).collect();
			let mut flat_ret = Vec::new();
			actual_ret.flat_kinds(&mut flat_ret);
			Rc::new(CompiledFn {
				memory: Rc::clone(&memory),
				addr,
				param_names,
				param_tys: owned_params,
				ret_ty: OwnedJType::from_borrowed(actual_ret),
				flat_ret,
			})
		})
		.collect();
	if let Some(t0) = trace_start {
		let cached_count = cached_helpers.len();
		let compiled_count = infos.len() - cached_count;
		eprintln!(
			"[jit-time] compile_module_batch {} entries ({} fns: {} compiled, {} cached) in {:.2}ms",
			entry_keys.len(),
			infos.len(),
			compiled_count,
			cached_count,
			t0.elapsed().as_secs_f64() * 1000.0
		);
	}
	Some(out)
}

pub(super) fn compile_entry<'t>(
	_name_hint: &str,
	parameters: &[Parameter<'t>],
	return_type: &Spanned<crate::ast::Type<'t>>,
	body: Rc<Spanned<Expr<'t>>>,
	captured: &Environment<'t>,
	body_key: usize,
) -> Option<Rc<CompiledFn>> {
	compile_entry_with_opt(_name_hint, parameters, return_type, body, captured, body_key, false)
}

pub(super) fn compile_entry_with_opt<'t>(
	_name_hint: &str,
	parameters: &[Parameter<'t>],
	return_type: &Spanned<crate::ast::Type<'t>>,
	body: Rc<Spanned<Expr<'t>>>,
	captured: &Environment<'t>,
	body_key: usize,
	fast_compile: bool,
) -> Option<Rc<CompiledFn>> {
	let entry_key = format!("#entry#{body_key:x}");
	let mut infos: HashMap<String, FnInfo<'t>> = HashMap::new();
	let mut stack = vec![entry_key.clone()];
	collect_fn_inner(&entry_key, parameters, return_type, body, captured, &mut stack, &mut infos)?;
	compile_module_with_opt(&infos, &entry_key, fast_compile)
}

