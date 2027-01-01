//! Cranelift JIT for pure scalar/record-of-scalar functions.
//!
//! AST tracing (`ULAM_TRACE=1`, see `eval::trace`) showed compile time is
//! dominated by a small set of pure helper functions (`river_pair_hit`,
//! `dual_land_lock`, `smoothstep`, `has_bit`, ...) invoked millions of times
//! through the tree-walking interpreter. Those functions compile cleanly to
//! native code: scalar/record/list/CubicPath/function types, direct and
//! recursive user calls (including omitted default arguments), indirect calls
//! through function-valued parameters or captured functions, whitelisted
//! scalar builtins (`sin`, `worley`, ...), and scalar globals baked in as
//! constants at compile time.
//!
//! Anything outside the eligible subset falls back to the interpreter
//! unchanged, so JIT bugs cannot affect correctness of unsupported code —
//! and every JIT eligibility check is conservative (doubt → bail).
//!
//! ABI: every compiled function has signature `(args_ptr, rets_ptr) -> i64`
//! where the arrays hold one 8-byte slot per flattened scalar
//! (f32 in low bits, i64 bits, bool as i32 0/1), simplifying the Rust side
//! to a single extern "C" fn-pointer type.
//!
//! Disable with `ULAM_NO_JIT=1`.

use std::{cell::RefCell, collections::{HashMap, HashSet}, rc::Rc, sync::{Mutex, OnceLock}};

// Global append-only string interner for JIT-compiled string literals,
// parameters, captures, and equality comparisons (`==` / `!=`).
struct StringInterner {
	to_id: HashMap<&'static str, i64>,
	to_str: Vec<&'static str>,
}

fn interner() -> &'static Mutex<StringInterner> {
	static INTERNER: OnceLock<Mutex<StringInterner>> = OnceLock::new();
	INTERNER.get_or_init(|| {
		Mutex::new(StringInterner {
			to_id: HashMap::new(),
			to_str: Vec::new(),
		})
	})
}

pub(crate) fn intern_string(s: &str) -> i64 {
	let mut guard = interner().lock().expect("string interner poisoned");
	if let Some(&id) = guard.to_id.get(s) {
		return id;
	}
	let leaked: &'static str = Box::leak(s.to_string().into_boxed_str());
	let id = guard.to_str.len() as i64;
	guard.to_str.push(leaked);
	guard.to_id.insert(leaked, id);
	id
}

pub(crate) fn lookup_interned_string(id: i64) -> Option<&'static str> {
	if id < 0 {
		return None;
	}
	let guard = interner().lock().expect("string interner poisoned");
	guard.to_str.get(id as usize).copied()
}

use cranelift_codegen::{
	ir::{AbiParam, Block as CBlock, InstBuilder, MemFlagsData, Signature, StackSlotData, StackSlotKind, condcodes::{FloatCC, IntCC}, types::{self as ct, Type as CType}},
	Context,
};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_codegen::settings::Configurable as _;
use cranelift_module::{Linkage, Module, default_libcall_names};

use super::{
	Environment, EvaluatedArg, Value,
	ast::{BinaryOp, Block, CallArg, Expr, Parameter, Statement, TypeKind, UnaryOp},
	span::Spanned,
};

pub fn trace_jit_enabled() -> bool {
	static ON: OnceLock<bool> = OnceLock::new();
	*ON.get_or_init(|| std::env::var_os("ULAM_TRACE_JIT").is_some())
}

thread_local! {
	static LAST_BAIL_REASON: RefCell<Option<String>> = const { RefCell::new(None) };
	static LAST_BAIL_EXPECTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
	static JIT_LIST_ARENA: RefCell<Vec<Box<[u64]>>> = const { RefCell::new(Vec::new()) };
}

struct JitListArenaGuard {
	prev_len: usize,
}

impl JitListArenaGuard {
	fn enter() -> Self {
		let prev_len = JIT_LIST_ARENA.with(|arena| arena.borrow().len());
		Self { prev_len }
	}
}

impl Drop for JitListArenaGuard {
	fn drop(&mut self) {
		JIT_LIST_ARENA.with(|arena| arena.borrow_mut().truncate(self.prev_len));
	}
}

extern "C" fn ulam_jit_alloc_list(words: i64) -> i64 {
	if words <= 0 {
		return 0;
	}
	let buf = vec![0u64; words as usize].into_boxed_slice();
	let ptr = buf.as_ptr() as i64;
	JIT_LIST_ARENA.with(|arena| arena.borrow_mut().push(buf));
	ptr
}

fn record_bail(reason: impl Into<String>) {
	let msg = reason.into();
	if trace_jit_enabled() {
		eprintln!("[jit-bail] {msg}");
	}
	LAST_BAIL_EXPECTED.with(|flag| flag.set(false));
	LAST_BAIL_REASON.with(|cell| {
		*cell.borrow_mut() = Some(msg);
	});
}

fn record_expected_skip(reason: impl Into<String>) {
	let msg = reason.into();
	if trace_jit_enabled() {
		eprintln!("[jit-skip] {msg}");
	}
	LAST_BAIL_EXPECTED.with(|flag| flag.set(true));
	LAST_BAIL_REASON.with(|cell| {
		*cell.borrow_mut() = Some(msg);
	});
}

fn take_last_bail_expected() -> bool {
	LAST_BAIL_EXPECTED.with(|flag| flag.replace(false))
}

fn take_last_bail() -> String {
	LAST_BAIL_EXPECTED.with(|flag| flag.set(false));
	LAST_BAIL_REASON
		.with(|cell| cell.borrow_mut().take())
		.unwrap_or_else(|| "unsupported type or operation in closure".to_string())
}

/// Comma-separated function names excluded from JIT (debugging aid).
pub fn excluded(name: &str) -> bool {
	static EXCLUDED: OnceLock<HashSet<String>> = OnceLock::new();
	let set = EXCLUDED.get_or_init(|| {
		std::env::var("ULAM_NO_JIT_NAMES")
			.map(|v| v.split(',').filter(|n| !n.is_empty()).map(|n| n.to_string()).collect())
			.unwrap_or_default()
	});
	set.contains(name)
}

pub fn disabled() -> bool {
	static DISABLED: OnceLock<bool> = OnceLock::new();
	*DISABLED.get_or_init(|| std::env::var_os("ULAM_NO_JIT").is_some())
}


mod bounds;
mod codegen;
mod collect;
mod invoke;
mod module;
mod types;
#[cfg(test)]
mod tests;

pub(crate) use bounds::extract_sdf_aabb;
use bounds::first_vec3_param;
use codegen::{CVal, CodeGen, GenResult};
pub(crate) use collect::{FnInfo, check_closure_undefined_vars, collect_fn_inner};
use collect::match_range_pipe_map_unbounded;
pub(crate) use invoke::count_exprs_capped;
pub use invoke::{CompiledClosure, compile_closure, compile_closure_checked, compile_closures_checked, try_invoke};
pub(crate) use module::{CompiledFn, MultiCompiledFn, compile_multi_module};
use module::{CallFn, JIT_CACHE, compile_entry, compile_entry_with_opt, compile_module_batch};
pub(crate) use types::{JType, SVal};
use types::{JKind, OwnedJType, is_record_superset, jtype_of_type, permute_to_match, sort_jtype_records, types_equal_modulo_order};
