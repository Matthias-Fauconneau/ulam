//! Cranelift JIT for pure scalar/record-of-scalar functions.
//!
//! AST tracing (`ULAM_TRACE=1`, see `eval::trace`) showed compile time is
//! dominated by a small set of pure helper functions (`river_pair_hit`,
//! `dual_land_lock`, `smoothstep`, `has_bit`, ...) invoked millions of times
//! through the tree-walking interpreter. Those functions compile cleanly to
//! native code: scalar/record types only, calls only to other eligible
//! functions or whitelisted scalar builtins (`sin`, `worley`, ...), and
//! scalar globals baked in as constants at compile time.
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

// ---------------------------------------------------------------------------
// Scalar value packing (Rust side <-> JIT arrays)

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum SVal {
	F(f32),
	I(i64),
	B(bool),
}

impl SVal {
	fn pack(self) -> u64 {
		match self {
			SVal::F(v) => v.to_bits() as u64,
			SVal::I(v) => v as u64,
			SVal::B(b) => b as u64,
		}
	}
	fn unpack(kind: JKind, bits: u64) -> SVal {
		match kind {
			JKind::Float => SVal::F(f32::from_bits(bits as u32)),
			JKind::Int => SVal::I(bits as i64),
			JKind::Bool => SVal::B((bits as u32) != 0),
		}
	}
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum JKind {
	Float,
	Int,
	Bool,
}

impl JKind {
	fn ctype(self) -> CType {
		match self {
			JKind::Float => ct::F32,
			JKind::Int => ct::I64,
			JKind::Bool => ct::I32,
		}
	}
}

// ---------------------------------------------------------------------------
// JIT types: scalars and (nested) records of scalars.
// `JType` borrows AST field names during compilation; `OwnedJType` owns them
// (leaked to `&'static str` when rebuilding interpreter `Value`s).

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum JType<'t> {
	Float,
	Int,
	Bool,
	String,
	Record(Vec<(&'t str, JType<'t>)>),
	List(Box<JType<'t>>),
}

impl<'t> JType<'t> {
	fn flat_kinds(&self, out: &mut Vec<JKind>) {
		match self {
			JType::Float => out.push(JKind::Float),
			JType::Int | JType::String => out.push(JKind::Int),
			JType::Bool => out.push(JKind::Bool),
			JType::Record(fields) => {
				for (_, field_ty) in fields {
					field_ty.flat_kinds(out);
				}
			},
			JType::List(_) => {
				// (ptr, len) slice pair packed as two i64 slots.
				out.push(JKind::Int);
				out.push(JKind::Int);
			},
		}
	}
	fn flat_arity(&self) -> usize {
		let mut out = Vec::new();
		self.flat_kinds(&mut out);
		out.len()
	}
	fn from_value(value: &Value<'t>) -> Option<(JType<'t>, Vec<SVal>)> {
		match value {
			Value::Float(v) => Some((JType::Float, vec![SVal::F(*v)])),
			Value::Integer(v) => Some((JType::Int, vec![SVal::I(*v)])),
			Value::Bool(v) => Some((JType::Bool, vec![SVal::B(*v)])),
			Value::String(s) => Some((JType::String, vec![SVal::I(intern_string(s))])),
			Value::Record(fields) => {
				let mut flat = Vec::new();
				let mut field_tys = Vec::with_capacity(fields.len());
				for (name, field_value) in fields.iter() {
					let (field_ty, mut field_flat) = JType::from_value(field_value)?;
					field_tys.push((*name, field_ty));
					flat.append(&mut field_flat);
				}
				Some((JType::Record(field_tys), flat))
			},
			_ => None,
		}
	}
}

#[derive(Clone, Debug, PartialEq)]
enum OwnedJType {
	Float,
	Int,
	Bool,
	String,
	Record(Vec<(&'static str, OwnedJType)>),
	List(Box<OwnedJType>),
}

impl OwnedJType {
	fn flat_kinds(&self, out: &mut Vec<JKind>) {
		match self {
			OwnedJType::Float => out.push(JKind::Float),
			OwnedJType::Int | OwnedJType::String => out.push(JKind::Int),
			OwnedJType::Bool => out.push(JKind::Bool),
			OwnedJType::Record(fields) => {
				for (_, field_ty) in fields {
					field_ty.flat_kinds(out);
				}
			},
			OwnedJType::List(_) => {
				out.push(JKind::Int);
				out.push(JKind::Int);
			},
		}
	}

	fn from_borrowed(ty: &JType) -> OwnedJType {
		match ty {
			JType::Float => OwnedJType::Float,
			JType::Int => OwnedJType::Int,
			JType::Bool => OwnedJType::Bool,
			JType::String => OwnedJType::String,
			JType::Record(fields) => OwnedJType::Record(
				fields
					.iter()
					.map(|(name, field_ty)| {
						// Leak once per compiled function (bounded by #compiled
						// functions × record fields); gives the &'static str
						// that Value::Record requires for rebuilt values.
						let leaked: &'static str = Box::leak(name.to_string().into_boxed_str());
						(leaked, OwnedJType::from_borrowed(field_ty))
					})
					.collect(),
			),
			JType::List(elem) => OwnedJType::List(Box::new(OwnedJType::from_borrowed(elem))),
		}
	}
	fn extract(value: &Value, ty: &OwnedJType, out: &mut Vec<SVal>, list_buffers: &mut Vec<Box<[u64]>>) -> Option<()> {
		match (ty, value) {
			(OwnedJType::Float, Value::Float(v)) => {
				out.push(SVal::F(*v));
				Some(())
			},
			(OwnedJType::Int, Value::Integer(v)) => {
				out.push(SVal::I(*v));
				Some(())
			},
			(OwnedJType::Bool, Value::Bool(v)) => {
				out.push(SVal::B(*v));
				Some(())
			},
			(OwnedJType::String, Value::String(s)) => {
				out.push(SVal::I(intern_string(s)));
				Some(())
			},
			(OwnedJType::Record(field_tys), Value::Record(fields)) => {
				if field_tys.len() != fields.len() {
					return None;
				}
				for (field_name, field_ty) in field_tys.iter() {
					let field_value = fields.iter().find(|(runtime_name, _)| runtime_name == field_name).map(|(_, v)| v)?;
					Self::extract(field_value, field_ty, out, list_buffers)?;
				}
				Some(())
			},
			(OwnedJType::List(elem_ty), Value::List(items)) => {
				// Empty lists cannot be safely indexed with the current clamp codegen (`len - 1`).
				if items.is_empty() {
					return None;
				}
				let elem_arity = elem_ty.flat_arity();
				let mut elem_svals = Vec::with_capacity(elem_arity);
				let mut packed = Vec::with_capacity(items.len() * elem_arity);
				for item in items.iter() {
					elem_svals.clear();
					Self::extract(item, elem_ty, &mut elem_svals, list_buffers)?;
					if elem_svals.len() != elem_arity {
						return None;
					}
					for sv in elem_svals.drain(..) {
						packed.push(sv.pack());
					}
				}
				let buf: Box<[u64]> = packed.into_boxed_slice();
				let ptr_val = buf.as_ptr() as i64;
				let len_val = items.len() as i64;
				list_buffers.push(buf);
				out.push(SVal::I(ptr_val));
				out.push(SVal::I(len_val));
				Some(())
			},
			_ => None,
		}
	}
	fn build(svals: &[SVal], ty: &OwnedJType, cursor: &mut usize) -> Option<Value<'static>> {
		match ty {
			OwnedJType::Float => match svals.get(*cursor)? {
				SVal::F(v) => {
					*cursor += 1;
					Some(Value::Float(*v))
				},
				_ => None,
			},
			OwnedJType::Int => match svals.get(*cursor)? {
				SVal::I(v) => {
					*cursor += 1;
					Some(Value::Integer(*v))
				},
				_ => None,
			},
			OwnedJType::Bool => match svals.get(*cursor)? {
				SVal::B(v) => {
					*cursor += 1;
					Some(Value::Bool(*v))
				},
				_ => None,
			},
			OwnedJType::String => match svals.get(*cursor)? {
				SVal::I(id) => {
					*cursor += 1;
					Some(Value::String(lookup_interned_string(*id)?.to_string()))
				},
				_ => None,
			},
			OwnedJType::Record(field_tys) => {
				let mut fields = Vec::with_capacity(field_tys.len());
				for (name, field_ty) in field_tys {
					fields.push((*name, Self::build(svals, field_ty, cursor)?));
				}
				Some(Value::Record(Rc::new(fields)))
			},
			OwnedJType::List(elem_ty) => {
				let ptr_val = match svals.get(*cursor)? {
					SVal::I(p) => *p,
					_ => return None,
				};
				let len_val = match svals.get(*cursor + 1)? {
					SVal::I(l) => *l,
					_ => return None,
				};
				*cursor += 2;
				if len_val < 0 {
					return None;
				}
				if len_val == 0 {
					return Some(Value::List(Rc::new(Vec::new())));
				}
				if ptr_val == 0 {
					return None;
				}
				let len = len_val as usize;
				let mut elem_kinds = Vec::new();
				elem_ty.flat_kinds(&mut elem_kinds);
				let elem_arity = elem_kinds.len();
				let ptr = ptr_val as *const u64;
				let mut items = Vec::with_capacity(len);
				let mut elem_svals = Vec::with_capacity(elem_arity);
				for i in 0..len {
					elem_svals.clear();
					let base = i * elem_arity;
					for (slot, kind) in elem_kinds.iter().enumerate() {
						let word = unsafe { *ptr.add(base + slot) };
						elem_svals.push(SVal::unpack(*kind, word));
					}
					let mut elem_cursor = 0usize;
					items.push(Self::build(&elem_svals, elem_ty, &mut elem_cursor)?);
				}
				Some(Value::List(Rc::new(items)))
			},
		}
	}
}

/// Structural equality of JIT types modulo record field order.
fn is_record_superset(from: &JType, to: &JType) -> bool {
	match (from, to) {
		(JType::Record(fa), JType::Record(fb)) => {
			fa.len() >= fb.len()
				&& fb.iter().all(|(name_b, ty_b)| {
					fa.iter().find(|(name_a, _)| name_a == name_b).is_some_and(|(_, ty_a)| is_record_superset(ty_a, ty_b))
				})
		},
		(JType::List(ea), JType::List(eb)) => is_record_superset(ea, eb),
		_ => from == to,
	}
}

fn types_equal_modulo_order(a: &JType, b: &JType) -> bool {
	match (a, b) {
		(JType::Record(fa), JType::Record(fb)) => {
			fa.len() == fb.len()
				&& fb.iter().all(|(name_b, ty_b)| {
					fa.iter().find(|(name_a, _)| name_a == name_b).is_some_and(|(_, ty_a)| types_equal_modulo_order(ty_a, ty_b))
				})
		},
		(JType::List(ea), JType::List(eb)) => types_equal_modulo_order(ea, eb),
		_ => a == b,
	}
}

fn sort_jtype_records<'t>(ty: &JType<'t>) -> JType<'t> {
	match ty {
		JType::Record(fields) => {
			let mut sorted: Vec<(&'t str, JType<'t>)> = fields
				.iter()
				.map(|(name, field_ty)| (*name, sort_jtype_records(field_ty)))
				.collect();
			sorted.sort_by_key(|(name, _)| *name);
			JType::Record(sorted)
		},
		JType::List(elem) => JType::List(Box::new(sort_jtype_records(elem))),
		other => other.clone(),
	}
}

/// Reorders flat SSA values from `from` layout to `to` layout when both are
/// the same record type modulo field order (resolved types sort fields
/// alphabetically; record constructions keep source order).
fn permute_to_match<'t>(from: &JType<'t>, vals: Vec<CVal>, to: &JType<'t>) -> GenResult<Vec<CVal>> {
	match (from, to) {
		(JType::Record(from_fields), JType::Record(to_fields)) => {
			// Width subtyping (like the interpreter's record check): the
			// produced record may carry extra fields; only declared fields
			// are carried across the boundary.
			if from_fields.len() < to_fields.len() {
				return None;
			}
			let mut offset = 0usize;
			let mut spans: HashMap<&'t str, (usize, usize, JType<'t>)> = HashMap::new();
			for (name, field_ty) in from_fields {
				let arity = field_ty.flat_arity();
				spans.insert(name, (offset, arity, field_ty.clone()));
				offset += arity;
			}
			let mut out = Vec::with_capacity(vals.len());
			for (name, to_ty) in to_fields {
				let (off, arity, from_ty) = spans.get(name)?.clone();
				let sub = vals[off..off + arity].to_vec();
				out.extend(permute_to_match(&from_ty, sub, to_ty)?);
			}
			Some(out)
		},
		_ if from == to => Some(vals),
		_ => None,
	}
}

fn jtype_of_type<'t>(
	registry: &super::types::TypeRegistry<'t>,
	ty: &Spanned<super::ast::Type<'t>>,
) -> Option<JType<'t>> {
	let resolved = registry.resolve_type_rc(ty).ok()?;
	fn convert<'t>(ty: &super::ast::Type<'t>) -> Option<JType<'t>> {
		match &ty.kind {
			TypeKind::Float => Some(JType::Float),
			TypeKind::Integer => Some(JType::Int),
			TypeKind::Bool => Some(JType::Bool),
			TypeKind::String => Some(JType::String),
			TypeKind::Record(fields) => {
				let mut out = Vec::with_capacity(fields.len());
				for (name, field_ty) in fields {
					out.push((*name, convert(&field_ty.inner)?));
				}
				Some(JType::Record(out))
			},
			TypeKind::List(elem) => Some(JType::List(Box::new(sort_jtype_records(&convert(&elem.inner)?)))),
			_ => None,
		}
	}
	convert(&resolved)
}

// ---------------------------------------------------------------------------
// Function info / dependency collection

#[derive(Clone)]
pub(crate) struct FnInfo<'t> {
	pub(crate) params: Vec<(&'t str, JType<'t>)>,
	pub(crate) ret: JType<'t>,
	pub(crate) body: Rc<Spanned<Expr<'t>>>,
	pub(crate) globals: HashMap<&'t str, (JType<'t>, Vec<SVal>)>,
	pub(crate) spline_globals: HashMap<&'t str, Rc<crate::cubic_path::CubicPath>>,
	/// Read-only list globals stored as `(elem_type, element_count, packed_u64_slots)`.
	pub(crate) list_globals: HashMap<&'t str, (JType<'t>, usize, Vec<u64>)>,
	/// Disambiguated `infos` key for each captured record-field callee `(base, field)`.
	pub(crate) field_callee_keys: HashMap<(&'t str, &'t str), String>,
}

const SCALAR_BUILTINS: [&str; 15] = [
	"sin", "cos", "tan", "asin", "acos", "exp", "ln", "floor", "ceil", "round", "fract", "sqrt", "abs", "atan2", "int",
];

fn match_range_pipe_map<'t, 'a>(
	lhs: &'a Spanned<Expr<'t>>,
	rhs: &'a Spanned<Expr<'t>>,
	bound: &HashSet<&'t str>,
) -> Option<(&'a Spanned<Expr<'t>>, &'a Spanned<Expr<'t>>, &'t str, &'a Spanned<Expr<'t>>)> {
	if let Expr::Call { callee, .. } = &lhs.inner {
		if let Expr::Ident("range") = callee.inner {
			if bound.contains("range") {
				return None;
			}
		}
	}
	match_range_pipe_map_unbounded(lhs, rhs)
}

fn match_range_pipe_map_unbounded<'t, 'a>(
	lhs: &'a Spanned<Expr<'t>>,
	rhs: &'a Spanned<Expr<'t>>,
) -> Option<(&'a Spanned<Expr<'t>>, &'a Spanned<Expr<'t>>, &'t str, &'a Spanned<Expr<'t>>)> {
	let Expr::Call { callee, args } = &lhs.inner else {
		return None;
	};
	let Expr::Ident("range") = callee.inner else {
		return None;
	};
	if args.len() != 2 {
		return None;
	}
	let mut start_expr: Option<&Spanned<Expr<'t>>> = None;
	let mut stop_expr: Option<&Spanned<Expr<'t>>> = None;
	let mut pos = 0usize;
	for arg in args {
		match arg.name.as_ref().map(|n| n.inner) {
			Some("start") => start_expr = Some(&arg.expr),
			Some("stop") => stop_expr = Some(&arg.expr),
			Some(_) => return None,
			None => {
				if pos == 0 {
					start_expr = Some(&arg.expr);
				} else if pos == 1 {
					stop_expr = Some(&arg.expr);
				}
				pos += 1;
			},
		}
	}
	let (start_expr, stop_expr) = (start_expr?, stop_expr?);
	let Expr::Closure { parameters, body, .. } = &rhs.inner else {
		return None;
	};
	if parameters.len() != 1 {
		return None;
	}
	Some((start_expr, stop_expr, parameters[0].name.inner, body))
}

struct Walker<'t> {
	free: HashSet<&'t str>,
	callees: HashSet<&'t str>,
	field_callees: HashSet<(&'t str, &'t str)>,
	unsupported: bool,
	unsupported_reason: &'static str,
}

impl<'t> Walker<'t> {
	fn walk_expr(&mut self, expr: &Spanned<Expr<'t>>, bound: &mut HashSet<&'t str>) {
		match &expr.inner {
			Expr::Ident(name) => {
				if !bound.contains(name) {
					self.free.insert(name);
				}
			},
			Expr::Call { callee, args } => {
				let is_sdf_tube = matches!(&callee.inner, Expr::Ident("sdf_tube"));
				let is_sdf_bounded = matches!(&callee.inner, Expr::Ident("sdf_bounded" | "sdf_bounded_box"));
				match &callee.inner {
					Expr::Ident(name) => {
						if bound.contains(name) {
							self.unsupported = true;
							self.unsupported_reason = "callee bound locally";
						} else {
							self.callees.insert(name);
						}
					},
					Expr::FieldAccess { base, field } => {
						if let Expr::Ident(base_name) = &base.inner {
							if bound.contains(base_name) {
								self.unsupported = true;
								self.unsupported_reason = "callee bound locally";
							} else {
								self.field_callees.insert((base_name, field.inner));
							}
						} else {
							self.unsupported = true;
							self.unsupported_reason = "complex callee";
							self.walk_expr(callee, bound);
						}
					},
					_ => {
						self.unsupported = true;
						self.unsupported_reason = "complex callee";
						self.walk_expr(callee, bound);
					},
				}
				let mut pos_idx = 0usize;
				for arg in args {
					let is_radius_arg = is_sdf_tube
						&& (matches!(arg.name.as_ref().map(|n| n.inner), Some("radius"))
							|| (arg.name.is_none() && pos_idx == 2));
					let is_eval_arg = is_sdf_bounded
						&& (matches!(arg.name.as_ref().map(|n| n.inner), Some("eval"))
							|| (arg.name.is_none() && pos_idx == 3));
					if arg.name.is_none() {
						pos_idx += 1;
					}
					if is_radius_arg || is_eval_arg {
						match &arg.expr.inner {
							Expr::Closure { parameters, body, .. } if parameters.len() == 1 => {
								let mut inner_bound = bound.clone();
								inner_bound.insert(parameters[0].name.inner);
								self.walk_expr(body, &mut inner_bound);
								continue;
							},
							Expr::Ident(fn_name) if !bound.contains(fn_name) => {
								self.callees.insert(fn_name);
								continue;
							},
							_ => {},
						}
					}
					self.walk_expr(&arg.expr, bound);
				}
			},
			Expr::Block(block) => self.walk_block(block, bound),
			Expr::If { cond, then_branch, else_branch } => {
				self.walk_expr(cond, bound);
				self.walk_block(&then_branch.inner, bound);
				self.walk_block(&else_branch.inner, bound);
			},
			Expr::Closure { .. } => {
				self.unsupported = true;
				self.unsupported_reason = "nested closure";
			},
			Expr::List(elements) => {
				for element in elements {
					self.walk_expr(element, bound);
				}
			},
			Expr::Record(fields) => {
				for (_, field_expr) in fields {
					self.walk_expr(field_expr, bound);
				}
			},
			Expr::Unary { operand, .. } => self.walk_expr(operand, bound),
			Expr::Binary { op, lhs, rhs } => {
				if *op == BinaryOp::PipeMap {
					if let Some((start_expr, stop_expr, param_name, body_expr)) =
						match_range_pipe_map(lhs, rhs, bound)
					{
						self.walk_expr(start_expr, bound);
						self.walk_expr(stop_expr, bound);
						let mut inner_bound = bound.clone();
						inner_bound.insert(param_name);
						self.walk_expr(body_expr, &mut inner_bound);
						return;
					}
				}
				self.walk_expr(lhs, bound);
				self.walk_expr(rhs, bound);
			},
			Expr::FieldAccess { base, .. } => self.walk_expr(base, bound),
			Expr::Index { base, index } => {
				self.walk_expr(base, bound);
				self.walk_expr(index, bound);
			},
			Expr::Bool(_) | Expr::Integer(_) | Expr::Float(_) | Expr::String(_) => {},
		}
	}

	fn walk_block(&mut self, block: &Block<'t>, bound: &mut HashSet<&'t str>) {
		let mut inner: HashSet<&'t str> = bound.clone();
		for stmt in &block.statements {
			match stmt {
				Statement::Binding { name, expr } => {
					self.walk_expr(expr, &mut inner);
					inner.insert(*name);
				},
				Statement::Expr(e) => self.walk_expr(e, &mut inner),
			}
		}
		self.walk_expr(&block.tail_expression, &mut inner);
		for name in inner.drain() {
			bound.insert(name);
		}
	}
}

/// Builds (but does not yet insert) the `FnInfo` for one function value,
/// collecting its free scalar globals and callee names via `walker_out`.
fn make_fn_info<'t>(
	name: &str,
	parameters: &[Parameter<'t>],
	return_type: &Spanned<super::ast::Type<'t>>,
	body: Rc<Spanned<Expr<'t>>>,
	captured: &Environment<'t>,
) -> Option<(FnInfo<'t>, Walker<'t>)> {
	let registry = captured.type_registry.borrow();
	let mut param_tys = Vec::with_capacity(parameters.len());
	for param in parameters {
		match jtype_of_type(&registry, &param.ty) {
			Some(jty) => param_tys.push((param.name.inner, jty)),
			None => {
				record_expected_skip(format!(
					"parameter `{}` in `{name}` has unsupported JIT type `{}`",
					param.name.inner,
					param.ty.inner,
				));
				return None;
			},
		}
	}
	let ret = match jtype_of_type(&registry, return_type) {
		Some(jty) => jty,
		None => {
			record_expected_skip(format!(
				"return type `{}` in `{name}` is unsupported by JIT",
				return_type.inner,
			));
			return None;
		},
	};
	drop(registry);

	let mut walker = Walker {
		free: HashSet::new(),
		callees: HashSet::new(),
		field_callees: HashSet::new(),
		unsupported: false,
		unsupported_reason: "",
	};
	let mut bound: HashSet<&'t str> = parameters.iter().map(|p| p.name.inner).collect();
	walker.walk_expr(&body, &mut bound);
	if walker.unsupported {
		record_bail(format!("collect: unsupported AST ({}) in {name}", walker.unsupported_reason));
		return None;
	}
	Some((
		FnInfo {
			params: param_tys,
			ret,
			body,
			globals: HashMap::new(),
			spline_globals: HashMap::new(),
			list_globals: HashMap::new(),
			field_callee_keys: HashMap::new(),
		},
		walker,
	))
}

fn resolve_globals<'t>(
	info: &mut FnInfo<'t>,
	walker: &Walker<'t>,
	captured: &Environment<'t>,
) -> Option<()> {
	for free_name in &walker.free {
		if walker.callees.contains(free_name) {
			continue;
		}
		let value = captured.get(free_name)?;
		if let Value::CubicPath(spline) = &value.inner {
			info.spline_globals.insert(free_name, spline.clone());
			continue;
		}
		if let Value::List(items) = &value.inner {
			let Some(first) = items.first() else {
				return None;
			};
			let Some((elem_ty, mut first_flat)) = JType::from_value(first) else {
				return None;
			};
			let mut packed: Vec<u64> = Vec::with_capacity(items.len() * first_flat.len());
			for sv in first_flat.drain(..) {
				packed.push(sv.pack());
			}
			for item in &items[1..] {
				let (item_ty, item_flat) = JType::from_value(item)?;
				if item_ty != elem_ty {
					return None;
				}
				for sv in item_flat {
					packed.push(sv.pack());
				}
			}
			info.list_globals.insert(free_name, (elem_ty, items.len(), packed));
			continue;
		}
		if let Some((jty, flat)) = JType::from_value(&value.inner) {
			info.globals.insert(free_name, (jty, flat));
			continue;
		}
		// Allow captured records that mix JIT-compatible fields with function fields
		// (e.g. `Station { v, profile, color }`) when only data fields are read and
		// function fields are called via `field_callees`.
		if let Value::Record(fields) = &value.inner {
			let mut flat = Vec::new();
			let mut field_tys = Vec::with_capacity(fields.len());
			for (field_name, field_value) in fields.iter() {
				if let Some((field_ty, mut field_flat)) = JType::from_value(field_value) {
					field_tys.push((*field_name, field_ty));
					flat.append(&mut field_flat);
				} else if !matches!(field_value, Value::Function { .. }) {
					return None;
				}
			}
			if !field_tys.is_empty() {
				info.globals.insert(free_name, (JType::Record(field_tys), flat));
				continue;
			}
		}
		return None;
	}
	Some(())
}

fn collect_fn<'t>(
	name: &str,
	from_env: &Environment<'t>,
	stack: &mut Vec<String>,
	infos: &mut HashMap<String, FnInfo<'t>>,
) -> Option<()> {
	if infos.contains_key(name) {
		return Some(());
	}
	if stack.iter().any(|n| n == name) {
		return None;
	}
	let callee = from_env.get(name)?;
	let (parameters, return_type, body, captured) = match &callee.inner {
		Value::Function { parameters, return_type, body, captured_env, .. } => {
			(parameters.clone(), (**return_type).clone(), body.clone(), captured_env.clone())
		},
		_ => return None,
	};
	stack.push(name.to_string());
	let result = collect_fn_inner(name, &parameters, &return_type, body, &captured, stack, infos);
	stack.pop();
	result
}

pub(crate) fn collect_fn_inner<'t>(
	name: &str,
	parameters: &[Parameter<'t>],
	return_type: &Spanned<super::ast::Type<'t>>,
	body: Rc<Spanned<Expr<'t>>>,
	captured: &Environment<'t>,
	stack: &mut Vec<String>,
	infos: &mut HashMap<String, FnInfo<'t>>,
) -> Option<()> {
	let (mut info, walker) = match make_fn_info(name, parameters, return_type, body, captured) {
		Some(v) => v,
		None => {
			if LAST_BAIL_REASON.with(|c| c.borrow().is_none()) {
				record_bail(format!("make_fn_info failed for `{name}` (unsupported parameter/return type or AST)"));
			}
			return None;
		},
	};
	let callees: Vec<&'t str> = walker.callees.iter().copied().collect();
	for callee_name in callees {
		if SCALAR_BUILTINS.contains(&callee_name)
			|| matches!(callee_name, "worley" | "noise" | "sdf_tube" | "sdf_bounded" | "sdf_bounded_box" | "len")
		{
			continue;
		}
		if collect_fn(callee_name, captured, stack, infos).is_none() {
			if LAST_BAIL_REASON.with(|c| c.borrow().is_none()) {
				record_bail(format!("dependency `{callee_name}` called from `{name}` failed to compile"));
			}
			return None;
		}
	}
	let field_callees: Vec<(&'t str, &'t str)> = walker.field_callees.iter().copied().collect();
	for (base_name, field_name) in field_callees {
		let key = format!("{name}#{base_name}.{field_name}");
		info.field_callee_keys.insert((base_name, field_name), key.clone());
		if infos.contains_key(&key) {
			continue;
		}
		if stack.iter().any(|n| n == &key) {
			return None;
		}
		let Some(base_val) = captured.get(base_name) else {
			record_bail(format!("field callee base `{base_name}` not found in captured env for `{name}`"));
			return None;
		};
		let Value::Record(fields) = &base_val.inner else {
			record_bail(format!("field callee base `{base_name}` is not a record in `{name}`"));
			return None;
		};
		let Some((_, field_val)) = fields.iter().find(|(k, _)| *k == field_name) else {
			record_bail(format!("field callee `{key}` not found on record `{base_name}` in `{name}`"));
			return None;
		};
		let (parameters, return_type, body, fn_captured) = match field_val {
			Value::Function { parameters, return_type, body, captured_env, .. } => {
				(parameters.clone(), (**return_type).clone(), body.clone(), captured_env.clone())
			},
			_ => {
				record_bail(format!("field callee `{key}` is not a function in `{name}`"));
				return None;
			},
		};
		stack.push(key.clone());
		let result = collect_fn_inner(&key, &parameters, &return_type, body, &fn_captured, stack, infos);
		stack.pop();
		if result.is_none() {
			if LAST_BAIL_REASON.with(|c| c.borrow().is_none()) {
				record_bail(format!("dependency `{key}` called from `{name}` failed to compile"));
			}
			return None;
		}
	}
	if resolve_globals(&mut info, &walker, captured).is_none() {
		record_bail(format!("resolve_globals failed for `{name}`, free={:?}", walker.free));
		return None;
	}
	infos.insert(name.to_string(), info);
	Some(())
}

// ---------------------------------------------------------------------------
// Compilation

pub(crate) struct ModuleMemory {
	// Kept alive for the process lifetime: dropping it would unmap the JIT code.
	#[allow(dead_code)]
	module: JITModule,
	#[allow(dead_code)]
	spline_buffers: Vec<Box<[[f32; 3]]>>,
	#[allow(dead_code)]
	list_buffers: Vec<Box<[u64]>>,
	#[allow(dead_code)]
	imported_memories: Vec<Rc<ModuleMemory>>,
}

struct CachedHelper {
	body: Rc<Spanned<Expr<'static>>>,
	globals_sig: Vec<(String, Vec<u64>)>,
	sym_name: String,
	addr: usize,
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
		&& info.field_callee_keys.is_empty()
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
	addr: usize,
	param_names: Vec<String>,
	param_tys: Vec<OwnedJType>,
	ret_ty: OwnedJType,
	flat_ret: Vec<JKind>,
}

thread_local! {
	// Always keep `owned_body` alive alongside both positive (`Some`) and negative (`None`)
	// cache entries so a freed closure's address can never be reused and hit a stale `None`.
	static JIT_CACHE: RefCell<HashMap<usize, (Rc<Spanned<Expr<'static>>>, Option<Rc<CompiledFn>>)>> =
		RefCell::new(HashMap::new());
}

type CallFn = unsafe extern "C" fn(i64, i64) -> i64;

/// JIT builder targeting a baseline ISA (no native CPU features such as
/// FMA/AVX), ensuring deterministic, contraction-free FP codegen.
fn jit_builder_baseline() -> Option<JITBuilder> {
	static BASELINE_ISA: OnceLock<Option<std::sync::Arc<dyn cranelift_codegen::isa::TargetIsa>>> = OnceLock::new();
	let isa = BASELINE_ISA
		.get_or_init(|| {
			let mut flag_builder = cranelift_codegen::settings::builder();
			flag_builder.set("use_colocated_libcalls", "false").ok()?;
			flag_builder.set("is_pic", if cfg!(target_arch = "x86_64") { "true" } else { "false" }).ok()?;
			let triple_name = match (std::env::consts::ARCH, std::env::consts::OS) {
				("x86_64", "linux") => "x86_64-unknown-linux-gnu",
				("aarch64", "linux") => "aarch64-unknown-linux-gnu",
				("x86_64", "macos") => "x86_64-apple-darwin",
				("aarch64", "macos") => "aarch64-apple-darwin",
				("x86_64", "windows") => "x86_64-pc-windows-msvc",
				("aarch64", "windows") => "aarch64-pc-windows-msvc",
				_ => return None,
			};
			let isa_builder = cranelift_codegen::isa::lookup_by_name(triple_name).ok()?;
			isa_builder.finish(cranelift_codegen::settings::Flags::new(flag_builder)).ok()
		})
		.clone()?;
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
	builder.symbol("ulam_sdf_capsule_chain", crate::builtins::ulam_sdf_capsule_chain as *const u8);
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
					list_buffers: &mut list_buffers,
					list_global_slices: HashMap::new(),
					inline_stack: Vec::new(),
				};
				let r = codegen.gen_function(info, false, &mut module);
				codegen.fb.finalize(module.isa().frontend_config());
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
		_list_buffers: list_buffers,
	}))
}

pub(crate) fn compile_module<'t>(infos: &HashMap<String, FnInfo<'t>>, entry_key: &str) -> Option<Rc<CompiledFn>> {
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
	let mut builder = match jit_builder_baseline() {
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
	builder.symbol("ulam_sdf_capsule_chain", crate::builtins::ulam_sdf_capsule_chain as *const u8);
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
					list_buffers: &mut list_buffers,
					list_global_slices: HashMap::new(),
					inline_stack: Vec::new(),
				};
				let r = codegen.gen_function(info, is_entry, &mut module);
				codegen.fb.finalize(module.isa().frontend_config());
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

fn compile_module_batch<'t>(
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
	builder.symbol("ulam_sdf_capsule_chain", crate::builtins::ulam_sdf_capsule_chain as *const u8);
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
					list_buffers: &mut list_buffers,
					list_global_slices: HashMap::new(),
					inline_stack: Vec::new(),
				};
				let r = codegen.gen_function(info, is_entry, &mut module);
				codegen.fb.finalize(module.isa().frontend_config());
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

fn compile_entry<'t>(
	_name_hint: &str,
	parameters: &[Parameter<'t>],
	return_type: &Spanned<super::ast::Type<'t>>,
	body: Rc<Spanned<Expr<'t>>>,
	captured: &Environment<'t>,
	body_key: usize,
) -> Option<Rc<CompiledFn>> {
	let entry_key = format!("#entry#{body_key:x}");
	let mut infos: HashMap<String, FnInfo<'t>> = HashMap::new();
	let mut stack = vec![entry_key.clone()];
	collect_fn_inner(&entry_key, parameters, return_type, body, captured, &mut stack, &mut infos)?;
	compile_module(&infos, &entry_key)
}

// ---------------------------------------------------------------------------
// IR generation

type GenResult<T> = Option<T>;
type CVal = cranelift_codegen::ir::Value;
type Locals<'t> = Vec<HashMap<&'t str, (JType<'t>, Vec<CVal>)>>;

struct CodeGen<'f, 'i, 't> {
	fb: FunctionBuilder<'f>,
	infos: &'i HashMap<String, FnInfo<'t>>,
	func_ids: &'i HashMap<String, cranelift_module::FuncId>,
	module_ptr_ty: CType,
	slot_bytes: u32,
	imports: HashMap<String, cranelift_codegen::ir::FuncRef>,
	leak_stack: Vec<HashSet<&'t str>>,
	leak_bail: HashSet<&'t str>,
	sealed_blocks: HashSet<CBlock>,
	spline_buffers: &'i mut Vec<Box<[[f32; 3]]>>,
	list_buffers: &'i mut Vec<Box<[u64]>>,
	list_global_slices: HashMap<&'t str, (i64, i64)>,
	inline_stack: Vec<String>,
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

	fn gen_function(&mut self, info: &FnInfo<'t>, is_entry: bool, module: &mut JITModule) -> GenResult<JType<'t>> {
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

	fn const_values(&mut self, svals: &[SVal]) -> Vec<CVal> {
		svals
			.iter()
			.map(|sval| match sval {
				SVal::F(v) => self.fb.ins().f32const(*v),
				SVal::I(v) => self.fb.ins().iconst(ct::I64, *v),
				SVal::B(v) => self.fb.ins().iconst(ct::I32, *v as i64),
			})
			.collect()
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
				let vals = self.const_values(svals);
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
			"sdf_tube" => self.gen_sdf_spline(args, frames, info, module),
			"sdf_bounded" => self.gen_sdf_bounded(args, frames, info, module),
			"sdf_bounded_box" => self.gen_sdf_bounded_box(args, frames, info, module),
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
		if args.len() != dep_params.len() {
			return None;
		}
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
		if param_exprs.iter().any(|expr| expr.is_none()) {
			return None;
		}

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
					let expr = param_exprs[param_idx].unwrap();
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
			let expr = param_exprs[param_idx].unwrap();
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
	// Per-instance anonymous closures (pebble/canopy field callbacks) are tiny
	// and numerous: compiling each costs more than interpreting it. Only
	// substantial closures (bandmesh fields) are worth JIT attempts.
	if !is_named && count_exprs_capped(&body, 40) < 40 {
		return None;
	}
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
	for (param_idx, &arg_idx) in mapping.iter().enumerate() {
		if OwnedJType::extract(
			&args[arg_idx].value.inner,
			&compiled.param_tys[param_idx],
			&mut flat,
			&mut call_list_buffers,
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
	let ret_svals: Vec<SVal> = compiled
		.flat_ret
		.iter()
		.enumerate()
		.map(|(idx, kind)| SVal::unpack(*kind, slots[idx]))
		.collect();
	let mut cursor = 0usize;
	let built_static: Value<'static> = match OwnedJType::build(&ret_svals, &compiled.ret_ty, &mut cursor) {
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
	fn flat_arity(&self) -> usize {
		match self {
			OwnedJType::Float | OwnedJType::Int | OwnedJType::Bool | OwnedJType::String => 1,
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
		let compiled = compile_entry("<jit-closure>", &parameters, &return_type, body.clone(), &captured, body_key);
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
		return callees.iter().map(|c| compile_closure_checked(c)).collect();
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

// ---------------------------------------------------------------------------
// Automatic conservative AABB analysis for pure union/intersection SDF functions

type Aabb3 = ([f32; 3], [f32; 3]);

#[derive(Clone, Copy)]
enum ConstVal {
	Float(f32),
	Vec3([f32; 3]),
}

fn first_vec3_param<'t>(
	params: &[(&'t str, JType<'t>)],
	frame0: &HashMap<&'t str, (JType<'t>, Vec<CVal>)>,
) -> Option<(&'t str, CVal, CVal, CVal)> {
	let (name, ty) = params.first()?;
	let JType::Record(fields) = ty else {
		return None;
	};
	let (_, vals) = frame0.get(name)?;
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
	Some((*name, pick("x")?, pick("y")?, pick("z")?))
}

fn aabb_union(a: Aabb3, b: Aabb3) -> Aabb3 {
	(
		[a.0[0].min(b.0[0]), a.0[1].min(b.0[1]), a.0[2].min(b.0[2])],
		[a.1[0].max(b.1[0]), a.1[1].max(b.1[1]), a.1[2].max(b.1[2])],
	)
}

fn aabb_expand(a: Aabb3, amount: f32) -> Aabb3 {
	let e = amount.max(0.0);
	(
		[a.0[0] - e, a.0[1] - e, a.0[2] - e],
		[a.1[0] + e, a.1[1] + e, a.1[2] + e],
	)
}

fn lookup_const_global<'t>(
	name: &str,
	globals: &HashMap<&'t str, (JType<'t>, Vec<SVal>)>,
) -> Option<ConstVal> {
	let (ty, vals) = globals.get(name)?;
	match ty {
		JType::Float => match vals.first()? {
			SVal::F(v) => Some(ConstVal::Float(*v)),
			_ => None,
		},
		JType::Int => match vals.first()? {
			SVal::I(v) => Some(ConstVal::Float(*v as f32)),
			_ => None,
		},
		JType::Record(fields) => {
			let pick = |target: &str| -> Option<f32> {
				let mut offset = 0usize;
				for (fname, fty) in fields {
					if *fname == target && *fty == JType::Float {
						if let SVal::F(v) = vals[offset] {
							return Some(v);
						}
					}
					offset += fty.flat_arity();
				}
				None
			};
			Some(ConstVal::Vec3([pick("x")?, pick("y")?, pick("z")?]))
		},
		_ => None,
	}
}

fn extract_const_val<'t>(
	expr: &Spanned<Expr<'t>>,
	globals: &HashMap<&'t str, (JType<'t>, Vec<SVal>)>,
	locals: &HashMap<&'t str, ConstVal>,
) -> Option<ConstVal> {
	match &expr.inner {
		Expr::Float(v) => Some(ConstVal::Float(*v)),
		Expr::Integer(v) => Some(ConstVal::Float(*v as f32)),
		Expr::Ident(name) => locals.get(name).copied().or_else(|| lookup_const_global(name, globals)),
		Expr::Unary { op: UnaryOp::Neg, operand } => match extract_const_val(operand, globals, locals)? {
			ConstVal::Float(v) => Some(ConstVal::Float(-v)),
			ConstVal::Vec3(v) => Some(ConstVal::Vec3([-v[0], -v[1], -v[2]])),
		},
		Expr::Binary { op, lhs, rhs } => {
			let l = extract_const_float(lhs, globals, locals)?;
			let r = extract_const_float(rhs, globals, locals)?;
			let v = match op {
				BinaryOp::Add => l + r,
				BinaryOp::Sub => l - r,
				BinaryOp::Mul => l * r,
				BinaryOp::Div if r != 0.0 => l / r,
				_ => return None,
			};
			Some(ConstVal::Float(v))
		},
		Expr::Call { callee, args } if matches!(&callee.inner, Expr::Ident("v3")) && args.len() == 3 => {
			let x = extract_const_float(&args[0].expr, globals, locals)?;
			let y = extract_const_float(&args[1].expr, globals, locals)?;
			let z = extract_const_float(&args[2].expr, globals, locals)?;
			Some(ConstVal::Vec3([x, y, z]))
		},
		Expr::Record(fields) => {
			let find = |target: &str| -> Option<f32> {
				let (_, e) = fields.iter().find(|(k, _)| *k == target)?;
				extract_const_float(e, globals, locals)
			};
			Some(ConstVal::Vec3([find("x")?, find("y")?, find("z")?]))
		},
		_ => None,
	}
}

fn extract_const_float<'t>(
	expr: &Spanned<Expr<'t>>,
	globals: &HashMap<&'t str, (JType<'t>, Vec<SVal>)>,
	locals: &HashMap<&'t str, ConstVal>,
) -> Option<f32> {
	match extract_const_val(expr, globals, locals)? {
		ConstVal::Float(v) if v.is_finite() => Some(v),
		_ => None,
	}
}

fn extract_const_vec3<'t>(
	expr: &Spanned<Expr<'t>>,
	globals: &HashMap<&'t str, (JType<'t>, Vec<SVal>)>,
	locals: &HashMap<&'t str, ConstVal>,
) -> Option<[f32; 3]> {
	match extract_const_val(expr, globals, locals)? {
		ConstVal::Vec3(v) if v[0].is_finite() && v[1].is_finite() && v[2].is_finite() => Some(v),
		_ => None,
	}
}

fn is_param_ident(expr: &Spanned<Expr<'_>>, p_name: &str) -> bool {
	matches!(&expr.inner, Expr::Ident(name) if *name == p_name)
}

fn extract_sdf_aabb<'t>(
	expr: &Spanned<Expr<'t>>,
	p_name: &str,
	globals: &HashMap<&'t str, (JType<'t>, Vec<SVal>)>,
	local_consts: &mut HashMap<&'t str, ConstVal>,
	local_aabbs: &mut HashMap<&'t str, (Aabb3, usize)>,
) -> Option<(Aabb3, usize)> {
	match &expr.inner {
		Expr::Ident(name) => local_aabbs.get(name).copied(),
		Expr::Block(block) => {
			let saved_consts = local_consts.clone();
			let saved_aabbs = local_aabbs.clone();
			for stmt in &block.statements {
				if let Statement::Binding { name, expr: rhs } = stmt {
					if let Some(cv) = extract_const_val(rhs, globals, local_consts) {
						local_consts.insert(*name, cv);
					}
					if let Some(ab) = extract_sdf_aabb(rhs, p_name, globals, local_consts, local_aabbs) {
						local_aabbs.insert(*name, ab);
					} else {
						local_aabbs.remove(*name);
					}
				}
			}
			let out = extract_sdf_aabb(&block.tail_expression, p_name, globals, local_consts, local_aabbs);
			*local_consts = saved_consts;
			*local_aabbs = saved_aabbs;
			out
		},
		Expr::Call { callee, args } => {
			let Expr::Ident(name) = &callee.inner else {
				return None;
			};
			if args.iter().any(|a| a.name.is_some()) {
				return None;
			}
			match (*name, args.len()) {
				("sdf_sphere", 3) if is_param_ident(&args[0].expr, p_name) => {
					let c = extract_const_vec3(&args[1].expr, globals, local_consts)?;
					let r = extract_const_float(&args[2].expr, globals, local_consts)?.max(0.0);
					Some((( [c[0] - r, c[1] - r, c[2] - r], [c[0] + r, c[1] + r, c[2] + r] ), 1))
				},
				("sdf_ellipsoid", 3) if is_param_ident(&args[0].expr, p_name) => {
					let c = extract_const_vec3(&args[1].expr, globals, local_consts)?;
					let rad = extract_const_vec3(&args[2].expr, globals, local_consts)?;
					let rx = rad[0].abs();
					let ry = rad[1].abs();
					let rz = rad[2].abs();
					Some((([c[0] - rx, c[1] - ry, c[2] - rz], [c[0] + rx, c[1] + ry, c[2] + rz]), 1))
				},
				("sdf_box", 3) if is_param_ident(&args[0].expr, p_name) => {
					let c = extract_const_vec3(&args[1].expr, globals, local_consts)?;
					let half = extract_const_vec3(&args[2].expr, globals, local_consts)?;
					let hx = half[0].abs();
					let hy = half[1].abs();
					let hz = half[2].abs();
					Some((([c[0] - hx, c[1] - hy, c[2] - hz], [c[0] + hx, c[1] + hy, c[2] + hz]), 1))
				},
				("sdf_capsule", 4) if is_param_ident(&args[0].expr, p_name) => {
					let a = extract_const_vec3(&args[1].expr, globals, local_consts)?;
					let b = extract_const_vec3(&args[2].expr, globals, local_consts)?;
					let r = extract_const_float(&args[3].expr, globals, local_consts)?.max(0.0);
					Some((
						(
							[a[0].min(b[0]) - r, a[1].min(b[1]) - r, a[2].min(b[2]) - r],
							[a[0].max(b[0]) + r, a[1].max(b[1]) + r, a[2].max(b[2]) + r],
						),
						1,
					))
				},
				("sdf_tapered_capsule", 5) if is_param_ident(&args[0].expr, p_name) => {
					let a = extract_const_vec3(&args[1].expr, globals, local_consts)?;
					let b = extract_const_vec3(&args[2].expr, globals, local_consts)?;
					let r0 = extract_const_float(&args[3].expr, globals, local_consts)?;
					let r1 = extract_const_float(&args[4].expr, globals, local_consts)?;
					let r = r0.max(r1).max(0.0);
					Some((
						(
							[a[0].min(b[0]) - r, a[1].min(b[1]) - r, a[2].min(b[2]) - r],
							[a[0].max(b[0]) + r, a[1].max(b[1]) + r, a[2].max(b[2]) + r],
						),
						1,
					))
				},
				("min_f" | "min", 2) => {
					let (ab, ca) = extract_sdf_aabb(&args[0].expr, p_name, globals, local_consts, local_aabbs)?;
					let (bb, cb) = extract_sdf_aabb(&args[1].expr, p_name, globals, local_consts, local_aabbs)?;
					Some((aabb_union(ab, bb), ca + cb))
				},
				("smin", 3) => {
					let (ab, ca) = extract_sdf_aabb(&args[0].expr, p_name, globals, local_consts, local_aabbs)?;
					let (bb, cb) = extract_sdf_aabb(&args[1].expr, p_name, globals, local_consts, local_aabbs)?;
					let k = extract_const_float(&args[2].expr, globals, local_consts)?;
					Some((aabb_expand(aabb_union(ab, bb), k), ca + cb))
				},
				("max_f" | "max", 2) => {
					extract_sdf_aabb(&args[0].expr, p_name, globals, local_consts, local_aabbs)
						.or_else(|| extract_sdf_aabb(&args[1].expr, p_name, globals, local_consts, local_aabbs))
				},
				_ => None,
			}
		},
		_ => None,
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::{builtins::register_std_builtins, eval::Environment, parser::parser};
	use chumsky::Parser;

	fn eval_closure_pair<'t>(program: &'t crate::ast::Program<'t>, fn_name: &'t str, arg: Value<'t>) -> (f32, f32) {
		let mut env = Environment::new_root();
		register_std_builtins(&mut env);
		env.load_program(program).expect("load_program");
		let closure = env.invoke_entry(fn_name, program.span, &[]).expect("entry");
		let compiled = compile_closure(&closure).expect("closure should JIT-compile");
		assert_eq!(compiled.input_slots(), 3);
		assert_eq!(compiled.float_output_slots(), Some(1));

		let sx = compiled.record_float_field_slot(0, "x").unwrap();
		let sy = compiled.record_float_field_slot(0, "y").unwrap();
		let sz = compiled.record_float_field_slot(0, "z").unwrap();
		let Value::Record(ref fields) = arg else { panic!("expected record") };
		let mut slots = [0u64; 3];
		for (k, v) in fields.iter() {
			let Value::Float(f) = v else { panic!("expected float") };
			let idx = match *k {
				"x" => sx,
				"y" => sy,
				"z" => sz,
				_ => panic!("unexpected field"),
			};
			slots[idx] = f.to_bits() as u64;
		}
		compiled.call_raw(&mut slots);
		let jit_out = f32::from_bits(slots[0] as u32);

		let interp_val = env
			.invoke_callable(
				Spanned::new(closure, program.span),
				&[EvaluatedArg { name: None, value: Spanned::new(arg, program.span), span: program.span }],
				program.span,
			)
			.expect("interp");
		let Value::Float(interp_out) = interp_val else { panic!("expected float") };
		(jit_out, interp_out)
	}

	#[test]
	fn test_jit_record_global_and_noise() {
		let src = r#"
			fn make_fn() -> fn((x: float, y: float, z: float)) -> float {
				offset = (x: 1.5, y: -0.5, z: 2.25);
				fn(p: (x: float, y: float, z: float)) -> float {
					dx = p.x - offset.x;
					dy = p.y - offset.y;
					dz = p.z - offset.z;
					n3 = noise(7, dx * 2.0, dy * 2.0, dz * 2.0);
					n2 = noise(11, p.x * 3.0, p.y * 3.0);
					sqrt(dx * dx + dy * dy + dz * dz) + n3 * 0.1 + n2 * 0.05
				}
			}
		"#;
		let p = Value::Record(Rc::new(vec![
			("x", Value::Float(0.75)),
			("y", Value::Float(0.25)),
			("z", Value::Float(1.1)),
		]));
		let (program, errors) = parser().parse(src).into_output_errors();
		assert!(errors.is_empty(), "parse errors: {:?}", errors);
		let program = program.expect("program");
		let (jit, interp) = eval_closure_pair(&program, "make_fn", p);
		assert!((jit - interp).abs() < 1e-6, "jit={jit} interp={interp}");
	}

	#[test]
	fn test_jit_sdf_spline() {
		let src = r#"
			fn make_fn() -> fn((x: float, y: float, z: float)) -> float {
				c = catmull_rom([
					(x: 0.0, y: 0.0, z: 0.0),
					(x: 0.2, y: 0.5, z: -0.3),
					(x: 0.0, y: 1.0, z: -0.6),
				]);
				fn(p: (x: float, y: float, z: float)) -> float {
					sdf_tube(p, c, fn(t: float) -> float { 0.2 - 0.15 * t + 0.04 * sin(t * 3.14159) }, 6)
				}
			}
		"#;
		let p = Value::Record(Rc::new(vec![
			("x", Value::Float(0.15)),
			("y", Value::Float(0.45)),
			("z", Value::Float(-0.2)),
		]));
		let (program, errors) = parser().parse(src).into_output_errors();
		assert!(errors.is_empty(), "parse errors: {:?}", errors);
		let program = program.expect("program");
		let (jit, interp) = eval_closure_pair(&program, "make_fn", p);
		assert!((jit - interp).abs() < 1e-6, "jit={jit} interp={interp}");
	}

	#[test]
	fn test_jit_sdf_bounded() {
		let src = r#"
			fn make_fn() -> fn((x: float, y: float, z: float)) -> float {
				fn(p: (x: float, y: float, z: float)) -> float {
					sdf_bounded(
						p,
						(x: 1.0, y: 0.0, z: 0.0),
						0.5,
						fn(q: (x: float, y: float, z: float)) -> float {
							dx = q.x - 1.0;
							sqrt(dx * dx + q.y * q.y + q.z * q.z) - 0.25
						},
						0.1
					)
				}
			}
		"#;
		let (program, errors) = parser().parse(src).into_output_errors();
		assert!(errors.is_empty(), "parse errors: {:?}", errors);
		let program = program.expect("program");
		for px in [1.1f32, 2.5f32, -0.5f32] {
			let p = Value::Record(Rc::new(vec![
				("x", Value::Float(px)),
				("y", Value::Float(0.0)),
				("z", Value::Float(0.0)),
			]));
			let (jit, interp) = eval_closure_pair(&program, "make_fn", p);
			assert!((jit - interp).abs() < 1e-5, "px={px} jit={jit} interp={interp}");
		}
	}

	#[test]
	fn test_jit_sdf_bounded_box() {
		let src = r#"
			fn make_fn() -> fn((x: float, y: float, z: float)) -> float {
				fn(p: (x: float, y: float, z: float)) -> float {
					sdf_bounded_box(
						p,
						(x: -0.5, y: 0.0, z: -0.5),
						(x: 0.5, y: 0.4, z: 0.5),
						fn(q: (x: float, y: float, z: float)) -> float {
							sqrt(q.x * q.x + q.y * q.y + q.z * q.z) - 0.2
						},
						0.08
					)
				}
			}
		"#;
		let (program, errors) = parser().parse(src).into_output_errors();
		assert!(errors.is_empty(), "parse errors: {:?}", errors);
		let program = program.expect("program");
		for (px, py, pz) in [(0.1f32, 0.1f32, 0.0f32), (2.0f32, 0.2f32, 0.0f32), (0.0f32, -1.0f32, 0.0f32)] {
			let p = Value::Record(Rc::new(vec![
				("x", Value::Float(px)),
				("y", Value::Float(py)),
				("z", Value::Float(pz)),
			]));
			let (jit, interp) = eval_closure_pair(&program, "make_fn", p);
			assert!((jit - interp).abs() < 1e-5, "p=({px},{py},{pz}) jit={jit} interp={interp}");
		}
	}

	#[test]
	fn test_jit_auto_aabb_guard_union_smin_max() {
		let src = r#"
			fn min_f(a: float, b: float) -> float = if a < b { a } else { b };
			fn max_f(a: float, b: float) -> float = if a > b { a } else { b };
			fn smin(a: float, b: float, k: float) -> float {
				h = if k > 0.0 {
					t = 0.5 + 0.5 * (b - a) / k;
					if t < 0.0 { 0.0 } else if t > 1.0 { 1.0 } else { t }
				} else { 0.0 };
				b * (1.0 - h) + a * h - k * h * (1.0 - h)
			}
			fn v3(x: float, y: float, z: float) -> (x: float, y: float, z: float) = (x: x, y: y, z: z);
			fn sdf_ellipsoid(p: (x: float, y: float, z: float), c: (x: float, y: float, z: float), r: (x: float, y: float, z: float)) -> float {
				dx = (p.x - c.x) / r.x;
				dy = (p.y - c.y) / r.y;
				dz = (p.z - c.z) / r.z;
				(sqrt(dx * dx + dy * dy + dz * dz) - 1.0) * min_f(r.x, min_f(r.y, r.z))
			}
			fn sdf_sphere(p: (x: float, y: float, z: float), c: (x: float, y: float, z: float), r: float) -> float {
				dx = p.x - c.x;
				dy = p.y - c.y;
				dz = p.z - c.z;
				sqrt(dx * dx + dy * dy + dz * dz) - r
			}
			fn make_fn() -> fn((x: float, y: float, z: float)) -> float {
				fn(p: (x: float, y: float, z: float)) -> float {
					a = sdf_ellipsoid(p, v3(0.0, 0.2, 0.0), v3(0.2, 0.2, 0.2));
					b = sdf_sphere(p, v3(0.3, 0.2, 0.0), 0.15);
					max_f(smin(a, b, 0.05), -p.y)
				}
			}
		"#;
		let (program, errors) = parser().parse(src).into_output_errors();
		assert!(errors.is_empty(), "parse errors: {:?}", errors);
		let program = program.expect("program");
		// Near point: inside guard (exact match). Far point: guard triggers conservative lower bound <= true distance.
		let near = Value::Record(Rc::new(vec![
			("x", Value::Float(0.15)),
			("y", Value::Float(0.2)),
			("z", Value::Float(0.0)),
		]));
		let (jit_near, interp_near) = eval_closure_pair(&program, "make_fn", near);
		assert!((jit_near - interp_near).abs() < 1e-5, "near jit={jit_near} interp={interp_near}");

		let far = Value::Record(Rc::new(vec![
			("x", Value::Float(2.0)),
			("y", Value::Float(2.0)),
			("z", Value::Float(0.0)),
		]));
		let (jit_far, interp_far) = eval_closure_pair(&program, "make_fn", far);
		assert!(jit_far > 0.0 && jit_far <= interp_far + 1e-4, "far jit={jit_far} interp={interp_far}");
	}

	#[test]
	fn test_jit_list_literal_and_return() {
		let src = r#"
			type Point2 = (x: float, y: float, crease: bool);
			fn make_points(w: float, h: float) -> [Point2] {
				[
					(x: -w, y: 0.0, crease: true),
					(x:  w, y: h,   crease: false),
				]
			}
		"#;
		let (program, errors) = parser().parse(src).into_output_errors();
		assert!(errors.is_empty(), "parse errors: {:?}", errors);
		let program = program.expect("program");
		let mut env = Environment::new_root();
		register_std_builtins(&mut env);
		env.load_program(&program).expect("load_program");
		let callee = env.lookup("make_points", program.span).expect("make_points").inner;
		let args = vec![
			EvaluatedArg {
				name: None,
				value: Spanned::new(Value::Float(0.25), program.span),
				span: program.span,
			},
			EvaluatedArg {
				name: None,
				value: Spanned::new(Value::Float(0.5), program.span),
				span: program.span,
			},
		];
		let out = try_invoke(&callee, &args).expect("JIT should compile and return list");
		let Value::List(items) = out else {
			panic!("expected list, got {out:?}");
		};
		assert_eq!(items.len(), 2);
		let get_f = |v: &Value, field: &str| -> f32 {
			match v {
				Value::Record(fields) => match fields.iter().find(|(k, _)| *k == field).map(|(_, val)| val) {
					Some(Value::Float(f)) => *f,
					other => panic!("expected float for {field}, got {other:?}"),
				},
				other => panic!("expected record, got {other:?}"),
			}
		};
		let get_b = |v: &Value, field: &str| -> bool {
			match v {
				Value::Record(fields) => match fields.iter().find(|(k, _)| *k == field).map(|(_, val)| val) {
					Some(Value::Bool(b)) => *b,
					other => panic!("expected bool for {field}, got {other:?}"),
				},
				other => panic!("expected record, got {other:?}"),
			}
		};
		assert!((get_f(&items[0], "x") - (-0.25)).abs() < 1e-6);
		assert!((get_f(&items[0], "y") - 0.0).abs() < 1e-6);
		assert!(get_b(&items[0], "crease"));
		assert!((get_f(&items[1], "x") - 0.25).abs() < 1e-6);
		assert!((get_f(&items[1], "y") - 0.5).abs() < 1e-6);
		assert!(!get_b(&items[1], "crease"));
	}

	#[test]
	fn test_jit_range_pipe_map_and_bool_unpack() {
		let src = r#"
type Point = (position: (x: float, y: float), flag: bool);
type Loop = (points: [Point], closed: bool);

fn make_loop(start: int, stop: int, closed: bool) -> Loop {
    pts = range(start, stop) |>> fn(i: int) -> Point {
        (position: (x: i * 1.0, y: i * 2.0), flag: i == 0)
    };
    (points: pts, closed: closed)
}
"#;
		let (program, errors) = parser().parse(src).into_output_errors();
		assert!(errors.is_empty(), "parse errors: {:?}", errors);
		let program = program.expect("program");
		let mut env = Environment::new_root();
		register_std_builtins(&mut env);
		env.load_program(&program).expect("load_program");
		let callee = env.lookup("make_loop", program.span).expect("make_loop").inner;

		// Non-empty range with `closed: false` (verifies Bool unpack ignores stale upper 32 bits)
		let args = vec![
			EvaluatedArg {
				name: None,
				value: Spanned::new(Value::Integer(0), program.span),
				span: program.span,
			},
			EvaluatedArg {
				name: None,
				value: Spanned::new(Value::Integer(4), program.span),
				span: program.span,
			},
			EvaluatedArg {
				name: None,
				value: Spanned::new(Value::Bool(false), program.span),
				span: program.span,
			},
		];
		let out = try_invoke(&callee, &args).expect("JIT should compile range PipeMap");
		let Value::Record(fields) = out else {
			panic!("expected record, got {out:?}");
		};
		let closed = fields.iter().find(|(k, _)| *k == "closed").map(|(_, v)| v);
		assert!(matches!(closed, Some(Value::Bool(false))), "expected closed=false, got {closed:?}");
		let Some(Value::List(points)) = fields.iter().find(|(k, _)| *k == "points").map(|(_, v)| v) else {
			panic!("expected points list");
		};
		assert_eq!(points.len(), 4);

		// Empty range
		let empty_args = vec![
			EvaluatedArg {
				name: None,
				value: Spanned::new(Value::Integer(5), program.span),
				span: program.span,
			},
			EvaluatedArg {
				name: None,
				value: Spanned::new(Value::Integer(5), program.span),
				span: program.span,
			},
			EvaluatedArg {
				name: None,
				value: Spanned::new(Value::Bool(true), program.span),
				span: program.span,
			},
		];
		let empty_out = try_invoke(&callee, &empty_args).expect("JIT should handle empty range");
		let Value::Record(empty_fields) = empty_out else {
			panic!("expected record");
		};
		let empty_closed = empty_fields.iter().find(|(k, _)| *k == "closed").map(|(_, v)| v);
		assert!(matches!(empty_closed, Some(Value::Bool(true))), "expected closed=true, got {empty_closed:?}");
		let Some(Value::List(empty_points)) = empty_fields.iter().find(|(k, _)| *k == "points").map(|(_, v)| v) else {
			panic!("expected empty points list");
		};
		assert_eq!(empty_points.len(), 0);
	}
}
