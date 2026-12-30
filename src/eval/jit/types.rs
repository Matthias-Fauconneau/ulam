use super::*;

// ---------------------------------------------------------------------------
// Scalar value packing (Rust side <-> JIT arrays)

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum SVal {
	F(f32),
	I(i64),
	B(bool),
}

impl SVal {
	pub(super) fn pack(self) -> u64 {
		match self {
			SVal::F(v) => v.to_bits() as u64,
			SVal::I(v) => v as u64,
			SVal::B(b) => b as u64,
		}
	}
	pub(super) fn unpack(kind: JKind, bits: u64) -> SVal {
		match kind {
			JKind::Float => SVal::F(f32::from_bits(bits as u32)),
			JKind::Int => SVal::I(bits as i64),
			JKind::Bool => SVal::B((bits as u32) != 0),
		}
	}
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum JKind {
	Float,
	Int,
	Bool,
}

impl JKind {
	pub(super) fn ctype(self) -> CType {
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
	/// Pointer to a captured compile-time `CubicPath` kept alive by the module.
	CubicPath,
	Record(Vec<(&'t str, JType<'t>)>),
	List(Box<JType<'t>>),
	/// First-class function value stored as a raw code pointer.
	Function {
		params: Vec<JType<'t>>,
		ret: Box<JType<'t>>,
	},
}

impl<'t> JType<'t> {
	pub(super) fn contains_cubic_path(&self) -> bool {
		match self {
			JType::CubicPath => true,
			JType::Record(fields) => fields.iter().any(|(_, ty)| ty.contains_cubic_path()),
			JType::List(elem) => elem.contains_cubic_path(),
			_ => false,
		}
	}

	pub(super) fn flat_kinds(&self, out: &mut Vec<JKind>) {
		match self {
			JType::Float => out.push(JKind::Float),
			JType::Int | JType::String | JType::CubicPath | JType::Function { .. } => out.push(JKind::Int),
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
	pub(super) fn flat_arity(&self) -> usize {
		let mut out = Vec::new();
		self.flat_kinds(&mut out);
		out.len()
	}
	pub(super) fn from_value(value: &Value<'t>) -> Option<(JType<'t>, Vec<SVal>)> {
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
pub(super) enum OwnedJType {
	Float,
	Int,
	Bool,
	String,
	CubicPath,
	Record(Vec<(&'static str, OwnedJType)>),
	List(Box<OwnedJType>),
	Function,
}

impl OwnedJType {
	pub(super) fn from_borrowed(ty: &JType) -> OwnedJType {
		match ty {
			JType::Float => OwnedJType::Float,
			JType::Int => OwnedJType::Int,
			JType::Bool => OwnedJType::Bool,
			JType::String => OwnedJType::String,
			JType::CubicPath => OwnedJType::CubicPath,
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
			JType::Function { .. } => OwnedJType::Function,
		}
	}
	pub(super) fn extract(
		value: &Value,
		ty: &OwnedJType,
		out: &mut Vec<SVal>,
		list_buffers: &mut Vec<Box<[u64]>>,
		path_keepalive: &mut Vec<Rc<crate::cubic_path::CubicPath>>,
	) -> Option<()> {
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
			(OwnedJType::CubicPath, Value::CubicPath(path)) => {
				let ptr = Rc::as_ptr(path) as i64;
				path_keepalive.push(Rc::clone(path));
				out.push(SVal::I(ptr));
				Some(())
			},
			(OwnedJType::Record(field_tys), Value::Record(fields)) => {
				if field_tys.len() != fields.len() {
					return None;
				}
				for (field_name, field_ty) in field_tys.iter() {
					let field_value = fields.iter().find(|(runtime_name, _)| runtime_name == field_name).map(|(_, v)| v)?;
					Self::extract(field_value, field_ty, out, list_buffers, path_keepalive)?;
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
					Self::extract(item, elem_ty, &mut elem_svals, list_buffers, path_keepalive)?;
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
	/// Rebuilds a `Value<'static>` directly from a packed `u64` word slice without
	/// intermediate `Vec<JKind>` or `Vec<SVal>` allocations.
	unsafe fn build_from_words(ptr: *const u64, cursor: &mut usize, ty: &OwnedJType) -> Option<Value<'static>> {
		match ty {
			OwnedJType::Float => {
				let word = unsafe { *ptr.add(*cursor) };
				*cursor += 1;
				Some(Value::Float(f32::from_bits(word as u32)))
			},
			OwnedJType::Int => {
				let word = unsafe { *ptr.add(*cursor) };
				*cursor += 1;
				Some(Value::Integer(word as i64))
			},
			OwnedJType::Bool => {
				let word = unsafe { *ptr.add(*cursor) };
				*cursor += 1;
				Some(Value::Bool(word != 0))
			},
			OwnedJType::String => {
				let word = unsafe { *ptr.add(*cursor) };
				*cursor += 1;
				Some(Value::String(lookup_interned_string(word as i64)?.to_string()))
			},
			OwnedJType::CubicPath | OwnedJType::Function => None,
			OwnedJType::Record(field_tys) => {
				let mut fields = Vec::with_capacity(field_tys.len());
				for (name, field_ty) in field_tys {
					fields.push((*name, unsafe { Self::build_from_words(ptr, cursor, field_ty) }?));
				}
				Some(Value::Record(Rc::new(fields)))
			},
			OwnedJType::List(elem_ty) => {
				let ptr_val = unsafe { *ptr.add(*cursor) } as i64;
				let len_val = unsafe { *ptr.add(*cursor + 1) } as i64;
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
				let inner_ptr = ptr_val as *const u64;
				let mut items = Vec::with_capacity(len);
				let mut elem_cursor = 0usize;
				for _ in 0..len {
					items.push(unsafe { Self::build_from_words(inner_ptr, &mut elem_cursor, elem_ty) }?);
				}
				Some(Value::List(Rc::new(items)))
			},
		}
	}

	pub(super) fn build(svals: &[SVal], ty: &OwnedJType, cursor: &mut usize) -> Option<Value<'static>> {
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
			OwnedJType::CubicPath | OwnedJType::Function => None,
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
				let ptr = ptr_val as *const u64;
				let mut items = Vec::with_capacity(len);
				let mut elem_cursor = 0usize;
				for _ in 0..len {
					items.push(unsafe { Self::build_from_words(ptr, &mut elem_cursor, elem_ty) }?);
				}
				Some(Value::List(Rc::new(items)))
			},
		}
	}
}

/// Structural equality of JIT types modulo record field order.
pub(super) fn is_record_superset(from: &JType, to: &JType) -> bool {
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

pub(super) fn types_equal_modulo_order(a: &JType, b: &JType) -> bool {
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

pub(super) fn sort_jtype_records<'t>(ty: &JType<'t>) -> JType<'t> {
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
pub(super) fn permute_to_match<'t>(from: &JType<'t>, vals: Vec<CVal>, to: &JType<'t>) -> GenResult<Vec<CVal>> {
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

pub(super) fn jtype_of_type<'t>(
	registry: &crate::eval::types::TypeRegistry<'t>,
	ty: &Spanned<crate::ast::Type<'t>>,
) -> Option<JType<'t>> {
	let resolved = registry.resolve_type_rc(ty).ok()?;
	fn convert<'t>(ty: &crate::ast::Type<'t>) -> Option<JType<'t>> {
		match &ty.kind {
			TypeKind::Float => Some(JType::Float),
			TypeKind::Integer => Some(JType::Int),
			TypeKind::Bool => Some(JType::Bool),
			TypeKind::String => Some(JType::String),
			TypeKind::CubicPath => Some(JType::CubicPath),
			TypeKind::Record(fields) => {
				let mut out = Vec::with_capacity(fields.len());
				for (name, field_ty) in fields {
					out.push((*name, convert(&field_ty.inner)?));
				}
				Some(JType::Record(out))
			},
			TypeKind::List(elem) => Some(JType::List(Box::new(sort_jtype_records(&convert(&elem.inner)?)))),
			TypeKind::Function { parameter_types, return_type } => {
				let mut params = Vec::with_capacity(parameter_types.len());
				for param in parameter_types {
					params.push(convert(&param.inner)?);
				}
				let ret = convert(&return_type.inner)?;
				Some(JType::Function { params, ret: Box::new(ret) })
			},
			_ => None,
		}
	}
	convert(&resolved)
}

