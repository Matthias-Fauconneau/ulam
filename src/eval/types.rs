use std::{cell::RefCell, hash::Hasher, rc::Rc};
use super::{
	span::{Span, Spanned},
	ast::{Type, TypeKind},
	env::{FastMap, FastSet, FxHasher},
	error::{Result, TypeError},
};

/// Structural hash of a type (alias + kind tree, ignoring spans), used as the
/// resolved-type cache key. Pointer identity is unsound here: `Spanned<Type>`
/// values cloned into function values are freed and their addresses reused.
fn structural_type_hash(ty: &Type) -> u64 {
	fn hash_type(ty: &Type, hasher: &mut FxHasher) {
		match ty.alias {
			Some(alias) => {
				hasher.write_u8(1);
				hasher.write(alias.as_bytes());
			},
			None => hasher.write_u8(0),
		}
		match &ty.kind {
			TypeKind::Unresolved => hasher.write_u8(1),
			TypeKind::List(elem) => {
				hasher.write_u8(2);
				hash_type(&elem.inner, hasher);
			},
			TypeKind::Record(fields) => {
				hasher.write_u8(3);
				hasher.write_usize(fields.len());
				for (name, field_ty) in fields {
					hasher.write(name.as_bytes());
					hash_type(&field_ty.inner, hasher);
				}
			},
			TypeKind::Function {
				parameter_types,
				return_type,
			} => {
				hasher.write_u8(4);
				hasher.write_usize(parameter_types.len());
				for parameter in parameter_types {
					hash_type(&parameter.inner, hasher);
				}
				hash_type(&return_type.inner, hasher);
			},
			TypeKind::Bool => hasher.write_u8(5),
			TypeKind::Integer => hasher.write_u8(6),
			TypeKind::Float => hasher.write_u8(7),
			TypeKind::String => hasher.write_u8(8),
			TypeKind::CubicPath => hasher.write_u8(9),
			TypeKind::Surface => hasher.write_u8(10),
			TypeKind::Texture => hasher.write_u8(12),
			TypeKind::Any => hasher.write_u8(11),
		}
	}
	let mut hasher = FxHasher::default();
	hash_type(ty, &mut hasher);
	hasher.finish()
}

impl<'t> Type<'t> {
	#[allow(unused)] pub fn detailed_name(&self) -> String {
		match &self.alias {
			Some(name) => format!("`{}` (i.e. `{}`)", name, self.kind),
			None => format!("`{}`", self.kind),
		}
	}
}

/*/// Statically verifies whether `actual` can be assigned to `expected`.
#[allow(unused)] pub fn check_assignable<'t>(expected: &Spanned<Type<'t>>, actual: &Spanned<Type<'t>>) -> Result<'t, ()> {
	let Spanned {
		inner: exp_ty,
		span: exp_span,
	} = expected;
	let Spanned {
		inner: act_ty,
		span: act_span,
	} = actual;

	match (&exp_ty.kind, &act_ty.kind) {
		// Direct structural kind or primitive scalar equality
		(a, b) if a == b => Ok(()),
		(TypeKind::Any, _) => Ok(()),

		// Structural Record Check
		(TypeKind::Record(exp_fields), TypeKind::Record(act_fields)) => {
			// 1. Missing fields: verify all expected fields exist on actual and typecheck
			for (field_name, exp_field) in exp_fields {
				match act_fields.iter().find(|(k, _)| k == field_name).map(|(_, v)| v) {
					Some(act_field) => {
						check_assignable(exp_field, act_field)?;
					},
					None => {
						let available: Vec<&'t str> = act_fields.iter().map(|(k, _)| k).copied().collect();
						let similar = find_similar(field_name, &available);

						return Err(TypeError::MissingField {
							field_name,
							available,
							similar,
							base_span: *act_span,
							field_span: exp_field.span.clone(),
						});
					},
				}
			}

			// 2. Strict width check: reject unexpected extra fields on actual
			for &act_field_name in act_fields.iter().map(|(k, _)| k) {
				if !exp_fields.iter().any(|&(k, _)| k == act_field_name) {
					let available: Vec<&'t str> = exp_fields.iter().map(|(k, _)| k).copied().collect();
					let field_span = act_fields.iter().find(|(k, _)| k == &act_field_name).map(|(_, v)| v).unwrap().span.clone();

					return Err(TypeError::UnexpectedField {
						field_name: act_field_name,
						expected_fields: available,
						field_span,
						base_span: *exp_span,
					});
				}
			}

			Ok(())
		},

		// Function Signature Subtyping
		(
			TypeKind::Function {
				parameter_types: exp_params,
				return_type: exp_ret,
			},
			TypeKind::Function {
				parameter_types: act_params,
				return_type: act_ret,
			},
		) => {
			if exp_params.len() != act_params.len() {
				return Err(TypeError::ArityMismatch {
					min_expected: exp_params.len(),
					max_expected: exp_params.len(),
					actual: act_params.len(),
					call_span: act_span.clone(),
					fn_span: Some(exp_span.clone()),
					signature: crate::signature::format_function_type_signature(exp_params, &exp_ret.inner),
				});
			}

			// Parameters are contravariant: expected <: actual
			for (p_exp, p_act) in exp_params.iter().zip(act_params.iter()) {
				check_assignable(p_act, p_exp)?;
			}

			// Return types are covariant: actual <: expected
			check_assignable(exp_ret, act_ret)?;

			Ok(())
		},

		// Structural and scalar type incompatibility fallback
		_ => Err(TypeError::Mismatch {
			expected: expected.clone(),
			actual: actual.clone(),
		}),
	}
}

#[allow(unused)] pub const BUILTIN_TYPES: &[&str] = &["bool", "int", "float", "CubicPath", "Surface"];*/

#[derive(Clone, Debug, Default)]
pub struct TypeRegistry<'t> {
	/// Maps alias names to canonical types: "Vec3" -> Type::Record(...)
	pub aliases: FastMap<&'t str, Spanned<Type<'t>>>,
	/// Resolved-type cache keyed by structural type hash (verified with full
	/// type equality on hit). Repeated per-call type assertions become cache
	/// hits instead of re-resolving (and re-cloning) the type tree every call.
	pub resolved_cache: RefCell<FastMap<u64, (Type<'t>, Rc<Type<'t>>)>>,
}

impl<'t> TypeRegistry<'t> {
	pub fn new() -> Self { Self::default() }

	/// Registers a new type alias, sorting record fields and checking for collisions.
	pub fn define(&mut self, alias: &'t str, mut ty: Type<'t>, name_span: Span) -> Result<'t, ()> {
		if let Some(Spanned { inner: _, span: prev_span }) = self.aliases.get(alias) {
			return Err(TypeError::DuplicateAlias {
				alias,
				first_span: *prev_span,
				duplicate_span: name_span,
			});
		}

		// Canonicalize record field order
		if let Type {
			kind: TypeKind::Record(ref mut fields),
			..
		} = ty
		{
			fields.sort_unstable_by_key(|&(k, _)| k);
		}

		self.aliases.insert(alias, Spanned::new(ty, name_span));
		Ok(())
	}

	fn is_primitive_kind(kind: &TypeKind<'t>) -> bool {
		matches!(
			kind,
			TypeKind::Bool
				| TypeKind::Integer
				| TypeKind::Float
				| TypeKind::String
				| TypeKind::CubicPath
				| TypeKind::Surface
				| TypeKind::Texture
				| TypeKind::Any
		)
	}

	/// Resolves a type to its canonical form, expanding aliases and checking for cycles.
	pub fn resolve_type(&self, ty: &Spanned<Type<'t>>) -> Result<'t, Type<'t>> {
		Ok((*self.resolve_type_rc(ty)?).clone())
	}

	/// Cached resolution returning a shared `Rc<Type>` (hot path for per-call
	/// type assertions; results are immutable so sharing is sound).
	pub fn resolve_type_rc(&self, ty: &Spanned<Type<'t>>) -> Result<'t, Rc<Type<'t>>> {
		if Self::is_primitive_kind(&ty.inner.kind) {
			return Ok(Rc::new(ty.inner.clone()));
		}
		let key = structural_type_hash(&ty.inner);
		if let Some((cached_ty, cached)) = self.resolved_cache.borrow().get(&key) {
			if *cached_ty == ty.inner {
				return Ok(cached.clone());
			}
		}
		let mut seen = Vec::new();
		let mut seen_set = FastSet::default();
		let resolved = self.resolve_type_inner(ty, &mut seen, &mut seen_set)?;
		let mut cache = self.resolved_cache.borrow_mut();
		if cache.len() >= 65_536 {
			cache.clear();
		}
		cache.insert(key, (ty.inner.clone(), resolved.clone()));
		Ok(resolved)
	}

	fn resolve_type_inner(
		&self,
		ty: &Spanned<Type<'t>>,
		seen: &mut Vec<&'t str>,
		seen_set: &mut FastSet<&'t str>,
	) -> Result<'t, Rc<Type<'t>>> {
		if Self::is_primitive_kind(&ty.inner.kind) {
			return Ok(Rc::new(ty.inner.clone()));
		}
		let resolved = match &ty.inner.kind {
			TypeKind::Unresolved => {
				let alias = ty.inner.alias.unwrap();
				if seen_set.contains(alias) {
					let mut cycle = seen.clone();
					cycle.push(alias);
					return Err(TypeError::CyclicAlias {
						cycle_path: cycle,
						span: ty.span.clone(),
						alias,
					});
				}

				let target = self
					.aliases
					.get(alias)
					.ok_or_else(|| {
						//let available: Vec<&'t str> = self.aliases.keys().copied().collect();
						//let similar = find_similar(alias, &available);
						TypeError::UnresolvedAlias {
							alias,
							span: ty.span.clone(),
							//similar,
						}
					})?
					.clone();

				seen.push(alias);
				seen_set.insert(alias);

				let target_resolved = self.resolve_type_inner(&target, seen, seen_set)?;

				seen.pop();
				seen_set.remove(alias);

				// Preserve top-level alias name on the resolved type
				if target_resolved.alias.is_none() {
					Rc::new(Type {
						alias: Some(alias),
						kind: target_resolved.kind.clone(),
					})
				} else {
					target_resolved
				}
			},

			TypeKind::List(elem) => {
				let resolved_elem = self.resolve_type_inner(elem, seen, seen_set)?;
				Rc::new(Type {
					alias: ty.inner.alias,
					kind: TypeKind::List(Box::new(Spanned::new((*resolved_elem).clone(), elem.span.clone()))),
				})
			},

			TypeKind::Record(fields) => {
				let mut resolved_fields = vec![];
				for (name, field_ty) in fields {
					let resolved = self.resolve_type_inner(field_ty, seen, seen_set)?;
					resolved_fields.push((*name, Spanned::new((*resolved).clone(), field_ty.span.clone())));
				}
				Rc::new(Type {
					alias: ty.inner.alias,
					kind: TypeKind::Record(resolved_fields),
				})
			},

			TypeKind::Function {
				parameter_types,
				return_type,
			} => {
				let mut resolved_params = Vec::with_capacity(parameter_types.len());
				for parameter in parameter_types {
					let resolved = self.resolve_type_inner(parameter, seen, seen_set)?;
					resolved_params.push(Spanned::new((*resolved).clone(), parameter.span.clone()));
				}
				let resolved_ret = self.resolve_type_inner(return_type, seen, seen_set)?;
				Rc::new(Type {
					alias: ty.inner.alias,
					kind: TypeKind::Function {
						parameter_types: resolved_params,
						return_type: Box::new(Spanned::new((*resolved_ret).clone(), return_type.span.clone())),
					},
				})
			},

			// Primitive scalar/geometry kinds (Float, Int, Bool, String, Mesh, etc.)
			_ => Rc::new(ty.inner.clone()),
		};
		Ok(resolved)
	}

	/*#[allow(unused)] pub fn all_known_type_names(&self) -> Vec<&'t str> {
		let mut names: Vec<&'t str> = BUILTIN_TYPES.to_vec();
		names.extend(self.aliases.keys());
		names.sort_unstable();
		names
	}*/
}
