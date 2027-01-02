use super::{
	Result,
	ast::{*, span::Span},
	nospan, EvaluatedArg, Rc, Environment, CubicPath, Surface, TypeError, FromValue,
};

#[derive(Clone)]
pub struct BuiltinFn<'t> {
	pub name: &'t str,
	/// Formal parameter declarations with mandatory `ty: Spanned<Type<'t>>`
	/// and optional default expressions for keyword/positional resolution.
	/// Shared via `Rc` so cloning the callable (performed on every lookup)
	/// does not deep-clone parameter/type trees.
	pub parameters: Rc<Vec<Parameter<'t>>>,
	/// Accepted named-argument aliases as (alias, canonical parameter) pairs.
	pub named_aliases: &'static [(&'static str, &'static str)],
	/// Expected return type for caller-side type enforcement.
	pub return_type: Rc<Spanned<Type<'t>>>,
	/// Native Rust execution pointer.
	pub implementation: Rc<dyn Fn(&mut Environment<'t>, &[EvaluatedArg<'t>], Span) -> Result<'t> + 't>,
}

impl<'t> std::fmt::Debug for BuiltinFn<'t> {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		f.debug_struct("BuiltinFn")
			.field("name", &self.name)
			.field("params", &self.parameters)
			.field("named_aliases", &self.named_aliases)
			.field("return_type", &self.return_type)
			.finish()
	}
}

impl<'t> BuiltinFn<'t> {
	#[allow(unused)] pub fn signature(&self) -> Type<'t> {
		let param_types = self.parameters.iter().map(|p| p.ty.clone()).collect();
		Type {
			alias: None,
			kind: TypeKind::Function {
				parameter_types: param_types,
				return_type: Box::new((*self.return_type).clone()),
			},
		}
	}
}

#[derive(Debug, Clone)]
pub enum Value<'t> {
	// --- Collections ---
	// Shared via `Rc`: values are immutable once constructed, and variable
	// lookup clones the bound value on every reference — deep-cloning the
	// backing vec per reference dominated compile time.
	List(Rc<Vec<Value<'t>>>),
	Record(Rc<Vec<(&'t str, Value<'t>)>>),

	// --- First-Class Callables ---
	Function {
		name: Option<&'t str>,
		parameters: Rc<Vec<Parameter<'t>>>,
		return_type: Rc<Spanned<Type<'t>>>,
		body: Rc<Spanned<Expr<'t>>>,
		captured_env: Environment<'t>,
		is_asset: bool,
	},
	Builtin(BuiltinFn<'t>),

	// --- Scalar Primitives ---
	Bool(bool),
	Integer(i64),
	Float(f32),
	String(String),

	// --- Geometric Kernel Handles ---
	CubicPath(Rc<CubicPath>),
	Surface(Rc<Surface /*Mesh*/>),
	Texture(Rc<crate::surface::TextureData>),
	//Volume(Rc<Volume/*Mesh*/>),
}

impl<'t> Value<'t> {
	pub fn type_name(&self) -> &'static str {
		match self {
			Self::Integer(_) => "int",
			Self::Float(_) => "float",
			Self::Bool(_) => "bool",
			Self::String(_) => "string",
			Self::List(_) => "list",
			Self::Record(_) => "Record",
			Self::Function { .. } => "fn",
			Self::Builtin { .. } => "builtin",
			Self::CubicPath(_) => "CubicPath",
			Self::Surface(_) => "Surface",
			Self::Texture(_) => "Texture",
		}
	}

	/// Checks whether this runtime value structurally conforms to `expected`.
	///
	/// - Primitive scalars match on variant tag.
	/// - Records check width and recursively check field conformance.
	/// - Lists check that all internal elements conform to the element schema.
	/// - Functions/closures conform if their signatures match or if untyped closures are permitted.
	/*#[allow(unused)] pub fn matches_type(&self, expected: &Type<'t>) -> bool {
		match (&self, &expected.kind) {
			// Scalar primitives
			(Value::Float(_), TypeKind::Float) => true,
			(Value::Integer(_), TypeKind::Integer) => true,
			(Value::Bool(_), TypeKind::Bool) => true,
			(Value::String(_), TypeKind::String) => true,

			// CAD Kernel primitives
			(Value::CubicPath(_), TypeKind::CubicPath) => true,
			(Value::Surface(_), TypeKind::Surface) => true,
			(Value::Texture(_), TypeKind::Texture) => true,

			// Homogeneous collections
			(Value::List(items), TypeKind::List(elem_ty)) => items.iter().all(|item| item.matches_type(&elem_ty.inner)),

			// Structural Record Conformance
			(Value::Record(val_fields), TypeKind::Record(type_fields)) => {
				// Strict width check: record must not have missing or unexpected fields
				if val_fields.len() != type_fields.len() {
					return false;
				}

				// Check that every declared field exists in value and conforms recursively
				for (field_name, field_type) in type_fields {
					match val_fields.iter().find(move |(k, _)| k == field_name).map(|(_, v)| v) {
						Some(val) => {
							if !val.matches_type(&field_type.inner) {
								return false;
							}
						},
						None => return false,
					}
				}

				true
			},

			// Closures & Functions
			(
				Value::Function {
					parameters: act_params,
					return_type: act_ret,
					..
				},
				TypeKind::Function {
					parameter_types: exp_params,
					return_type: exp_ret,
				},
			) => {
				if act_params.len() != exp_params.len() {
					return false;
				}

				// Contravariant parameters: expected <: actual
				for (exp_p, act_p) in exp_params.iter().zip(act_params.iter()) {
					if check_assignable(&act_p.ty, exp_p).is_err() {
						return false;
					}
				}

				// Covariant return: actual <: expected
				check_assignable(exp_ret, act_ret).is_ok()
			},

			// Builtin function handles
			(
				Value::Builtin(b),
				TypeKind::Function {
					parameter_types: exp_params,
					return_type: exp_ret,
				},
			) => {
				if b.parameters.len() != exp_params.len() {
					return false;
				}

				for (exp_p, act_p) in exp_params.iter().zip(b.parameters.iter()) {
					if check_assignable(&act_p.ty, exp_p).is_err() {
						return false;
					}
				}

				check_assignable(exp_ret, &b.return_type).is_ok()
			},

			_ => false,
		}
	}*/

	/// Silently promotes integers to floats, returning an f64.
	pub fn as_float(&self, span: Span) -> Result<'t, f32> {
		match self {
			Self::Float(f) => Ok(*f),
			Self::Integer(i) => Ok(*i as f32),
			other => Err(TypeError::Mismatch {
				expected: nospan(f32::expected_type()),
				actual: Spanned::new(other.type_of(), span),
			}),
		}
	}

	pub fn as_int(&self, span: Span) -> Result<'t, i64> {
		match self {
			Value::Integer(i) => Ok(*i),
			Value::Float(f) => Ok(*f as i64),
			other => Err(TypeError::Mismatch {
				expected: nospan(i64::expected_type()),
				actual: Spanned::new(other.type_of(), span),
			}),
		}
	}

	pub fn as_uint(&self, span: Span) -> Result<'t, u64> { Ok(self.as_int(span)? as u64) }

	pub fn as_bool(&self, span: Span) -> Result<'t, bool> {
		match self {
			Value::Bool(b) => Ok(*b),
			other => Err(TypeError::Mismatch {
				expected: nospan(bool::expected_type()),
				actual: Spanned::new(other.type_of(), span),
			}),
		}
	}

	pub fn as_string(&self, span: Span) -> Result<'t, String> {
		match self {
			Value::String(s) => Ok(s.clone()),
			other => Err(TypeError::Mismatch {
				expected: nospan(String::expected_type()),
				actual: Spanned::new(other.type_of(), span),
			}),
		}
	}
}

impl<'t> Value<'t> {
	/// Deep equality comparison supporting cross-numeric promotion.
	pub fn is_equal(&self, other: &Value<'t>) -> bool {
		match (self, other) {
			// Exact primitive matches
			(Value::Integer(a), Value::Integer(b)) => a == b,
			(Value::Float(a), Value::Float(b)) => a == b,
			(Value::Bool(a), Value::Bool(b)) => a == b,
			(Value::String(a), Value::String(b)) => a == b,

			// Cross-numeric promotion: int vs float
			(Value::Integer(a), Value::Float(b)) => (*a as f32) == *b,
			(Value::Float(a), Value::Integer(b)) => *a == (*b as f32),

			// Recursive list equality
			(Value::List(a), Value::List(b)) => a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.is_equal(y)),

			// Record equality
			(Value::Record(a), Value::Record(b)) => {
				if a.len() != b.len() {
					return false;
				}
				a.iter().zip(b.iter()).all(|((k1, v1), (k2, v2))| k1 == k2 && v1.is_equal(v2))
			},

			// Callables: functions and builtins are not value-comparable unless same instance
			(Value::Function { name: n1, body: b1, .. }, Value::Function { name: n2, body: b2, .. }) => {
				n1 == n2 && std::rc::Rc::ptr_eq(b1, b2)
			}, /*std::rc::Rc::ptr_eq(b1, b2)*/

			(Value::Builtin(BuiltinFn { name: n1, .. }), Value::Builtin(BuiltinFn { name: n2, .. })) => n1 == n2,

			// Incompatible types are never equal
			_ => false,
		}
	}
}

impl<'t> Value<'t> {
	/// Reconstructs the structural `Type<'t>` corresponding to this runtime value.
	///
	/// Primitive types carry `alias: None`. Records recursively map their fields
	/// into `Spanned<Type<'t>>` using dummy/inherited spans so structural checks
	/// can traverse them uniformly.
	pub fn type_of(&self) -> Type<'t> {
		match self {
			Value::Float(_) => Type {
				alias: None,
				kind: TypeKind::Float,
			},
			Value::Integer(_) => Type {
				alias: None,
				kind: TypeKind::Integer,
			},
			Value::Bool(_) => Type {
				alias: None,
				kind: TypeKind::Bool,
			},
			Value::String(_) => Type {
				alias: None,
				kind: TypeKind::String,
			},
			Value::List(items) => Type {
				alias: None,
				kind: TypeKind::List(Box::new(Spanned {
					inner: items.first().map(Value::type_of).unwrap_or(Type {
						alias: None,
						kind: TypeKind::Any,
					}),
					span: Span::default(),
				})),
			},
			Value::Record(fields) => {
				let mut type_fields = vec![];
				for (name, value) in fields.iter() {
					type_fields.push((*name, Spanned {
						inner: value.type_of(),
						span: (0..0).into(),
					}));
				}
				Type {
					alias: None,
					kind: TypeKind::Record(type_fields),
				}
			},
			Value::Function {
				parameters, return_type, ..
			} => Type {
				alias: None,
				kind: TypeKind::Function {
					parameter_types: parameters.iter().map(|p| p.ty.clone()).collect(),
					return_type: Box::new((**return_type).clone()),
				},
			},
			Value::Builtin(builtin) => Type {
				alias: Some(builtin.name),
				kind: TypeKind::Function {
					parameter_types: builtin.parameters.iter().map(|p| p.ty.clone()).collect(),
					return_type: Box::new((*builtin.return_type).clone()),
				},
			},
			Value::CubicPath(_) => Type {
				alias: Some("CubicPath"),
				kind: TypeKind::CubicPath,
			},
			Value::Surface(_) => Type {
				alias: Some("Surface"),
				kind: TypeKind::Surface,
			},
			Value::Texture(_) => Type {
				alias: Some("Texture"),
				kind: TypeKind::Texture,
			},
		}
	}
}
