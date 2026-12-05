use super::{
	Result,
	span::{Span, Spanned},
	Parameter, CallArg, Value, Environment, TypeError, Type, TypeKind, Expr,
	error::find_similar,
};

#[derive(Debug, Clone)]
pub struct EvaluatedArg<'t> {
	pub name: Option<Spanned<&'t str>>,
	pub value: Spanned<Value<'t>>,
	pub span: Span,
}
impl<'t> EvaluatedArg<'t> {
	pub fn as_int(&self) -> Result<'t, i64> { self.value.as_int(self.span) }
	pub fn as_uint(&self) -> Result<'t, u64> { self.value.as_uint(self.span) }
	pub fn as_float(&self) -> Result<'t, f32> { self.value.as_float(self.span) }
}

impl<'t> Environment<'t> {
	/// Evaluates a slice of AST `CallArg<'t>` nodes in the current lexical environment.
	///
	/// Preserves parameter identifiers (borrowed from source `&'t str`), source byte spans
	/// (copyable `SimpleSpan`), and reports the exact span if an argument expression fails.
	pub fn eval_args(&mut self, args: &[CallArg<'t>]) -> Result<'t, Vec<EvaluatedArg<'t>>> {
		Ok(args
			.iter()
			.map(|arg| {
				Ok(EvaluatedArg {
					name: arg.name.map(|name| Spanned::new(name.inner, arg.expr.span)),
					value: Spanned::new(self.eval_expr(&arg.expr)?, arg.expr.span),
					span: arg.expr.span,
				})
			})
			.collect::<Result<Vec<_>>>()?)
	}
}

/// Resolved parameter binding ready for type assertion and scope insertion.
#[derive(Clone, Debug)]
pub struct BoundArg<'t> {
	pub param_name: &'t str,
	#[allow(unused)] pub param_span: Span,
	pub value: Spanned<Value<'t>>,
	#[allow(unused)] pub is_default: bool,
}

impl<'t> Environment<'t> {
	/// Matches evaluated arguments against function parameters.
	///
	/// Rules enforced:
	/// - Positional arguments must appear before any named arguments.
	/// - Named arguments map to their matching parameter declaration.
	/// - Unexpected named arguments trigger Damerau-Levenshtein suggestions.
	/// - Duplicate arguments produce dual-span diagnostics (`first_span` and `duplicate_span`).
	/// - Unfilled parameters evaluate their default expression fallback in `self`.
	/// - Missing parameters without defaults report `MissingArgument`.
	pub fn bind_parameters(
		&mut self,
		parameters: &[Parameter<'t>],
		args: &[EvaluatedArg<'t>],
		call_span: Span,
		fn_span: Option<Span>,
	) -> Result<'t, Vec<BoundArg<'t>>> {
		// Track populated slots: None indicates an unfilled parameter
		let mut bound: Vec<Option<BoundArg<'t>>> = vec![None; parameters.len()];
		let mut named_mode: Option<(Span, &'t str)> = None;

		for arg in args {
			if let Some(ref name) = arg.name {
				named_mode = Some((arg.span.clone(), name.inner));

				// Match against formal parameter declarations
				let param_idx = parameters.iter().position(|p| p.name.inner == name.inner);

				match param_idx {
					Some(idx) => {
						// Check if slot was already filled (either by positional or earlier named arg)
						if let Some(ref existing) = bound[idx] {
							return Err(TypeError::DuplicateArgument {
								parameter_name: name.inner,
								first_span: existing.value.span,
								duplicate_span: arg.span,
							});
						}

						bound[idx] = Some(BoundArg {
							param_name: parameters[idx].name.inner,
							param_span: parameters[idx].name.span.clone(),
							value: arg.value.clone(),
							is_default: false,
						});
					},
					None => {
						// Typo recovery over valid parameter names
						let available: Vec<&'t str> = parameters.iter().map(|p| p.name.inner).collect();
						let similar = find_similar(name.inner, &available);

						return Err(TypeError::UnexpectedArgument {
							name: Some(name.inner),
							span: name.span.clone(),
							expected_count: available.len(),
							available,
							similar,
							actual_position: None,
						});
					},
				}
			} else {
				// Positional argument encountered after a named argument
				if let Some((named_span, named_name)) = named_mode {
		            return Err(TypeError::PositionalAfterNamedArgument {
		                positional_span: arg.span.clone(),
		                named_span,
		                named_name,
		            });
		        }
										
				// Locate the next vacant parameter slot
				let next_free = bound.iter().position(|slot| slot.is_none());
				match next_free {
					Some(idx) if idx < parameters.len() => {
						bound[idx] = Some(BoundArg {
							param_name: parameters[idx].name.inner,
							param_span: parameters[idx].name.span.clone(),
							value: arg.value.clone(),
							is_default: false,
						});
					},
					_ => {
						// More positional arguments provided than parameters available
						return Err(TypeError::UnexpectedArgument {
							name: None,
							span: arg.span.clone(),
							expected_count: parameters.len(),
							available: parameters.iter().map(|p| p.name.inner).collect(),
							similar: None,
							actual_position: None,
						});
					},
				}
			}
		}

		// Resolve unfilled parameter slots: evaluate defaults or report missing
		let mut final_args = Vec::with_capacity(parameters.len());
		for (idx, slot) in bound.into_iter().enumerate() {
			match slot {
				Some(b) => final_args.push(b),
				None => {
					let param = &parameters[idx];
					if let Some(ref default_expr) = param.default {
						let def_val = self.eval_expr(default_expr)?;
						final_args.push(BoundArg {
							param_name: param.name.inner,
							param_span: param.name.span.clone(),
							value: Spanned::new(def_val, default_expr.span.clone()),
							is_default: true,
						});
					} else {
						// In a strict static type system, param.ty is mandatory Spanned<Type<'t>>
						let expected_type = self.type_registry.borrow().resolve_type(&param.ty)?;

						return Err(TypeError::MissingArgument {
							name: param.name.inner,
							expected_type,
							param_span: param.name.span.clone(),
							call_span: call_span.clone(),
							fn_span,
						});
					}
				},
			}
		}

		Ok(final_args)
	}
}

impl<'t> Environment<'t> {
	/// Validates that a runtime value conforms to an expected type specification.
	///
	/// Resolves aliases, verifies structural subtyping for records and lists,
	/// and reports precise mismatched spans if validation fails.
	pub fn assert_value_type(&self, value: &Spanned<Value<'t>>, expected_ty: &Spanned<Type<'t>>) -> Result<'t, ()> {
		let canonical_expected = self.type_registry.borrow().resolve_type(expected_ty)?;

		if self.value_matches_type(&value.inner, &canonical_expected)? {
			Ok(())
		} else {
			let actual_type = value.inner.type_of();
			Err(TypeError::Mismatch {
				expected: Spanned::new(canonical_expected, value.span),
				actual: Spanned::new(actual_type, expected_ty.span),
			})
		}
	}

	/// Structural type conformance check.
	fn value_matches_type(&self, value: &Value<'t>, expected: &Type<'t>) -> Result<'t, bool> {
		match (&expected.kind, value) {
			// Primitives
			(TypeKind::Float, Value::Float(_)) => Ok(true),
			(TypeKind::Integer, Value::Integer(_)) => Ok(true),
			(TypeKind::Bool, Value::Bool(_)) => Ok(true),
			(TypeKind::String, Value::String(_)) => Ok(true),
			(TypeKind::Spline, Value::Spline(_)) => Ok(true),
			(TypeKind::Surface, Value::Surface(_)) => Ok(true),
			(TypeKind::Any, _) => Ok(true),

			// List checking (homogeneous validation of elements)
			(TypeKind::List(expected_elem), Value::List(items)) => {
				let canonical_elem = self.type_registry.borrow().resolve_type(expected_elem)?;
				for item in items {
					if !self.value_matches_type(item, &canonical_elem)? {
						return Ok(false);
					}
				}
				Ok(true)
			},

			// Structural Record checking (width & depth subtyping)
			(TypeKind::Record(expected_fields), Value::Record(actual_fields)) => {
				for (field_name, expected_field_ty) in expected_fields {
					match actual_fields.iter().find(move |(k, _)| k == field_name).map(|(_, v)| v) {
						Some(field_val) => {
							let canonical_field_ty = self.type_registry.borrow().resolve_type(expected_field_ty)?;
							if !self.value_matches_type(field_val, &canonical_field_ty)? {
								return Ok(false);
							}
						},
						// Missing required field
						None => return Ok(false),
					}
				}
				Ok(true)
			},

			// Function signatures
			(
				TypeKind::Function {
					parameter_types: expected_parameters,
					return_type: expected_return,
				},
				Value::Function {
					parameters: actual_parameters,
					return_type: actual_return,
					..
				},
			) => {
				if expected_parameters.len() != actual_parameters.len() {
					return Ok(false);
				}

				// Check parameter types
				for (expected_parameter, actual_parameter) in expected_parameters.iter().zip(actual_parameters.iter()) {
					let exp_resolved = self.type_registry.borrow().resolve_type(expected_parameter)?;
					let act_resolved = self.type_registry.borrow().resolve_type(&actual_parameter.ty)?;
					if exp_resolved != act_resolved {
						return Ok(false);
					}
				}

				// Check return type
				let exp_ret_resolved = self.type_registry.borrow().resolve_type(expected_return)?;
				let act_ret_resolved = self.type_registry.borrow().resolve_type(actual_return)?;
				if exp_ret_resolved != act_ret_resolved {
					return Ok(false);
				}

				Ok(true)
			},

			_ => Ok(false),
		}
	}

	/// Binds a name to a runtime value in the current (innermost) scope frame.
	/// Operates via `&self` through interior mutability.
	#[inline]
	pub fn bind(&self, name: &'t str, value: Spanned<Value<'t>>) { self.current.borrow_mut().bindings.insert(name, value); }

	/// Evaluates and invokes a call expression (`callee(args...)`).
	///
	/// - Evaluates `callee` into a runtime `Value<'t>`.
	/// - Eagerly evaluates all argument expressions via `eval_call_args`.
	/// - Dispatches to `invoke_callable` for slot binding, type checks, and execution.
	#[allow(unused)] pub fn invoke_call(&mut self, callee: &Spanned<Expr<'t>>, args: &[Spanned<CallArg<'t>>], call_span: Span) -> Result<'t, Value<'t>> {
		// 1. Evaluate callee expression in caller scope
		let callee_val = self.eval_expr(callee)?;
		let spanned_callee = Spanned::new(callee_val, callee.span.clone());

		// 2. Evaluate arguments eagerly left-to-right
		let evaluated_args = self.eval_call_args(args)?;

		// 3. Delegate to callable dispatcher
		self.invoke_callable(spanned_callee, &evaluated_args, call_span)
	}

	/// Evaluates call arguments in caller scope while preserving
	/// keyword name labels and value spans.
	#[allow(unused)] pub fn eval_call_args(&mut self, call_args: &[Spanned<CallArg<'t>>]) -> Result<'t, Vec<EvaluatedArg<'t>>> {
		call_args.into_iter().map(|arg| {
			let val = self.eval_expr(&arg.inner.expr)?;
			let full_span = match &arg.inner.name {
                Some(name) => (name.span.start..arg.inner.expr.span.end).into(),
                None => arg.inner.expr.span,
            };
			Ok(EvaluatedArg {
				name: arg.inner.name,
				value: Spanned::new(val, arg.inner.expr.span),
				span: full_span
			})
		}).collect()
	}

	/// Dispatches execution to a callable `Value<'t>` using pre-evaluated arguments.
	pub fn invoke_callable(
		&mut self,
		callee_value: Spanned<Value<'t>>,
		evaluated_args: &[EvaluatedArg<'t>],
		call_span: Span,
	) -> Result<'t, Value<'t>> {
		match callee_value.inner {
			Value::Function {
				name: _,
				parameters,
				return_type,
				body,
				captured_env,
			} => {
				let fn_span = parameters
					.first()
					.map(|p| (p.name.span.start..body.span.end).into())
					.unwrap_or_else(|| body.span.clone());

				// 1. Bind EvaluatedArg items into parameter slots
				let bound_args = self.bind_parameters(&parameters, evaluated_args, call_span.clone(), Some(fn_span))?;

				// 2. Strict static check: every bound argument must match mandatory param.ty
				for (bound, param) in bound_args.iter().zip(parameters.iter()) {
					self.assert_value_type(&bound.value, &param.ty)?;
				}

				// 3. Spawn child scope rooted at closure's captured environment
				let mut child_env = captured_env.enter_scope();
				for bound in bound_args {
					child_env.bind(bound.param_name, bound.value);
				}

				// 4. Evaluate closure body in the isolated child frame
				let return_val = child_env.eval_expr(&body)?;

				// 5. Strict static check: return value must match mandatory return_type
				let actual_spanned = Spanned::new(return_val.clone(), body.span.clone());
				self.assert_value_type(&actual_spanned, &return_type)?;

				Ok(return_val)
			},

			Value::Builtin(builtin) => {
				(builtin.implementation)(self, &evaluated_args, call_span)
			},

			other => Err(TypeError::NotCallable {
				actual_type: Spanned::new(other.type_of(), callee_value.span),
				call_span,
			}),
		}
	}
}
