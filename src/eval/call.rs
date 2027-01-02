use super::{
	Result,
	span::{Span, Spanned},
	Parameter, CallArg, Value, Environment, TypeError, Type, TypeKind, Expr,
	error::find_similar,
};
use crate::signature::format_signature;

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

/// Attempts a direct parameter mapping for the common case where every
/// parameter is supplied exactly once (positional and/or named, no defaults
/// needed). Returns `param_index -> arg_index` on success; `None` falls back
/// to the full `bind_parameters` path, which produces the precise errors for
/// duplicate/missing/unexpected arguments.
fn try_fast_param_mapping<'t>(parameters: &[Parameter<'t>], args: &[EvaluatedArg<'t>]) -> Option<Vec<usize>> {
	if args.len() != parameters.len() || parameters.len() >= 64 {
		return None;
	}
	let mut mapping = vec![usize::MAX; parameters.len()];
	let mut seen_mask: u64 = 0;
	let mut positional_idx = 0usize;
	let mut named_seen = false;
	for (arg_idx, arg) in args.iter().enumerate() {
		let param_idx = match &arg.name {
			Some(name) => {
				named_seen = true;
				parameters.iter().position(|p| p.name.inner == name.inner)?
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
		if param_idx >= parameters.len() || seen_mask & (1u64 << param_idx) != 0 {
			return None;
		}
		seen_mask |= 1u64 << param_idx;
		mapping[param_idx] = arg_idx;
	}
	if mapping.iter().any(|&idx| idx == usize::MAX) {
		return None;
	}
	Some(mapping)
}

impl<'t> Environment<'t> {
	/// Evaluates a slice of AST `CallArg<'t>` nodes in the current lexical environment.
	///
	/// Preserves parameter identifiers (borrowed from source `&'t str`), source byte spans
	/// (copyable `SimpleSpan`), and reports the exact span if an argument expression fails.
	pub fn eval_args(&mut self, args: &[CallArg<'t>]) -> Result<'t, Vec<EvaluatedArg<'t>>> {
		let mut evaluated = Vec::with_capacity(args.len());
		for arg in args {
			evaluated.push(EvaluatedArg {
				name: arg.name.map(|name| Spanned::new(name.inner, arg.expr.span)),
				value: Spanned::new(self.eval_expr(&arg.expr)?, arg.expr.span),
				span: arg.expr.span,
			});
		}
		Ok(evaluated)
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
		signature: &str,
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
								signature: signature.to_string(),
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
							signature: signature.to_string(),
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
		                signature: signature.to_string(),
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
							signature: signature.to_string(),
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
							signature: signature.to_string(),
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
	pub fn assert_value_type(&self, value: &Value<'t>, value_span: Span, expected_ty: &Spanned<Type<'t>>) -> Result<'t, ()> {
		if self.matches_spanned_type(value, expected_ty)? {
			Ok(())
		} else {
			let actual_type = value.type_of();
			let canonical_expected = self.type_registry.borrow().resolve_type(expected_ty)?;
			Err(TypeError::Mismatch {
				expected: Spanned::new(canonical_expected, value_span),
				actual: Spanned::new(actual_type, expected_ty.span),
			})
		}
	}

	/// Type conformance against a (possibly aliased) spanned type, resolving
	/// through the registry cache. Primitive unaliased types match directly
	/// with no allocation or resolution.
	fn matches_spanned_type(&self, value: &Value<'t>, expected_ty: &Spanned<Type<'t>>) -> Result<'t, bool> {
		if expected_ty.inner.alias.is_none()
			&& matches!(
				expected_ty.inner.kind,
				TypeKind::Bool
					| TypeKind::Integer
					| TypeKind::Float
					| TypeKind::String
					| TypeKind::CubicPath
					| TypeKind::Surface
					| TypeKind::Texture
					| TypeKind::Any
			)
		{
			return self.value_matches_type(value, &expected_ty.inner);
		}
		let canonical = self.type_registry.borrow().resolve_type_rc(expected_ty)?;
		self.value_matches_type(value, &canonical)
	}

	/// Structural type equality ignoring source `Span`s and type aliases.
	fn types_structurally_equal(expected: &Type<'t>, actual: &Type<'t>) -> bool {
		match (&expected.kind, &actual.kind) {
			(TypeKind::Any, _) | (_, TypeKind::Any) => true,
			(TypeKind::Bool, TypeKind::Bool)
			| (TypeKind::Integer, TypeKind::Integer)
			| (TypeKind::Float, TypeKind::Float)
			| (TypeKind::String, TypeKind::String)
			| (TypeKind::CubicPath, TypeKind::CubicPath)
			| (TypeKind::Surface, TypeKind::Surface)
			| (TypeKind::Texture, TypeKind::Texture) => true,
			(TypeKind::List(e_elem), TypeKind::List(a_elem)) => {
				Self::types_structurally_equal(&e_elem.inner, &a_elem.inner)
			},
			(TypeKind::Record(e_fields), TypeKind::Record(a_fields)) => {
				e_fields.iter().all(|(name, e_ty)| {
					a_fields
						.iter()
						.find(|(a_name, _)| a_name == name)
						.is_some_and(|(_, a_ty)| Self::types_structurally_equal(&e_ty.inner, &a_ty.inner))
				})
			},
			(
				TypeKind::Function {
					parameter_types: e_params,
					return_type: e_ret,
				},
				TypeKind::Function {
					parameter_types: a_params,
					return_type: a_ret,
				},
			) => {
				e_params.len() == a_params.len()
					&& e_params
						.iter()
						.zip(a_params.iter())
						.all(|(ep, ap)| Self::types_structurally_equal(&ep.inner, &ap.inner))
					&& Self::types_structurally_equal(&e_ret.inner, &a_ret.inner)
			},
			_ => false,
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
			(TypeKind::CubicPath, Value::CubicPath(_)) => Ok(true),
			(TypeKind::Surface, Value::Surface(_)) => Ok(true),
			(TypeKind::Texture, Value::Texture(_)) => Ok(true),
			(TypeKind::Any, _) => Ok(true),

			// List checking (homogeneous validation of elements)
			(TypeKind::List(expected_elem), Value::List(items)) => {
				for item in items.iter() {
					if !self.matches_spanned_type(item, expected_elem)? {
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
							if !self.matches_spanned_type(field_val, expected_field_ty)? {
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

				// Check parameter types (ignoring source spans and type aliases)
				for (expected_parameter, actual_parameter) in expected_parameters.iter().zip(actual_parameters.iter()) {
					let exp_resolved = self.type_registry.borrow().resolve_type(expected_parameter)?;
					let act_resolved = self.type_registry.borrow().resolve_type(&actual_parameter.ty)?;
					if !Self::types_structurally_equal(&exp_resolved, &act_resolved) {
						return Ok(false);
					}
				}

				// Check return type (ignoring source spans and type aliases)
				let exp_ret_resolved = self.type_registry.borrow().resolve_type(expected_return)?;
				let act_ret_resolved = self.type_registry.borrow().resolve_type(actual_return)?;
				if !Self::types_structurally_equal(&exp_ret_resolved, &act_ret_resolved) {
					return Ok(false);
				}

				Ok(true)
			},

			(
				TypeKind::Function {
					parameter_types: expected_parameters,
					return_type: expected_return,
				},
				Value::Builtin(b),
			) => {
				if expected_parameters.len() != b.parameters.len() {
					return Ok(false);
				}
				for (expected_parameter, actual_parameter) in expected_parameters.iter().zip(b.parameters.iter()) {
					let exp_resolved = self.type_registry.borrow().resolve_type(expected_parameter)?;
					let act_resolved = self.type_registry.borrow().resolve_type(&actual_parameter.ty)?;
					if !Self::types_structurally_equal(&exp_resolved, &act_resolved) {
						return Ok(false);
					}
				}
				let exp_ret_resolved = self.type_registry.borrow().resolve_type(expected_return)?;
				let act_ret_resolved = self.type_registry.borrow().resolve_type(&b.return_type)?;
				Ok(Self::types_structurally_equal(&exp_ret_resolved, &act_ret_resolved))
			},

			_ => Ok(false),
		}
	}

	/// Binds a name to a runtime value in the current (innermost) scope frame.
	/// Operates via `&self` through interior mutability.
	#[inline]
	pub fn bind(&self, name: &'t str, value: Spanned<Value<'t>>) { self.current.borrow_mut().bind(name, value); }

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
		let mut evaluated = Vec::with_capacity(call_args.len());
		for arg in call_args {
			let val = self.eval_expr(&arg.inner.expr)?;
			let full_span = match &arg.inner.name {
                Some(name) => (name.span.start..arg.inner.expr.span.end).into(),
                None => arg.inner.expr.span,
            };
			evaluated.push(EvaluatedArg {
				name: arg.inner.name,
				value: Spanned::new(val, arg.inner.expr.span),
				span: full_span
			});
		}
		Ok(evaluated)
	}

	/// Dispatches execution to a callable `Value<'t>` using pre-evaluated arguments.
	pub fn invoke_callable(
		&mut self,
		callee_value: Spanned<Value<'t>>,
		evaluated_args: &[EvaluatedArg<'t>],
		call_span: Span,
	) -> Result<'t, Value<'t>> {
		let trace_on = super::trace::enabled();
		let verbose_on = super::trace::verbose_enabled();
		let tracked_builtin = if verbose_on {
			match &callee_value.inner {
				Value::Builtin(builtin) if super::trace::is_tracked_builtin(builtin.name) => {
					Some(builtin.name)
				},
				_ => None,
			}
		} else {
			None
		};
		let (trace_name, trace_start) = if trace_on {
			let name = match &callee_value.inner {
				Value::Function { name, .. } => Some(name.unwrap_or("<closure>").to_string()),
				Value::Builtin(builtin) => Some(builtin.name.to_string()),
				_ => Some("<other>".to_string()),
			};
			(name, Some(std::time::Instant::now()))
		} else if tracked_builtin.is_some() {
			(None, Some(std::time::Instant::now()))
		} else {
			(None, None)
		};
		let result = self.invoke_callable_inner(callee_value, evaluated_args, call_span);
		if let Some(start) = trace_start {
			let elapsed = start.elapsed();
			if let Some(builtin_name) = tracked_builtin {
				super::trace::log_stage_done(builtin_name, elapsed);
			}
			if trace_on {
				super::trace::InvokeGuard::start(trace_name).finish(elapsed);
			}
		}
		result
	}

	fn invoke_callable_inner(
		&mut self,
		callee_value: Spanned<Value<'t>>,
		evaluated_args: &[EvaluatedArg<'t>],
		call_span: Span,
	) -> Result<'t, Value<'t>> {
		// JIT fast path for eligible pure functions (see eval::jit);
		// falls back to interpretation on any ineligibility.
		if !super::jit::disabled() {
			if let Some(jit_value) = super::jit::try_invoke(&callee_value.inner, evaluated_args) {
				return Ok(jit_value);
			}
		}
		match callee_value.inner {
			Value::Function {
				name: fn_name,
				parameters,
				return_type,
				body,
				captured_env,
				is_asset,
			} => {
				// Fast path: every parameter supplied exactly once — assert and
				// bind directly, skipping slot-vector allocation in bind_parameters.
				if !is_asset {
					if let Some(mapping) = try_fast_param_mapping(&parameters, evaluated_args) {
						for (param_idx, &arg_idx) in mapping.iter().enumerate() {
							let arg = &evaluated_args[arg_idx];
							self.assert_value_type(&arg.value.inner, arg.value.span, &parameters[param_idx].ty)?;
						}
						let mut child_env = captured_env.enter_scope();
						for (param_idx, &arg_idx) in mapping.iter().enumerate() {
							child_env.bind(parameters[param_idx].name.inner, evaluated_args[arg_idx].value.clone());
						}
						let return_val = child_env.eval_expr(&body)?;
						self.assert_value_type(&return_val, body.span, &return_type)?;
						return Ok(return_val);
					}
				}

				let fn_span = parameters
					.first()
					.map(|p| (p.name.span.start..body.span.end).into())
					.unwrap_or_else(|| body.span.clone());

				// 1. Bind EvaluatedArg items into parameter slots
				let signature = format_signature(fn_name, &parameters, Some(&return_type.inner));
				let bound_args = self.bind_parameters(&parameters, evaluated_args, call_span.clone(), Some(fn_span), &signature)?;

				// 2. Strict static check: every bound argument must match mandatory param.ty
				for (bound, param) in bound_args.iter().zip(parameters.iter()) {
					self.assert_value_type(&bound.value.inner, bound.value.span, &param.ty)?;
				}

				// Handle `@asset` interception for Resolve / Export / Compile modes.
				if is_asset {
					let asset_fn_name = fn_name.unwrap_or("asset");
					let key_args: Vec<(&'t str, &Value<'t>)> = bound_args
						.iter()
						.map(|b| (b.param_name, &b.value.inner))
						.collect();
					let key = super::env::compute_asset_key(asset_fn_name, &key_args);
					let mode_action = match &*self.asset_mode.borrow() {
						super::env::AssetMode::Compile => (0u8, std::path::PathBuf::new(), false),
						super::env::AssetMode::Resolve { output_dir } => {
							(1u8, output_dir.join(format!("{key}.glb")), false)
						},
						super::env::AssetMode::Export { output_dir, force, newest_source, exported, .. } => {
							let path = output_dir.join(format!("{key}.glb"));
							let already_done = exported.contains(&key);
							let up_to_date = !*force
								&& path.exists()
								&& match (std::fs::metadata(&path).and_then(|m| m.modified()).ok(), *newest_source) {
									(Some(glb_mtime), Some(src_mtime)) => glb_mtime >= src_mtime,
									_ => false,
								};
							(2u8, path, already_done || up_to_date)
						},
					};
					if mode_action.0 == 1 {
						// Resolve mode: never execute `@asset` body; return lightweight placement handle.
						return Ok(Value::Surface(std::rc::Rc::new(
							crate::surface::Surface::from_asset_placement(key, mode_action.1),
						)));
					}
					if mode_action.0 == 2 && mode_action.2 {
						// Export mode: skip up-to-date or already-exported asset.
						super::trace::asset_skip(&key, "up-to-date");
						let mut mode = self.asset_mode.borrow_mut();
						if let super::env::AssetMode::Export { exported, skipped, .. } = &mut *mode {
							if exported.insert(key.clone()) {
								*skipped += 1;
							}
						}
						return Ok(Value::Surface(std::rc::Rc::new(
							crate::surface::Surface::from_asset_placement(key, mode_action.1),
						)));
					}
					// Compile or Export (needs build): evaluate body and tag skin name with asset key.
					let asset_start = if super::trace::verbose_enabled() {
						super::trace::asset_start(&key);
						Some(std::time::Instant::now())
					} else {
						None
					};
					let mut child_env = captured_env.enter_scope();
					for bound in bound_args {
						child_env.bind(bound.param_name, bound.value);
					}
					let return_val = child_env.eval_expr(&body)?;
					self.assert_value_type(&return_val, body.span, &return_type)?;
					if let Value::Surface(surf) = return_val {
						let named = surf.with_skin_name(&key);
						if let Some(start) = asset_start {
							super::trace::asset_finish(
								&key,
								start.elapsed(),
								Some((named.vertex_count(), named.triangle_count())),
							);
						}
						if mode_action.0 == 2 {
							if let Some(parent) = mode_action.1.parent() {
								let _ = std::fs::create_dir_all(parent);
							}
							#[cfg(feature = "full")]
							if let Err(err) = crate::glb::export_surface_glb(&mode_action.1, &named) {
								eprintln!("error: failed to export asset {}: {}", mode_action.1.display(), err);
							} else {
								println!("Exported {}", mode_action.1.display());
								let mut mode = self.asset_mode.borrow_mut();
								if let super::env::AssetMode::Export { exported, written, .. } = &mut *mode {
									exported.insert(key.clone());
									*written += 1;
								}
							}
							#[cfg(not(feature = "full"))]
							let _ = (&named, &key);
							return Ok(Value::Surface(std::rc::Rc::new(
								crate::surface::Surface::from_asset_placement(key, mode_action.1),
							)));
						}
						return Ok(Value::Surface(std::rc::Rc::new(named)));
					}
					if let Some(start) = asset_start {
						super::trace::asset_finish(&key, start.elapsed(), None);
					}
					return Ok(return_val);
				}

				// 3. Spawn child scope rooted at closure's captured environment
				let mut child_env = captured_env.enter_scope();
				for bound in bound_args {
					child_env.bind(bound.param_name, bound.value);
				}

				// 4. Evaluate closure body in the isolated child frame
				let return_val = child_env.eval_expr(&body)?;

				// 5. Strict static check: return value must match mandatory return_type
				self.assert_value_type(&return_val, body.span, &return_type)?;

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
