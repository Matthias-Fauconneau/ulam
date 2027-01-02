use std::rc::Rc;
pub(crate) use crate::eval::{*, call::EvaluatedArg, Result};
use crate::signature::format_signature;

// --- Helpers ---
pub(crate) fn register_builtin<'t>(
	env: &mut Environment<'t>,
	name: &'t str,
	parameters: Vec<Parameter<'t>>,
	return_type: Type<'t>,
	func: impl Fn(&mut Environment<'t>, &[EvaluatedArg<'t>], Span) -> Result<'t> + 't,
) {
	register_builtin_with_aliases(env, name, parameters, &[], return_type, func);
}

fn register_builtin_with_aliases<'t>(
	env: &mut Environment<'t>,
	name: &'t str,
	parameters: Vec<Parameter<'t>>,
	aliases: &'static [(&'static str, &'static str)],
	return_type: Type<'t>,
	func: impl Fn(&mut Environment<'t>, &[EvaluatedArg<'t>], Span) -> Result<'t> + 't,
) {
	env.bind(
		name,
		nospan(Value::Builtin(value::BuiltinFn {
			name,
			parameters: Rc::new(parameters),
			named_aliases: aliases,
			return_type: Rc::new(nospan(return_type)),
			implementation: Rc::new(func),
		})),
	);
}

fn args<'a, 't, const N: usize>(
	args: &'a [EvaluatedArg<'t>],
	call_span: Span,
	signature: &str,
) -> Result<'t, [&'a EvaluatedArg<'t>; N]> {
	Ok(
		<&[_; N]>::try_from(args)
			.map_err(|_| TypeError::ArityMismatch {
				fn_span: None,
				min_expected: N,
				max_expected: N,
				actual: args.len(),
				call_span,
				signature: signature.to_string(),
			})?
			.each_ref(), //does not .map(|arg| arg.value) so that we can use FromArg which autopass the span
	)
}

pub(crate) fn run_builtin<'t, const N: usize>(
	_function_name: &'t str,
	signature: &str,
	env: &mut Environment<'t>, 
	args: &[EvaluatedArg<'t>],
	span: Span,
	f: impl Fn(&mut Environment<'t>, [&EvaluatedArg<'t>; N]) -> Result<'t>,
) -> Result<'t> {
	Ok(f(env, self::args::<N>(args, span, signature)?)?)
}

pub(crate) fn wrap<'t, const N: usize>(
	name: &'t str,
	signature: String,
	f: impl Fn(&mut Environment<'t>, [&EvaluatedArg<'t>; N]) -> Result<'t> + 't,
) -> impl Fn(&mut Environment<'t>, &[EvaluatedArg<'t>], Span) -> Result<'t> {
	move |env, args, call_span| -> Result<'t> { run_builtin::<N>(name, &signature, env, args, call_span, &f) }
}

pub(crate) fn register<'t, const N: usize>(
	env: &mut Environment<'t>,
	name: &'t str,
	parameters: Vec<Parameter<'t>>,
	return_type: Type<'t>,
	f: impl Fn(&mut Environment<'t>, [&EvaluatedArg<'t>; N]) -> Result<'t> + 't,
) {
	let signature = format_signature(Some(name), &parameters, Some(&return_type));
	register_builtin(env, name, parameters, return_type, wrap::<N>(name, signature, f));
}

pub struct Args<'a, 't> {
	function: &'t str,
	parameters: Rc<Vec<Parameter<'t>>>,
	slots: Vec<Option<(&'a Value<'t>, Span)>>,
	pub(crate) call_span: Span,
	signature: String,
	defused: bool,
}

impl<'a, 't> Args<'a, 't> {
	/// Constructs and pre-maps arguments to fixed parameter slots.
	/// Immediately flags duplicate assignments, positional overflows, and unknown keywords.
	pub fn new(
		function: &'t str,
		parameters: Rc<Vec<Parameter<'t>>>,
		arguments: &'a [EvaluatedArg<'t>],
		call_span: Span,
	) -> Result<'t, Self> {
		let signature = format_signature(Some(function), parameters.as_slice(), None);
		Self::new_with_aliases(function, parameters, arguments, call_span, &[], &signature)
	}

	fn new_with_aliases(
		function: &'t str,
		parameters: Rc<Vec<Parameter<'t>>>,
		arguments: &'a [EvaluatedArg<'t>],
		call_span: Span,
		aliases: &'static [(&'static str, &'static str)],
		signature: &str,
	) -> Result<'t, Self> {
		let mut slots: Vec<Option<(&'a Value<'t>, Span)>> = vec![None; parameters.len()];
		let mut positional_idx = 0;

		for argument in arguments {
			if let Some(argument_name) = argument.name {
				// Named argument: resolve slot index by key
				let param_idx = parameters.iter().position(|p| p.name.inner == argument_name.inner)
					.or_else(|| aliases.iter().find(|(alias, _)| *alias == argument_name.inner)
						.and_then(|(_, canonical)| parameters.iter().position(|p| p.name.inner == *canonical)));
				if let Some(idx) = param_idx {
					if let Some((_, prev_span)) = slots[idx] {
						return Err(TypeError::DuplicateArgument {
							parameter_name: parameters[idx].name.inner,
							first_span: prev_span,
							duplicate_span: argument.span,
							signature: signature.to_string(),
						});
					}
					slots[idx] = Some((&argument.value, argument.span));
				} else {
					let mut available = parameters.iter().map(|p| p.name.inner).collect::<Vec<_>>();
					available.extend(aliases.iter().map(|(alias, _)| *alias));
					let similar = super::error::find_similar(argument_name.inner, &available);
					return Err(TypeError::UnexpectedNamedArgument {
						fn_span: None,
						name: argument_name,
						available,
						similar,
						signature: signature.to_string(),
					});
				}
			} else {
				// Positional argument: map directly to next slot index
				if positional_idx >= parameters.len() {
					return Err(TypeError::ArityMismatch {
						fn_span: None,
						min_expected: parameters.len(),
						max_expected: parameters.len(),
						actual: arguments.len(),
						call_span: argument.span,
						signature: signature.to_string(),
					});
				}

				if let Some((_, prev_span)) = slots[positional_idx] {
					return Err(TypeError::DuplicateArgument {
						parameter_name: &parameters[positional_idx].name.inner,
						first_span: prev_span,
						duplicate_span: argument.span,
						signature: signature.to_string(),
					});
				}

				slots[positional_idx] = Some((&argument.value, argument.span));
				positional_idx += 1;
			}
		}
		Ok(Self {
			function,
			parameters,
			slots,
			call_span,
			signature: signature.to_string(),
			defused: false,
		})
	}

	/// Explicitly defuse the drop guard when an early error occurs (e.g. from `?`).
	#[inline]
	pub fn defuse(&mut self) { self.defused = true; }

	/// Extracts an argument from a fixed slot index.
	pub fn nth<T: FromValue<'t>>(&mut self, idx: usize) -> Result<'t, Option<T>> {
		match self.slots[idx].take() {
			Some((val, span)) => Ok(Some(T::from_value(val, span).inspect_err(|_| self.defuse())?)),
			None => Ok(None),
		}
	}

	/// Extracts an argument by parameter name using its fixed index.
	pub fn named<T: FromValue<'t>>(&mut self, key: &'static str) -> Result<'t, Option<T>> {
		let idx = self
			.parameters
			.iter()
			.position(|p| p.name.inner == key)
			.expect("internal error: unknown parameter query");
		self.nth(idx)
	}

	/// Extracts a required argument from its fixed slot. Errors if unoccupied.
	pub fn get<T: FromValue<'t>>(&mut self, key: &'static str) -> Result<'t, T> { self.named::<T>(key).transpose().unwrap() }

	/// Extracts an argument from its fixed slot, falling back to a default if unoccupied.
	pub fn get_or<T: FromValue<'t>>(&mut self, key: &'static str, default: T) -> Result<'t, T> {
		Ok(self.named::<T>(key)?.unwrap_or(default))
	}

	/// Defuses the extractor: verifies that all slots were extracted by the builtin implementation.
	/// Ensures builtins don't leave slots unread.
	pub fn verify_all_consumed(mut self) -> Result<'t, ()> {
		self.defuse();
		for (idx, slot) in self.slots.iter().enumerate() {
			if let Some((_, span)) = slot {
				return Err(TypeError::UnexpectedArgument {
					name: None,
					span: *span,
					available: self.parameters.iter().map(|p| p.name.inner).collect::<Vec<_>>(),
					similar: None,
					expected_count: self.parameters.len(),
					actual_position: Some(idx),
					signature: self.signature.clone(),
				});
			}
		}
		Ok(())
	}
}
impl<'a, 't> Drop for Args<'a, 't> {
	fn drop(&mut self) {
		// Do not panic if already unwinding/panicking, or if defused via error/verification
		if !self.defused && !std::thread::panicking() {
			panic!(
				"Compiler bug: `Args` for builtin `{}` was dropped without checking argument consumption. \
                Ensure `verify_all_consumed()` is invoked or wrap the call in `run_builtin`.",
				self.function
			);
		}
	}
}

pub(crate) fn run_builtin_with_named_args<'a, 't>(
	function_name: &'t str,
	parameters: Rc<Vec<Parameter<'t>>>,
	return_type: Type<'t>,
	env: &mut Environment<'t>,
	args: &'a [EvaluatedArg<'t>],
	call_span: Span,
	body: impl Fn(&mut Environment<'t>, &mut Args<'a, 't>) -> Result<'t>,
) -> Result<'t> {
	run_builtin_with_aliases(function_name, parameters, &[], return_type, env, args, call_span, body)
}

fn run_builtin_with_aliases<'a, 't>(
	function_name: &'t str,
	parameters: Rc<Vec<Parameter<'t>>>,
	aliases: &'static [(&'static str, &'static str)],
	return_type: Type<'t>,
	env: &mut Environment<'t>,
	args: &'a [EvaluatedArg<'t>],
	call_span: Span,
	body: impl Fn(&mut Environment<'t>, &mut Args<'a, 't>) -> Result<'t>,
) -> Result<'t> {
	let signature = format_signature(Some(function_name), parameters.as_slice(), Some(&return_type));
	let mut extractor = Args::new_with_aliases(function_name, parameters, args, call_span, aliases, &signature)?;

	// Execute the user builtin
	let result = body(env, &mut extractor).inspect_err(|_| extractor.defuse())?;

	// Automatically check that every arg was fetched exactly once
	extractor.verify_all_consumed()?;

	Ok(result)
}

pub(crate) fn wrap_with_named_args<'t>(
	name: &'t str,
	parameters: Vec<Parameter<'t>>,
	return_type: Type<'t>,
	f: impl Fn(&mut Environment<'t>, &mut Args<'_, 't>) -> Result<'t>,
) -> impl Fn(&mut Environment<'t>, &[EvaluatedArg<'t>], Span) -> Result<'t> {
	let parameters = Rc::new(parameters);
	move |env, args, call_span| -> Result<'t> { run_builtin_with_named_args(name, parameters.clone(), return_type.clone(), env, args, call_span, &f) }
}

pub(crate) fn register_with_named_args<'t>(
	env: &mut Environment<'t>,
	name: &'static str,
	parameters: Vec<Parameter<'t>>,
	return_type: Type<'t>,
	f: impl Fn(&mut Environment<'t>, &mut Args<'_, 't>) -> Result<'t> +'t,
) {
	register_builtin(
		env,
		name,
		parameters.clone(),
		return_type.clone(),
		wrap_with_named_args(name, parameters, return_type, f),
	);
}

#[allow(unused_doc_comments)]
pub fn register_core_builtins<'t>(ref mut env: &mut Environment<'t>) {
	// --- Functions ---
	// --- Maths ---
	macro_rules! builtin {
		($($id:ident $path:path),*) => {{$(register(env, stringify!($id), vec![Parameter {
			name: nospan("x"),
			ty: nospan(f32::expected_type()),
			default: None,
		}], f32::expected_type(), move |_, [x]:[&EvaluatedArg<'t>;1]| Ok(Value::Float(x.as_float()?.$id()))); )*}};
    }
	builtin! {
		sin f32::sin, cos f32::cos, tan f32::tan,
		asin f32::asin, acos f32::acos,
		sqrt f32::sqrt, abs f32::abs, exp f32::exp, ln f32::ln,
		floor f32::floor, ceil f32::ceil, round f32::round, fract f32::fract
	}
	register(
		env,
		"atan2",
		vec![
			Parameter {
				name: nospan("y"),
				ty: nospan(f32::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("x"),
				ty: nospan(f32::expected_type()),
				default: None,
			},
		],
		f32::expected_type(),
		|_, [y, x]: [&EvaluatedArg<'t>; _]| Ok(Value::Float(y.as_float()?.atan2(x.as_float()?))),
	);
	register(
		env,
		"int",
		vec![Parameter {
			name: nospan("x"),
			ty: nospan(u64::expected_type()),
			default: None,
		}],
		i64::expected_type(),
		|_, [x]: [&EvaluatedArg<'t>; _]| Ok(Value::Integer(x.as_float()? as i64)),
	);
	// --- Collections ---
	register(
		env,
		"range",
		vec![
			Parameter {
				name: nospan("start"),
				ty: nospan(usize::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("stop"),
				ty: nospan(u64::expected_type()),
				default: None,
			},
		],
		Vec::<usize>::expected_type(),
		|_, [start, end]: [&EvaluatedArg<'t>; _]| Ok(Value::List(Rc::new((start.as_int()?..end.as_int()?).map(Value::Integer).collect()))),
	);
	register(
		env,
		"len",
		vec![Parameter {
			name: nospan("list"),
			ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(Type::anonymous(TypeKind::Any)))))),
			default: None,
		}],
		i64::expected_type(),
		|_, [arg]: [&EvaluatedArg<'t>; _]| match &*arg.value {
			Value::List(items) => Ok(Value::Integer(items.len() as i64)),
			other => unreachable!("Expected List for len(), got {:?}", other),
		},
	);
	/// Reduces `list` from left to right starting from `init`, calling `step(acc, item)` for each element.
	register(
		env,
		"fold",
		vec![
			Parameter {
				name: nospan("list"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(Type::anonymous(TypeKind::Any)))))),
				default: None,
			},
			Parameter {
				name: nospan("init"),
				ty: nospan(Type::anonymous(TypeKind::Any)),
				default: None,
			},
			Parameter {
				name: nospan("step"),
				ty: nospan(Type::anonymous(TypeKind::Function {
					parameter_types: vec![
						nospan(Type::anonymous(TypeKind::Any)),
						nospan(Type::anonymous(TypeKind::Any)),
					],
					return_type: Box::new(nospan(Type::anonymous(TypeKind::Any))),
				})),
				default: None,
			},
		],
		Type::anonymous(TypeKind::Any),
		|env, [list_arg, init_arg, step_arg]: [&EvaluatedArg<'t>; _]| {
			let items = match &*list_arg.value {
				Value::List(items) => items.clone(),
				other => unreachable!("Expected List for fold(), got {:?}", other),
			};
			let step = step_arg.value.clone();
			let call_span = step_arg.span;
			let mut acc = (*init_arg.value).clone();
			for item in items.iter() {
				let args = [
					EvaluatedArg {
						name: None,
						value: Spanned::new(acc, call_span),
						span: call_span,
					},
					EvaluatedArg {
						name: None,
						value: Spanned::new(item.clone(), list_arg.span),
						span: list_arg.span,
					},
				];
				acc = env.invoke_callable(step.clone(), &args, call_span)?;
			}
			Ok(acc)
		},
	);
	/// Returns a new list containing only the elements of `list` for which `predicate(item)` returns `true`.
	register(
		env,
		"filter",
		vec![
			Parameter {
				name: nospan("list"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(Type::anonymous(TypeKind::Any)))))),
				default: None,
			},
			Parameter {
				name: nospan("predicate"),
				ty: nospan(Type::anonymous(TypeKind::Function {
					parameter_types: vec![nospan(Type::anonymous(TypeKind::Any))],
					return_type: Box::new(nospan(bool::expected_type())),
				})),
				default: None,
			},
		],
		Type::anonymous(TypeKind::List(Box::new(nospan(Type::anonymous(TypeKind::Any))))),
		|env, [list_arg, predicate_arg]: [&EvaluatedArg<'t>; _]| {
			let items = match &*list_arg.value {
				Value::List(items) => items.clone(),
				other => unreachable!("Expected List for filter(), got {:?}", other),
			};
			let predicate = predicate_arg.value.clone();
			let call_span = predicate_arg.span;
			let mut kept = Vec::with_capacity(items.len());
			for item in items.iter() {
				let args = [EvaluatedArg {
					name: None,
					value: Spanned::new(item.clone(), list_arg.span),
					span: list_arg.span,
				}];
				let keep = match env.invoke_callable(predicate.clone(), &args, call_span)? {
					Value::Bool(b) => b,
					other => unreachable!("Expected bool from filter() predicate, got {:?}", other),
				};
				if keep {
					kept.push(item.clone());
				}
			}
			Ok(Value::List(Rc::new(kept)))
		},
	);
}

#[cfg(test)]
mod tests {
	use crate::{builtins::register_std_builtins, eval::Environment, parser::parser};
	use chumsky::Parser;

	#[test]
	fn filter_builtin_keeps_matching_elements_and_supports_pipe() {
		let src = r#"
			fn main() -> [int] {
				[1, 2, 3, 4, 5, 6] |> filter(fn(x: int) -> bool { x % 2 == 0 })
			}
		"#;
		let program = parser().parse(src).into_result().expect("parse");
		let mut env = Environment::new_root();
		register_std_builtins(&mut env);
		env.load_program(&program).expect("load_program");
		let result = env.invoke_entry("main", program.span, &[]).expect("invoke main");
		assert_eq!(format!("{result:?}"), "List([Integer(2), Integer(4), Integer(6)])");
	}
}


pub(crate) fn register_with_named_aliases<'t>(
	env: &mut Environment<'t>,
	name: &'static str,
	parameters: Vec<Parameter<'t>>,
	aliases: &'static [(&'static str, &'static str)],
	return_type: Type<'t>,
	f: impl Fn(&mut Environment<'t>, &mut Args<'_, 't>) -> Result<'t> + 't,
) {
	let parameters = Rc::new(parameters);
	let implementation_parameters = parameters.clone();
	let implementation_return_type = return_type.clone();
	let implementation = move |env: &mut Environment<'t>, args: &[EvaluatedArg<'t>], call_span: Span| {
		run_builtin_with_aliases(name, implementation_parameters.clone(), aliases, implementation_return_type.clone(), env, args, call_span, &f)
	};
	register_builtin_with_aliases(env, name, (*parameters).clone(), aliases, return_type, implementation);
}
