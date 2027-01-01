pub mod error;
pub mod trace;
#[cfg(feature = "full")]
pub mod jit;
#[cfg(not(feature = "full"))]
pub mod jit {
	pub struct CompiledClosure;
	impl CompiledClosure {
		pub fn input_slots(&self) -> usize { unreachable!() }
		pub fn float_output_slots(&self) -> Option<usize> { unreachable!() }
		pub fn param_float_slot(&self, _: &str) -> Option<usize> { unreachable!() }
		pub fn record_float_field_slot(&self, _: usize, _: &str) -> Option<usize> { unreachable!() }
		pub fn ret_record_float_slot(&self, _: &str, _: Option<&str>) -> Option<usize> { unreachable!() }
		pub fn ret_record_int_slot(&self, _: &str, _: Option<&str>) -> Option<usize> { unreachable!() }
		pub fn call_raw(&self, _: &mut [u64]) { unreachable!() }
		pub fn call_f32(&self, _: &[f32]) -> f32 { unreachable!() }
		pub fn call_buf(&self, _: &[f32], _: &mut [f32]) { unreachable!() }
	}
	pub fn compile_closure_checked<'t>(_: &super::Value<'t>) -> Result<CompiledClosure, String> {
		Err("JIT disabled (built without `full` feature)".to_string())
	}
	pub fn compile_closures_checked<'t>(_: &[&super::Value<'t>]) -> Result<Vec<CompiledClosure>, String> {
		Err("JIT disabled (built without `full` feature)".to_string())
	}
	pub fn compile_closure<'t>(_: &super::Value<'t>) -> Option<CompiledClosure> { None }
	pub fn disabled() -> bool { true }
	pub fn try_invoke<'t>(_: &super::Value<'t>, _: &[super::EvaluatedArg<'t>]) -> Option<super::Value<'t>> { None }
}
#[cfg(feature = "full")]
pub mod interval;
pub mod call;
pub mod args;
pub mod value;
pub mod env;
pub mod builtins;
pub mod types;
use std::rc::Rc;
use crate::ast::{self, *};
pub(crate) use ast::span::{Span, nospan};
pub use value::Value;
pub use error::{Result, TypeError};
pub use env::Environment;
pub use args::{FromValue, extract};
pub use call::EvaluatedArg;
pub(crate) use super::{CubicPath, Surface}; // for Value (fixme: dynamic register of pluggable opaque types)

impl<'t> Environment<'t> {
	pub fn eval_expr(&mut self, Spanned { inner, span }: &Spanned<Expr<'t>>) -> Result<'t> {
		trace::record_expr(match inner {
			Expr::Bool(_) => 0,
			Expr::Integer(_) => 1,
			Expr::Float(_) => 2,
			Expr::String(_) => 3,
			Expr::List(_) => 4,
			Expr::Record(_) => 5,
			Expr::Ident(_) => 6,
			Expr::Block(_) => 7,
			Expr::Call { .. } => 8,
			Expr::If { .. } => 9,
			Expr::Closure { .. } => 10,
			Expr::Unary { .. } => 11,
			Expr::Binary { .. } => 12,
			Expr::FieldAccess { .. } => 13,
			Expr::Index { .. } => 14,
		});
		match inner {
			// --- Literals ---
			Expr::Bool(b) => Ok(Value::Bool(*b)),
			Expr::String(s) => Ok(Value::String(s.clone())),
			Expr::Integer(i) => Ok(Value::Integer(*i)),
			Expr::Float(f) => Ok(Value::Float(*f)),

			Expr::Ident(name) => Ok(self.lookup(name, *span)?.inner),

			Expr::List(elements) => Ok(Value::List(Rc::new(
				elements
					.iter()
					.map(|e| self.eval_expr(e))
					.collect::<Result<Vec<_>>>()?,
			))),
			Expr::Record(fields) => Ok(Value::Record(Rc::new(
				fields
					.into_iter()
					.map(|(k, v)| Ok((*k, self.eval_expr(v)?)))
					.collect::<Result<Vec<_>>>()?,
			))),
			Expr::Block(block) => self.eval_block(block),
			Expr::Closure {
				parameters,
				return_type,
				body,
				..
			} => Ok(Value::Function {
				name: None,
				parameters: Rc::new(parameters.clone()),
				return_type: Rc::new(return_type.clone())/*.unwrap()*/,
				body: Rc::new((**body).clone()),
				captured_env: self.clone(),
				is_asset: false,
			}),

			Expr::If {
				cond,
				then_branch,
				else_branch,
			} => {
				let condition = self.eval_expr(&cond)?.as_bool(*span)?;
				if condition {
					self.eval_block(&then_branch)
				} else {
					self.eval_block(&else_branch)
				}
			},

			Expr::Unary { op, operand } => {
				let value = self.eval_expr(&operand)?;
				match op {
					UnaryOp::Neg => match value {
						Value::Integer(i) => Ok(Value::Integer(-i)),
						Value::Float(f) => Ok(Value::Float(-f)),
						other => Err(TypeError::InvalidUnaryOp {
							op: *op,
							operand_type: Spanned::new(other.type_of(), operand.span.clone()),
							span: operand.span,
						}),
					},
					UnaryOp::Not => Ok(Value::Bool(!value.as_bool(*span)?)),
				}
			},

			Expr::Binary { op, lhs, rhs } => match op {
				// Pipeline operator special case: lhs |> rhs(args...)
				BinaryOp::Pipe => self.eval_pipe(lhs, rhs, *span),
				BinaryOp::PipeMap => {
					let lhs_value = self.eval_expr(lhs)?;
					let mapper_value = self.eval_expr(rhs)?;

					match lhs_value {
						Value::List(items) => {
							let mut mapped = Vec::with_capacity(items.len());
							for item in items.iter() {
								let args = vec![EvaluatedArg {
									name: None,
									value: Spanned::new(item.clone(), rhs.span),
									span: rhs.span,
								}];
								let res = self.invoke_callable(Spanned::new(mapper_value.clone(), rhs.span), &args, rhs.span)?;
								mapped.push(res);
							}
							Ok(Value::List(Rc::new(mapped)))
						},
						other => Err(TypeError::NotIterable {
							actual_type: Spanned{inner: other.type_of(), span: lhs.span},
							span: lhs.span,
							op_span: *span,
						}),
					}
				},
				_ => {
					let ref left = self.eval_expr(&lhs)?;
					let ref right = self.eval_expr(&rhs)?;

					let err = || {
						Err(TypeError::InvalidBinaryOp {
							op: *op,
							lhs: Spanned::new(left.type_of(), lhs.span),
							rhs: Spanned::new(right.type_of(), rhs.span),
							span: *span
						})
					};
					let op_fn =
						|op: fn(f32, f32) -> f32, opi: fn(i64, i64) -> i64, left: &Value<'t>, right: &Value<'t>| -> Result<'t> {
							match (left, right) {
								(&Value::Integer(a), &Value::Integer(b)) => Ok(Value::Integer(opi(a, b))),
								(&Value::Float(a), &Value::Float(b)) => Ok(Value::Float(op(a, b))),
								(&Value::Integer(a), &Value::Float(b)) => Ok(Value::Float(op(a as f32, b))),
								(&Value::Float(a), &Value::Integer(b)) => Ok(Value::Float(op(a, b as f32))),
								_ => err(),
							}
						};

					match op {
						BinaryOp::Add => op_fn(|a, b| a + b, |a, b| a + b, left, right),
						BinaryOp::Sub => op_fn(|a, b| a - b, |a, b| a - b, left, right),
						BinaryOp::Mul => op_fn(|a, b| a * b, |a, b| a * b, left, right),
						BinaryOp::Div => {
							let r = right.as_float(*span)?;
							Ok(Value::Float(left.as_float(*span)? / r))
						},
						BinaryOp::Mod => match (left, right) {
							(Value::Integer(a), Value::Integer(b)) => Ok(Value::Integer(a % b)),
							_ => err(),
						},
						BinaryOp::Eq => Ok(Value::Bool(left.is_equal(&right))),
						BinaryOp::NotEq => Ok(Value::Bool(!left.is_equal(&right))),
						BinaryOp::Lt => Ok(Value::Bool(left.as_float(*span)? < right.as_float(*span)?)),
						BinaryOp::Lte => Ok(Value::Bool(left.as_float(*span)? <= right.as_float(*span)?)),
						BinaryOp::Gt => Ok(Value::Bool(left.as_float(*span)? > right.as_float(*span)?)),
						BinaryOp::Gte => Ok(Value::Bool(left.as_float(*span)? >= right.as_float(*span)?)),
						BinaryOp::And => Ok(Value::Bool(left.as_bool(*span)? && right.as_bool(*span)?)),
						BinaryOp::Or => Ok(Value::Bool(left.as_bool(*span)? || right.as_bool(*span)?)),
						BinaryOp::Pipe | BinaryOp::PipeMap => err(),
					}
				},
			},

			Expr::Call { callee, args } => {
				let callee_value = self.eval_expr(&callee)?;
				let args = self.eval_args(args)?;
				self.invoke_callable(Spanned::new(callee_value, callee.span), &args, *span)
			},

			Expr::FieldAccess { base, field } => {
				let base_value = self.eval_expr(base)?;
				match base_value {
					Value::Record(fields) => extract(&fields, field.inner, *span),
					// Base is NOT a record: member projection is invalid
					other => Err(TypeError::NotARecord {
						actual_type: Spanned::new(other.type_of(), base.span),
						access_span: *span,
					}),
				}
			},

			Expr::Index { base, index } => {
				let base_value = self.eval_expr(&base)?;
				let index_value = self.eval_expr(&index)?;

				match (base_value, index_value) {
					(Value::List(items), Value::Integer(mut index_value)) => {
						let len = items.len() as i64;
						// Support negative indexing: xs[-1] == xs[len - 1]
						if index_value < 0 {
							index_value += len;
						}

						if index_value >= 0 && (index_value as usize) < items.len() {
							Ok(items[index_value as usize].clone())
						} else {
							Err(TypeError::IndexOutOfBounds {
								index: index_value,
								len: len as usize,
								index_span: index.span,
								collection_span: base.span,
							})
						}
					},
					(Value::List(_), other) => Err(TypeError::Mismatch {
						expected: Spanned{inner:Type{kind:TypeKind::Integer,alias:None},span:Span::default()},
						actual: Spanned{inner:other.type_of(),span: index.span},
					}),
					(base_value, _) => Err(TypeError::NotIndexable {
						base_type: nospan(base_value.type_of()),
						base_span: base.span,
						index_span: index.span,
					}),
				}
			},
		}
	}

	fn eval_block(&mut self, block: &Block<'t>) -> Result<'t> {
		let mut surfaces: Vec<Rc<crate::surface::Surface>> = Vec::new();
		// Blocks without bindings need no child scope: an empty child scope
		// resolves identically to its parent, so evaluate in place and skip
		// the scope allocation (branch bodies hit this constantly).
		if block.statements.iter().all(|stmt| matches!(stmt, Statement::Expr(_))) {
			for stmt in &block.statements {
				if let Statement::Expr(e) = stmt {
					let value = self.eval_expr(e)?;
					if let Value::Surface(surface) = value {
						surfaces.push(surface);
					}
				}
			}
			let tail = self.eval_expr(&block.tail_expression)?;
			if !surfaces.is_empty() {
				if let Value::Surface(tail_surface) = tail {
					surfaces.push(tail_surface);
					eprintln!(
						"Warning: auto-combining {} Surface expressions in block",
						surfaces.len()
					);
					return Ok(Value::Surface(Rc::new(crate::surface::Surface::combine(
						surfaces.iter().map(|s| s.as_ref()),
					))));
				}
			}
			return Ok(tail);
		}

		let mut scope = self.enter_scope();

		for stmt in &block.statements {
			match stmt {
				Statement::Binding { name, expr } => {
					let value = scope.eval_expr(expr)?;
					scope.bind(name, Spanned::new(value, expr.span));
				},
				Statement::Expr(e) => {
					let value = scope.eval_expr(e)?;
					if let Value::Surface(surface) = value {
						surfaces.push(surface);
					}
				},
			}
		}

		let tail = scope.eval_expr(&block.tail_expression)?;
		if !surfaces.is_empty() {
			if let Value::Surface(tail_surface) = tail {
				surfaces.push(tail_surface);
				eprintln!(
					"Warning: auto-combining {} Surface expressions in block",
					surfaces.len()
				);
				return Ok(Value::Surface(Rc::new(crate::surface::Surface::combine(
					surfaces.iter().map(|s| s.as_ref()),
				))));
			}
		}
		Ok(tail)
	}

	fn eval_pipe(&mut self, lhs: &Spanned<Expr<'t>>, rhs: &Spanned<Expr<'t>>, span: Span) -> Result<'t> {
		match &rhs.inner {
			Expr::Call { callee, args } => {
				let callee_value = self.eval_expr(&callee)?;
				let lhs = self.eval_args(
					&[
						&[CallArg {
							name: None,
							expr: lhs.clone(),
						}],
						&args as &[_],
					]
					.concat(),
				)?;
				self.invoke_callable(
					Spanned::new(callee_value, callee.span),
					&lhs,
					span,
				)
			},
			_ => {
				let lhs = vec![EvaluatedArg {
					name: None,
					value: Spanned::new(self.eval_expr(lhs)?, lhs.span),
					span: lhs.span,
				}];
				let callee_value = self.eval_expr(rhs)?;
				self.invoke_callable(
					Spanned::new(callee_value, rhs.span),
					&lhs,
					span,
				)
			},
		}
	}
}
