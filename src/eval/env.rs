use std::{cell::RefCell, rc::Rc, collections::HashMap, hash::{BuildHasherDefault, Hasher}};

/// Fast non-cryptographic hasher (FxHash) for evaluator symbol tables.
/// The default SipHash13 `RandomState` rehashes every variable name on every
/// lookup; profiling showed hashing dominating compile time. FxHash quality
/// is ample for short identifier strings in these maps.
#[derive(Default)]
pub struct FxHasher {
	hash: usize,
}

const FX_SEED: usize = 0x51_7c_c1_b7_27_22_0a_95;

impl FxHasher {
	#[inline]
	fn add(&mut self, word: usize) {
		self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(FX_SEED);
	}
}

impl Hasher for FxHasher {
	#[inline]
	fn finish(&self) -> u64 { self.hash as u64 }

	fn write(&mut self, mut bytes: &[u8]) {
		while bytes.len() >= 8 {
			self.add(usize::from_le_bytes(bytes[..8].try_into().unwrap()));
			bytes = &bytes[8..];
		}
		if bytes.len() >= 4 {
			self.add(u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize);
			bytes = &bytes[4..];
		}
		if bytes.len() >= 2 {
			self.add(u16::from_le_bytes(bytes[..2].try_into().unwrap()) as usize);
			bytes = &bytes[2..];
		}
		if !bytes.is_empty() {
			self.add(bytes[0] as usize);
		}
	}

	#[inline]
	fn write_u8(&mut self, n: u8) { self.add(n as usize) }
	#[inline]
	fn write_u16(&mut self, n: u16) { self.add(n as usize) }
	#[inline]
	fn write_u32(&mut self, n: u32) { self.add(n as usize) }
	#[inline]
	fn write_u64(&mut self, n: u64) { self.add(n as usize) }
	#[inline]
	fn write_usize(&mut self, n: usize) { self.add(n) }
	#[inline]
	fn write_i8(&mut self, n: i8) { self.add(n as usize) }
	#[inline]
	fn write_i16(&mut self, n: i16) { self.add(n as usize) }
	#[inline]
	fn write_i32(&mut self, n: i32) { self.add(n as usize) }
	#[inline]
	fn write_i64(&mut self, n: i64) { self.add(n as usize) }
	#[inline]
	fn write_isize(&mut self, n: isize) { self.add(n as usize) }
}

pub type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;
pub type FastSet<K> = std::collections::HashSet<K, BuildHasherDefault<FxHasher>>;
use super::{
	ast::{
		Item, Program,
		span::{Span, Spanned},
	},
	error::Result,
	Value,
	types::TypeRegistry,
	EvaluatedArg, TypeError,
};

/// An individual lexical scope level storing local bindings.
///
/// The root scope (no parent) keeps globals in a hash map (hundreds of
/// top-level functions/constants); child scopes keep locals in a vec scanned
/// newest-first (small, sequential binds — hashing per lookup dominated
/// compile time in profiling). Shadowing by re-binding the same name in the
/// same scope pushes a newer entry that lookup finds first, matching the
/// previous replace-on-insert map semantics observably.
#[derive(Debug, Default)]
pub struct Scope<'t> {
	pub locals: Vec<(&'t str, Spanned<Value<'t>>)>,
	pub globals: FastMap<&'t str, Spanned<Value<'t>>>,
	pub parent: Option<Rc<RefCell<Scope<'t>>>>,
}

impl<'t> Scope<'t> {
	pub fn new() -> Self {
		Self {
			locals: Vec::new(),
			globals: FastMap::default(),
			parent: None,
		}
	}

	pub fn with_parent(parent: Rc<RefCell<Scope<'t>>>) -> Self {
		Self {
			locals: Vec::new(),
			globals: FastMap::default(),
			parent: Some(parent),
		}
	}

	pub fn bind(&mut self, name: &'t str, value: Spanned<Value<'t>>) {
		if self.parent.is_none() {
			self.globals.insert(name, value);
		} else {
			self.locals.push((name, value));
		}
	}

	pub fn get(&self, name: &str) -> Option<&Spanned<Value<'t>>> {
		if self.parent.is_none() {
			self.globals.get(name)
		} else {
			self.locals.iter().rev().find(|(key, _)| *key == name).map(|(_, value)| value)
		}
	}

	pub fn names(&self) -> impl Iterator<Item = &'t str> + '_ {
		if self.parent.is_none() {
			// Root globals are in the map; locals is always empty there.
			Box::new(self.globals.keys().copied()) as Box<dyn Iterator<Item = &'t str> + '_>
		} else {
			Box::new(self.locals.iter().map(|(key, _)| *key)) as Box<dyn Iterator<Item = &'t str> + '_>
		}
	}
}

/// The runtime environment holding the active lexical scope pointer.
#[derive(Clone, Debug)]
pub struct Environment<'t> {
	pub current: Rc<RefCell<Scope<'t>>>,
	/// Global type registry containing hoisted aliases and cyclic checking.
	pub type_registry: Rc<RefCell<TypeRegistry<'t>>>,
}

impl<'t> Environment<'t> {
	/// Creates a fresh root environment (global scope).
	pub fn new_root() -> Self {
		Self {
			current: Rc::new(RefCell::new(Scope::new())),
			type_registry: Rc::new(RefCell::new(TypeRegistry::new())),
		}
	}

	/// Spawns a child lexical environment referencing `self` as the parent.
	///
	/// Ideal for function bodies, closures, and block scopes. Dropping the
	/// returned `Environment` cleanly exits the scope.
	pub fn enter_scope(&self) -> Self {
		Self {
			current: Rc::new(RefCell::new(Scope::with_parent(Rc::clone(&self.current)))),
			type_registry: Rc::clone(&self.type_registry),
		}
	}

	/// Defines or shadows a variable binding in the current innermost scope.
	//pub fn define(&self, name: &'t str, value: Value<'t>) { self.current.borrow_mut().bindings.insert(name, value); }

	/// Looks up a variable by walking upward through parent scopes.
	pub fn get(&self, name: &str) -> Option<Spanned<Value<'t>>> {
		let mut curr = Some(Rc::clone(&self.current));

		while let Some(scope_rc) = curr {
			let scope = scope_rc.borrow();
			if let Some(value) = scope.get(name) {
				return Some(value.clone());
			}
			curr = scope.parent.as_ref().map(Rc::clone);
		}

		None
	}

	/// Collects all currently accessible identifiers across all visible scopes.
	pub fn visible_names(&self) -> Vec<&'t str> {
		let mut names = Vec::new();
		let mut curr = Some(Rc::clone(&self.current));

		while let Some(scope_rc) = curr {
			let scope = scope_rc.borrow();
			for name in scope.names() {
				if !names.contains(&name) {
					names.push(name);
				}
			}
			curr = scope.parent.as_ref().map(Rc::clone);
		}

		names
	}

	/// Looks up a variable, returning a rich `UnboundVariable` error with
	/// Levenshtein typo suggestion if the symbol does not exist.
	pub fn lookup(&self, name: &'t str, span: Span) -> Result<'t, Spanned<Value<'t>>> {
		if let Some(value) = self.get(name) {
			return Ok(value);
		}

		let available = self.visible_names();
		let similar = super::error::find_similar(name, &available);

		Err(TypeError::UndefinedVariable {
			name,
			available,
			similar,
			span,
		})
	}

	/// Loads top-level declarations (functions, constants) into the root scope.
	pub fn load_program(&mut self, program: &'t Program<'t>) -> Result<'t, ()> {
		// --- Pass 1: Hoist type aliases and register signatures ---
		for item in &program.items {
			if let Spanned {
				inner: Item::TypeAlias { name, target },
				..
			} = item
			{
				self.type_registry
					.borrow_mut()
					.define(name.inner, target.inner.clone(), name.span)?;
			}
		}

		// Validate that all aliases resolve without cycles
		for (_name, ty) in &self.type_registry.borrow().aliases {
			self.type_registry.borrow().resolve_type(ty)?;
		}

		// --- Pass 2: Bind top-level lets and functions ---
		for Spanned { inner: item, .. } in &program.items {
			match item {
				Item::TypeAlias { .. } => {}, // Already hoisted
				Item::Binding { name, expr, .. } => {
					let evaluated = self.eval_expr(expr)?;
					self.bind(name.inner, Spanned::new(evaluated,expr.span));
				},
				Item::FunctionDef {
					name,
					parameters,
					return_type,
					body,
				} => {
					let func_val = Value::Function {
						name: Some(name.inner),
						parameters: Rc::new(parameters.clone()),
						return_type: Rc::new(return_type.clone()),
						body: Rc::new(body.clone()),
						captured_env: self.clone(), // Snapshot lexical environment
					};
					self.bind(name.inner, Spanned::new(func_val, body.span));
				},
			}
		}
		Ok(())
	}

	/// Invokes a zero-argument top-level entry point function by name (e.g., "main").
	pub fn invoke_entry(&mut self, entry_name: &'t str, span: Span, args: &[EvaluatedArg<'t>]) -> Result<'t> {
		let callee = self.lookup(entry_name, span)?.clone();
		self.invoke_callable(callee, args, span)
	}
}
