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

/// Controls how `@asset`-annotated functions returning `Surface` are evaluated.
#[derive(Debug, Clone)]
pub enum AssetMode {
	/// Normal merged build: execute `@asset` bodies and tag their skins with the asset key.
	Compile,
	/// Makefile-like split exporter: write each unique `@asset` call as an unposed `.glb`.
	Export {
		output_dir: std::path::PathBuf,
		force: bool,
		newest_source: Option<std::time::SystemTime>,
		exported: std::collections::HashSet<String>,
		written: usize,
		skipped: usize,
	},
	/// Scene-only resolver (used by `glbviewer`): skip `@asset` bodies and return placement handles.
	Resolve {
		output_dir: std::path::PathBuf,
	},
}

/// Computes a stable, conflict-free asset key for an `@asset` function call.
/// Parameters are sorted by name so argument order does not affect the key.
pub fn compute_asset_key<'t>(fn_name: &str, args: &[(&'t str, &Value<'t>)]) -> String {
	if args.is_empty() {
		return fn_name.to_string();
	}
	let mut sorted: Vec<(&'t str, &Value<'t>)> = args.to_vec();
	sorted.sort_by_key(|(name, _)| *name);

	struct Fnv1a(u64);
	impl Fnv1a {
		fn write_bytes(&mut self, bytes: &[u8]) {
			for &b in bytes {
				self.0 ^= b as u64;
				self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
			}
		}
		fn write_tag(&mut self, tag: u8) { self.write_bytes(&[tag]); }
		fn write_value<'a>(&mut self, val: &Value<'a>) {
			match val {
				Value::Integer(i) => {
					self.write_tag(1);
					self.write_bytes(&i.to_le_bytes());
				},
				Value::Float(f) => {
					self.write_tag(2);
					let norm = if *f == 0.0 { 0.0f32 } else { *f };
					self.write_bytes(&norm.to_bits().to_le_bytes());
				},
				Value::Bool(b) => {
					self.write_tag(3);
					self.write_tag(u8::from(*b));
				},
				Value::String(s) => {
					self.write_tag(4);
					self.write_bytes(&(s.len() as u64).to_le_bytes());
					self.write_bytes(s.as_bytes());
				},
				Value::List(items) => {
					self.write_tag(5);
					self.write_bytes(&(items.len() as u64).to_le_bytes());
					for item in items.iter() {
						self.write_value(item);
					}
				},
				Value::Record(fields) => {
					self.write_tag(6);
					let mut sfields: Vec<_> = fields.iter().collect();
					sfields.sort_by_key(|(k, _)| *k);
					self.write_bytes(&(sfields.len() as u64).to_le_bytes());
					for (k, v) in sfields {
						self.write_bytes(&(k.len() as u64).to_le_bytes());
						self.write_bytes(k.as_bytes());
						self.write_value(v);
					}
				},
				other => {
					self.write_tag(7);
					let text = format!("{:?}", other.type_name());
					self.write_bytes(text.as_bytes());
				},
			}
		}
	}

	let mut hasher = Fnv1a(0xcbf2_9ce4_8422_2325);
	hasher.write_bytes(fn_name.as_bytes());
	for (name, val) in sorted {
		hasher.write_bytes(name.as_bytes());
		hasher.write_tag(b'=');
		hasher.write_value(val);
	}
	let short = hasher.0 & 0x0000_FFFF_FFFF_FFFF;
	format!("{fn_name}_{short:012x}")
}

/// The runtime environment holding the active lexical scope pointer.
#[derive(Clone, Debug)]
pub struct Environment<'t> {
	pub current: Rc<RefCell<Scope<'t>>>,
	/// Global type registry containing hoisted aliases and cyclic checking.
	pub type_registry: Rc<RefCell<TypeRegistry<'t>>>,
	/// Shared mode controlling `@asset` evaluation across all child scopes.
	pub asset_mode: Rc<RefCell<AssetMode>>,
}

impl<'t> Environment<'t> {
	/// Creates a fresh root environment (global scope).
	pub fn new_root() -> Self {
		Self {
			current: Rc::new(RefCell::new(Scope::new())),
			type_registry: Rc::new(RefCell::new(TypeRegistry::new())),
			asset_mode: Rc::new(RefCell::new(AssetMode::Compile)),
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
			asset_mode: Rc::clone(&self.asset_mode),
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
					is_asset,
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
						is_asset: *is_asset,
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
