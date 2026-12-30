//! Opt-in interpreter tracing and live verbosity for performance analysis.
//!
//! - `ULAM_TRACE=1`: collects per-`Expr`-variant evaluation counts and
//!   per-function inclusive call counts/durations (printed to stderr at exit),
//!   and also enables live `@asset` / heavy-builtin progress logs.
//! - `-v` / `--verbose` (or `ULAM_VERBOSE=1`): prints live `@asset` evaluation
//!   times, heavy builtin stage timings (`sdf_mesh`, `simplify`, `unwrap`,
//!   `bake`, `skin`, `extrude_shells`, ...), and top-level phase timings to
//!   stderr as compilation progresses, without per-expression overhead.

use std::{
	cell::RefCell,
	collections::HashMap,
	sync::{
		atomic::{AtomicBool, AtomicUsize, Ordering},
		OnceLock,
	},
	time::Duration,
};

static VERBOSE_FLAG: AtomicBool = AtomicBool::new(false);
static ASSET_DEPTH: AtomicUsize = AtomicUsize::new(0);
static KEEP_SUBMESHES: OnceLock<std::sync::Mutex<Option<Vec<String>>>> = OnceLock::new();

/// Enables live verbose progress output (called from CLI `-v` / `--verbose`).
pub fn set_verbose(verbose: bool) {
	VERBOSE_FLAG.store(verbose, Ordering::Relaxed);
}

/// Configures `--keep-submeshes` debug bypass for `merge_submeshes`:
/// - `None`: merge normally.
/// - `Some(empty)`: skip all `merge_submeshes` calls.
/// - `Some(names)`: skip `merge_submeshes` only when its target `name` matches one of `names`.
pub fn set_keep_submeshes(filter: Option<Vec<String>>) {
	let cell = KEEP_SUBMESHES.get_or_init(|| std::sync::Mutex::new(None));
	if let Ok(mut guard) = cell.lock() {
		*guard = filter;
	}
}

/// Returns `true` when `merge_submeshes(surface, name)` should preserve submeshes instead of merging.
pub fn should_keep_submeshes(name: Option<&str>) -> bool {
	let Some(cell) = KEEP_SUBMESHES.get() else {
		return false;
	};
	let Ok(guard) = cell.lock() else {
		return false;
	};
	match guard.as_ref() {
		None => false,
		Some(names) if names.is_empty() => true,
		Some(names) => name.is_some_and(|target| names.iter().any(|item| item == target)),
	}
}

pub fn enabled() -> bool {
	static ENABLED: OnceLock<bool> = OnceLock::new();
	*ENABLED.get_or_init(|| std::env::var_os("ULAM_TRACE").is_some())
}

pub fn verbose_enabled() -> bool {
	static ENV_VERBOSE: OnceLock<bool> = OnceLock::new();
	let env_on = *ENV_VERBOSE.get_or_init(|| std::env::var_os("ULAM_VERBOSE").is_some());
	VERBOSE_FLAG.load(Ordering::Relaxed) || env_on || enabled()
}

pub fn is_tracked_builtin(name: &str) -> bool {
	matches!(
		name,
		"sdf_mesh"
			| "simplify"
			| "unwrap"
			| "bake"
			| "skin"
			| "extrude_shells"
			| "pose"
			| "blend_seam"
			| "transfer_attributes"
			| "with_texture"
			| "texture"
			| "bandmesh"
			| "morph_wrap_mesh"
			| "remesh_isotropic"
			| "smooth_union"
			| "skin_weights"
	)
}

fn current_indent() -> String {
	"  ".repeat(ASSET_DEPTH.load(Ordering::Relaxed).min(6))
}

pub fn asset_start(key: &str) {
	if !verbose_enabled() {
		return;
	}
	let indent = current_indent();
	eprintln!("[ulam] {indent}@asset {key} ...");
	ASSET_DEPTH.fetch_add(1, Ordering::Relaxed);
}

pub fn asset_finish(key: &str, elapsed: Duration, stats: Option<(usize, usize)>) {
	if !verbose_enabled() {
		return;
	}
	let prev = ASSET_DEPTH.load(Ordering::Relaxed);
	if prev > 0 {
		ASSET_DEPTH.store(prev - 1, Ordering::Relaxed);
	}
	let indent = current_indent();
	match stats {
		Some((verts, tris)) => eprintln!(
			"[ulam] {indent}@asset {key} done in {:.2}s ({verts} verts, {tris} tris)",
			elapsed.as_secs_f64()
		),
		None => eprintln!(
			"[ulam] {indent}@asset {key} done in {:.2}s",
			elapsed.as_secs_f64()
		),
	}
}

pub fn asset_skip(key: &str, reason: &str) {
	if !verbose_enabled() {
		return;
	}
	let indent = current_indent();
	eprintln!("[ulam] {indent}@asset {key} skipped ({reason})");
}

pub fn log_stage_done(name: &str, elapsed: Duration) {
	if !verbose_enabled() {
		return;
	}
	// Always print core expensive geometry stages; suppress tiny helper calls (<50ms)
	let always_show = matches!(
		name,
		"sdf_mesh"
			| "simplify"
			| "unwrap"
			| "bake"
			| "skin"
			| "extrude_shells"
			| "morph_wrap_mesh"
			| "remesh_isotropic"
	);
	if !always_show && elapsed < Duration::from_millis(50) {
		return;
	}
	let indent = current_indent();
	eprintln!("[ulam] {indent}{name} done in {:.2}s", elapsed.as_secs_f64());
}

pub fn log_phase(name: &str, elapsed: Duration) {
	if !verbose_enabled() {
		return;
	}
	eprintln!("[ulam] {name} done in {:.2}s", elapsed.as_secs_f64());
}

#[derive(Default)]
struct TraceData {
	expr_counts: [u64; 16],
	fn_counts: HashMap<String, u64>,
	fn_ns: HashMap<String, u128>,
}

thread_local! {
	static DATA: RefCell<TraceData> = RefCell::new(TraceData::default());
}

pub const EXPR_KINDS: [&str; 16] = [
	"Bool", "Integer", "Float", "String", "List", "Record", "Ident", "Block",
	"Call", "If", "Closure", "Unary", "Binary", "FieldAccess", "Index", "reserved",
];

#[inline]
pub fn record_expr(kind: usize) {
	if enabled() {
		DATA.with(|data| data.borrow_mut().expr_counts[kind] += 1);
	}
}

pub struct InvokeGuard {
	name: Option<String>,
}

impl InvokeGuard {
	pub fn start(name: Option<String>) -> Self {
		Self {
			name: if enabled() { name } else { None },
		}
	}

	pub fn finish(self, duration: Duration) {
		if let Some(name) = self.name {
			DATA.with(|data| {
				let mut data = data.borrow_mut();
				*data.fn_counts.entry(name.clone()).or_default() += 1;
				*data.fn_ns.entry(name).or_default() += duration.as_nanos();
			});
		}
	}
}

pub fn print_report() {
	if !enabled() {
		return;
	}
	DATA.with(|data| {
		let data = data.borrow();
		eprintln!("--- ulam trace (ULAM_TRACE) ---");
		eprintln!("Expr evaluations by kind:");
		let total: u64 = data.expr_counts.iter().sum();
		for (kind, count) in EXPR_KINDS.iter().zip(data.expr_counts.iter()) {
			if *count > 0 {
				eprintln!("  {kind:<12} {count:>12} ({:.1}%)", *count as f64 * 100.0 / total.max(1) as f64);
			}
		}
		let mut rows: Vec<(&String, &u64, &u128)> = data
			.fn_counts
			.iter()
			.map(|(name, count)| (name, count, data.fn_ns.get(name).unwrap_or(&0)))
			.collect();
		rows.sort_by_key(|(_, _, ns)| std::cmp::Reverse(**ns));
		eprintln!("Functions by inclusive time (top 30):");
		for (name, count, ns) in rows.iter().take(30) {
			eprintln!(
				"  {name:<28} calls={count:>10} total={:.3}s avg={:.2}us",
				**ns as f64 / 1e9,
				**ns as f64 / (**count as f64) / 1e3
			);
		}
	});
}
