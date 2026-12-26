/// 3D affine form: `c + dx*ex + dy*ey + dz*ez + err*er`, with `|ei| <= 1`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aff {
	pub c: f32,
	pub dx: f32,
	pub dy: f32,
	pub dz: f32,
	pub err: f32,
}

impl Aff {
	pub const UNBOUNDED: Self = Self {
		c: 0.0,
		dx: 0.0,
		dy: 0.0,
		dz: 0.0,
		err: f32::INFINITY,
	};

	#[inline]
	pub fn constant(v: f32) -> Self {
		if v.is_finite() {
			Self { c: v, dx: 0.0, dy: 0.0, dz: 0.0, err: 0.0 }
		} else {
			Self::UNBOUNDED
		}
	}

	#[inline]
	pub fn from_interval(lo: f32, hi: f32) -> Self {
		if !lo.is_finite() || !hi.is_finite() || lo > hi {
			return Self::UNBOUNDED;
		}
		let c = 0.5 * (lo + hi);
		let half = 0.5 * (hi - lo);
		let ulp = lo.abs().max(hi.abs()) * 1e-6;
		Self {
			c,
			dx: 0.0,
			dy: 0.0,
			dz: 0.0,
			err: half + ulp,
		}
	}

	#[inline]
	pub fn is_unbounded(&self) -> bool {
		!self.c.is_finite()
			|| !self.dx.is_finite()
			|| !self.dy.is_finite()
			|| !self.dz.is_finite()
			|| !self.err.is_finite()
	}

	#[inline]
	pub fn is_const(&self) -> bool {
		!self.is_unbounded()
			&& self.dx == 0.0
			&& self.dy == 0.0
			&& self.dz == 0.0
			&& self.err == 0.0
	}

	#[inline]
	pub fn rad(&self) -> f32 {
		if self.is_unbounded() {
			f32::INFINITY
		} else {
			self.dx.abs() + self.dy.abs() + self.dz.abs() + self.err
		}
	}

	#[inline]
	pub fn lo(&self) -> f32 {
		if self.is_unbounded() {
			f32::NEG_INFINITY
		} else {
			let r = self.rad();
			self.c - r - (self.c.abs() + r) * 1e-6
		}
	}

	#[inline]
	pub fn hi(&self) -> f32 {
		if self.is_unbounded() {
			f32::INFINITY
		} else {
			let r = self.rad();
			self.c + r + (self.c.abs() + r) * 1e-6
		}
	}

	#[inline]
	pub fn intersect_interval(&self, lo: f32, hi: f32) -> Self {
		let cur_lo = self.lo();
		let cur_hi = self.hi();
		let new_lo = cur_lo.max(lo);
		let new_hi = cur_hi.min(hi);
		if new_lo > new_hi {
			return *self;
		}
		if new_lo <= cur_lo && new_hi >= cur_hi {
			return *self;
		}
		Self::from_interval(new_lo, new_hi)
	}

	#[inline]
	pub fn neg(self) -> Self {
		if self.is_unbounded() {
			Self::UNBOUNDED
		} else {
			Self {
				c: -self.c,
				dx: -self.dx,
				dy: -self.dy,
				dz: -self.dz,
				err: self.err,
			}
		}
	}

	#[inline]
	pub fn add(self, other: Self) -> Self {
		if self.is_unbounded() || other.is_unbounded() {
			return Self::UNBOUNDED;
		}
		let c = self.c + other.c;
		let dx = self.dx + other.dx;
		let dy = self.dy + other.dy;
		let dz = self.dz + other.dz;
		let err = self.err + other.err + (c.abs() + dx.abs() + dy.abs() + dz.abs()) * 1e-6;
		let out = Self { c, dx, dy, dz, err };
		if out.is_unbounded() { Self::UNBOUNDED } else { out }
	}

	#[inline]
	pub fn sub(self, other: Self) -> Self {
		self.add(other.neg())
	}

	#[inline]
	pub fn mul(self, other: Self) -> Self {
		if self.is_unbounded() || other.is_unbounded() {
			return Self::UNBOUNDED;
		}
		if other.is_const() {
			let s = other.c;
			let out = Self {
				c: self.c * s,
				dx: self.dx * s,
				dy: self.dy * s,
				dz: self.dz * s,
				err: self.err * s.abs(),
			};
			return if out.is_unbounded() { Self::UNBOUNDED } else { out };
		}
		if self.is_const() {
			return other.mul(self);
		}
		let r_self = self.rad();
		let r_other = other.rad();
		let c = self.c * other.c;
		let dx = self.c * other.dx + other.c * self.dx;
		let dy = self.c * other.dy + other.c * self.dy;
		let dz = self.c * other.dz + other.c * self.dz;
		let err = self.c.abs() * other.err
			+ other.c.abs() * self.err
			+ r_self * r_other
			+ (c.abs() + dx.abs() + dy.abs() + dz.abs()) * 1e-6;
		let out = Self { c, dx, dy, dz, err };
		if out.is_unbounded() {
			return Self::UNBOUNDED;
		}
		// Tight interval bounds for squaring (`x * x >= 0`) and general product.
		let alo = self.lo();
		let ahi = self.hi();
		if self == other {
			let abs_max = alo.abs().max(ahi.abs());
			let abs_min = if alo <= 0.0 && ahi >= 0.0 { 0.0 } else { alo.abs().min(ahi.abs()) };
			return out.intersect_interval(abs_min * abs_min, abs_max * abs_max);
		}
		let blo = other.lo();
		let bhi = other.hi();
		let corners = [alo * blo, alo * bhi, ahi * blo, ahi * bhi];
		let exact_lo = corners.iter().copied().fold(f32::INFINITY, f32::min);
		let exact_hi = corners.iter().copied().fold(f32::NEG_INFINITY, f32::max);
		if exact_lo.is_finite() && exact_hi.is_finite() {
			out.intersect_interval(exact_lo, exact_hi)
		} else {
			out
		}
	}

	pub fn div(self, other: Self) -> Self {
		if self.is_unbounded() || other.is_unbounded() {
			return Self::UNBOUNDED;
		}
		if other.is_const() {
			if other.c == 0.0 {
				return Self::UNBOUNDED;
			}
			return self.mul(Self::constant(1.0 / other.c));
		}
		let blo = other.lo();
		let bhi = other.hi();
		if blo <= 0.0 && bhi >= 0.0 {
			return Self::UNBOUNDED;
		}
		// Linearize 1/y over [blo, bhi] using Chebyshev slope -1/(blo*bhi).
		let inv_lo = 1.0 / bhi;
		let inv_hi = 1.0 / blo;
		let alpha = -1.0 / (blo * bhi);
		let mid_y = 0.5 * (blo + bhi);
		let q_mid = 1.0 / mid_y;
		let tangent_at_blo = 1.0 / blo;
		let tangent_at_bhi = 1.0 / bhi;
		let max_dev = 0.5 * ((tangent_at_blo - q_mid) - alpha * (blo - mid_y))
			.abs()
			.max(((tangent_at_bhi - q_mid) - alpha * (bhi - mid_y)).abs());
		let c = q_mid + alpha * (other.c - mid_y);
		let inv = Self {
			c,
			dx: alpha * other.dx,
			dy: alpha * other.dy,
			dz: alpha * other.dz,
			err: alpha.abs() * other.err + max_dev + (inv_lo.abs().max(inv_hi.abs())) * 1e-5,
		};
		let prod = self.mul(inv);
		// Tighten to exact interval division bounds if tighter.
		let a_lo = self.lo();
		let a_hi = self.hi();
		let corners = [a_lo * inv_lo, a_lo * inv_hi, a_hi * inv_lo, a_hi * inv_hi];
		let exact_lo = corners.iter().copied().fold(f32::INFINITY, f32::min);
		let exact_hi = corners.iter().copied().fold(f32::NEG_INFINITY, f32::max);
		if exact_lo.is_finite() && exact_hi.is_finite() {
			prod.intersect_interval(exact_lo, exact_hi)
		} else {
			prod
		}
	}

	pub fn sqrt(self) -> Self {
		if self.is_unbounded() {
			return Self::UNBOUNDED;
		}
		let lo = self.lo().max(0.0);
		let hi = self.hi().max(0.0);
		let slo = lo.sqrt();
		let shi = hi.sqrt();
		if (hi - lo) < 1e-12 {
			return Self::constant(0.5 * (slo + shi));
		}
		let alpha = (shi - slo) / (hi - lo);
		// Secant y = slo + alpha*(x - lo) lies below sqrt(x); max gap is at x* = 1/(4*alpha^2).
		let gap = (0.25 / alpha - slo + alpha * lo).max(0.0);
		let zeta = slo - alpha * lo + 0.5 * gap;
		let out = Self {
			c: alpha * self.c + zeta,
			dx: alpha * self.dx,
			dy: alpha * self.dy,
			dz: alpha * self.dz,
			err: alpha * self.err + 0.5 * gap + shi * 1e-6,
		};
		out.intersect_interval(slo, shi)
	}

	pub fn abs(self) -> Self {
		if self.is_unbounded() {
			return Self::UNBOUNDED;
		}
		let lo = self.lo();
		let hi = self.hi();
		if lo >= 0.0 {
			self
		} else if hi <= 0.0 {
			self.neg()
		} else {
			Self::from_interval(0.0, (-lo).max(hi))
		}
	}

	pub fn union(self, other: Self) -> Self {
		if self.is_unbounded() || other.is_unbounded() {
			return Self::UNBOUNDED;
		}
		Self::from_interval(self.lo().min(other.lo()), self.hi().max(other.hi()))
	}
}
