#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mat4(pub [f32; 16]);

impl Mat4 {
	#[allow(unused)] pub fn identity() -> Self { Self([1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.]) }

	#[allow(unused)] pub fn mul(&self, rhs: &Self) -> Self {
		let mut out = [0.; 16];
		for r in 0..4 {
			for c in 0..4 {
				let mut sum = 0.;
				for k in 0..4 {
					sum += self.0[r * 4 + k] * rhs.0[k * 4 + c];
				}
				out[r * 4 + c] = sum;
			}
		}
		Self(out)
	}

	#[allow(unused)] pub fn scaling(s: f32) -> Self { Self([s, 0., 0., 0., 0., s, 0., 0., 0., 0., s, 0., 0., 0., 0., 1.]) }

	#[allow(unused)] pub fn rot_x(angle: f32) -> Self {
		let (s, c) = (angle.sin(), angle.cos());
		Self([1., 0., 0., 0., 0., c, -s, 0., 0., s, c, 0., 0., 0., 0., 1.])
	}

	#[allow(unused)] pub fn rot_z(angle: f32) -> Self {
		let (s, c) = (angle.sin(), angle.cos());
		Self([c, -s, 0., 0., s, c, 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.])
	}

	/// Origin + local basis (normal as X, tangent as Y, binormal as Z)
	#[allow(unused)] pub fn from_frame(origin: [f32; 3], normal: [f32; 3], tangent: [f32; 3], binormal: [f32; 3]) -> Self {
		Self([
			normal[0],
			tangent[0],
			binormal[0],
			origin[0],
			normal[1],
			tangent[1],
			binormal[1],
			origin[1],
			normal[2],
			tangent[2],
			binormal[2],
			origin[2],
			0.,
			0.,
			0.,
			1.,
		])
	}

	pub fn transform_point(&self, p: [f32; 3]) -> [f32; 3] {
		[
			self.0[0] * p[0] + self.0[1] * p[1] + self.0[2] * p[2] + self.0[3],
			self.0[4] * p[0] + self.0[5] * p[1] + self.0[6] * p[2] + self.0[7],
			self.0[8] * p[0] + self.0[9] * p[1] + self.0[10] * p[2] + self.0[11],
		]
	}

	/// Transforms a surface normal by the inverse-transpose of the upper-left 3x3 matrix and normalizes.
	pub fn transform_normal(&self, n: [f32; 3]) -> [f32; 3] {
		let (a, b, c) = (self.0[0], self.0[1], self.0[2]);
		let (d, e, f) = (self.0[4], self.0[5], self.0[6]);
		let (g, h, i) = (self.0[8], self.0[9], self.0[10]);
		// Cofactor matrix rows (equals det * M^-T)
		let c00 = e * i - f * h;
		let c01 = f * g - d * i;
		let c02 = d * h - e * g;
		let c10 = c * h - b * i;
		let c11 = a * i - c * g;
		let c12 = b * g - a * h;
		let c20 = b * f - c * e;
		let c21 = c * d - a * f;
		let c22 = a * e - b * d;
		let det = a * c00 + b * c01 + c * c02;
		let sign = if det < 0.0 { -1.0 } else { 1.0 };
		let nx = (c00 * n[0] + c01 * n[1] + c02 * n[2]) * sign;
		let ny = (c10 * n[0] + c11 * n[1] + c12 * n[2]) * sign;
		let nz = (c20 * n[0] + c21 * n[1] + c22 * n[2]) * sign;
		let len = (nx * nx + ny * ny + nz * nz).sqrt();
		if len > 1e-8 {
			[nx / len, ny / len, nz / len]
		} else {
			[0.0, 1.0, 0.0]
		}
	}
}
