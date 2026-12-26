pub(super) fn compute_smooth_normals(positions: &[[f32; 3]], indices: &[u32]) -> Vec<[f32; 3]> {
    let mut normals = vec![[0.0f32; 3]; positions.len()];
    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 < positions.len() && i1 < positions.len() && i2 < positions.len() {
            let p0 = positions[i0];
            let p1 = positions[i1];
            let p2 = positions[i2];
            let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
            let fn_vec = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            for idx in [i0, i1, i2] {
                normals[idx][0] += fn_vec[0];
                normals[idx][1] += fn_vec[1];
                normals[idx][2] += fn_vec[2];
            }
        }
    }
    for n in &mut normals {
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if len > 1e-8 {
            n[0] /= len;
            n[1] /= len;
            n[2] /= len;
        } else {
            *n = [0.0, 1.0, 0.0];
        }
    }
    normals
}

/// Computes per-vertex orthogonalized tangents (`[tx, ty, tz, handedness]`) from triangle
/// positions, vertex normals, UVs, and indices for normal-mapped glTF primitives.
pub(super) fn compute_tangents(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    uvs: &[[f32; 2]],
    indices: &[u32],
) -> Vec<[f32; 4]> {
    let count = positions.len();
    let mut tan1 = vec![[0.0f32; 3]; count];
    let mut tan2 = vec![[0.0f32; 3]; count];

    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= count || i1 >= count || i2 >= count {
            continue;
        }
        let (p0, p1, p2) = (positions[i0], positions[i1], positions[i2]);
        let (uv0, uv1, uv2) = (uvs[i0], uvs[i1], uvs[i2]);

        let dx1 = p1[0] - p0[0];
        let dy1 = p1[1] - p0[1];
        let dz1 = p1[2] - p0[2];
        let dx2 = p2[0] - p0[0];
        let dy2 = p2[1] - p0[1];
        let dz2 = p2[2] - p0[2];

        let du1 = uv1[0] - uv0[0];
        let dv1 = uv1[1] - uv0[1];
        let du2 = uv2[0] - uv0[0];
        let dv2 = uv2[1] - uv0[1];

        let det = du1 * dv2 - du2 * dv1;
        if det.abs() <= 1e-10 {
            continue;
        }
        let r = 1.0 / det;
        let sdir = [
            (dv2 * dx1 - dv1 * dx2) * r,
            (dv2 * dy1 - dv1 * dy2) * r,
            (dv2 * dz1 - dv1 * dz2) * r,
        ];
        let tdir = [
            (du1 * dx2 - du2 * dx1) * r,
            (du1 * dy2 - du2 * dy1) * r,
            (du1 * dz2 - du2 * dz1) * r,
        ];
        for idx in [i0, i1, i2] {
            tan1[idx][0] += sdir[0];
            tan1[idx][1] += sdir[1];
            tan1[idx][2] += sdir[2];
            tan2[idx][0] += tdir[0];
            tan2[idx][1] += tdir[1];
            tan2[idx][2] += tdir[2];
        }
    }

    let mut tangents = Vec::with_capacity(count);
    for i in 0..count {
        let n = normals[i];
        let t = tan1[i];
        let b = tan2[i];
        let ndott = n[0] * t[0] + n[1] * t[1] + n[2] * t[2];
        let mut ortho = [t[0] - n[0] * ndott, t[1] - n[1] * ndott, t[2] - n[2] * ndott];
        let len = (ortho[0] * ortho[0] + ortho[1] * ortho[1] + ortho[2] * ortho[2]).sqrt();
        let w = if len > 1e-8 {
            ortho[0] /= len;
            ortho[1] /= len;
            ortho[2] /= len;
            let cross = [
                n[1] * ortho[2] - n[2] * ortho[1],
                n[2] * ortho[0] - n[0] * ortho[2],
                n[0] * ortho[1] - n[1] * ortho[0],
            ];
            let handed = cross[0] * b[0] + cross[1] * b[1] + cross[2] * b[2];
            if handed < 0.0 { -1.0 } else { 1.0 }
        } else {
            // Degenerate UV fallback: pick a stable axis orthogonal to normal.
            let ref_axis = if n[1].abs() < 0.9 { [0.0f32, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
            let c = [
                ref_axis[1] * n[2] - ref_axis[2] * n[1],
                ref_axis[2] * n[0] - ref_axis[0] * n[2],
                ref_axis[0] * n[1] - ref_axis[1] * n[0],
            ];
            let clen = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt().max(1e-8);
            ortho = [c[0] / clen, c[1] / clen, c[2] / clen];
            1.0
        };
        tangents.push([ortho[0], ortho[1], ortho[2], w]);
    }
    tangents
}

fn quat_from_yxz_deg(yaw_deg: f32, pitch_deg: f32, roll_deg: f32) -> [f32; 4] {
    let (sy, cy) = (yaw_deg.to_radians() * 0.5).sin_cos();
    let (sp, cp) = (pitch_deg.to_radians() * 0.5).sin_cos();
    let (sr, cr) = (roll_deg.to_radians() * 0.5).sin_cos();
    let qy = [0.0, sy, 0.0, cy];
    let qx = [sp, 0.0, 0.0, cp];
    let qz = [0.0, 0.0, sr, cr];
    quat_mul(quat_mul(qy, qx), qz)
}

fn quat_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

fn quat_conj(q: [f32; 4]) -> [f32; 4] {
    [-q[0], -q[1], -q[2], q[3]]
}

pub(super) fn compute_joint_pose_rotation(
    poses: &[crate::surface::JointPoseOverride],
    joint_name: &str,
    bind_rotation: [f32; 4],
) -> Option<[f32; 4]> {
    let target = joint_name.to_ascii_lowercase();
    let mut acc: Option<[f32; 4]> = None;
    for pose in poses {
        if pose.joint.to_ascii_lowercase() == target {
            let q = quat_from_yxz_deg(pose.yaw_deg, pose.pitch_deg, pose.roll_deg);
            acc = Some(match acc {
                Some(prev) => quat_mul(prev, q),
                None => q,
            });
        }
    }
    acc.map(|q_local| {
        // Conjugate frog-local pose rotation into world-aligned joint space: R * q_local * R^-1.
        quat_mul(quat_mul(bind_rotation, q_local), quat_conj(bind_rotation))
    })
}

/// Decomposes a row-major `Mat4` into glTF `(translation, rotation_quat_xyzw, scale)`.
pub(super) fn decompose_mat4_trs(row_major: &[f32; 16]) -> ([f32; 3], [f32; 4], [f32; 3]) {
    let translation = [row_major[3], row_major[7], row_major[11]];
    let mut c0 = [row_major[0], row_major[4], row_major[8]];
    let mut c1 = [row_major[1], row_major[5], row_major[9]];
    let mut c2 = [row_major[2], row_major[6], row_major[10]];
    let len = |v: [f32; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let sx = len(c0).max(1e-8);
    let sy = len(c1).max(1e-8);
    let sz = len(c2).max(1e-8);
    for k in 0..3 {
        c0[k] /= sx;
        c1[k] /= sy;
        c2[k] /= sz;
    }
    let (m00, m01, m02) = (c0[0], c1[0], c2[0]);
    let (m10, m11, m12) = (c0[1], c1[1], c2[1]);
    let (m20, m21, m22) = (c0[2], c1[2], c2[2]);
    let trace = m00 + m11 + m22;
    let quat = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        [(m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s]
    } else if m00 > m11 && m00 > m22 {
        let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
        [0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s]
    } else if m11 > m22 {
        let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
        [(m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s]
    } else {
        let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
        [(m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s]
    };
    let qlen = (quat[0] * quat[0] + quat[1] * quat[1] + quat[2] * quat[2] + quat[3] * quat[3])
        .sqrt()
        .max(1e-8);
    (
        translation,
        [quat[0] / qlen, quat[1] / qlen, quat[2] / qlen, quat[3] / qlen],
        [sx, sy, sz],
    )
}

pub(super) fn mat4_to_gltf_column_major(matrix: &[f32; 16]) -> [f32; 16] {
    [
        matrix[0], matrix[4], matrix[8], matrix[12],
        matrix[1], matrix[5], matrix[9], matrix[13],
        matrix[2], matrix[6], matrix[10], matrix[14],
        matrix[3], matrix[7], matrix[11], matrix[15],
    ]
}
