#!/usr/bin/env -S cargo -Zscript
---
package = { edition = "2024" }
[dependencies]
---
//! Fast, zero-dependency, general GLB triangle-intersection audit.
//!
//! Builds a world-space AABB BVH for every opaque triangle primitive in a `.glb`
//! (applying full glTF scene-node transforms) and runs dual-BVH broad-phase +
//! exact triangle-triangle narrow-phase across ALL overlapping primitive pairs
//! with NO anatomical or name-based special cases.
//!
//! Materials with `alphaMode` of `"MASK"` or `"BLEND"` are skipped structurally
//! (fur shells, foliage cards, glass). Adjacent triangles sharing a 3D vertex
//! position within epsilon are ignored so clean welded seams do not false-positive.
//!
//! Usage:
//!   ./scripts/glb-audit.rs <model.glb> [--ignore-pair A,B] [--self-overlap] [--min-depth D] [--quiet]

use std::{
    collections::{HashMap, HashSet},
    env, fs,
    process::ExitCode,
};

// ---------------------------------------------------------------------------
// Minimal JSON parser (zero dependencies, handles full glTF JSON subset)

#[derive(Debug, Clone)]
enum Json {
    Null,
    #[allow(dead_code)]
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(HashMap<String, Json>),
}

impl Json {
    fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
    fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Num(n) => Some(*n),
            _ => None,
        }
    }
    fn as_usize(&self) -> Option<usize> {
        match self {
            Json::Num(n) if *n >= 0.0 => Some(*n as usize),
            _ => None,
        }
    }
    fn as_arr(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(a) => Some(a.as_slice()),
            _ => None,
        }
    }
    fn as_obj(&self) -> Option<&HashMap<String, Json>> {
        match self {
            Json::Obj(o) => Some(o),
            _ => None,
        }
    }
    fn get(&self, key: &str) -> Option<&Json> {
        self.as_obj()?.get(key)
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self { bytes: input.as_bytes(), pos: 0 }
    }
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }
    fn parse_value(&mut self) -> Result<Json, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_obj(),
            Some(b'[') => self.parse_arr(),
            Some(b'"') => self.parse_str().map(Json::Str),
            Some(b't') => {
                self.expect(b"true")?;
                Ok(Json::Bool(true))
            }
            Some(b'f') => {
                self.expect(b"false")?;
                Ok(Json::Bool(false))
            }
            Some(b'n') => {
                self.expect(b"null")?;
                Ok(Json::Null)
            }
            Some(b'-') | Some(b'0'..=b'9') => self.parse_num().map(Json::Num),
            other => Err(format!("unexpected byte {other:?} at {}", self.pos)),
        }
    }
    fn expect(&mut self, lit: &[u8]) -> Result<(), String> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(format!("expected {:?} at {}", lit, self.pos))
        }
    }
    fn parse_str(&mut self) -> Result<String, String> {
        self.pos += 1; // opening '"'
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = *self.bytes.get(self.pos).ok_or("eof in escape")?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hex = std::str::from_utf8(
                                self.bytes.get(self.pos..self.pos + 4).ok_or("bad \\u")?,
                            )
                            .map_err(|_| "bad utf8 in \\u")?;
                            self.pos += 4;
                            let code = u32::from_str_radix(hex, 16).map_err(|_| "bad hex")?;
                            if let Some(ch) = char::from_u32(code) {
                                out.push(ch);
                            }
                        }
                        other => return Err(format!("invalid escape \\{}", other as char)),
                    }
                }
                _ => {
                    let start = self.pos - 1;
                    while self.pos < self.bytes.len()
                        && self.bytes[self.pos] != b'"'
                        && self.bytes[self.pos] != b'\\'
                    {
                        self.pos += 1;
                    }
                    let slice = std::str::from_utf8(&self.bytes[start..self.pos])
                        .map_err(|_| "invalid utf8 in string")?;
                    out.push_str(slice);
                }
            }
        }
        Err("unterminated string".to_string())
    }
    fn parse_num(&mut self) -> Result<f64, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| "bad num")?;
        s.parse::<f64>().map_err(|e| format!("bad number {s:?}: {e}"))
    }
    fn parse_arr(&mut self) -> Result<Json, String> {
        self.pos += 1;
        let mut out = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(Json::Arr(out));
        }
        loop {
            out.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(Json::Arr(out));
                }
                other => return Err(format!("expected ',' or ']' at {}, got {other:?}", self.pos)),
            }
        }
    }
    fn parse_obj(&mut self) -> Result<Json, String> {
        self.pos += 1;
        let mut out = HashMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(Json::Obj(out));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(format!("expected object key at {}", self.pos));
            }
            let key = self.parse_str()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' at {}", self.pos));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            out.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(Json::Obj(out));
                }
                other => return Err(format!("expected ',' or '}}' at {}, got {other:?}", self.pos)),
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Math & geometry

type V3 = [f32; 3];
type Mat4 = [f32; 16]; // column-major, matching glTF

#[inline]
fn v_sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn v_dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
fn v_cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
#[inline]
fn v_len_sq(a: V3) -> f32 {
    v_dot(a, a)
}

fn mat4_identity() -> Mat4 {
    [
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0, //
        0.0, 0.0, 0.0, 1.0,
    ]
}

fn mat4_mul(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut out = [0.0f32; 16];
    for c in 0..4 {
        for r in 0..4 {
            out[c * 4 + r] = a[r] * b[c * 4]
                + a[4 + r] * b[c * 4 + 1]
                + a[8 + r] * b[c * 4 + 2]
                + a[12 + r] * b[c * 4 + 3];
        }
    }
    out
}

fn mat4_from_trs(t: [f32; 3], q: [f32; 4], s: [f32; 3]) -> Mat4 {
    let [x, y, z, w] = q;
    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let xy = x * y;
    let xz = x * z;
    let yz = y * z;
    let wx = w * x;
    let wy = w * y;
    let wz = w * z;
    [
        (1.0 - 2.0 * (yy + zz)) * s[0],
        (2.0 * (xy + wz)) * s[0],
        (2.0 * (xz - wy)) * s[0],
        0.0,
        (2.0 * (xy - wz)) * s[1],
        (1.0 - 2.0 * (xx + zz)) * s[1],
        (2.0 * (yz + wx)) * s[1],
        0.0,
        (2.0 * (xz + wy)) * s[2],
        (2.0 * (yz - wx)) * s[2],
        (1.0 - 2.0 * (xx + yy)) * s[2],
        0.0,
        t[0],
        t[1],
        t[2],
        1.0,
    ]
}

#[inline]
fn mat4_transform_point(m: &Mat4, p: V3) -> V3 {
    [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
    ]
}

#[derive(Clone, Copy, Debug)]
struct Aabb {
    min: V3,
    max: V3,
}

impl Aabb {
    fn empty() -> Self {
        Self {
            min: [f32::INFINITY; 3],
            max: [f32::NEG_INFINITY; 3],
        }
    }
    fn from_tri(t: &[V3; 3]) -> Self {
        let mut b = Self::empty();
        for p in t {
            b.expand_point(*p);
        }
        b
    }
    #[inline]
    fn expand_point(&mut self, p: V3) {
        for i in 0..3 {
            self.min[i] = self.min[i].min(p[i]);
            self.max[i] = self.max[i].max(p[i]);
        }
    }
    #[inline]
    fn expand_box(&mut self, o: &Aabb) {
        for i in 0..3 {
            self.min[i] = self.min[i].min(o.min[i]);
            self.max[i] = self.max[i].max(o.max[i]);
        }
    }
    #[inline]
    fn overlaps(&self, o: &Aabb, eps: f32) -> bool {
        self.min[0] <= o.max[0] + eps
            && self.max[0] >= o.min[0] - eps
            && self.min[1] <= o.max[1] + eps
            && self.max[1] >= o.min[1] - eps
            && self.min[2] <= o.max[2] + eps
            && self.max[2] >= o.min[2] - eps
    }
    fn longest_axis(&self) -> usize {
        let dx = self.max[0] - self.min[0];
        let dy = self.max[1] - self.min[1];
        let dz = self.max[2] - self.min[2];
        if dx >= dy && dx >= dz {
            0
        } else if dy >= dz {
            1
        } else {
            2
        }
    }
    fn center_axis(&self, axis: usize) -> f32 {
        (self.min[axis] + self.max[axis]) * 0.5
    }
}

// ---------------------------------------------------------------------------
// Fast flat AABB BVH

struct BvhNode {
    aabb: Aabb,
    left: u32,
    right: u32,
    first: u32,
    count: u32,
}

#[derive(Clone, Debug)]
struct AllowedContact {
    partner: String,
    max_depth: Option<f32>,
    reason: Option<String>,
}

struct PrimMesh {
    name: String,
    tris: Vec<[V3; 3]>,
    tri_aabbs: Vec<Aabb>,
    tri_order: Vec<u32>,
    nodes: Vec<BvhNode>,
    is_closed: bool,
    allowed_contacts: Vec<AllowedContact>,
}

fn quantize_v3(p: V3) -> [i64; 3] {
    [
        (p[0] * 100_000.0).round() as i64,
        (p[1] * 100_000.0).round() as i64,
        (p[2] * 100_000.0).round() as i64,
    ]
}

/// Checks whether every undirected edge (by quantized 3D position) is shared by at least
/// two triangles, distinguishing watertight closed solids from open/thin sheets.
fn compute_is_closed(tris: &[[V3; 3]]) -> bool {
    if tris.len() < 4 {
        return false;
    }
    let mut edge_counts: HashMap<([i64; 3], [i64; 3]), u32> = HashMap::with_capacity(tris.len() * 2);
    for tri in tris {
        let q = [quantize_v3(tri[0]), quantize_v3(tri[1]), quantize_v3(tri[2])];
        for &(i0, i1) in &[(0usize, 1usize), (1, 2), (2, 0)] {
            let key = if q[i0] <= q[i1] {
                (q[i0], q[i1])
            } else {
                (q[i1], q[i0])
            };
            *edge_counts.entry(key).or_insert(0) += 1;
        }
    }
    edge_counts.values().all(|&c| c >= 2)
}

impl PrimMesh {
    fn build(name: String, tris: Vec<[V3; 3]>, allowed_contacts: Vec<AllowedContact>) -> Self {
        let tri_aabbs: Vec<Aabb> = tris.iter().map(Aabb::from_tri).collect();
        let mut tri_order: Vec<u32> = (0..tris.len() as u32).collect();
        let mut nodes = Vec::with_capacity(tris.len().max(1) * 2);
        if !tris.is_empty() {
            build_bvh_node(&tri_aabbs, &mut tri_order, 0, tris.len(), &mut nodes);
        }
        let is_closed = compute_is_closed(&tris);
        Self { name, tris, tri_aabbs, tri_order, nodes, is_closed, allowed_contacts }
    }
    fn root_aabb(&self) -> Aabb {
        self.nodes.first().map(|n| n.aabb).unwrap_or_else(Aabb::empty)
    }
}

fn build_bvh_node(
    aabbs: &[Aabb],
    order: &mut [u32],
    start: usize,
    end: usize,
    nodes: &mut Vec<BvhNode>,
) -> u32 {
    let mut bounds = Aabb::empty();
    for &idx in &order[start..end] {
        bounds.expand_box(&aabbs[idx as usize]);
    }
    let node_idx = nodes.len() as u32;
    nodes.push(BvhNode {
        aabb: bounds,
        left: 0,
        right: 0,
        first: start as u32,
        count: (end - start) as u32,
    });
    let count = end - start;
    if count <= 8 {
        return node_idx;
    }
    let axis = bounds.longest_axis();
    let mid = start + count / 2;
    order[start..end].select_nth_unstable_by(mid - start, |&a, &b| {
        aabbs[a as usize]
            .center_axis(axis)
            .partial_cmp(&aabbs[b as usize].center_axis(axis))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let left = build_bvh_node(aabbs, order, start, mid, nodes);
    let right = build_bvh_node(aabbs, order, mid, end, nodes);
    nodes[node_idx as usize].left = left;
    nodes[node_idx as usize].right = right;
    nodes[node_idx as usize].count = 0;
    node_idx
}

// ---------------------------------------------------------------------------
// Narrow-phase triangle-triangle intersection (shared-vertex & eps safe)

#[inline]
fn shares_vertex(a: &[V3; 3], b: &[V3; 3], eps_sq: f32) -> bool {
    for pa in a {
        for pb in b {
            if v_len_sq(v_sub(*pa, *pb)) <= eps_sq {
                return true;
            }
        }
    }
    false
}

/// Returns `Some((sample_point, penetration_estimate))` if non-adjacent triangles strictly cross.
fn tri_tri_intersect(a: &[V3; 3], b: &[V3; 3]) -> Option<(V3, f32)> {
    const EPS: f32 = 1e-6;
    if shares_vertex(a, b, 1e-10) {
        return None;
    }
    // Plane of triangle A
    let na = v_cross(v_sub(a[1], a[0]), v_sub(a[2], a[0]));
    let na_len = v_len_sq(na).sqrt();
    if na_len < 1e-10 {
        return None;
    }
    let da = [
        v_dot(na, v_sub(b[0], a[0])) / na_len,
        v_dot(na, v_sub(b[1], a[0])) / na_len,
        v_dot(na, v_sub(b[2], a[0])) / na_len,
    ];
    if (da[0] >= -EPS && da[1] >= -EPS && da[2] >= -EPS)
        || (da[0] <= EPS && da[1] <= EPS && da[2] <= EPS)
    {
        return None;
    }
    // Plane of triangle B
    let nb = v_cross(v_sub(b[1], b[0]), v_sub(b[2], b[0]));
    let nb_len = v_len_sq(nb).sqrt();
    if nb_len < 1e-10 {
        return None;
    }
    let db = [
        v_dot(nb, v_sub(a[0], b[0])) / nb_len,
        v_dot(nb, v_sub(a[1], b[0])) / nb_len,
        v_dot(nb, v_sub(a[2], b[0])) / nb_len,
    ];
    if (db[0] >= -EPS && db[1] >= -EPS && db[2] >= -EPS)
        || (db[0] <= EPS && db[1] <= EPS && db[2] <= EPS)
    {
        return None;
    }
    // Segment-triangle crossing check in both directions (clean & exact)
    let mut best: Option<(V3, f32)> = None;
    let check_edges = |tri_s: &[V3; 3], dists: [f32; 3], tri_t: &[V3; 3], best: &mut Option<(V3, f32)>| {
        for &(i0, i1) in &[(0usize, 1usize), (1, 2), (2, 0)] {
            let s0 = dists[i0];
            let s1 = dists[i1];
            if (s0 > EPS && s1 < -EPS) || (s0 < -EPS && s1 > EPS) {
                let t = s0 / (s0 - s1);
                let p = [
                    tri_s[i0][0] + (tri_s[i1][0] - tri_s[i0][0]) * t,
                    tri_s[i0][1] + (tri_s[i1][1] - tri_s[i0][1]) * t,
                    tri_s[i0][2] + (tri_s[i1][2] - tri_s[i0][2]) * t,
                ];
                if point_in_tri(p, tri_t) {
                    let depth = s0.abs().min(s1.abs());
                    if best.map_or(true, |(_, d)| depth > d) {
                        *best = Some((p, depth));
                    }
                }
            }
        }
    };
    check_edges(b, da, a, &mut best);
    check_edges(a, db, b, &mut best);
    best
}

fn point_in_tri(p: V3, t: &[V3; 3]) -> bool {
    let e0 = v_sub(t[1], t[0]);
    let e1 = v_sub(t[2], t[0]);
    let ep = v_sub(p, t[0]);
    let d00 = v_dot(e0, e0);
    let d01 = v_dot(e0, e1);
    let d11 = v_dot(e1, e1);
    let d20 = v_dot(ep, e0);
    let d21 = v_dot(ep, e1);
    let denom = d00 * d11 - d01 * d01;
    if denom.abs() < 1e-12 {
        return false;
    }
    let v = (d11 * d20 - d01 * d21) / denom;
    let w = (d00 * d21 - d01 * d20) / denom;
    const TOL: f32 = 1e-5;
    v >= -TOL && w >= -TOL && (v + w) <= 1.0 + TOL
}

struct OverlapStats {
    pairs: usize,
    max_depth: f32,
    sample: V3,
}

fn check_self_bvh(a: &PrimMesh, min_depth: f32) -> Option<OverlapStats> {
    if a.nodes.is_empty() {
        return None;
    }
    let mut stack = vec![(0u32, 0u32)];
    let mut pairs = 0usize;
    let mut max_depth = 0.0f32;
    let mut sample = [0.0f32; 3];
    while let Some((ia, ib)) = stack.pop() {
        let na = &a.nodes[ia as usize];
        let nb = &a.nodes[ib as usize];
        if !na.aabb.overlaps(&nb.aabb, 0.0) {
            continue;
        }
        if na.count > 0 && nb.count > 0 {
            let slice_a = &a.tri_order[na.first as usize..(na.first + na.count) as usize];
            let slice_b = &a.tri_order[nb.first as usize..(nb.first + nb.count) as usize];
            for &ta_idx in slice_a {
                let ab_a = &a.tri_aabbs[ta_idx as usize];
                let ta = &a.tris[ta_idx as usize];
                for &tb_idx in slice_b {
                    if ia == ib && tb_idx <= ta_idx {
                        continue;
                    }
                    if ta_idx == tb_idx || !ab_a.overlaps(&a.tri_aabbs[tb_idx as usize], 0.0) {
                        continue;
                    }
                    if let Some((pt, depth)) = tri_tri_intersect(ta, &a.tris[tb_idx as usize]) {
                        if depth >= min_depth {
                            pairs += 1;
                            if depth > max_depth {
                                max_depth = depth;
                                sample = pt;
                            }
                        }
                    }
                }
            }
        } else if ia == ib {
            let l = na.left;
            let r = na.right;
            stack.push((l, l));
            stack.push((r, r));
            stack.push((l, r));
        } else if nb.count > 0 || (na.count == 0 && (na.aabb.max[0] - na.aabb.min[0]) >= (nb.aabb.max[0] - nb.aabb.min[0])) {
            stack.push((na.left, ib));
            stack.push((na.right, ib));
        } else {
            stack.push((ia, nb.left));
            stack.push((ia, nb.right));
        }
    }
    if pairs > 0 {
        Some(OverlapStats { pairs, max_depth, sample })
    } else {
        None
    }
}

fn check_pair_bvh(a: &PrimMesh, b: &PrimMesh, min_depth: f32) -> Option<OverlapStats> {
    if a.nodes.is_empty() || b.nodes.is_empty() {
        return None;
    }
    if !a.root_aabb().overlaps(&b.root_aabb(), 0.0) {
        return None;
    }
    let mut stack = vec![(0u32, 0u32)];
    let mut pairs = 0usize;
    let mut max_depth = 0.0f32;
    let mut sample = [0.0f32; 3];
    while let Some((ia, ib)) = stack.pop() {
        let na = &a.nodes[ia as usize];
        let nb = &b.nodes[ib as usize];
        if !na.aabb.overlaps(&nb.aabb, 0.0) {
            continue;
        }
        if na.count > 0 && nb.count > 0 {
            for &ta_idx in &a.tri_order[na.first as usize..(na.first + na.count) as usize] {
                let ab_a = &a.tri_aabbs[ta_idx as usize];
                let ta = &a.tris[ta_idx as usize];
                for &tb_idx in &b.tri_order[nb.first as usize..(nb.first + nb.count) as usize] {
                    if !ab_a.overlaps(&b.tri_aabbs[tb_idx as usize], 0.0) {
                        continue;
                    }
                    if let Some((pt, depth)) = tri_tri_intersect(ta, &b.tris[tb_idx as usize]) {
                        if depth >= min_depth {
                            pairs += 1;
                            if depth > max_depth {
                                max_depth = depth;
                                sample = pt;
                            }
                        }
                    }
                }
            }
        } else if nb.count > 0 || (na.count == 0 && (na.aabb.max[0] - na.aabb.min[0]) >= (nb.aabb.max[0] - nb.aabb.min[0])) {
            stack.push((na.left, ib));
            stack.push((na.right, ib));
        } else {
            stack.push((ia, nb.left));
            stack.push((ia, nb.right));
        }
    }
    if pairs > 0 {
        Some(OverlapStats { pairs, max_depth, sample })
    } else {
        None
    }
}

#[inline]
fn aabb_dist2(a: &Aabb, b: &Aabb) -> f32 {
    let mut sum = 0.0f32;
    for k in 0..3 {
        let d = if a.max[k] < b.min[k] {
            b.min[k] - a.max[k]
        } else if b.max[k] < a.min[k] {
            a.min[k] - b.max[k]
        } else {
            0.0
        };
        sum += d * d;
    }
    sum
}

/// Exact squared distance from point `p` to triangle `[a, b, c]` (Ericson, RTCD 5.1.5).
#[inline]
fn point_tri_dist2(p: V3, tri: &[V3; 3]) -> f32 {
    let a = tri[0];
    let b = tri[1];
    let c = tri[2];
    let ab = v_sub(b, a);
    let ac = v_sub(c, a);
    let ap = v_sub(p, a);
    let d1 = v_dot(ab, ap);
    let d2 = v_dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return v_len_sq(ap);
    }

    let bp = v_sub(p, b);
    let d3 = v_dot(ab, bp);
    let d4 = v_dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return v_len_sq(bp);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        let closest = [a[0] + ab[0] * v, a[1] + ab[1] * v, a[2] + ab[2] * v];
        return v_len_sq(v_sub(p, closest));
    }

    let cp = v_sub(p, c);
    let d5 = v_dot(ab, cp);
    let d6 = v_dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return v_len_sq(cp);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        let closest = [a[0] + ac[0] * w, a[1] + ac[1] * w, a[2] + ac[2] * w];
        return v_len_sq(v_sub(p, closest));
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        let bc = v_sub(c, b);
        let closest = [b[0] + bc[0] * w, b[1] + bc[1] * w, b[2] + bc[2] * w];
        return v_len_sq(v_sub(p, closest));
    }

    let denom = va + vb + vc;
    if denom <= 1e-20 {
        return v_len_sq(ap);
    }
    let inv = 1.0 / denom;
    let v = vb * inv;
    let w = vc * inv;
    let closest = [
        a[0] + ab[0] * v + ac[0] * w,
        a[1] + ab[1] * v + ac[1] * w,
        a[2] + ab[2] * v + ac[2] * w,
    ];
    v_len_sq(v_sub(p, closest))
}

/// BVH branch-and-bound lower-bounded closest vertex-to-triangle squared distance
/// between meshes `a` and `b`. Updates and returns the improved `best_dist2`.
fn min_dist2_bvh(a: &PrimMesh, b: &PrimMesh, mut best_dist2: f32) -> f32 {
    if a.nodes.is_empty() || b.nodes.is_empty() {
        return best_dist2;
    }
    let root_d2 = aabb_dist2(&a.root_aabb(), &b.root_aabb());
    if root_d2 >= best_dist2 {
        return best_dist2;
    }
    // (lower_bound_dist2, node_a, node_b)
    let mut stack = vec![(root_d2, 0u32, 0u32)];
    while let Some((lb, ia, ib)) = stack.pop() {
        if lb >= best_dist2 {
            continue;
        }
        let na = &a.nodes[ia as usize];
        let nb = &b.nodes[ib as usize];
        if na.count > 0 && nb.count > 0 {
            for &ta_idx in &a.tri_order[na.first as usize..(na.first + na.count) as usize] {
                let ta = &a.tris[ta_idx as usize];
                for &tb_idx in &b.tri_order[nb.first as usize..(nb.first + nb.count) as usize] {
                    if aabb_dist2(&a.tri_aabbs[ta_idx as usize], &b.tri_aabbs[tb_idx as usize])
                        >= best_dist2
                    {
                        continue;
                    }
                    let tb = &b.tris[tb_idx as usize];
                    for &pa in ta {
                        let d2 = point_tri_dist2(pa, tb);
                        if d2 < best_dist2 {
                            best_dist2 = d2;
                        }
                    }
                    for &pb in tb {
                        let d2 = point_tri_dist2(pb, ta);
                        if d2 < best_dist2 {
                            best_dist2 = d2;
                        }
                    }
                }
            }
        } else if nb.count > 0
            || (na.count == 0
                && (na.aabb.max[0] - na.aabb.min[0]) >= (nb.aabb.max[0] - nb.aabb.min[0]))
        {
            let dl = aabb_dist2(&a.nodes[na.left as usize].aabb, &nb.aabb);
            let dr = aabb_dist2(&a.nodes[na.right as usize].aabb, &nb.aabb);
            if dl < dr {
                if dr < best_dist2 {
                    stack.push((dr, na.right, ib));
                }
                if dl < best_dist2 {
                    stack.push((dl, na.left, ib));
                }
            } else {
                if dl < best_dist2 {
                    stack.push((dl, na.left, ib));
                }
                if dr < best_dist2 {
                    stack.push((dr, na.right, ib));
                }
            }
        } else {
            let dl = aabb_dist2(&na.aabb, &b.nodes[nb.left as usize].aabb);
            let dr = aabb_dist2(&na.aabb, &b.nodes[nb.right as usize].aabb);
            if dl < dr {
                if dr < best_dist2 {
                    stack.push((dr, ia, nb.right));
                }
                if dl < best_dist2 {
                    stack.push((dl, ia, nb.left));
                }
            } else {
                if dl < best_dist2 {
                    stack.push((dl, ia, nb.left));
                }
                if dr < best_dist2 {
                    stack.push((dr, ia, nb.right));
                }
            }
        }
    }
    best_dist2
}

// ---------------------------------------------------------------------------
// GLB binary loader

fn read_u32_le(bytes: &[u8], off: usize) -> Option<u32> {
    let s = bytes.get(off..off + 4)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}
fn read_u16_le(bytes: &[u8], off: usize) -> Option<u16> {
    let s = bytes.get(off..off + 2)?;
    Some(u16::from_le_bytes([s[0], s[1]]))
}
fn read_f32_le(bytes: &[u8], off: usize) -> Option<f32> {
    let s = bytes.get(off..off + 4)?;
    Some(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_accessor_positions(gltf: &Json, bin: &[u8], idx: usize) -> Option<Vec<V3>> {
    let acc = gltf.get("accessors")?.as_arr()?.get(idx)?;
    let bv_idx = acc.get("bufferView")?.as_usize()?;
    let bv = gltf.get("bufferViews")?.as_arr()?.get(bv_idx)?;
    let count = acc.get("count")?.as_usize()?;
    let base = bv.get("byteOffset").and_then(Json::as_usize).unwrap_or(0)
        + acc.get("byteOffset").and_then(Json::as_usize).unwrap_or(0);
    let stride = bv.get("byteStride").and_then(Json::as_usize).unwrap_or(12);
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let o = base + i * stride;
        out.push([read_f32_le(bin, o)?, read_f32_le(bin, o + 4)?, read_f32_le(bin, o + 8)?]);
    }
    Some(out)
}

fn read_accessor_indices(gltf: &Json, bin: &[u8], idx: usize) -> Option<Vec<usize>> {
    let acc = gltf.get("accessors")?.as_arr()?.get(idx)?;
    let bv_idx = acc.get("bufferView")?.as_usize()?;
    let bv = gltf.get("bufferViews")?.as_arr()?.get(bv_idx)?;
    let count = acc.get("count")?.as_usize()?;
    let comp_ty = acc.get("componentType")?.as_usize()?;
    let base = bv.get("byteOffset").and_then(Json::as_usize).unwrap_or(0)
        + acc.get("byteOffset").and_then(Json::as_usize).unwrap_or(0);
    let mut out = Vec::with_capacity(count);
    match comp_ty {
        5121 => {
            for i in 0..count {
                out.push(*bin.get(base + i)? as usize);
            }
        }
        5123 => {
            for i in 0..count {
                out.push(read_u16_le(bin, base + i * 2)? as usize);
            }
        }
        5125 => {
            for i in 0..count {
                out.push(read_u32_le(bin, base + i * 4)? as usize);
            }
        }
        _ => return None,
    }
    Some(out)
}

fn node_local_matrix(node: &Json) -> Mat4 {
    if let Some(arr) = node.get("matrix").and_then(Json::as_arr)
        && arr.len() == 16
    {
        let mut m = [0.0f32; 16];
        for i in 0..16 {
            m[i] = arr[i].as_f64().unwrap_or(0.0) as f32;
        }
        return m;
    }
    let t = node
        .get("translation")
        .and_then(Json::as_arr)
        .filter(|a| a.len() == 3)
        .map(|a| [a[0].as_f64().unwrap_or(0.0) as f32, a[1].as_f64().unwrap_or(0.0) as f32, a[2].as_f64().unwrap_or(0.0) as f32])
        .unwrap_or([0.0, 0.0, 0.0]);
    let q = node
        .get("rotation")
        .and_then(Json::as_arr)
        .filter(|a| a.len() == 4)
        .map(|a| [a[0].as_f64().unwrap_or(0.0) as f32, a[1].as_f64().unwrap_or(0.0) as f32, a[2].as_f64().unwrap_or(0.0) as f32, a[3].as_f64().unwrap_or(1.0) as f32])
        .unwrap_or([0.0, 0.0, 0.0, 1.0]);
    let s = node
        .get("scale")
        .and_then(Json::as_arr)
        .filter(|a| a.len() == 3)
        .map(|a| [a[0].as_f64().unwrap_or(1.0) as f32, a[1].as_f64().unwrap_or(1.0) as f32, a[2].as_f64().unwrap_or(1.0) as f32])
        .unwrap_or([1.0, 1.0, 1.0]);
    mat4_from_trs(t, q, s)
}

fn read_accessor_mat4(gltf: &Json, bin: &[u8], idx: usize) -> Option<Vec<Mat4>> {
    let acc = gltf.get("accessors")?.as_arr()?.get(idx)?;
    let bv_idx = acc.get("bufferView")?.as_usize()?;
    let bv = gltf.get("bufferViews")?.as_arr()?.get(bv_idx)?;
    let count = acc.get("count")?.as_usize()?;
    let base = bv.get("byteOffset").and_then(Json::as_usize).unwrap_or(0)
        + acc.get("byteOffset").and_then(Json::as_usize).unwrap_or(0);
    let stride = bv.get("byteStride").and_then(Json::as_usize).unwrap_or(64);
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let o = base + i * stride;
        let mut m = [0.0f32; 16];
        for k in 0..16 {
            m[k] = read_f32_le(bin, o + k * 4)?;
        }
        out.push(m);
    }
    Some(out)
}

fn read_accessor_joints(gltf: &Json, bin: &[u8], idx: usize) -> Option<Vec<[usize; 4]>> {
    let acc = gltf.get("accessors")?.as_arr()?.get(idx)?;
    let bv_idx = acc.get("bufferView")?.as_usize()?;
    let bv = gltf.get("bufferViews")?.as_arr()?.get(bv_idx)?;
    let count = acc.get("count")?.as_usize()?;
    let comp_ty = acc.get("componentType")?.as_usize()?;
    let base = bv.get("byteOffset").and_then(Json::as_usize).unwrap_or(0)
        + acc.get("byteOffset").and_then(Json::as_usize).unwrap_or(0);
    let mut out = Vec::with_capacity(count);
    match comp_ty {
        5121 => {
            let stride = bv.get("byteStride").and_then(Json::as_usize).unwrap_or(4);
            for i in 0..count {
                let o = base + i * stride;
                out.push([
                    *bin.get(o)? as usize,
                    *bin.get(o + 1)? as usize,
                    *bin.get(o + 2)? as usize,
                    *bin.get(o + 3)? as usize,
                ]);
            }
        }
        5123 => {
            let stride = bv.get("byteStride").and_then(Json::as_usize).unwrap_or(8);
            for i in 0..count {
                let o = base + i * stride;
                out.push([
                    read_u16_le(bin, o)? as usize,
                    read_u16_le(bin, o + 2)? as usize,
                    read_u16_le(bin, o + 4)? as usize,
                    read_u16_le(bin, o + 6)? as usize,
                ]);
            }
        }
        _ => return None,
    }
    Some(out)
}

fn read_accessor_weights(gltf: &Json, bin: &[u8], idx: usize) -> Option<Vec<[f32; 4]>> {
    let acc = gltf.get("accessors")?.as_arr()?.get(idx)?;
    let bv_idx = acc.get("bufferView")?.as_usize()?;
    let bv = gltf.get("bufferViews")?.as_arr()?.get(bv_idx)?;
    let count = acc.get("count")?.as_usize()?;
    let comp_ty = acc.get("componentType")?.as_usize()?;
    let base = bv.get("byteOffset").and_then(Json::as_usize).unwrap_or(0)
        + acc.get("byteOffset").and_then(Json::as_usize).unwrap_or(0);
    let mut out = Vec::with_capacity(count);
    match comp_ty {
        5126 => {
            let stride = bv.get("byteStride").and_then(Json::as_usize).unwrap_or(16);
            for i in 0..count {
                let o = base + i * stride;
                out.push([
                    read_f32_le(bin, o)?,
                    read_f32_le(bin, o + 4)?,
                    read_f32_le(bin, o + 8)?,
                    read_f32_le(bin, o + 12)?,
                ]);
            }
        }
        _ => return None,
    }
    Some(out)
}

fn collect_world_primitives(gltf: &Json, bin: &[u8]) -> Vec<PrimMesh> {
    let nodes = gltf.get("nodes").and_then(Json::as_arr).unwrap_or(&[]);
    let meshes = gltf.get("meshes").and_then(Json::as_arr).unwrap_or(&[]);
    let materials = gltf.get("materials").and_then(Json::as_arr).unwrap_or(&[]);
    let skins = gltf.get("skins").and_then(Json::as_arr).unwrap_or(&[]);

    // Compute world transform for EVERY node first so posed skin joints are exact.
    let mut is_child = vec![false; nodes.len()];
    for node in nodes {
        if let Some(children) = node.get("children").and_then(Json::as_arr) {
            for c in children {
                if let Some(ci) = c.as_usize()
                    && ci < nodes.len()
                {
                    is_child[ci] = true;
                }
            }
        }
    }
    let mut world_mats = vec![mat4_identity(); nodes.len()];
    let mut stack: Vec<(usize, Mat4)> = Vec::new();
    for i in 0..nodes.len() {
        if !is_child[i] {
            stack.push((i, mat4_identity()));
        }
    }
    while let Some((node_idx, parent_m)) = stack.pop() {
        let world_m = mat4_mul(&parent_m, &node_local_matrix(&nodes[node_idx]));
        world_mats[node_idx] = world_m;
        if let Some(children) = nodes[node_idx].get("children").and_then(Json::as_arr) {
            for c in children {
                if let Some(ci) = c.as_usize()
                    && ci < nodes.len()
                {
                    stack.push((ci, world_m));
                }
            }
        }
    }

    // Precompute posed skin matrices: joint_mats[skin_idx][j] = world[joint_node] * ibm[j]
    let mut skin_matrices: Vec<Vec<Mat4>> = Vec::with_capacity(skins.len());
    for skin in skins {
        let joint_nodes: Vec<usize> = skin
            .get("joints")
            .and_then(Json::as_arr)
            .map(|arr| arr.iter().filter_map(Json::as_usize).collect())
            .unwrap_or_default();
        let ibms = skin
            .get("inverseBindMatrices")
            .and_then(Json::as_usize)
            .and_then(|idx| read_accessor_mat4(gltf, bin, idx));
        let mats = joint_nodes
            .iter()
            .enumerate()
            .map(|(j, &node_idx)| {
                let wm = world_mats.get(node_idx).copied().unwrap_or_else(mat4_identity);
                let ibm = ibms
                    .as_ref()
                    .and_then(|v| v.get(j).copied())
                    .unwrap_or_else(mat4_identity);
                mat4_mul(&wm, &ibm)
            })
            .collect();
        skin_matrices.push(mats);
    }

    let mut out = Vec::new();
    for (node_idx, node) in nodes.iter().enumerate() {
        let Some(mesh_idx) = node.get("mesh").and_then(Json::as_usize) else {
            continue;
        };
        let Some(mesh) = meshes.get(mesh_idx) else {
            continue;
        };
        let Some(prims) = mesh.get("primitives").and_then(Json::as_arr) else {
            continue;
        };
        let world_m = world_mats[node_idx];
        let node_skin_mats = node
            .get("skin")
            .and_then(Json::as_usize)
            .and_then(|si| skin_matrices.get(si));

        for (p_idx, prim) in prims.iter().enumerate() {
            let mode = prim.get("mode").and_then(Json::as_usize).unwrap_or(4);
            if mode != 4 {
                continue;
            }
            let mat_idx = prim.get("material").and_then(Json::as_usize);
            let mat = mat_idx.and_then(|mi| materials.get(mi));
            let alpha_mode = mat
                .and_then(|m| m.get("alphaMode"))
                .and_then(Json::as_str)
                .unwrap_or("OPAQUE");
            if alpha_mode == "MASK" || alpha_mode == "BLEND" {
                continue;
            }
            let name = mat
                .and_then(|m| m.get("name"))
                .and_then(Json::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| format!("mesh{mesh_idx}_prim{p_idx}"));
            let Some(attrs) = prim.get("attributes") else {
                continue;
            };
            let Some(pos_idx) = attrs.get("POSITION").and_then(Json::as_usize) else {
                continue;
            };
            let Some(raw_positions) = read_accessor_positions(gltf, bin, pos_idx) else {
                continue;
            };
            let posed_positions: Vec<V3> = if let (Some(jmats), Some(j_idx), Some(w_idx)) = (
                node_skin_mats,
                attrs.get("JOINTS_0").and_then(Json::as_usize),
                attrs.get("WEIGHTS_0").and_then(Json::as_usize),
            ) && let (Some(joints), Some(weights)) = (
                read_accessor_joints(gltf, bin, j_idx),
                read_accessor_weights(gltf, bin, w_idx),
            ) && joints.len() == raw_positions.len()
                && weights.len() == raw_positions.len()
            {
                raw_positions
                    .iter()
                    .zip(joints.iter().zip(weights.iter()))
                    .map(|(&p, (js, ws))| {
                        let mut acc = [0.0f32; 3];
                        let mut wsum = 0.0f32;
                        for k in 0..4 {
                            let w = ws[k];
                            if w <= 1e-6 {
                                continue;
                            }
                            if let Some(m) = jmats.get(js[k]) {
                                let tp = mat4_transform_point(m, p);
                                acc[0] += tp[0] * w;
                                acc[1] += tp[1] * w;
                                acc[2] += tp[2] * w;
                                wsum += w;
                            }
                        }
                        if wsum > 1e-6 {
                            [acc[0] / wsum, acc[1] / wsum, acc[2] / wsum]
                        } else {
                            mat4_transform_point(&world_m, p)
                        }
                    })
                    .collect()
            } else {
                raw_positions
                    .iter()
                    .map(|&p| mat4_transform_point(&world_m, p))
                    .collect()
            };

            let indices = match prim.get("indices").and_then(Json::as_usize) {
                Some(ii) => match read_accessor_indices(gltf, bin, ii) {
                    Some(v) => v,
                    None => continue,
                },
                None => (0..posed_positions.len()).collect(),
            };
            let mut tris = Vec::with_capacity(indices.len() / 3);
            for chunk in indices.chunks_exact(3) {
                tris.push([
                    posed_positions[chunk[0]],
                    posed_positions[chunk[1]],
                    posed_positions[chunk[2]],
                ]);
            }
            let allowed_contacts: Vec<AllowedContact> = mat
                .and_then(|m| m.get("extras"))
                .and_then(|e| e.get("allowed_contacts"))
                .and_then(Json::as_arr)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|entry| {
                            let partner = entry.get("partner").and_then(Json::as_str)?.to_string();
                            let max_depth = entry.get("max_depth").and_then(Json::as_f64).map(|v| v as f32);
                            let reason = entry.get("reason").and_then(Json::as_str).map(str::to_string);
                            Some(AllowedContact { partner, max_depth, reason })
                        })
                        .collect()
                })
                .unwrap_or_default();
            out.push(PrimMesh::build(name, tris, allowed_contacts));
        }
    }
    out
}

fn load_glb(path: &str) -> Result<(Json, Vec<u8>), String> {
    let data = fs::read(path).map_err(|e| format!("failed to read {path}: {e}"))?;
    if data.len() < 12 || read_u32_le(&data, 0) != Some(0x46546C67) || read_u32_le(&data, 4) != Some(2) {
        return Err(format!("{path} is not a valid glTF 2.0 binary (.glb)"));
    }
    let mut off = 12usize;
    let mut json_bytes: Option<&[u8]> = None;
    let mut bin_bytes: Vec<u8> = Vec::new();
    while off + 8 <= data.len() {
        let len = read_u32_le(&data, off).unwrap() as usize;
        let kind = read_u32_le(&data, off + 4).unwrap();
        off += 8;
        let end = (off + len).min(data.len());
        match kind {
            0x4E4F534A => json_bytes = Some(&data[off..end]), // JSON
            0x004E4942 => bin_bytes = data[off..end].to_vec(), // BIN\0
            _ => {}
        }
        off = end;
    }
    let json_str = std::str::from_utf8(json_bytes.ok_or("missing JSON chunk")?)
        .map_err(|_| "JSON chunk is not valid UTF-8")?;
    let gltf = JsonParser::new(json_str).parse_value()?;
    Ok((gltf, bin_bytes))
}

fn write_clip_markers_glb(path: &str, samples: &[[f32; 3]], radius: f32) -> std::io::Result<()> {
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut pmin = [f32::INFINITY; 3];
    let mut pmax = [f32::NEG_INFINITY; 3];

    if samples.is_empty() {
        positions.push([0.0, 0.0, 0.0]);
        pmin = [0.0, 0.0, 0.0];
        pmax = [0.0, 0.0, 0.0];
    } else {
        let oct_verts: [[f32; 3]; 6] = [
            [radius, 0.0, 0.0],
            [-radius, 0.0, 0.0],
            [0.0, radius, 0.0],
            [0.0, -radius, 0.0],
            [0.0, 0.0, radius],
            [0.0, 0.0, -radius],
        ];
        let oct_tris: [[u32; 3]; 8] = [
            [0, 2, 4], [4, 2, 1], [1, 2, 5], [5, 2, 0],
            [4, 3, 0], [1, 3, 4], [5, 3, 1], [0, 3, 5],
        ];
        for s in samples {
            let base = positions.len() as u32;
            for v in oct_verts {
                let p = [s[0] + v[0], s[1] + v[1], s[2] + v[2]];
                for k in 0..3 {
                    pmin[k] = pmin[k].min(p[k]);
                    pmax[k] = pmax[k].max(p[k]);
                }
                positions.push(p);
            }
            for t in oct_tris {
                indices.push(base + t[0]);
                indices.push(base + t[1]);
                indices.push(base + t[2]);
            }
        }
    }

    let mut bin: Vec<u8> = Vec::with_capacity(positions.len() * 12 + indices.len() * 4);
    for p in &positions {
        for c in p {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let idx_offset = bin.len();
    for idx in &indices {
        bin.extend_from_slice(&idx.to_le_bytes());
    }
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }

    let json_str = if indices.is_empty() {
        format!(
            r#"{{"asset":{{"version":"2.0","generator":"glb-audit"}},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0,"name":"ClipMarkers"}}],"meshes":[{{"name":"ClipMarkers","primitives":[]}}],"buffers":[{{"byteLength":{}}}]}}"#,
            bin.len()
        )
    } else {
        format!(
            r#"{{"asset":{{"version":"2.0","generator":"glb-audit"}},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0,"name":"ClipMarkers"}}],"materials":[{{"name":"ClipMarker","pbrMetallicRoughness":{{"baseColorFactor":[1.0,0.08,0.22,1.0],"metallicFactor":0.0,"roughnessFactor":0.4}},"emissiveFactor":[1.0,0.08,0.22]}}],"meshes":[{{"name":"ClipMarkers","primitives":[{{"attributes":{{"POSITION":0}},"indices":1,"material":0}}]}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":{},"type":"VEC3","min":[{:.6},{:.6},{:.6}],"max":[{:.6},{:.6},{:.6}]}},{{"bufferView":1,"componentType":5125,"count":{},"type":"SCALAR"}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":{},"target":34962}},{{"buffer":0,"byteOffset":{},"byteLength":{},"target":34963}}],"buffers":[{{"byteLength":{}}}]}}"#,
            positions.len(),
            pmin[0], pmin[1], pmin[2],
            pmax[0], pmax[1], pmax[2],
            indices.len(),
            idx_offset,
            idx_offset,
            indices.len() * 4,
            bin.len()
        )
    };
    let mut json_bytes = json_str.into_bytes();
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&0x46546C67u32.to_le_bytes()); // "glTF"
    out.extend_from_slice(&2u32.to_le_bytes()); // version 2
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F534Au32.to_le_bytes()); // "JSON"
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E4942u32.to_le_bytes()); // "BIN\0"
    out.extend_from_slice(&bin);
    std::fs::write(path, out)
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut model_path: Option<String> = None;
    let mut ignore_pairs: HashSet<(String, String)> = HashSet::new();
    let mut part_filter: HashSet<String> = HashSet::new();
    let mut min_depth = 0.0f32;
    let mut contact_tol = 0.008f32;
    let mut gap_tol = 0.015f32;
    let mut check_attached = false;
    let mut self_overlap = false;
    let mut sort_depth = false;
    let mut summary = false;
    let mut quiet = false;
    let mut json_out = false;
    let mut compare_path: Option<String> = None;
    let mut markers_glb_path: Option<String> = None;
    let mut marker_radius: f32 = 0.015;
    let usage = "Usage: glb-audit.rs <model.glb> [--part NAME]... [--ignore-pair A,B] [--self-overlap] [--check-attached] [--gap-tol G] [--min-depth D] [--contact-tol T] [--sort-depth] [--summary] [--compare BASELINE.json] [--markers-glb OUT.glb] [--marker-radius R] [--quiet] [--json]";
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--part" => {
                i += 1;
                if let Some(raw) = args.get(i) {
                    for name in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                        part_filter.insert(name.to_string());
                    }
                } else {
                    eprintln!("error: --part expects a primitive/part name");
                    return ExitCode::FAILURE;
                }
            }
            "--ignore-pair" => {
                i += 1;
                if let Some(raw) = args.get(i)
                    && let Some((a, b)) = raw.split_once(',')
                {
                    let (a, b) = (a.trim().to_string(), b.trim().to_string());
                    ignore_pairs.insert((a.clone(), b.clone()));
                    ignore_pairs.insert((b, a));
                } else {
                    eprintln!("error: --ignore-pair expects A,B");
                    return ExitCode::FAILURE;
                }
            }
            "--min-depth" => {
                i += 1;
                match args.get(i).and_then(|s| s.parse::<f32>().ok()) {
                    Some(v) if v >= 0.0 => min_depth = v,
                    _ => {
                        eprintln!("error: --min-depth expects a non-negative float");
                        return ExitCode::FAILURE;
                    }
                }
            }
            "--contact-tol" => {
                i += 1;
                match args.get(i).and_then(|s| s.parse::<f32>().ok()) {
                    Some(v) if v >= 0.0 => contact_tol = v,
                    _ => {
                        eprintln!("error: --contact-tol expects a non-negative float");
                        return ExitCode::FAILURE;
                    }
                }
            }
            "--self-overlap" => self_overlap = true,
            "--sort-depth" => sort_depth = true,
            "--summary" => summary = true,
            "--check-attached" => check_attached = true,
            "--gap-tol" => {
                i += 1;
                match args.get(i).and_then(|s| s.parse::<f32>().ok()) {
                    Some(v) if v >= 0.0 => gap_tol = v,
                    _ => {
                        eprintln!("error: --gap-tol expects a non-negative float");
                        return ExitCode::FAILURE;
                    }
                }
            }
            "--compare" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    compare_path = Some(p.to_string());
                } else {
                    eprintln!("error: --compare expects a baseline JSON path");
                    return ExitCode::FAILURE;
                }
            }
            "--markers-glb" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    markers_glb_path = Some(p.to_string());
                } else {
                    eprintln!("error: --markers-glb expects an output .glb path");
                    return ExitCode::FAILURE;
                }
            }
            "--marker-radius" => {
                i += 1;
                if let Some(raw) = args.get(i)
                    && let Ok(val) = raw.parse::<f32>()
                    && val > 0.0
                {
                    marker_radius = val;
                } else {
                    eprintln!("error: --marker-radius expects a positive float");
                    return ExitCode::FAILURE;
                }
            }
            "--quiet" => quiet = true,
            "--json" => {
                json_out = true;
                quiet = true;
            }
            "-h" | "--help" => {
                eprintln!("{usage}");
                return ExitCode::SUCCESS;
            }
            other if model_path.is_none() => model_path = Some(other.to_string()),
            other => {
                eprintln!("error: unexpected argument: {other}");
                return ExitCode::FAILURE;
            }
        }
        i += 1;
    }
    let Some(path) = model_path else {
        eprintln!("{usage}");
        return ExitCode::FAILURE;
    };

    let t0 = std::time::Instant::now();
    let (gltf, bin) = match load_glb(&path) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let prims = collect_world_primitives(&gltf, &bin);
    let total_tris: usize = prims.iter().map(|p| p.tris.len()).sum();
    if !quiet {
        println!(
            "glb-audit: {path} ({} opaque primitives, {total_tris} triangles)",
            prims.len()
        );
    }

    let json_esc = |s: &str| -> String {
        let mut out = String::with_capacity(s.len());
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c => out.push(c),
            }
        }
        out
    };
    struct Finding {
        is_self: bool,
        is_clip: bool,
        is_allowed: bool,
        allowed_max_depth: Option<f32>,
        allowed_exceeded: bool,
        reason: Option<String>,
        a: String,
        a_kind: &'static str,
        b: String,
        b_kind: &'static str,
        pairs: usize,
        max_depth: f32,
        sample: [f32; 3],
    }
    let find_allowed = |a: &PrimMesh, b: &PrimMesh| -> Option<(Option<f32>, Option<String>)> {
        let from_a = a.allowed_contacts.iter().find(|c| c.partner == b.name);
        let from_b = b.allowed_contacts.iter().find(|c| c.partner == a.name);
        match (from_a, from_b) {
            (None, None) => None,
            (Some(x), None) => Some((x.max_depth, x.reason.clone())),
            (None, Some(y)) => Some((y.max_depth, y.reason.clone())),
            (Some(x), Some(y)) => {
                let max_depth = match (x.max_depth, y.max_depth) {
                    (Some(da), Some(db)) => Some(da.min(db)),
                    (Some(da), None) => Some(da),
                    (None, Some(db)) => Some(db),
                    (None, None) => None,
                };
                let reason = x.reason.clone().or_else(|| y.reason.clone());
                Some((max_depth, reason))
            }
        }
    };
    let mut findings: Vec<Finding> = Vec::new();
    let mut json_attachments: Vec<String> = Vec::new();

    let mut clips = 0usize;
    let mut contacts = 0usize;
    let mut allowed = 0usize;
    let mut pairs_checked = 0usize;
    for a_idx in 0..prims.len() {
        for b_idx in (a_idx + 1)..prims.len() {
            let a = &prims[a_idx];
            let b = &prims[b_idx];
            if !part_filter.is_empty() && !part_filter.contains(&a.name) && !part_filter.contains(&b.name) {
                continue;
            }
            if ignore_pairs.contains(&(a.name.clone(), b.name.clone())) {
                continue;
            }
            if !a.root_aabb().overlaps(&b.root_aabb(), 0.0) {
                continue;
            }
            pairs_checked += 1;
            if let Some(stats) = check_pair_bvh(a, b, min_depth) {
                let kind_a = if a.is_closed { "closed" } else { "sheet" };
                let kind_b = if b.is_closed { "closed" } else { "sheet" };
                let (is_allowed, is_clip, allowed_max_depth, allowed_exceeded, reason) =
                    if let Some((ceiling, why)) = find_allowed(a, b) {
                        if let Some(lim) = ceiling
                            && stats.max_depth > lim
                        {
                            (false, true, Some(lim), true, why)
                        } else {
                            (true, false, ceiling, false, why)
                        }
                    } else {
                        (false, stats.max_depth >= contact_tol, None, false, None)
                    };
                if is_allowed {
                    allowed += 1;
                } else if is_clip {
                    clips += 1;
                } else {
                    contacts += 1;
                }
                findings.push(Finding {
                    is_self: false,
                    is_clip,
                    is_allowed,
                    allowed_max_depth,
                    allowed_exceeded,
                    reason,
                    a: a.name.clone(),
                    a_kind: kind_a,
                    b: b.name.clone(),
                    b_kind: kind_b,
                    pairs: stats.pairs,
                    max_depth: stats.max_depth,
                    sample: stats.sample,
                });
            }
        }
    }

    if self_overlap {
        for prim in &prims {
            if !part_filter.is_empty() && !part_filter.contains(&prim.name) {
                continue;
            }
            if ignore_pairs.contains(&(prim.name.clone(), prim.name.clone())) {
                continue;
            }
            pairs_checked += 1;
            if let Some(stats) = check_self_bvh(prim, min_depth) {
                let kind = if prim.is_closed { "closed" } else { "sheet" };
                let (is_allowed, is_clip, allowed_max_depth, allowed_exceeded, reason) =
                    if let Some((ceiling, why)) = find_allowed(prim, prim) {
                        if let Some(lim) = ceiling
                            && stats.max_depth > lim
                        {
                            (false, true, Some(lim), true, why)
                        } else {
                            (true, false, ceiling, false, why)
                        }
                    } else {
                        (false, stats.max_depth >= contact_tol, None, false, None)
                    };
                if is_allowed {
                    allowed += 1;
                } else if is_clip {
                    clips += 1;
                } else {
                    contacts += 1;
                }
                findings.push(Finding {
                    is_self: true,
                    is_clip,
                    is_allowed,
                    allowed_max_depth,
                    allowed_exceeded,
                    reason,
                    a: prim.name.clone(),
                    a_kind: kind,
                    b: prim.name.clone(),
                    b_kind: kind,
                    pairs: stats.pairs,
                    max_depth: stats.max_depth,
                    sample: stats.sample,
                });
            }
        }
    }

    if sort_depth {
        findings.sort_by(|x, y| y.max_depth.total_cmp(&x.max_depth));
    }

    let mut json_findings: Vec<String> = Vec::with_capacity(findings.len());
    for f in &findings {
        if json_out {
            let ty = match (f.is_self, f.is_allowed, f.is_clip) {
                (true, true, _) => "self_allowed",
                (false, true, _) => "allowed",
                (false, false, true) => "clip",
                (false, false, false) => "contact",
                (true, false, true) => "self_clip",
                (true, false, false) => "self_contact",
            };
            let mut extra = String::new();
            if let Some(lim) = f.allowed_max_depth {
                if f.allowed_exceeded {
                    extra.push_str(&format!(",\"exceeded_allowed_max_depth\":{lim:.6}"));
                } else {
                    extra.push_str(&format!(",\"allowed_max_depth\":{lim:.6}"));
                }
            }
            if let Some(ref why) = f.reason {
                extra.push_str(&format!(",\"reason\":\"{}\"", json_esc(why)));
            }
            json_findings.push(format!(
                "{{\"type\":\"{ty}\",\"a\":\"{}\",\"a_kind\":\"{}\",\"b\":\"{}\",\"b_kind\":\"{}\",\"pairs\":{},\"max_depth\":{:.6},\"sample\":[{:.6},{:.6},{:.6}]{extra}}}",
                json_esc(&f.a),
                f.a_kind,
                json_esc(&f.b),
                f.b_kind,
                f.pairs,
                f.max_depth,
                f.sample[0],
                f.sample[1],
                f.sample[2]
            ));
        } else if f.is_self {
            if f.is_allowed {
                if !quiet {
                    let mut note_parts: Vec<String> = Vec::new();
                    if let Some(lim) = f.allowed_max_depth {
                        note_parts.push(format!("limit={lim:.4}"));
                    }
                    if let Some(ref why) = f.reason {
                        note_parts.push(why.clone());
                    }
                    let suffix = if note_parts.is_empty() {
                        String::new()
                    } else {
                        format!(" [{}]", note_parts.join(", "))
                    };
                    println!(
                        "SELF-ALLOWED: '{}' [{}] — {} pair(s), max_depth={:.4}, sample=({:.4}, {:.4}, {:.4}){suffix}",
                        f.a, f.a_kind, f.pairs, f.max_depth, f.sample[0], f.sample[1], f.sample[2]
                    );
                }
            } else if f.is_clip {
                let suffix = if f.allowed_exceeded {
                    let lim = f.allowed_max_depth.unwrap_or(0.0);
                    match &f.reason {
                        Some(why) => format!(" [exceeded allowed limit={lim:.4}: {why}]"),
                        None => format!(" [exceeded allowed limit={lim:.4}]"),
                    }
                } else {
                    String::new()
                };
                eprintln!(
                    "SELF-CLIP: '{}' [{}] — {} pair(s), max_depth={:.4}, sample=({:.4}, {:.4}, {:.4}){suffix}",
                    f.a, f.a_kind, f.pairs, f.max_depth, f.sample[0], f.sample[1], f.sample[2]
                );
            } else if !quiet {
                println!(
                    "SELF-CONTACT: '{}' [{}] — {} pair(s), max_depth={:.4}, sample=({:.4}, {:.4}, {:.4})",
                    f.a, f.a_kind, f.pairs, f.max_depth, f.sample[0], f.sample[1], f.sample[2]
                );
            }
        } else if f.is_allowed {
            if !quiet {
                let mut note_parts: Vec<String> = Vec::new();
                if let Some(lim) = f.allowed_max_depth {
                    note_parts.push(format!("limit={lim:.4}"));
                }
                if let Some(ref why) = f.reason {
                    note_parts.push(why.clone());
                }
                let suffix = if note_parts.is_empty() {
                    String::new()
                } else {
                    format!(" [{}]", note_parts.join(", "))
                };
                println!(
                    "ALLOWED: '{}' [{}] vs '{}' [{}] — {} pair(s), max_depth={:.4}, sample=({:.4}, {:.4}, {:.4}){suffix}",
                    f.a, f.a_kind, f.b, f.b_kind, f.pairs, f.max_depth, f.sample[0], f.sample[1], f.sample[2]
                );
            }
        } else if f.is_clip {
            let suffix = if f.allowed_exceeded {
                let lim = f.allowed_max_depth.unwrap_or(0.0);
                match &f.reason {
                    Some(why) => format!(" [exceeded allowed limit={lim:.4}: {why}]"),
                    None => format!(" [exceeded allowed limit={lim:.4}]"),
                }
            } else {
                String::new()
            };
            eprintln!(
                "CLIP: '{}' [{}] vs '{}' [{}] — {} pair(s), max_depth={:.4}, sample=({:.4}, {:.4}, {:.4}){suffix}",
                f.a, f.a_kind, f.b, f.b_kind, f.pairs, f.max_depth, f.sample[0], f.sample[1], f.sample[2]
            );
        } else if !quiet {
            println!(
                "CONTACT: '{}' [{}] vs '{}' [{}] — {} pair(s), max_depth={:.4}, sample=({:.4}, {:.4}, {:.4})",
                f.a, f.a_kind, f.b, f.b_kind, f.pairs, f.max_depth, f.sample[0], f.sample[1], f.sample[2]
            );
        }
    }

    if summary && !json_out && !findings.is_empty() {
        #[derive(Default)]
        struct PartStat {
            clips: usize,
            contacts: usize,
            worst_depth: f32,
            worst_partner: String,
        }
        let mut stats_map: HashMap<String, PartStat> = HashMap::new();
        for f in &findings {
            let mut record = |name: &str, partner: &str| {
                let entry = stats_map.entry(name.to_string()).or_default();
                if f.is_clip { entry.clips += 1; } else { entry.contacts += 1; }
                if f.max_depth > entry.worst_depth {
                    entry.worst_depth = f.max_depth;
                    entry.worst_partner = partner.to_string();
                }
            };
            if f.is_self {
                record(&f.a, "SELF");
            } else {
                record(&f.a, &f.b);
                record(&f.b, &f.a);
            }
        }
        let mut rows: Vec<(String, PartStat)> = stats_map.into_iter().collect();
        rows.sort_by(|x, y| y.1.worst_depth.total_cmp(&x.1.worst_depth));
        println!("Summary by part (worst depth first):");
        for (name, st) in rows {
            println!(
                "  {name:<18} clips={:<3} contacts={:<3} worst={:.4} (vs {})",
                st.clips, st.contacts, st.worst_depth, st.worst_partner
            );
        }
    }

    if let Some(out_path) = markers_glb_path.as_deref() {
        let clip_samples: Vec<[f32; 3]> = findings
            .iter()
            .filter(|f| f.is_clip && !f.is_allowed)
            .map(|f| f.sample)
            .collect();
        if let Err(err) = write_clip_markers_glb(out_path, &clip_samples, marker_radius) {
            eprintln!("error: failed to write markers GLB '{out_path}': {err}");
            return ExitCode::FAILURE;
        }
        if !quiet {
            println!(
                "Wrote {} clip marker(s) (radius={marker_radius:.4}) to {out_path}",
                clip_samples.len()
            );
        }
    }

    if check_attached && prims.len() > 1 {
        let mut floating = 0usize;
        for a_idx in 0..prims.len() {
            let a = &prims[a_idx];
            if a.tris.is_empty() {
                continue;
            }
            let mut best_dist2 = f32::INFINITY;
            let mut best_neighbor = "";
            for b_idx in 0..prims.len() {
                if a_idx == b_idx {
                    continue;
                }
                let b = &prims[b_idx];
                if b.tris.is_empty() {
                    continue;
                }
                let d2 = min_dist2_bvh(a, b, best_dist2);
                if d2 < best_dist2 {
                    best_dist2 = d2;
                    best_neighbor = b.name.as_str();
                }
            }
            let min_dist = best_dist2.sqrt();
            if json_out {
                json_attachments.push(format!(
                    "{{\"part\":\"{}\",\"attached\":{},\"min_dist\":{:.6},\"nearest\":\"{}\"}}",
                    json_esc(&a.name),
                    min_dist <= gap_tol,
                    min_dist,
                    json_esc(best_neighbor)
                ));
            }
            if min_dist > gap_tol {
                floating += 1;
                if !json_out {
                    eprintln!(
                        "DETACHED: '{}' min_dist={:.4} (nearest='{}', gap_tol={:.4})",
                        a.name, min_dist, best_neighbor, gap_tol
                    );
                }
            } else if !quiet {
                println!(
                    "ATTACHED: '{}' min_dist={:.4} (nearest='{}')",
                    a.name, min_dist, best_neighbor
                );
            }
        }
        if floating > 0 {
            clips += floating;
        }
    }

    let mut compare_json = String::new();
    if let Some(ref base_path) = compare_path {
        let base_text = match fs::read_to_string(base_path) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("error: failed to read baseline '{base_path}': {e}");
                return ExitCode::FAILURE;
            }
        };
        let base_val = match JsonParser::new(&base_text).parse_value() {
            Ok(v) => v,
            Err(e) => {
                eprintln!("error: failed to parse baseline JSON '{base_path}': {e}");
                return ExitCode::FAILURE;
            }
        };
        let canon_key = |is_self: bool, a: &str, b: &str| -> (bool, String, String) {
            if is_self {
                (true, a.to_string(), a.to_string())
            } else if a <= b {
                (false, a.to_string(), b.to_string())
            } else {
                (false, b.to_string(), a.to_string())
            }
        };
        let mut base_clips: HashMap<(bool, String, String), (usize, f32)> = HashMap::new();
        if let Some(arr) = base_val.get("findings").and_then(Json::as_arr) {
            for item in arr {
                let ty = item.get("type").and_then(Json::as_str).unwrap_or("");
                if ty != "clip" && ty != "self_clip" {
                    continue;
                }
                let a = item.get("a").and_then(Json::as_str).unwrap_or("");
                let b = item.get("b").and_then(Json::as_str).unwrap_or(a);
                let pairs = item.get("pairs").and_then(Json::as_usize).unwrap_or(0);
                let max_depth = item.get("max_depth").and_then(Json::as_f64).unwrap_or(0.0) as f32;
                base_clips.insert(canon_key(ty == "self_clip", a, b), (pairs, max_depth));
            }
        }
        let mut cur_clips: HashMap<(bool, String, String), (usize, f32)> = HashMap::new();
        for f in &findings {
            if f.is_clip {
                cur_clips.insert(canon_key(f.is_self, &f.a, &f.b), (f.pairs, f.max_depth));
            }
        }
        let mut new_items: Vec<((bool, String, String), usize, f32)> = Vec::new();
        let mut resolved_items: Vec<((bool, String, String), usize, f32)> = Vec::new();
        let mut changed_items: Vec<((bool, String, String), usize, usize, f32, f32)> = Vec::new();
        for (k, &(cp, cd)) in &cur_clips {
            match base_clips.get(k) {
                None => new_items.push((k.clone(), cp, cd)),
                Some(&(bp, bd)) if bp != cp || (cd - bd).abs() >= 0.0005 => {
                    changed_items.push((k.clone(), bp, cp, bd, cd));
                }
                _ => {}
            }
        }
        for (k, &(bp, bd)) in &base_clips {
            if !cur_clips.contains_key(k) {
                resolved_items.push((k.clone(), bp, bd));
            }
        }
        new_items.sort_by(|x, y| x.0.cmp(&y.0));
        resolved_items.sort_by(|x, y| x.0.cmp(&y.0));
        changed_items.sort_by(|x, y| x.0.cmp(&y.0));
        let fmt_label = |k: &(bool, String, String)| -> String {
            if k.0 { format!("'{}' (self)", k.1) } else { format!("'{}' vs '{}'", k.1, k.2) }
        };
        if json_out {
            let new_j: Vec<String> = new_items
                .iter()
                .map(|(k, p, d)| {
                    format!(
                        "{{\"self\":{},\"a\":\"{}\",\"b\":\"{}\",\"pairs\":{p},\"max_depth\":{d:.6}}}",
                        k.0,
                        json_esc(&k.1),
                        json_esc(&k.2)
                    )
                })
                .collect();
            let res_j: Vec<String> = resolved_items
                .iter()
                .map(|(k, p, d)| {
                    format!(
                        "{{\"self\":{},\"a\":\"{}\",\"b\":\"{}\",\"pairs\":{p},\"max_depth\":{d:.6}}}",
                        k.0,
                        json_esc(&k.1),
                        json_esc(&k.2)
                    )
                })
                .collect();
            let chg_j: Vec<String> = changed_items
                .iter()
                .map(|(k, bp, cp, bd, cd)| {
                    format!(
                        "{{\"self\":{},\"a\":\"{}\",\"b\":\"{}\",\"base_pairs\":{bp},\"pairs\":{cp},\"base_max_depth\":{bd:.6},\"max_depth\":{cd:.6}}}",
                        k.0,
                        json_esc(&k.1),
                        json_esc(&k.2)
                    )
                })
                .collect();
            compare_json = format!(
                ",\"compare\":{{\"baseline\":\"{}\",\"new\":[{}],\"resolved\":[{}],\"changed\":[{}]}}",
                json_esc(base_path),
                new_j.join(","),
                res_j.join(","),
                chg_j.join(",")
            );
        } else {
            println!(
                "Compare vs '{base_path}': +{} new, -{} resolved, {} changed",
                new_items.len(),
                resolved_items.len(),
                changed_items.len()
            );
            for (k, p, d) in &new_items {
                println!("  NEW:      {} ({p} pair(s), max_depth={d:.4})", fmt_label(k));
            }
            for (k, p, d) in &resolved_items {
                println!("  RESOLVED: {} (was {p} pair(s), max_depth={d:.4})", fmt_label(k));
            }
            for (k, bp, cp, bd, cd) in &changed_items {
                let tag = if *cd < *bd - 0.0005 || ((*cd - *bd).abs() < 0.0005 && *cp < *bp) { "BETTER" } else { "WORSE" };
                println!(
                    "  {tag:<8}  {} (pairs: {bp} -> {cp}, max_depth: {bd:.4} -> {cd:.4})",
                    fmt_label(k)
                );
            }
        }
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if json_out {
        println!(
            "{{\"path\":\"{}\",\"primitives\":{},\"triangles\":{total_tris},\"pairs_checked\":{pairs_checked},\"clips\":{clips},\"contacts\":{contacts},\"allowed\":{allowed},\"contact_tol\":{contact_tol:.6},\"elapsed_ms\":{elapsed_ms:.2},\"findings\":[{}],\"attachments\":[{}]{compare_json}}}",
            json_esc(&path),
            prims.len(),
            json_findings.join(","),
            json_attachments.join(",")
        );
    } else if !quiet {
        println!(
            "Done in {:.1}ms ({pairs_checked} overlapping-AABB pair(s) tested, {clips} clip(s), {contacts} contact(s), {allowed} allowed, contact_tol={contact_tol:.4})",
            elapsed_ms
        );
    }
    if clips > 0 {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}
