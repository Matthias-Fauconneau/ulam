use super::*;

#[allow(unused_doc_comments)] // `///` lines above `register(...)` are extracted by `docs.rs` for `ulam --builtins`.
pub(super) fn register_sculpt<'t>(env: &mut Environment<'t>) {
	/// Smoothly unions `surfaces` via BVH-backed signed distance fields (`smin` with radius `blend`)
	/// and extracts a single watertight manifold mesh using dual contouring.
	/// Supports isotropic `res` (scaled automatically by bounding-box aspect ratio), optional
	/// explicit `res_x`/`res_y`/`res_z` overrides, local `refine` boxes, `padding`, uniform `color`,
	/// and submesh `name`.
	register(
		env,
		"smooth_union",
		vec![
			Parameter {
				name: nospan("surfaces"),
				ty: nospan(Vec::<Rc<Surface>>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("blend"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.03))),
			},
			Parameter {
				name: nospan("res"),
				ty: nospan(usize::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(96))),
			},
			Parameter {
				name: nospan("res_x"),
				ty: nospan(usize::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(0))),
			},
			Parameter {
				name: nospan("res_y"),
				ty: nospan(usize::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(0))),
			},
			Parameter {
				name: nospan("res_z"),
				ty: nospan(usize::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(0))),
			},
			Parameter {
				name: nospan("padding"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.0))),
			},
			Parameter {
				name: nospan("refine"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(Type::anonymous(
					TypeKind::Record(vec![
						("min", nospan(vec3::expected_type())),
						("max", nospan(vec3::expected_type())),
						("scale", nospan(usize::expected_type())),
					]),
				)))))),
				default: Some(nospan(crate::ast::Expr::List(Vec::new()))),
			},
			Parameter {
				name: nospan("color"),
				ty: nospan(rgb3::expected_type()),
				default: Some(nospan(crate::ast::Expr::Record(vec![
					("r", nospan(crate::ast::Expr::Float(-1.0))),
					("g", nospan(crate::ast::Expr::Float(-1.0))),
					("b", nospan(crate::ast::Expr::Float(-1.0))),
				]))),
			},
			Parameter {
				name: nospan("name"),
				ty: nospan(String::expected_type()),
				default: Some(nospan(crate::ast::Expr::String(String::new()))),
			},
		],
		Rc::<Surface>::expected_type(),
		|_env, args: &mut Args| {
			let surfaces = args.get::<Vec<Rc<Surface>>>("surfaces")?;
			let blend = args.get_or("blend", 0.03f32)?.max(0.0);
			let res = args.get_or("res", 96usize)?.max(4);
			let res_x = args.get_or("res_x", 0usize)?;
			let res_y = args.get_or("res_y", 0usize)?;
			let res_z = args.get_or("res_z", 0usize)?;
			let padding_arg = args.get_or("padding", 0.0f32)?;
			let refine_vals = args.get_or("refine", Vec::<Value>::new())?;
			let rgb3(color_arg) = args.get_or("color", rgb3([-1.0, -1.0, -1.0]))?;
			let name = args.get_or("name", String::new())?;
			let span = args.call_span;

			let mut refine_boxes = Vec::with_capacity(refine_vals.len());
			for rv in &refine_vals {
				if let Value::Record(fields) = rv {
					let min_v = fields.iter().find(|(k, _)| *k == "min").map(|(_, v)| v);
					let max_v = fields.iter().find(|(k, _)| *k == "max").map(|(_, v)| v);
					let scale_v = fields.iter().find(|(k, _)| *k == "scale").map(|(_, v)| v);
					if let (Some(mnv), Some(mxv)) = (min_v, max_v) {
						let vec3(r_min) = vec3::from_value(mnv, span)?;
						let vec3(r_max) = vec3::from_value(mxv, span)?;
						let scale = match scale_v {
							Some(sv) => usize::from_value(sv, span)?,
							None => 2,
						};
						refine_boxes.push(crate::sdf::SdfRefineBox {
							min: r_min,
							max: r_max,
							scale,
						});
					}
				}
			}

			let mut mesh_sdfs = Vec::with_capacity(surfaces.len());
			for surf in &surfaces {
				if let Some(sdf) = crate::surface::MeshSdf::from_surface(surf) {
					mesh_sdfs.push(sdf);
				}
			}
			if mesh_sdfs.is_empty() {
				return Ok(Value::Surface(Rc::new(Surface {
					submeshes: Vec::new(),
					joints: Vec::new(),
					skins: Vec::new(),
					placements: Vec::new(),
				})));
			}

			let mut bmin = [f32::INFINITY; 3];
			let mut bmax = [f32::NEG_INFINITY; 3];
			for sdf in &mesh_sdfs {
				for axis in 0..3 {
					bmin[axis] = bmin[axis].min(sdf.bounds_min[axis]);
					bmax[axis] = bmax[axis].max(sdf.bounds_max[axis]);
				}
			}
			let pad = if padding_arg > 0.0 {
				padding_arg
			} else {
				(blend * 1.5).max(0.02)
			};
			for axis in 0..3 {
				bmin[axis] -= pad;
				bmax[axis] += pad;
			}

			let mut grid_res = crate::sdf::isotropic_grid_resolution(bmin, bmax, res);
			if res_x > 0 {
				grid_res[0] = res_x.max(4);
			}
			if res_y > 0 {
				grid_res[1] = res_y.max(4);
			}
			if res_z > 0 {
				grid_res[2] = res_z.max(4);
			}

			let smin_poly = |a: f32, b: f32, k: f32| -> f32 {
				if k <= 0.0 {
					a.min(b)
				} else {
					let h = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0);
					b + (a - b) * h - k * h * (1.0 - h)
				}
			};

			let mesh = crate::sdf::extract_dual_contouring_refined(
				bmin,
				bmax,
				grid_res,
				&refine_boxes,
				None,
				|p| {
					let mut d = mesh_sdfs[0].signed_distance(p);
					for sdf in &mesh_sdfs[1..] {
						let box_d = aabb_signed_distance(p, sdf.bounds_min, sdf.bounds_max);
						if box_d > d + blend {
							continue;
						}
						let di = sdf.signed_distance(p);
						d = smin_poly(d, di, blend);
					}
					d
				},
			);

			let uniform_color = if color_arg[0] >= 0.0 {
				Some(color_arg)
			} else {
				None
			};
			let colors: Vec<[f32; 3]> = if let Some(col) = uniform_color {
				vec![col; mesh.positions.len()]
			} else {
				let inv_w = 1.0 / blend.max(0.005);
				mesh.positions
					.iter()
					.map(|&p| {
						let mut sum = [0.0f32; 3];
						let mut w_total = 0.0f32;
						for sdf in &mesh_sdfs {
							let d = sdf.unsigned_distance(p);
							let w = (-d * inv_w).exp();
							sum[0] += sdf.representative_color[0] * w;
							sum[1] += sdf.representative_color[1] * w;
							sum[2] += sdf.representative_color[2] * w;
							w_total += w;
						}
						if w_total > 1e-8 {
							[sum[0] / w_total, sum[1] / w_total, sum[2] / w_total]
						} else {
							mesh_sdfs[0].representative_color
						}
					})
					.collect()
			};

			let mut surf = Surface::from_mesh_with_biome(
				mesh.positions,
				colors,
				Vec::new(),
				mesh.indices,
			);
			if let Some(sm) = surf.submeshes.first_mut() {
				sm.normals = mesh.normals;
				sm.material.name = if name.is_empty() { None } else { Some(name) };
				sm.sdf_info = Some(crate::surface::SdfGridInfo {
					res: mesh.grid_res,
					min_voxel: mesh.min_voxel,
					max_voxel: mesh.max_voxel,
				});
			}
			Ok(Value::Surface(Rc::new(surf)))
		},
	);

	/// Projects a list of 3D `CubicPath` strokes onto `surface` via BVH closest-point snapping
	/// Projects 3D curve strokes onto `surface` via `parry3d` BVH queries, runs
	/// adaptive local conforming subdivision near narrow strokes, and sculpts
	/// creases (`depth < 0`) or ridges (`depth > 0`) along each projected polyline.
	/// Each stroke record accepts `(curve, width, depth[, samples, max_dist, mirror_x, end_taper, max_subdiv, target_edge])`.
	register(
		env,
		"sculpt_curves",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("curves"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(
					Type::anonymous(TypeKind::Record(vec![
						("curve", nospan(Rc::<CubicPath>::expected_type())),
						("width", nospan(f32::expected_type())),
						("depth", nospan(f32::expected_type())),
					])),
				))))),
				default: None,
			},
			Parameter {
				name: nospan("recompute_normals"),
				ty: nospan(bool::expected_type()),
				default: Some(nospan(crate::ast::Expr::Bool(true))),
			},
		],
		Rc::<Surface>::expected_type(),
		|_env, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let curve_vals = args.get::<Vec<Value>>("curves")?;
			let recompute_normals = args.get_or("recompute_normals", true)?;
			let span = args.call_span;

			let mut specs = Vec::with_capacity(curve_vals.len());
			for cv in &curve_vals {
				let Value::Record(fields) = cv else { continue; };
				let get_field = |k: &str| fields.iter().find(|(fk, _)| *fk == k).map(|(_, v)| v);
				let Some(curve_v) = get_field("curve") else { continue; };
				let curve = Rc::<CubicPath>::from_value(curve_v, span)?;
				let width = match get_field("width") {
					Some(v) => f32::from_value(v, span)?.max(0.0005),
					None => 0.015,
				};
				let depth = match get_field("depth") {
					Some(v) => f32::from_value(v, span)?,
					None => -0.005,
				};
				let samples = match get_field("samples") {
					Some(v) => usize::from_value(v, span)?.clamp(2, 128),
					None => 20,
				};
				let max_dist = match get_field("max_dist") {
					Some(v) => f32::from_value(v, span)?.max(0.001),
					None => 0.25,
				};
				let mirror_x = match get_field("mirror_x") {
					Some(v) => bool::from_value(v, span)?,
					None => false,
				};
				let end_taper = match get_field("end_taper") {
					Some(v) => f32::from_value(v, span)?.clamp(0.0, 0.5),
					None => 0.15,
				};
				let max_subdiv = match get_field("max_subdiv") {
					Some(v) => usize::from_value(v, span)?.min(4),
					None => 2,
				};
				let target_edge = match get_field("target_edge") {
					Some(v) => Some(f32::from_value(v, span)?.max(0.0005)),
					None => None,
				};
				specs.push(crate::sculpt::CurveStrokeSpec {
					curve,
					width,
					depth,
					samples,
					max_dist,
					mirror_x,
					end_taper,
					max_subdiv,
					target_edge,
				});
			}

			let out = crate::sculpt::sculpt_curves_on_surface(&surface, &specs, recompute_normals);
			Ok(Value::Surface(Rc::new(out)))
		},
	);

	/// Projects vertices of `surface` within `max_dist` onto `target` along
	/// `target`'s outward normal by `offset`, using `parry3d` BVH closest-point queries.
	/// Set `preserve_thickness: true` to translate closed 3D volumes relative to their
	/// closest signed distance without collapsing them into a flat sheet.
	/// Set `relax: N` (`relax_strength: 0.5`) to run `N` tangential Laplacian relaxation +
	/// re-projection passes that equalize quad/triangle spacing along the target tangent plane
	/// without shrinking volume.
	register(
		env,
		"project_onto",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("target"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("offset"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.0))),
			},
			Parameter {
				name: nospan("max_dist"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.05))),
			},
			Parameter {
				name: nospan("preserve_thickness"),
				ty: nospan(bool::expected_type()),
				default: Some(nospan(crate::ast::Expr::Bool(false))),
			},
			Parameter {
				name: nospan("recompute_normals"),
				ty: nospan(bool::expected_type()),
				default: Some(nospan(crate::ast::Expr::Bool(false))),
			},
			Parameter {
				name: nospan("relax"),
				ty: nospan(i64::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(0))),
			},
			Parameter {
				name: nospan("relax_strength"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.5))),
			},
		],
		Rc::<Surface>::expected_type(),
		|_env, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let target = args.get::<Rc<Surface>>("target")?;
			let offset = args.get_or("offset", 0.0f32)?;
			let max_dist = args.get_or("max_dist", 0.05f32)?.max(0.0);
			let preserve_thickness = args.get_or("preserve_thickness", false)?;
			let recompute_normals = args.get_or("recompute_normals", false)?;
			let relax = args.get_or::<i64>("relax", 0)?.clamp(0, 32) as usize;
			let relax_strength = args.get_or("relax_strength", 0.5f32)?;
			let out = crate::sculpt::project_surface_onto(
				&surface,
				&target,
				offset,
				max_dist,
				preserve_thickness,
				recompute_normals,
				relax,
				relax_strength,
			);
			Ok(Value::Surface(Rc::new(out)))
		},
	);

	/// Applies `iterations` passes of volume-preserving Taubin smoothing (`strength` in `0..0.8`)
	/// to each submesh of `surface`, pinning open boundary vertices and recomputing smooth normals.
	/// Optional `weight(pos) -> float` (`0..1`) scales smoothing per vertex (e.g. to pin bony landmarks).
	register(
		env,
		"smooth_mesh",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("iterations"),
				ty: nospan(i64::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(2))),
			},
			Parameter {
				name: nospan("strength"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.5))),
			},
			Parameter {
				name: nospan("weight"),
				ty: nospan(Type::anonymous(TypeKind::Function {
					parameter_types: vec![nospan(vec3::expected_type())],
					return_type: Box::new(nospan(f32::expected_type())),
				})),
				default: Some(nospan(crate::ast::Expr::Bool(false))),
			},
		],
		Rc::<Surface>::expected_type(),
		|env, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let iterations = args.get_or::<i64>("iterations", 2)?.clamp(0, 64) as usize;
			let strength = args.get_or("strength", 0.5f32)?;
			let weight_fn = args
				.named::<Value>("weight")?
				.filter(|v| !matches!(v, Value::Bool(false)));
			let out = if let Some(weight_fn) = weight_fn {
				let span = args.call_span;
				let make_vec3 = |v: [f32; 3]| {
					Value::Record(Rc::new(vec![
						("x", Value::Float(v[0])),
						("y", Value::Float(v[1])),
						("z", Value::Float(v[2])),
					]))
				};
				let mut weights_all: Vec<Vec<f32>> = Vec::with_capacity(surface.submeshes.len());
				for sm in &surface.submeshes {
					let mut ws = Vec::with_capacity(sm.positions.len());
					for &pos in &sm.positions {
						let call_args = [crate::eval::EvaluatedArg {
							name: None,
							value: Spanned::new(make_vec3(pos), span),
							span,
						}];
						let res = env.invoke_callable(
							Spanned::new(weight_fn.clone(), span),
							&call_args,
							span,
						)?;
						ws.push(f32::from_value(&res, span)?.clamp(0.0, 1.0));
					}
					weights_all.push(ws);
				}
				crate::sculpt::smooth_surface_weighted(
					&surface,
					iterations,
					strength,
					Some(&weights_all),
				)
			} else {
				crate::sculpt::smooth_surface(&surface, iterations, strength)
			};
			Ok(Value::Surface(Rc::new(out)))
		},
	);

	/// Adaptively subdivides edges of `surface` inside each axis-aligned region
	/// `(min, max, target_edge[, max_subdiv])` using conforming midpoint splits
	/// so local `displace()` sculpting stays crisp without increasing global density.
	register(
		env,
		"subdivide_regions",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("regions"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(
					Type::anonymous(TypeKind::Record(vec![
						("min", nospan(vec3::expected_type())),
						("max", nospan(vec3::expected_type())),
						("target_edge", nospan(f32::expected_type())),
					])),
				))))),
				default: None,
			},
		],
		Rc::<Surface>::expected_type(),
		|_env, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let region_vals = args.get::<Vec<Value>>("regions")?;
			let span = args.call_span;

			let mut regions = Vec::with_capacity(region_vals.len());
			for rv in &region_vals {
				let Value::Record(fields) = rv else { continue; };
				let get_field = |k: &str| fields.iter().find(|(fk, _)| *fk == k).map(|(_, v)| v);
				let (Some(min_v), Some(max_v)) = (get_field("min"), get_field("max")) else { continue; };
				let min_p = vec3::from_value(min_v, span)?.0;
				let max_p = vec3::from_value(max_v, span)?.0;
				let target_edge = match get_field("target_edge") {
					Some(v) => f32::from_value(v, span)?.max(0.0005),
					None => 0.005,
				};
				let max_subdiv = match get_field("max_subdiv") {
					Some(v) => usize::from_value(v, span)?.min(4),
					None => 2,
				};
				if let Some(r) = crate::subdivide::SubdivRegion::new(min_p, max_p, target_edge, max_subdiv) {
					regions.push(r);
				}
			}

			let mut out = (*surface).clone();
			if !regions.is_empty() {
				for sm in &mut out.submeshes {
					crate::subdivide::subdivide_submesh_in_regions(sm, &regions);
				}
			}
			Ok(Value::Surface(Rc::new(out)))
		},
	);

	/// Remeshes each submesh of `surface` using Botsch-Kobbelt isotropic remeshing
	/// (edge split, collapse, valence flip, tangential relaxation, and BVH re-projection)
	/// toward `target_edge`. Setting `adaptivity > 0.0` shrinks edges in high-curvature areas
	/// (such as hands, face, and sharp creases) while keeping flat regions coarser.
	register(
		env,
		"remesh_isotropic",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("target_edge"),
				ty: nospan(f32::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("iterations"),
				ty: nospan(i64::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(3))),
			},
			Parameter {
				name: nospan("adaptivity"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.0))),
			},
			Parameter {
				name: nospan("preserve_bounds"),
				ty: nospan(bool::expected_type()),
				default: Some(nospan(crate::ast::Expr::Bool(true))),
			},
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let target_edge = args.get::<f32>("target_edge")?;
			let iterations = args.get_or::<i64>("iterations", 3)?.clamp(0, 16) as usize;
			let adaptivity = args.get_or("adaptivity", 0.0f32)?;
			let preserve_bounds = args.get_or("preserve_bounds", true)?;
			let out = crate::remesh::remesh_isotropic_surface(
				&surface,
				target_edge,
				iterations,
				adaptivity,
				preserve_bounds,
			);
			Ok(Value::Surface(Rc::new(out)))
		},
	);

	/// Wraps any triangle mesh (watertight or not) with a morphological closing on a 3D rectilinear grid:
	/// dilates by `r_bridge` (optionally overridden inside axis-aligned `r_bridge_zones` with smooth falloff),
	/// erodes back by `r_local - thickness` using an exact separable 3D EDT, supports optional local
	/// refinement boxes (`refine`, matching `sdf_mesh`), guarantees `sd <= d_mesh - thickness_local`,
	/// and extracts a single watertight mesh via Naive Surface Nets with topological non-manifold edge repair.
	register(
		env,
		"morph_wrap_mesh",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("min"),
				ty: nospan(vec3::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("max"),
				ty: nospan(vec3::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("res_x"),
				ty: nospan(i64::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(96))),
			},
			Parameter {
				name: nospan("res_y"),
				ty: nospan(i64::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(210))),
			},
			Parameter {
				name: nospan("res_z"),
				ty: nospan(i64::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(56))),
			},
			Parameter {
				name: nospan("r_bridge"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.018))),
			},
			Parameter {
				name: nospan("thickness"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.004))),
			},
			Parameter {
				name: nospan("floor_y"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(-1000000.0))),
			},
			Parameter {
				name: nospan("color"),
				ty: nospan(rgb3::expected_type()),
				default: Some(nospan(crate::ast::Expr::Record(vec![
					("r", nospan(crate::ast::Expr::Float(0.92))),
					("g", nospan(crate::ast::Expr::Float(0.74))),
					("b", nospan(crate::ast::Expr::Float(0.64))),
				]))),
			},
			Parameter {
				name: nospan("refine"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(Type::anonymous(
					TypeKind::Record(vec![
						("min", nospan(vec3::expected_type())),
						("max", nospan(vec3::expected_type())),
						("scale", nospan(usize::expected_type())),
					]),
				)))))),
				default: Some(nospan(crate::ast::Expr::List(Vec::new()))),
			},
			Parameter {
				name: nospan("r_bridge_zones"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(Type::anonymous(
					TypeKind::Record(vec![
						("min", nospan(vec3::expected_type())),
						("max", nospan(vec3::expected_type())),
						("r_bridge", nospan(f32::expected_type())),
					]),
				)))))),
				default: Some(nospan(crate::ast::Expr::List(Vec::new()))),
			},
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let vec3(min) = args.get::<vec3>("min")?;
			let vec3(max) = args.get::<vec3>("max")?;
			let res_x = args.get_or::<i64>("res_x", 96)?.clamp(8, 320) as usize;
			let res_y = args.get_or::<i64>("res_y", 210)?.clamp(8, 480) as usize;
			let res_z = args.get_or::<i64>("res_z", 56)?.clamp(8, 256) as usize;
			let r_bridge = args.get_or("r_bridge", 0.018f32)?;
			let thickness = args.get_or("thickness", 0.004f32)?;
			let floor_y_val = args.get_or("floor_y", -1_000_000.0f32)?;
			let floor_y = if floor_y_val > -999_999.0 {
				Some(floor_y_val)
			} else {
				None
			};
			let rgb3(color) = args.get_or("color", rgb3([0.92, 0.74, 0.64]))?;
			let refine_vals = args.get_or("refine", Vec::<Value>::new())?;
			let zone_vals = args.get_or("r_bridge_zones", Vec::<Value>::new())?;
			let span = args.call_span;

			let mut refine_boxes = Vec::with_capacity(refine_vals.len());
			for rv in &refine_vals {
				if let Value::Record(fields) = rv {
					let min_v = fields.iter().find(|(k, _)| *k == "min").map(|(_, v)| v);
					let max_v = fields.iter().find(|(k, _)| *k == "max").map(|(_, v)| v);
					let scale_v = fields.iter().find(|(k, _)| *k == "scale").map(|(_, v)| v);
					if let (Some(mnv), Some(mxv)) = (min_v, max_v) {
						let vec3(r_min) = vec3::from_value(mnv, span)?;
						let vec3(r_max) = vec3::from_value(mxv, span)?;
						let scale = match scale_v {
							Some(sv) => usize::from_value(sv, span)?,
							None => 2,
						};
						refine_boxes.push(crate::sdf::SdfRefineBox {
							min: r_min,
							max: r_max,
							scale,
						});
					}
				}
			}

			let mut zones = Vec::with_capacity(zone_vals.len());
			for zv in &zone_vals {
				if let Value::Record(fields) = zv {
					let min_v = fields.iter().find(|(k, _)| *k == "min").map(|(_, v)| v);
					let max_v = fields.iter().find(|(k, _)| *k == "max").map(|(_, v)| v);
					let rb_v = fields.iter().find(|(k, _)| *k == "r_bridge").map(|(_, v)| v);
					if let (Some(mnv), Some(mxv), Some(rbv)) = (min_v, max_v, rb_v) {
						let vec3(z_min) = vec3::from_value(mnv, span)?;
						let vec3(z_max) = vec3::from_value(mxv, span)?;
						let z_rb = f32::from_value(rbv, span)?.max(0.002);
						zones.push((z_min, z_max, z_rb));
					}
				}
			}

			let feather = 0.020f32;
			let r_bridge_eval = |p: [f32; 3]| -> f32 {
				let mut val = r_bridge;
				for &(zmin, zmax, zrb) in &zones {
					let dx = (zmin[0] - p[0]).max(p[0] - zmax[0]).max(0.0);
					let dy = (zmin[1] - p[1]).max(p[1] - zmax[1]).max(0.0);
					let dz = (zmin[2] - p[2]).max(p[2] - zmax[2]).max(0.0);
					let dist = (dx * dx + dy * dy + dz * dz).sqrt();
					if dist < feather {
						let t = 1.0 - (dist / feather).clamp(0.0, 1.0);
						let s = t * t * (3.0 - 2.0 * t);
						val = val.min(r_bridge + (zrb - r_bridge) * s);
					}
				}
				val
			};

			let out = crate::morph_wrap::morph_wrap_surface_adaptive(
				&surface,
				min,
				max,
				[res_x, res_y, res_z],
				r_bridge,
				thickness,
				floor_y,
				color,
				&refine_boxes,
				if zones.is_empty() {
					None
				} else {
					Some(&r_bridge_eval)
				},
			);
			Ok(Value::Surface(Rc::new(out)))
		},
	);

	/// Runs a sparse cotangent-weighted Bi-Laplacian ARAP surface tension and gravity pass
	/// on each submesh of `surface`, pinning vertices according to `pin(pos) -> float` (`0..1`).
	/// Pulls free tissue taut between pinned bony anchors while preserving smooth curvature via `bi_laplacian`.
	register(
		env,
		"arap_tension",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("pin"),
				ty: nospan(Type::anonymous(TypeKind::Function {
					parameter_types: vec![nospan(vec3::expected_type())],
					return_type: Box::new(nospan(f32::expected_type())),
				})),
				default: None,
			},
			Parameter {
				name: nospan("iterations"),
				ty: nospan(i64::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(4))),
			},
			Parameter {
				name: nospan("tension"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.15))),
			},
			Parameter {
				name: nospan("gravity"),
				ty: nospan(vec3::expected_type()),
				default: Some(nospan(crate::ast::Expr::Record(vec![
					("x", nospan(crate::ast::Expr::Float(0.0))),
					("y", nospan(crate::ast::Expr::Float(0.0))),
					("z", nospan(crate::ast::Expr::Float(0.0))),
				]))),
			},
			Parameter {
				name: nospan("bi_laplacian"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.25))),
			},
			Parameter {
				name: nospan("floor_y"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(-1000000.0))),
			},
		],
		Rc::<Surface>::expected_type(),
		|env, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let pin_fn = args.get::<Value>("pin")?;
			let iterations = args.get_or::<i64>("iterations", 4)?.clamp(0, 24) as usize;
			let tension = args.get_or("tension", 0.15f32)?;
			let gravity = args.get_or("gravity", vec3([0.0, 0.0, 0.0]))?.0;
			let bi_laplacian = args.get_or("bi_laplacian", 0.25f32)?;
			let floor_y_val = args.get_or("floor_y", -1_000_000.0f32)?;
			let floor_y = if floor_y_val > -999_999.0 {
				Some(floor_y_val)
			} else {
				None
			};
			let span = args.call_span;

			let make_vec3 = |v: [f32; 3]| {
				Value::Record(Rc::new(vec![
					("x", Value::Float(v[0])),
					("y", Value::Float(v[1])),
					("z", Value::Float(v[2])),
				]))
			};

			let mut out = (*surface).clone();
			for sm in &mut out.submeshes {
				if sm.positions.is_empty() || sm.indices.is_empty() {
					continue;
				}
				let mut pins = Vec::with_capacity(sm.positions.len());
				for &p in &sm.positions {
					let eval_args = [crate::eval::EvaluatedArg {
						name: None,
						value: Spanned::new(make_vec3(p), span),
						span,
					}];
					let res = env.invoke_callable(
						Spanned::new(pin_fn.clone(), span),
						&eval_args,
						span,
					)?;
					pins.push(f32::from_value(&res, span)?.clamp(0.0, 1.0));
				}
				crate::arap::arap_tension_submesh(
					sm,
					&pins,
					iterations,
					tension,
					gravity,
					bi_laplacian,
					floor_y,
				);
			}
			Ok(Value::Surface(Rc::new(out)))
		},
	);

	/// Ensures each closed submesh in `surface` has outward-facing triangle winding
	/// by flipping indices and negating vertex normals/tangent handedness when its
	/// signed volume is negative.
	register(
		env,
		"orient_outward",
		vec![Parameter {
			name: nospan("surface"),
			ty: nospan(Rc::<Surface>::expected_type()),
			default: None,
		}],
		Rc::<Surface>::expected_type(),
		|_env, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let out = crate::sculpt::orient_surface_outward(&surface);
			Ok(Value::Surface(Rc::new(out)))
		},
	);
}

