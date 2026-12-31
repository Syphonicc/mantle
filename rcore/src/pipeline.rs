//! End-to-end shell-first pipeline: shell-clipped octree -> hex core + pillow -> boundary layers -> OpenFOAM / SU2 writers.
//! Shared by `hexcore_bench` and the `mantle` CLI.
use crate::dexel::Tri;
use crate::hexcore::{self, Options};
use crate::layers::{self, Columns, LayerOptions};
use crate::octree::{Clip, Octree, SignMode, SizeField};
use crate::sizing::{self, CurvOptions, CurvStats};
use std::path::Path;
use std::time::Instant;

/// Everything the pipeline needs; `delta < 0` means 4 h_surf, `dy0 <= 0` the stack fit for `growth`, `h_max` infinite = domain size.
#[derive(Clone, Debug)]
pub struct MeshSpec {
    pub origin: [f64; 3],
    pub size: f64,
    pub lmax: u8,
    pub h_surf: f64,
    pub grade: f64,
    pub h_max: f64,
    pub delta: f64,
    pub mode: SignMode,
    pub opt: Options,
    pub nlayers: usize,
    pub dy0: f64,
    pub growth: f64,
    pub snap: f64,
    pub repair_sj: f64,
    pub features: bool,
    pub cont: u8,
    pub cont_rings: usize,
    pub zip: bool,
    pub columns: Columns,
    pub hg_k: f64,
    /// see `LayerOptions::feature_angle` (degrees, 0 = off)
    pub feature_angle: f64,
    /// see `LayerOptions::edge_nodes`
    pub edge_nodes: bool,
    /// see `LayerOptions::phong`
    pub phong: bool,
    /// certified untangling of the layer cells around invalid cells (`layerfix`)
    pub layer_untangle: bool,
    /// local first-height relaxation at columns whose cells cannot be valid at the requested first height (`layerfix::relax_first_height`)
    pub relax_first: bool,
    /// smoothing sweeps; negative = default (25 harmonic, 0 nearest)
    pub smooth: i64,
    pub write_foam: bool,
    pub write_su2: bool,
    pub write_shell_quads: bool,
    /// curvature-based per-triangle surface size (`sizing`); the octree gets up to `extra_levels` finer levels
    pub curvature: bool,
    pub curv: CurvOptions,
    pub extra_levels: u8,
    /// synthetic grading (tests / bench): triangles with centroid z > `grade_z` get the surface size `grade_fac * h_surf` (the octree gets the
    /// extra levels needed); combined with `curvature` by taking the minimum
    pub grade_z: Option<f64>,
    pub grade_fac: f64,
    /// feature refinement: triangles within the layer thickness of a sharp edge (turn above `feature_angle`, default 60) get the surface size
    /// `edge_refine * h_surf` (needs the graded shell); `None` = off
    pub edge_refine: Option<f64>,
    /// split the shell quads of sharp convex edge fans whose spokes turn by more than this many degrees (`fansplit`); `None` = off
    pub fan_split: Option<f64>,
    /// align the shell vertices of sharp convex edge fans with the edge (rows at one arc length, equal fan angles; `fanalign`)
    pub fan_align: (bool, bool),
    /// fan spokes leave the edge in the edge-normal plane (`LayerOptions::fan_bend`)
    pub fan_bend: bool,
    /// wall-defined sub-spokes in sharp-edge fans with sectors wider than this many degrees (`fanrefine`); `None` = off
    pub fan_refine: Option<f64>,
    /// hold the open rim of the shell in the plane y = `root_plane` (`halfplane`); capture tolerance in units of h_surf
    pub root_plane: Option<f64>,
    pub root_tol: f64,
    /// drop the layer-mesh cells that start on or beyond this corner (`halfplane::drop_outside`)
    pub box_max: Option<[f64; 3]>,
    /// user regions (centre, radius) where the layers are removed (`--no-layers-at`, via the layer fallback)
    pub no_layers: Vec<([f64; 3], f64)>,
}

impl Default for MeshSpec {
    fn default() -> Self {
        MeshSpec { origin: [0.0; 3], size: 1.0, lmax: 6, h_surf: 0.0, grade: 0.2, h_max: f64::INFINITY, delta: -1.0, mode: SignMode::Dexel, opt: Options::default(), nlayers: 0, dy0: -1.0, growth: 1.25, snap: 0.4, repair_sj: 0.05, features: false, cont: 0, cont_rings: 3, zip: false, columns: Columns::Harmonic, hg_k: 8.0, feature_angle: 0.0, edge_nodes: false, phong: false, layer_untangle: false, relax_first: false, smooth: -1, write_foam: true, write_su2: true, write_shell_quads: false, curvature: false, curv: CurvOptions::default(), extra_levels: 3, grade_z: None, grade_fac: 0.5, edge_refine: None, fan_split: None, fan_align: (false, false), fan_bend: false, fan_refine: None, no_layers: Vec::new(), root_plane: None, root_tol: 0.5, box_max: None }
    }
}

/// Result of one run: the full stats JSON (bench format) and the headline numbers.
#[derive(Clone, Debug, Default)]
pub struct Summary {
    pub half_domain: Option<crate::halfplane::HalfDomain>,
    pub json: String,
    pub delta: f64,
    pub dy0: f64,
    pub cells: usize,
    pub hex_cells: usize,
    pub poly_cells: usize,
    pub n_prism: usize,
    pub n_pyramid: usize,
    pub n_points: usize,
    pub nonpositive_cells: usize,
    pub orphan_faces: usize,
    pub core_cells: usize,
    pub pillow_hexes: usize,
    pub layer_cells: usize,
    pub layer_nonpositive: usize,
    /// fold fixup of the layer build: folded wall faces before, absorb merges kept, folded faces left
    pub folds: [usize; 3],
    pub layer_sj_min: f64,
    pub first_min: f64,
    pub first_median: f64,
    pub first_max: f64,
    pub growth_used: [f64; 2],
    pub sj_min_core: f64,
    pub su2_nonpositive: usize,
    pub t_octree: f64,
    pub t_hexcore: f64,
    pub t_layers: f64,
    pub t_foam: f64,
    pub t_su2: f64,
    pub t_total: f64,
    /// curvature sizing: (stats, octree leaves per level); `None` when off
    pub curv: Option<CurvStats>,
    pub leaves_per_level: Vec<usize>,
    pub t_sizing: f64,
    /// OpenFOAM-equivalent metrics and localised issue clusters of the final mesh
    pub mesh: crate::report::MeshReport,
    pub n_faces: usize,
    pub n_internal_faces: usize,
    pub volume: f64,
    pub growth_min: f64,
    pub growth_max: f64,
    pub t_report: f64,
    /// hex-core statistics (graded shell counters etc.)
    pub hc: crate::hexcore::HcStats,
    /// places changed by the layer fallback
    pub treated: Vec<crate::report::Treated>,
}

/// Run the pipeline on `tris` and write the requested outputs under `out`.
pub fn run(tris: &[Tri], spec: &MeshSpec, out: &Path) -> Result<Summary, String> {
    run_with(tris, spec, out, None)
}

/// As `run`, with the precomputed input geometry analysis (`checks::analyze`) reused for the issue localisation.
pub fn run_with(tris: &[Tri], spec: &MeshSpec, out: &Path, geom: Option<&crate::checks::Geometry>) -> Result<Summary, String> {
    let io = |e: std::io::Error| e.to_string();
    let t0 = Instant::now();
    let (mut opt, mut dy0) = (spec.opt.clone(), spec.dy0);
    let (nlayers, growth, columns) = (spec.nlayers, spec.growth, spec.columns);
    let h_surf = if spec.h_surf <= 0.0 { spec.size / (1u64 << spec.lmax) as f64 } else { spec.h_surf };
    let h_max = if spec.h_max.is_finite() { spec.h_max } else { spec.size };
    let delta = if spec.delta < 0.0 { 4.0 * h_surf } else { spec.delta };
    opt.delta = delta;
    opt.hold_lower_y = spec.root_plane.is_some();
    let tol = if opt.hold_lower_y { spec.root_tol * h_surf } else { 0.0 };
    if spec.root_plane.is_some_and(|y| y != spec.origin[1] || !tol.is_finite() || tol <= 0.0) {
        return Err("root plane must be the lower y face and capture tolerance must be positive".into());
    }
    if (opt.hold_lower_y || spec.box_max.is_some()) && nlayers == 0 {
        return Err("half-domain options require at least one layer".into());
    }
    let mut sf = SizeField::new(h_surf, spec.grade, h_max);
    let (mut lvl, mut curv) = (spec.lmax, None);
    if spec.curvature {
        // finest allowed size: h_min, and at most `extra_levels` below the base level (a leaf is never finer than that)
        let cs = spec.size / (1u64 << spec.lmax) as f64;
        let mut co = spec.curv.clone();
        if co.h_min <= 0.0 {
            co.h_min = h_surf / 8.0;
        }
        co.h_min = co.h_min.max(cs / (1u64 << spec.extra_levels) as f64);
        co.offset = delta;
        let (th, st) = sizing::curvature_sizes(tris, h_surf, &co);
        // octree depth: just enough for the finest size actually requested
        let extra = ((cs / st.h_min_used).log2().ceil().max(0.0) as u8).min(spec.extra_levels);
        lvl = spec.lmax + extra;
        sf.tri_h = Some(th);
        curv = Some(st);
    }
    if let Some(zc) = spec.grade_z {
        let fine = spec.grade_fac.clamp(1e-3, 1.0);
        let mut th = sf.tri_h.take().unwrap_or_else(|| vec![h_surf; tris.len()]);
        for (t, h) in tris.iter().zip(th.iter_mut()) {
            if (t[0][2] + t[1][2] + t[2][2]) / 3.0 > zc {
                *h = h.min(h_surf * fine);
            }
        }
        let cs = spec.size / (1u64 << spec.lmax) as f64;
        let hmin = th.iter().cloned().fold(f64::INFINITY, f64::min);
        lvl = lvl.max(spec.lmax + ((cs / hmin).log2().ceil().max(0.0) as u8).min(spec.extra_levels));
        sf.tri_h = Some(th);
    }
    if let Some(fe) = spec.edge_refine {
        let fine = fe.clamp(1e-3, 1.0);
        let ang = if spec.feature_angle > 0.0 { spec.feature_angle } else { 60.0 };
        let wn = crate::wallnormal::WallNormals::new(tris, ang);
        let bvh = crate::bvh::Bvh::new(tris);
        let mut th = sf.tri_h.take().unwrap_or_else(|| vec![h_surf; tris.len()]);
        let near: Vec<bool> = crate::tree::par_map(tris, |t| {
            let c = [0, 1, 2].map(|d| (t[0][d] + t[1][d] + t[2][d]) / 3.0);
            wn.sharp_within(&bvh, c, delta)
        });
        for (h, &nr) in th.iter_mut().zip(&near) {
            if nr {
                *h = h.min(h_surf * fine);
            }
        }
        let cs = spec.size / (1u64 << spec.lmax) as f64;
        let hmin = th.iter().cloned().fold(f64::INFINITY, f64::min);
        lvl = lvl.max(spec.lmax + ((cs / hmin).log2().ceil().max(0.0) as u8).min(spec.extra_levels));
        sf.tri_h = Some(th);
    }
    let t_sizing = t0.elapsed().as_secs_f64();
    let oc = Octree::build_clipped(tris, spec.origin, spec.size, lvl, &sf, 0, spec.mode, Clip::Shell { delta });
    let t_octree = t0.elapsed().as_secs_f64();
    let viol = oc.balance_violations();

    let t = Instant::now();
    let mut hc = hexcore::build(&oc, tris, &opt);
    let mut half = crate::halfplane::HalfDomain {
        plane: spec.root_plane, max: spec.box_max, tolerance: tol, ..Default::default()
    };
    let rim = spec.root_plane.map(|y| crate::halfplane::hold_core(&mut hc, y, tol, &mut half)).transpose()?;
    if (spec.fan_align.0 || spec.fan_align.1) && nlayers > 0 {
        let ang = if spec.feature_angle > 0.0 { spec.feature_angle } else { 60.0 };
        let fa = crate::fanalign::align_fans(&mut hc, tris, ang, spec.fan_align.0, spec.fan_align.1);
        eprintln!("fan_align {}", fa.json());
    }
    if let (Some(md), true) = (spec.fan_split, nlayers > 0) {
        let ang = if spec.feature_angle > 0.0 { spec.feature_angle } else { 60.0 };
        let fs = crate::fansplit::split_fans(&mut hc, tris, ang, md);
        eprintln!("fan_split {}", fs.json());
    }
    if std::env::var_os("MANTLE_E2_REPORT").is_some() {
        // edge-aligned shell stage E2 diagnostics: fan bands, charts and clipped band grids of the sharp convex edges (no change to the mesh)
        let ang = if spec.feature_angle > 0.0 { spec.feature_angle } else { 60.0 };
        let te = Instant::now();
        let b = crate::edgeband::bands(&hc.shell, tris, ang, delta, &crate::edgeband::GridOptions::default());
        eprintln!("edgeband {} \"seconds\": {:.3}", b.json(), te.elapsed().as_secs_f64());
    }
    if crate::exp::on("edge-bands") {
        // edge-aligned shell (stages E3/E4): band meshes applied to the hex core; the layer step builds prisms over the band polygons
        let ang = if spec.feature_angle > 0.0 { spec.feature_angle } else { 60.0 };
        let e3 = crate::edgeshell::apply(&mut hc, tris, ang, &crate::edgeshell::E3Options::default());
        eprintln!("edgeshell {}", e3.json());
    }
    let t_hexcore = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let lm = (nlayers > 0).then(|| {
        if dy0 <= 0.0 {
            dy0 = layers::fit_dy0(delta, nlayers, growth);
        }
        layers::build(&hc, tris, &LayerOptions { features: spec.features, cont: spec.cont, cont_rings: spec.cont_rings, zip: spec.zip, n: nlayers, dy0, growth, snap: spec.snap, repair_sj: spec.repair_sj, columns, hg_k: spec.hg_k, feature_angle: spec.feature_angle, edge_nodes: spec.edge_nodes, phong: spec.phong, fan_bend: spec.fan_bend, smooth_sweeps: if spec.smooth >= 0 { spec.smooth as usize } else if columns == Columns::Harmonic { 25 } else { 0 } })
    });
    let mut lm = lm;
    let fix = match lm.as_mut() {
        Some(l) if spec.layer_untangle => {
            let bvh = crate::bvh::Bvh::new(tris);
            let ang = if spec.feature_angle > 0.0 { spec.feature_angle } else { 25.0 };
            let wn = crate::wallnormal::WallNormals::new(tris, ang);
            Some(crate::layerfix::untangle(&hc, l, &bvh, &wn, 2, 200_000))
        }
        _ => None,
    };
    let relax = match lm.as_mut() {
        Some(l) if spec.relax_first => Some(crate::layerfix::relax_first_height(&hc, l, 3.0, 1000.0, 8)),
        _ => None,
    };
    // Layer fallback (default since 22 Dec 2026; A/B: MANTLE_NO_FALLBACK): straighten / unfold / merge ladder for the cells still invalid, and
    // the `--no-layers-at` regions (`layerfix::fallback`)
    let fb_on = std::env::var_os("MANTLE_NO_FALLBACK").is_none() || crate::exp::on("layer-fallback");
    let mut fallback = match lm.as_mut() {
        Some(l) if spec.relax_first && (fb_on || !spec.no_layers.is_empty()) => Some(crate::layerfix::fallback(&hc, l, &crate::bvh::Bvh::new(tris), &spec.no_layers)),
        _ => None,
    };
    if let (Some(l), true) = (lm.as_ref(), std::env::var_os("MANTLE_DBG_NEGCELLS").is_some()) {
        // debug: every non-positive-volume cell after the fallback (layer level, 0 = core / pillow; centre; OpenFOAM score)
        let first = l.mesh.cells.len() - l.cell_layer.len();
        let mut k = 0;
        for c in 0..l.mesh.cells.len() {
            if l.mesh.cell_volume(c) <= 0.0 || (std::env::var_os("MANTLE_DBG_BADCELLS").is_some() && l.mesh.foam_cell_score(c) <= 0.0) {
                let lev = if c >= first { l.cell_layer[c - first] } else { 0 };
                let mut vs: Vec<u32> = l.mesh.cells[c].faces.iter().flat_map(|&f| l.mesh.faces[f as usize].verts.iter().copied()).collect();
                vs.sort_unstable();
                vs.dedup();
                let cc = vs.iter().fold([0.0; 3], |a, &q| { let x = l.mesh.points[q as usize]; [a[0] + x[0], a[1] + x[1], a[2] + x[2]] }).map(|x| x / vs.len() as f64);
                eprintln!("NEGCELL {} layer {} at {:.4e} {:.4e} {:.4e} vol {:.3e} foam {:.3}", c, lev, cc[0], cc[1], cc[2], l.mesh.cell_volume(c), l.mesh.foam_cell_score(c));
                k += 1;
            }
        }
        eprintln!("NEGCELL total {}", k);
    }
    // last: cells still invalid are merged with a neighbour (local layer termination); changes cell ids
    // (the fallback supersedes it, and its cell ids for the report would go stale)
    let merged = match lm.as_mut() {
        Some(l) if spec.relax_first && fallback.is_none() => Some(crate::layerfix::merge_invalid_layer_cells(l, 6, 4)),
        _ => None,
    };
    if let (Some(l), Some(md)) = (lm.as_mut(), spec.fan_refine) {
        let fr = crate::fanrefine::refine_fans(&hc, l, md);
        eprintln!("fan_refine {}", fr.json());
    }
    let mut n_core = hc.stats.core_cells;
    let mut n_pillow = hc.stats.pillow_hexes;
    let half_domain = if spec.root_plane.is_some() || spec.box_max.is_some() {
        let l = lm.as_mut().ok_or("half-domain options require layers")?;
        if let (Some(y), Some(edges)) = (spec.root_plane, &rim) {
            crate::halfplane::hold_mesh(l, edges, y, tol, &mut half)?;
        }
        let start = l.mesh.cells.len() - l.cell_layer.len();
        n_core = n_core.min(start);
        n_pillow = start - n_core;
        if let Some(max) = spec.box_max {
            let ids = crate::halfplane::drop_outside(l, max, 1e-10 * spec.size)?;
            let retained = |&id: &&u32| *id != crate::cutmesh::NONE;
            half.dropped = ids.len() - l.mesh.cells.len();
            n_pillow = ids[n_core..start].iter().filter(retained).count();
            n_core = ids[..n_core].iter().filter(retained).count();
            if let Some(f) = &mut fallback {
                f.cells = f.cells.iter().map(|&c| ids[c as usize]).filter(|&id| id != crate::cutmesh::NONE).collect();
            }
        }
        if spec.root_plane.is_some() {
            crate::halfplane::check_root(&l.mesh, &mut half);
        }
        std::fs::create_dir_all(out).map_err(io)?;
        std::fs::write(out.join("root-hold.json"), half.json()).map_err(io)?;
        Some(half)
    } else {
        None
    };
    let t_layers = t.elapsed().as_secs_f64();
    let (m, s) = (lm.as_ref().map_or(&hc.mesh, |l| &l.mesh), &hc.stats);

    std::fs::create_dir_all(out).map_err(io)?;
    if spec.write_shell_quads {
        hexcore::write_shell_quads(&hc.shell, &out.join("shell_quads.bin")).map_err(io)?;
    }
    let t = Instant::now();
    let (mut ni, mut patches) = (0, Vec::new());
    if spec.write_foam {
        (ni, patches) = crate::foam::write_polymesh(m, &out.join("constant").join("polyMesh")).map_err(io)?;
        std::fs::create_dir_all(out.join("system")).map_err(io)?;
        std::fs::write(
            out.join("system").join("controlDict"),
            "FoamFile\n{\n    version 2.0;\n    format ascii;\n    class dictionary;\n    object controlDict;\n}\n\napplication simpleFoam;\nstartFrom startTime;\nstartTime 0;\nstopAt endTime;\nendTime 1;\ndeltaT 1;\nwriteControl timeStep;\nwriteInterval 1;\nwritePrecision 15;\nwriteFormat ascii;\n",
        )
        .map_err(io)?;
        let hdr = |f: &str| format!("FoamFile\n{{\n    version 2.0;\n    format ascii;\n    class dictionary;\n    object {f};\n}}\n\n");
        std::fs::write(
            out.join("system").join("fvSchemes"),
            hdr("fvSchemes") + "ddtSchemes { default steadyState; }\ngradSchemes { default Gauss linear; }\ndivSchemes { default none; }\nlaplacianSchemes { default Gauss linear corrected; }\ninterpolationSchemes { default linear; }\nsnGradSchemes { default corrected; }\n",
        )
        .map_err(io)?;
        std::fs::write(out.join("system").join("fvSolution"), hdr("fvSolution") + "solvers {}\n").map_err(io)?;
    }
    let t_foam = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let lbad: &[([f64; 3], usize, f64)] = lm.as_ref().map_or(&[], |l| &l.stats.bad_cells);
    let mesh = crate::report::analyze_mesh(m, &crate::report::Locate { tris, geom, h_surf, delta, nlayers, growth: lm.as_ref().map_or(growth, |l| 0.5 * (l.stats.growth_min + l.stats.growth_max)), n_core, n_pillow, layer_bad: lbad, cell_layer: lm.as_ref().map_or(&[], |l| &l.cell_layer) });
    if spec.write_foam {
        crate::report::write_cellset(out, &mesh.bad_cells).map_err(io)?;
    }
    // places changed by the layer fallback, described like the issue clusters
    let treated: Vec<crate::report::Treated> = match &fallback {
        Some(f) if !f.sites.is_empty() => {
            let loc = crate::report::Locate { tris, geom, h_surf, delta, nlayers, growth, n_core, n_pillow, layer_bad: &[], cell_layer: &[] };
            let at: Vec<[f64; 3]> = f.sites.iter().map(|x| x.at).collect();
            let d = crate::report::describe_points(&at, &loc);
            let dy0v = lm.as_ref().map_or(1.0, |l| l.stats.dy0).max(1e-300);
            f.sites
                .iter()
                .zip(d)
                .map(|(x, (feature, cause, suggestion))| crate::report::Treated { at: x.at, action: x.action, quads: x.quads, wall_area: x.wall_area, layers: x.layers, first_ratio: if x.action == "wall nodes moved" { x.first_h } else { x.first_h / dy0v }, feature, cause, suggestion, flipped: x.flipped })
                .collect()
        }
        _ => Vec::new(),
    };
    if spec.write_foam {
        if let Some(f) = &fallback {
            crate::report::write_cellset_named(out, "mantleTreatedCells", &f.cells).map_err(io)?;
        }
        let sets: Vec<&str> = [("mantleTreatedCells", fallback.as_ref().is_some_and(|f| !f.cells.is_empty())), ("mantleBadCells", !mesh.bad_cells.is_empty())].iter().filter(|x| x.1).map(|x| x.0).collect();
        if !sets.is_empty() {
            std::fs::write(out.join("constant").join("fvOptions.mantle"), crate::report::fvoptions_example(&sets)).map_err(io)?;
        }
    }
    let t_report = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let s2 = if spec.write_su2 { crate::su2::write_su2(m, &out.join("mesh.su2")).map_err(io)? } else { Default::default() };
    let t_su2 = t.elapsed().as_secs_f64();

    let pj: Vec<String> = patches.iter().map(|(n, c)| format!("\"{n}\": {c}")).collect();
    let stg = |x: &hexcore::SjStage| format!("{{\"min\": {:e}, \"mean\": {:.6}, \"n_lt_0p1\": {}, \"n_lt_0p2\": {}, \"n_lt_0p3\": {}}}", x.min, x.mean, x.n_lt_0p1, x.n_lt_0p2, x.n_lt_0p3);
    let lj = lm.as_ref().map_or(String::new(), |l| format!(", \"layers\": {}, \"t_layers_total\": {:.3}", l.stats.json(), t_layers));
    let lj = match &relax {
        Some(r) => format!("{lj}, \"relax_first\": {}", r.json()),
        None => lj,
    };
    let lj = match &merged {
        Some(r) => format!("{lj}, \"layer_merge\": {}", r.json()),
        None => lj,
    };
    let lj = match &fallback {
        Some(f) => {
            let sites: Vec<String> = f.sites.iter().map(|x| format!("{{\"at\": [{:e}, {:e}, {:e}], \"action\": \"{}\", \"quads\": {}, \"wall_area\": {:e}, \"layers\": [{}, {}], \"first_h\": {:e}}}", x.at[0], x.at[1], x.at[2], x.action, x.quads, x.wall_area, x.layers.0, x.layers.1, x.first_h)).collect();
            format!("{lj}, \"fallback\": {}, \"fallback_sites\": [{}]", f.json(), sites.join(", "))
        }
        None => lj,
    };
    let lj = match &fix {
        Some(f) => format!("{lj}, \"layer_untangle\": {}", f.json()),
        None => lj,
    };
    let ext = format!(
        ", \"sj_min_initial\": {:e}, \"sj_min_after_smooth\": {:e}, \"sj_min_after_opt\": {:e}, \"n_sj_below_0p1\": {}, \"n_sj_below_0p3\": {}, \"opt_sweeps\": {}, \"moved_core_vertices\": {}, \"core_sj_min\": {:e}, \"t_opt\": {:.3}, \"fillet\": {}, \"ridge_nodes\": {}, \"grid_nodes\": {}, \"t_shell\": {:.3}, \"stage_initial\": {}, \"stage_smooth\": {}, \"stage_opt\": {}, \"graded_shell\": {}, \"odd_faces\": {}, \"tjoin_edges\": {}, \"tjoin_max_path\": {}, \"tpl_count\": [{}, {}, {}, {}], \"shell_faces\": {}, \"shell_levels\": {}, \"transition_cells\": {}, \"removed_parity\": {}",
        s.stage_initial.min, s.stage_smooth.min, s.stage_opt.min, s.n_sj_below_0p1, s.n_sj_below_0p3, s.opt_sweeps, s.moved_core_vertices, s.core_sj_min, s.t_opt, opt.fillet, s.ridge_nodes, s.grid_nodes, s.t_shell, stg(&s.stage_initial), stg(&s.stage_smooth), stg(&s.stage_opt), opt.graded_shell, s.odd_faces, s.tjoin_edges, s.tjoin_max_path, s.tpl_count[0], s.tpl_count[1], s.tpl_count[2], s.tpl_count[3], s.shell_faces, s.shell_levels, s.transition_cells, s.removed_parity
    ) + &lj;
    // S4 / S5 members, only when a non-default pillow option is on (default summaries stay byte-identical)
    let ext = if opt.pillow_init != hexcore::PillowInit::ClosestPoint || opt.untangler != hexcore::Untangler::Local {
        let c = &s.cone;
        let f = &s.ff;
        ext + &format!(
            ", \"pillow_init\": \"{}\", \"untangler\": \"{}\", \"sj_cp_min\": {:e}, \"cone_dirs\": {}, \"cone_moves_accepted\": {}, \"pocket_quads\": {}, \"cone\": {{\"ran\": {}, \"n_violators\": {}, \"n_active\": {}, \"iters\": {}, \"n_projected\": {}, \"n_lemma_h\": {}, \"n_no_cone\": {}, \"n_ray_miss\": {}, \"e2_fail\": {}, \"e3_fail\": {}, \"e4_fail\": {}, \"e5_fail\": {}, \"cert_fail\": {}, \"fail_initial\": {}, \"fail_final\": {}, \"inflated\": {}, \"pockets\": {}, \"sigma\": {:e}, \"sigma_fan\": {:e}, \"refined\": {}}}, \"foldfree\": {{\"ran\": {}, \"phase\": \"{}\", \"cells\": {}, \"iterations\": {}, \"dmin_start\": {:e}, \"dmin_end\": {:e}, \"certificate_pass\": {}, \"bad_cells\": {}, \"time\": {:.3}}}",
            if opt.pillow_init == hexcore::PillowInit::Cone { "cone" } else { "cp" },
            if opt.untangler == hexcore::Untangler::Pillow { "pillow" } else { "local" },
            s.sj_cp_min, s.cone_dirs, s.cone_moves_accepted, s.pocket_quads, s.cone_ran, c.n_violators, c.n_active, c.iters, c.n_projected, c.n_lemma_h, c.n_no_cone, c.n_ray_miss, c.e2_fail, c.e3_fail, c.e4_fail, c.e5_fail, c.cert_fail, c.fail_initial, c.fail_final, c.inflated, c.pockets, c.sigma, c.sigma_fan, c.refined,
            f.ran, f.phase, f.cells, f.iterations, f.dmin_start, f.dmin_end, f.certificate_pass, f.bad_cells, f.time
        )
    } else {
        ext
    };
    let h = |a: &[usize; 5]| format!("[{}, {}, {}, {}, {}]", a[0], a[1], a[2], a[3], a[4]);
    let json = format!(
        "{{\"leaves\": {}, \"balance_violations\": {}, \"delta\": {}, \"gamma\": {}, \"theta_max\": {}, \"core_initial\": {}, \"core_cells\": {}, \"removed_margin\": {}, \"removed_nonfluid\": {}, \"removed_nonmanifold\": {}, \"removed_hanging\": {}, \"removed_split\": {}, \"removed_normal\": {}, \"added_fill\": {}, \"removed_jacobian\": {}, \"rounds\": {}, \"post_rounds\": {}, \"budget_hit\": {}, \"unprojected\": {}, \"ray_targets\": {}, \"smooth_ray_moves\": {}, \"manifold_iters\": {}, \"core_boundary_quads\": {}, \"core_boundary_verts\": {}, \"open_edges\": {}, \"nonmanifold_edges_final\": {}, \"nonmanifold_verts_final\": {}, \"normal_violations_final\": {}, \"jacobian_violations_final\": {}, \"pillow_hexes\": {}, \"core_hex\": {}, \"core_poly\": {}, \"core_split_faces\": {}, \"sj_min_before\": {:e}, \"sj_min_after\": {:e}, \"sj_mean\": {:.6}, \"n_sj_below_0p2\": {}, \"n_sj_below_0\": {}, \"sj_hist_before\": {}, \"sj_hist_after\": {}, \"max_proj_dist_over_h\": {:.4}, \"smooth_accepted\": {}, \"smooth_rejected\": {}, \"core_move_rejected\": {}, \"cells\": {}, \"hex_cells\": {}, \"poly_cells\": {}, \"orphan_faces\": {}, \"nonmanifold_faces\": {}, \"nonpositive_cells\": {}, \"min_vol_ratio\": {:e}, \"volume\": {:.15e}, \"n_points\": {}, \"n_faces\": {}, \"n_internal_faces\": {}, \"patches\": {{{}}}, \"su2\": {{\"tet\": {}, \"hex\": {}, \"prism\": {}, \"pyramid\": {}, \"points\": {}, \"shell_elems\": {}, \"farfield_elems\": {}, \"hex_decomposed\": {}, \"quads_split\": {}, \"nonpositive\": {}}}, \"t_octree\": {:.3}, \"t_hexcore\": {:.3}, \"t_core\": {:.3}, \"t_manifold\": {:.3}, \"t_normal\": {:.3}, \"t_pillow\": {:.3}, \"t_smooth\": {:.3}, \"t_assemble\": {:.3}, \"t_foam\": {:.3}, \"t_su2\": {:.3}, \"t_total\": {:.3}{}}}",
        s.leaves, viol, delta, opt.gamma, opt.theta_max, s.core_initial, n_core, s.removed_margin, s.removed_nonfluid, s.removed_nonmanifold, s.removed_hanging, s.removed_split, s.removed_normal, s.added_fill, s.removed_jacobian, s.rounds, s.post_rounds, s.budget_hit, s.unprojected, s.ray_targets, s.smooth_ray_moves, s.manifold_iters, s.core_boundary_quads, s.core_boundary_verts, s.open_edges, s.nonmanifold_edges_final, s.nonmanifold_verts_final, s.normal_violations_final, s.jacobian_violations_final, n_pillow, s.core_hex, s.core_poly, s.core_split_faces, s.sj_min_before, s.sj_min_after, s.sj_mean, s.n_sj_below_0p2, s.n_sj_below_0, h(&s.sj_hist_before), h(&s.sj_hist_after), s.max_proj_dist_over_h, s.smooth_accepted, s.smooth_rejected, s.core_move_rejected,
        m.cells.len(), m.stats.hex_cells, m.stats.poly_cells, m.stats.orphan_faces, m.stats.nonmanifold_faces, m.stats.n_nonpositive_cells, m.stats.min_vol_ratio, m.stats.volume, m.points.len(), m.faces.len(), ni, pj.join(", "),
        s2.n_tet, s2.n_hex, s2.n_prism, s2.n_pyramid, s2.n_points, s2.n_wall_elems, s2.n_far_elems, s2.hex_decomposed, s2.quads_split, s2.nonpositive,
        t_octree, t_hexcore, s.t_core, s.t_manifold, s.t_normal, s.t_pillow, s.t_smooth, s.t_assemble, t_foam, t_su2, t0.elapsed().as_secs_f64(), ext
    );
    let ls = lm.as_ref().map(|l| &l.stats);
    Ok(Summary {
        treated,
        json,
        delta,
        dy0: ls.map_or(0.0, |l| l.dy0),
        cells: m.cells.len(),
        hex_cells: m.stats.hex_cells,
        poly_cells: m.stats.poly_cells,
        n_prism: s2.n_prism,
        n_pyramid: s2.n_pyramid,
        n_points: m.points.len(),
        // from the final geometry (layer post-passes move points after assembly)
        nonpositive_cells: mesh.metrics.n_neg_vol,
        orphan_faces: m.stats.orphan_faces,
        core_cells: n_core,
        pillow_hexes: n_pillow,
        layer_cells: if half_domain.is_some() { m.cells.len() - n_core - n_pillow } else { ls.map_or(0, |l| l.hex + l.prism + l.pyramid + l.poly) },
        half_domain,
        layer_nonpositive: ls.map_or(0, |l| l.n_nonpositive),
        folds: ls.map_or([0; 3], |l| [l.folded_before, l.fold_merges, l.folded_after]),
        layer_sj_min: ls.map_or(f64::NAN, |l| l.sj_min),
        first_min: ls.map_or(0.0, |l| l.first_min),
        first_median: ls.map_or(0.0, |l| l.first_median),
        first_max: ls.map_or(0.0, |l| l.first_max),
        growth_used: ls.map_or([0.0; 2], |l| [l.growth_min, l.growth_max]),
        sj_min_core: s.sj_min_after,
        su2_nonpositive: s2.nonpositive,
        t_octree,
        t_hexcore,
        t_layers,
        t_foam,
        t_su2,
        t_total: t0.elapsed().as_secs_f64(),
        curv,
        leaves_per_level: {
            let mut v = oc.leaves_per_level();
            while v.last() == Some(&0) {
                v.pop();
            }
            v
        },
        t_sizing,
        mesh,
        n_faces: m.faces.len(),
        n_internal_faces: ni,
        volume: m.stats.volume,
        growth_min: ls.map_or(0.0, |l| l.growth_min),
        growth_max: ls.map_or(0.0, |l| l.growth_max),
        t_report,
        hc: hc.stats.clone(),
    })
}
