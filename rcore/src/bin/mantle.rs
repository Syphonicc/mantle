//! mantle: STL -> shell-first hybrid CFD mesh (OpenFOAM polyMesh + SU2). See `--help`.
use rcore::dexel::Tri;
use rcore::hexcore::{self, Options};
use rcore::checks;
use rcore::pipeline::{self, MeshSpec, Summary};
use rcore::report;
use rcore::sizing::CurvOptions;
use rcore::stl;
use std::path::{Path, PathBuf};

const HELP: &str = "mantle: shell-first hybrid CFD mesher (hex core + boundary layers) from a closed STL surface

usage: mantle INPUT.stl -o CASE_DIR [options]

  -o, --out DIR        output case directory (required)
  --yplus Y --re RE    first cell from target y+ and Reynolds number (Re on body length; flat-plate Cf = 0.026 Re^(-1/7))
  --dy0 D              first cell height, absolute (overrides --yplus/--re)
  --layers N           boundary layers (default 12; raised automatically, max 60, if dy0 needs growth > 1.3)
  --growth G           layer growth ratio (default 1.2)
  --delta D            layer / shell thickness (default 4 h_surf; caps h_surf at delta/2 when --h-surf is not given)
  --preset P           coarse | medium | fine: h_surf = length / 32 | 48 | 80 (default medium; explicit flags override)
  --h-surf H           surface cell size (default bbox length / preset divisor)
  --farfield F         domain side = F * bbox length, cube centred on the body (default 5)
  --level L            octree depth (default: smallest with side/2^L <= h_surf)
  --domain-size S      exact cube side (requires --level, overrides --farfield)
  --domain-origin X,Y,Z lower corner of the cube (requires --domain-size, default centred on the body)
  --grade G --h-max H --repair-sj R      bulk size gradation (default 0.25), largest cell (default none), layer repair threshold (default 0.05)
  --root-plane Y       half domain on the lower y face of --domain-origin, written as the root patch
  --root-tol T         maximum rim correction as a fraction of h_surf (default 0.5)
  --box-max X,Y,Z      drop the cells starting on or beyond this corner, uncut; each limit must be an octree face plane
  --fillet F           shell fillet radius at concave creases, in units of delta (default 1.0; 0 = plain offset)
  --feature-angle DEG  sharp-edge threshold (default 60): edges turning more get multiple layer directions (fans); smoother facet edges get smoothed
                       normals. 60 deg keeps the first cell's scaled Jacobian >= cos(30 deg) = 0.87 where an edge is smoothed
  --shell-centroid N   centroidal smoothing sweeps of the shell quads (default 10, 0 = off): lowers the OpenFOAM skewness of every layer cell;
                       vertices of sharp-edge fans are not moved
  --relax-first on|off local first-height relaxation (default on): where a layer cell cannot be valid at the requested first height (its base is
                       warped by more than its height, e.g. at feature corners of thin trailing edges) the first height of those columns is raised
  --layer-untangle on|off  certified untangling of the layer cells around invalid cells (experimental, default off; fold-free optimiser)
  --wall-normals phong|nearest  column feet (default phong): smooth crease-split wall normals, the near-wall part of every
                       column follows the normal of its foot, so feet do not collapse onto facet edges of faceted round walls (leading edges)
  --edge-nodes on|off  structured fans: wall nodes of columns on sharp convex edges from a 1D discretisation of the edge curve (default on; off = cluster feet by proximity)
  --curvature on|off   curvature-based surface sizing: h = clamp(c R, h_min, h_surf) per triangle (default OFF, experimental: the hex core / pillow needs one uniform shell level, so size transitions on the shell break it, see README of the sizing module); sharp edges (dihedral > 60 deg) are ignored
  --graded-shell on|off graded conforming shell (experimental, default off): shell quads may change size 2:1 (surface T-join + face templates, `surfq`), so curvature sizing can refine leading edges and tips; off = one uniform shell level
  --pillow-init cp|cone start of the pillow tops (experimental, default cp = closest-point targets): cone = ray targets of a cone field that keeps every fibre inside the cone of its incident core-boundary quad normals (fixes folded pillow hexes at 2:1 steps of the graded core boundary)
  --untangler local|pillow pillow-layer untangler (experimental, default local = pattern search): pillow = certified fold-free solve on the pillow + one ring of core hexes; falls back to local if its certificate fails
  --edge-refine F      feature refinement (experimental): surface size F * h_surf within the layer thickness of sharp edges (finer trailing-edge fans;
                       use with --graded-shell on --pillow-init cone)
  --grade-z Z --grade-fac F  test hook: triangles with centroid z > Z get the surface size F * h_surf (default F 0.5); use with --graded-shell on
  --curv-c C           cells per radius of curvature, h = C R (default 0.25, ~25 cells per circle)
  --h-min H            smallest surface size (default h_surf / 8; the octree gets at most 3 extra levels)
  --su2-only           write only CASE_DIR/mesh.su2
  --foam-only          write only the OpenFOAM case
  --force              mesh even if the input checks find fatal problems (open / non-manifold / inconsistent / inward surface)
  --report-only        run the input checks and sizing warnings only, print them (and write CASE_DIR/mantle_report.md if -o is given), exit
  --no-layers-at X,Y,Z,R  remove the boundary layers within R of the point (columns there get evenly spaced cells, blended over two rings;
                       repeatable). For spots the report flags, when resolved layers there are not worth the cell quality
  --exp NAME[,NAME]    switch on experimental features (off by default, not validated as defaults; recorded in the report)
  --list-exp           list the experimental features with their status and evidence, exit
  --quiet              no stdout summary
  --json               print the JSON summary instead of the text summary
  -h, --help           this text

output: CASE_DIR/constant/polyMesh (patches wall, farfield), CASE_DIR/system/*, CASE_DIR/mesh.su2, CASE_DIR/mantle_summary.json,
        CASE_DIR/mantle_report.md (input checks, sizing, checkMesh-equivalent quality, localised issues, suggestions),
        CASE_DIR/constant/polyMesh/sets/mantleBadCells (cellSet of bad cells: foamToVTK -cellSet mantleBadCells, open in ParaView)
The STL must be a closed, consistently oriented surface (any units; the mesh uses the same units).";

struct Cli {
    input: PathBuf,
    out: PathBuf,
    yplus: Option<f64>,
    re: Option<f64>,
    dy0: Option<f64>,
    layers: Option<usize>,
    growth: f64,
    delta: Option<f64>,
    h_surf: Option<f64>,
    farfield: f64,
    preset: String,
    level: Option<u8>,
    fillet: f64,
    angle: f64,
    edge_nodes: bool,
    phong: bool,
    untangle_layers: bool,
    relax_first: bool,
    curvature: bool,
    graded: bool,
    pillow_init: hexcore::PillowInit,
    untangler: hexcore::Untangler,
    grade_z: Option<f64>,
    grade_fac: f64,
    edge_refine: Option<f64>,
    fan_split: Option<f64>,
    shell_centroid: usize,
    fan_align: (bool, bool),
    fan_bend: bool,
    fan_refine: Option<f64>,
    no_layers: Vec<([f64; 3], f64)>,
    curv_c: f64,
    h_min: Option<f64>,
    su2: bool,
    foam: bool,
    quiet: bool,
    json: bool,
    force: bool,
    report_only: bool,
    grade: f64,
    h_max: f64,
    repair_sj: f64,
    domain_origin: Option<[f64; 3]>,
    domain_size: Option<f64>,
    root_plane: Option<f64>,
    root_tol: f64,
    box_max: Option<[f64; 3]>,
    exps: Vec<String>,
    list_exp: bool,
}

fn parse_args(args: &[String]) -> Result<Option<Cli>, String> {
    let mut c = Cli { input: PathBuf::new(), out: PathBuf::new(), yplus: None, re: None, dy0: None, layers: None, growth: 1.2, delta: None, h_surf: None, farfield: 5.0, preset: "medium".into(), level: None, fillet: 1.0, angle: 60.0, edge_nodes: true, phong: true, untangle_layers: false, relax_first: true, curvature: false, graded: false, pillow_init: hexcore::PillowInit::ClosestPoint, untangler: hexcore::Untangler::Local, grade_z: None, grade_fac: 0.5, edge_refine: None, fan_split: None, shell_centroid: 10, fan_align: (false, false), fan_bend: false, fan_refine: None, no_layers: Vec::new(), curv_c: 0.25, h_min: None, su2: true, foam: true, quiet: false, json: false, force: false, report_only: false, exps: Vec::new(), list_exp: false, grade: 0.25, h_max: f64::INFINITY, repair_sj: 0.05, domain_origin: None, domain_size: None, root_plane: None, root_tol: 0.5, box_max: None };
    let (mut have_in, mut have_out) = (false, false);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = |what: &str| it.next().ok_or_else(|| format!("{a} needs a value ({what})")).cloned();
        let num = |s: String, a: &str| s.parse::<f64>().ok().filter(|x| x.is_finite() && *x > 0.0 || (a == "--fillet" || a == "--feature-angle") && *x == 0.0).ok_or_else(|| format!("{a}: need a positive number, got '{s}'"));
        match a.as_str() {
            "-h" | "--help" => return Ok(None),
            "-o" | "--out" => (c.out, have_out) = (PathBuf::from(val("directory")?), true),
            "--yplus" => c.yplus = Some(num(val("Y")?, a)?),
            "--re" => c.re = Some(num(val("RE")?, a)?),
            "--dy0" => c.dy0 = Some(num(val("D")?, a)?),
            "--layers" => c.layers = Some(val("N")?.parse().ok().filter(|n| (0..=60).contains(n)).ok_or("--layers: integer 0..60 (0: core and pillow only)")?),
            "--growth" => c.growth = num(val("G")?, a).and_then(|g| if g >= 1.0 && g <= 1.5 { Ok(g) } else { Err("--growth: need 1.0..1.5".to_string()) })?,
            "--delta" => c.delta = Some(num(val("D")?, a)?),
            "--h-surf" => c.h_surf = Some(num(val("H")?, a)?),
            "--farfield" => c.farfield = num(val("F")?, a).and_then(|f| if f >= 2.0 { Ok(f) } else { Err("--farfield: need >= 2".to_string()) })?,
            "--preset" => c.preset = val("coarse|medium|fine")?.to_lowercase(),
            "--level" => c.level = Some(val("L")?.parse().ok().filter(|l| (1..=16).contains(l)).ok_or("--level: integer 1..16")?),
            "--fillet" => c.fillet = num(val("F")?, a)?,
            "--feature-angle" => c.angle = num(val("DEG")?, a)?,
            "--relax-first" => c.relax_first = match val("on|off")?.as_str() { "on" => true, "off" => false, o => return Err(format!("--relax-first: on|off, got '{o}'")) },
            "--layer-untangle" => c.untangle_layers = match val("on|off")?.as_str() { "on" => true, "off" => false, o => return Err(format!("--layer-untangle: on|off, got '{o}'")) },
            "--wall-normals" => c.phong = match val("nearest|phong")?.as_str() { "nearest" => false, "phong" => true, o => return Err(format!("--wall-normals: nearest|phong, got '{o}'")) },
            "--edge-nodes" => c.edge_nodes = match val("on|off")?.as_str() { "on" => true, "off" => false, o => return Err(format!("--edge-nodes: on|off, got '{o}'")) },
            "--curvature" => c.curvature = match val("on|off")?.as_str() { "on" => true, "off" => false, o => return Err(format!("--curvature: on|off, got '{o}'")) },
            "--graded-shell" => c.graded = match val("on|off")?.as_str() { "on" => true, "off" => false, o => return Err(format!("--graded-shell: on|off, got '{o}'")) },
            "--pillow-init" => c.pillow_init = match val("cp|cone")?.as_str() { "cp" => hexcore::PillowInit::ClosestPoint, "cone" => hexcore::PillowInit::Cone, o => return Err(format!("--pillow-init: cp|cone, got '{o}'")) },
            "--untangler" => c.untangler = match val("local|pillow")?.as_str() { "local" => hexcore::Untangler::Local, "pillow" => hexcore::Untangler::Pillow, o => return Err(format!("--untangler: local|pillow, got '{o}'")) },
            "--grade-z" => c.grade_z = Some(val("Z")?.parse::<f64>().map_err(|e| format!("--grade-z: {e}"))?),
            "--edge-refine" => c.edge_refine = Some(num(val("F")?, a)?),
            "--shell-centroid" => c.shell_centroid = val("N")?.parse::<usize>().map_err(|e| format!("--shell-centroid: {e}"))?,
            "--fan-align" => c.fan_align = match val("s|phi|both|off")?.as_str() { "s" => (true, false), "phi" => (false, true), "both" => (true, true), "off" => (false, false), o => return Err(format!("--fan-align: s|phi|both|off, got '{o}'")) },
            "--fan-bend" => c.fan_bend = match val("on|off")?.as_str() { "on" => true, "off" => false, o => return Err(format!("--fan-bend: on|off, got '{o}'")) },
            "--fan-refine" => c.fan_refine = { let v = val("DEG|off")?; if v == "off" { None } else { Some(num(v, a)?) } },
            "--fan-split" => c.fan_split = { let v = val("DEG|off")?; if v == "off" { None } else { Some(num(v, a)?) } },
            "--grade-fac" => c.grade_fac = num(val("F")?, a)?,
            "--curv-c" => c.curv_c = num(val("C")?, a)?,
            "--h-min" => c.h_min = Some(num(val("H")?, a)?),
            "--su2-only" => c.foam = false,
            "--foam-only" => c.su2 = false,
            "--quiet" => c.quiet = true,
            "--json" => c.json = true,
            "--force" => c.force = true,
            "--report-only" => c.report_only = true,
            "--grade" => c.grade = num(val("G")?, a)?,
            "--h-max" => c.h_max = num(val("H")?, a)?,
            "--repair-sj" => c.repair_sj = val("R")?.parse::<f64>().ok().filter(|v| (0.0..=1.0).contains(v)).ok_or("--repair-sj: expected 0..=1")?,
            "--domain-size" => c.domain_size = Some(num(val("S")?, a)?),
            "--domain-origin" => c.domain_origin = Some(triple(&val("X,Y,Z")?, a)?),
            "--root-plane" => c.root_plane = Some(val("Y")?.parse::<f64>().ok().filter(|v| v.is_finite()).ok_or("--root-plane: finite number")?),
            "--root-tol" => c.root_tol = num(val("T")?, a)?,
            "--box-max" => c.box_max = Some(triple(&val("X,Y,Z")?, a)?),
            "--no-layers-at" => {
                let v: Vec<f64> = val("x,y,z,r")?.split(',').map(|x| x.trim().parse::<f64>()).collect::<Result<_, _>>().map_err(|_| "--no-layers-at: need x,y,z,r".to_string())?;
                if v.len() != 4 || !v.iter().all(|x| x.is_finite()) || v[3] <= 0.0 {
                    return Err("--no-layers-at: need x,y,z,r with r > 0".into());
                }
                c.no_layers.push(([v[0], v[1], v[2]], v[3]));
            }
            "--exp" => c.exps.extend(val("name[,name...]")?.split(',').map(|s| s.to_string())),
            "--list-exp" => c.list_exp = true,
            s if s.starts_with('-') => return Err(format!("unknown option {s} (see --help)")),
            s => {
                if have_in {
                    return Err(format!("unexpected extra argument '{s}'"));
                }
                (c.input, have_in) = (PathBuf::from(s), true)
            }
        }
    }
    if c.list_exp {
        return Ok(Some(c));
    }
    if !have_in || (!have_out && !c.report_only) {
        return Err("need INPUT.stl and -o CASE_DIR (see --help)".into());
    }
    if let Some(y) = c.root_plane {
        let origin = c.domain_origin.ok_or("--root-plane requires --domain-origin")?;
        if y != origin[1] {
            return Err("--root-plane must equal the lower y face of --domain-origin".into());
        }
    }
    if c.layers == Some(0) && (c.root_plane.is_some() || c.box_max.is_some()) {
        return Err("half-domain options require at least one layer".into());
    }
    if c.domain_origin.is_some() && c.domain_size.is_none() {
        return Err("--domain-origin requires --domain-size".into());
    }
    if c.domain_size.is_some() && c.level.is_none() {
        return Err("--domain-size requires --level to fix the octree spacing".into());
    }
    if !c.su2 && !c.foam {
        return Err("--su2-only and --foam-only are mutually exclusive".into());
    }
    if !["coarse", "medium", "fine"].contains(&c.preset.as_str()) {
        return Err("--preset: coarse|medium|fine".into());
    }
    if c.yplus.is_some() != c.re.is_some() {
        return Err("--yplus and --re must be given together".into());
    }
    Ok(Some(c))
}

/// Growth ratio r with dy0 (r^n - 1) / (r - 1) = h (1 if dy0 n >= h).
fn growth_needed(h: f64, n: usize, dy0: f64) -> f64 {
    let sum = |r: f64| if (r - 1.0).abs() < 1e-12 { dy0 * n as f64 } else { dy0 * (r.powi(n as i32) - 1.0) / (r - 1.0) };
    if sum(1.0) >= h {
        return 1.0;
    }
    let (mut lo, mut hi) = (1.0, 4.0);
    for _ in 0..60 {
        let m = 0.5 * (lo + hi);
        if sum(m) < h { lo = m } else { hi = m }
    }
    hi
}

type V3 = [f64; 3];
fn sub3(a: V3, b: V3) -> V3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn dot3(a: V3, b: V3) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn cross3(a: V3, b: V3) -> V3 { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }

/// Inward-ray thickness at triangle `t`: ray along -n from its centroid, first hit distance (Moller-Trumbore over all triangles).
fn ray_thickness(tris: &[Tri], t: &Tri, eps: f64) -> Option<f64> {
    let n = cross3(sub3(t[1], t[0]), sub3(t[2], t[0]));
    let nl = dot3(n, n).sqrt();
    if nl < 1e-300 {
        return None;
    }
    let o = [0, 1, 2].map(|k| (t[0][k] + t[1][k] + t[2][k]) / 3.0);
    let d = n.map(|x| -x / nl);
    let mut best = f64::INFINITY;
    for u in tris {
        let (e1, e2) = (sub3(u[1], u[0]), sub3(u[2], u[0]));
        let pv = cross3(d, e2);
        let det = dot3(e1, pv);
        if det.abs() < 1e-300 {
            continue;
        }
        let tv = sub3(o, u[0]);
        let a = dot3(tv, pv) / det;
        let q = cross3(tv, e1);
        let b = dot3(d, q) / det;
        if a < 0.0 || b < 0.0 || a + b > 1.0 {
            continue;
        }
        let dist = dot3(e2, q) / det;
        if dist > eps && dist < best {
            best = dist;
        }
    }
    best.is_finite().then_some(best)
}

/// Thickness scale of the body: the smaller of the shortest bbox side and twice the median inward-ray thickness (rays along -n from up to 300 triangle
/// centroids, first hit distance, Moller-Trumbore); robust against thin trailing edges because only the median is used.
fn thickness(tris: &[Tri], bbox_min_side: f64) -> f64 {
    let eps = 1e-9 * bbox_min_side.max(1e-300);
    let step = (tris.len() / 300).max(1);
    let mut th: Vec<f64> = tris.iter().step_by(step).filter_map(|t| ray_thickness(tris, t, eps)).collect();
    th.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if th.is_empty() { bbox_min_side } else { bbox_min_side.min(2.0 * th[th.len() / 2]) }
}

/// Thickness of the thinnest large part. The surface is split into parts at sharp edges (dihedral > `angle`, welded vertices); every part with at
/// least 5 % of the wall area gets its own scale, 2 x the median ray thickness of up to 100 of its triangles. Returns (scale, area share) of the
/// thinnest such part. A global median misses a thin part next to a thick one (a wing on a fuselage: the median is the fuselage diameter).
fn part_thickness(tris: &[Tri], angle: f64, bbox_min_side: f64) -> Option<(f64, f64)> {
    use std::collections::HashMap;
    let eps = 1e-9 * bbox_min_side.max(1e-300);
    let mut vid: HashMap<[u64; 3], u32> = HashMap::new();
    let tv: Vec<[u32; 3]> = tris.iter().map(|t| t.map(|p| { let k = p.map(f64::to_bits); let n = vid.len() as u32; *vid.entry(k).or_insert(n) })).collect();
    let nrm: Vec<V3> = tris.iter().map(|t| { let n = cross3(sub3(t[1], t[0]), sub3(t[2], t[0])); let l = dot3(n, n).sqrt().max(1e-300); n.map(|x| x / l) }).collect();
    let area: Vec<f64> = tris.iter().map(|t| { let n = cross3(sub3(t[1], t[0]), sub3(t[2], t[0])); 0.5 * dot3(n, n).sqrt() }).collect();
    let mut edges: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    for (i, v) in tv.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (v[k], v[(k + 1) % 3]);
            edges.entry((a.min(b), a.max(b))).or_default().push(i);
        }
    }
    let mut par: Vec<usize> = (0..tris.len()).collect();
    fn find(par: &mut [usize], mut x: usize) -> usize {
        while par[x] != x {
            par[x] = par[par[x]];
            x = par[x];
        }
        x
    }
    let c = angle.to_radians().cos();
    for ts in edges.values() {
        if ts.len() == 2 && dot3(nrm[ts[0]], nrm[ts[1]]) > c {
            let (a, b) = (find(&mut par, ts[0]), find(&mut par, ts[1]));
            par[a] = b;
        }
    }
    let mut parts: HashMap<usize, Vec<usize>> = HashMap::new();
    for i in 0..tris.len() {
        let r = find(&mut par, i);
        parts.entry(r).or_default().push(i);
    }
    if parts.len() < 2 {
        return None;
    }
    let total: f64 = area.iter().sum();
    let mut best: Option<(f64, f64)> = None;
    for ids in parts.values() {
        let share = ids.iter().map(|&i| area[i]).sum::<f64>() / total.max(1e-300);
        if share < 0.05 {
            continue;
        }
        let mut th: Vec<f64> = ids.iter().step_by((ids.len() / 100).max(1)).filter_map(|&i| ray_thickness(tris, &tris[i], eps)).collect();
        if th.is_empty() {
            continue;
        }
        th.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let s = 2.0 * th[th.len() / 2];
        if best.is_none_or(|(b, _)| s < b) {
            best = Some((s, share));
        }
    }
    best
}

fn t(x: f64) -> String {
    format!("{x:.2}s")
}

fn check_domain(origin: V3, side: f64, lo: V3, hi: V3, delta: f64, root: bool, crop: Option<V3>) -> Result<(), String> {
    for (d, axis) in ["x", "y", "z"].iter().enumerate() {
        let end = origin[d] + side;
        if !end.is_finite() || end <= origin[d] {
            return Err(format!("invalid {axis} extent for --domain-origin and --domain-size"));
        }
        let end = crop.map_or(end, |max| max[d]);
        if end <= origin[d] || end > origin[d] + side {
            return Err(format!("--box-max must lie inside the cube on axis {axis}"));
        }
        let lower = lo[d] - origin[d];
        let upper = end - hi[d];
        for (face, gap) in [("min", lower), ("max", upper)] {
            if root && d == 1 && face == "min" {
                if lo[d] > origin[d] || hi[d] <= origin[d] {
                    return Err("--root-plane must intersect the body".into());
                }
                continue;
            }
            if gap < delta && delta - gap > 1e-12 * delta {
                return Err(format!("explicit domain must enclose the body plus delta: {axis}{face} clearance {gap:e}, need {delta:e}"));
            }
        }
    }
    Ok(())
}

fn domain_fields(spec: &MeshSpec) -> String {
    let spacing = spec.size / (1u64 << spec.lmax) as f64;
    let mut fields = format!("\"domain_origin\": {:?}, \"level_spacing\": {spacing:e}", spec.origin);
    if spec.grade != 0.25 {
        fields += &format!(", \"grade\": {}", spec.grade);
    }
    if spec.h_max.is_finite() {
        fields += &format!(", \"h_max\": {}", spec.h_max);
    }
    if spec.repair_sj != 0.05 {
        fields += &format!(", \"repair_sj\": {}", spec.repair_sj);
    }
    fields
}

fn run(c: &Cli) -> Result<(), String> {
    let tris = stl::read(&c.input)?;
    let geom = checks::analyze(&tris, c.angle);
    let input = c.input.display().to_string();
    if geom.has_errors() && !c.force && !c.report_only {
        let md = report::input_markdown(&input, &geom, None);
        if !c.out.as_os_str().is_empty() && std::fs::create_dir_all(&c.out).is_ok() {
            let _ = std::fs::write(c.out.join("mantle_report.md"), &md);
        }
        let msgs: Vec<String> = geom.findings.iter().filter(|f| f.severity == checks::Severity::Error).map(|f| format!("  - {}\n    fix: {}", f.title, f.suggestion)).collect();
        return Err(format!("the input surface has fatal problems, not meshing (use --force to try anyway; details in {}):\n{}", c.out.join("mantle_report.md").display(), msgs.join("\n")));
    }
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in tris.iter().flatten() {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let lb = (0..3).map(|k| hi[k] - lo[k]).fold(0.0, f64::max);
    if lb <= 0.0 {
        return Err("degenerate STL: zero extent".into());
    }
    let div = match c.preset.as_str() { "coarse" => 32.0, "fine" => 80.0, _ => 48.0 };
    let bb_min = (0..3).map(|k| hi[k] - lo[k]).fold(f64::INFINITY, f64::min);
    let mut tscale = thickness(&tris, bb_min);
    // a part at least twice thinner than the global scale (a wing on a fuselage) sets the scale; single-part wings and bodies are unchanged
    let mut part_note = String::new();
    if c.delta.is_none() && std::env::var_os("MANTLE_NO_PART_THICKNESS").is_none() {
        if let Some((ps, share)) = part_thickness(&tris, c.angle, bb_min).filter(|&(ps, _)| ps < 0.5 * tscale) {
            part_note = format!(" from its thinnest part ({:.0} % of the wall; the whole-body median gives {tscale:.4e})", 100.0 * share);
            tscale = ps;
        }
    }
    let mut h_surf = c.h_surf.unwrap_or(lb / div);
    let mut delta = c.delta.unwrap_or(4.0 * h_surf);
    let mut cap = String::new();
    if c.delta.is_none() && delta > 0.5 * tscale {
        delta = 0.5 * tscale;
        if c.h_surf.is_none() {
            h_surf = delta / 2.0;
        }
        cap = format!("thin body (thickness scale {tscale:.4e}{part_note}): delta capped to {delta:.4e} (0.5 t), h_surf {h_surf:.4e} (= delta/2)");
    } else if delta > 0.5 * tscale && !c.quiet && !c.json {
        eprintln!("warning: delta {delta:.3e} > 0.5 x thickness scale {tscale:.3e}: thin parts may produce an invalid shell");
    }
    // the shell must span at least two surface cells: an explicit --delta without --h-surf caps the surface size, like the thin-body rule
    if c.delta.is_some() && c.h_surf.is_none() && h_surf > 0.5 * delta {
        h_surf = 0.5 * delta;
        cap = format!("h_surf {h_surf:.4e} (= delta/2) from the explicit --delta, so the layer shell spans at least two surface cells");
    } else if c.delta.is_some() && c.h_surf.is_some() && delta < 2.0 * h_surf && !c.quiet && !c.json {
        eprintln!("warning: delta {delta:.3e} < 2 x h_surf {h_surf:.3e}: the layer shell is thinner than two surface cells; expect a poor hex core / pillow layer");
    }
    let mut side = c.domain_size.unwrap_or(c.farfield * lb);
    let level = c.level.unwrap_or_else(|| (side / h_surf).log2().ceil().clamp(1.0, 16.0) as u8);
    if c.level.is_none() {
        // the finest octree cell is exactly h_surf (the domain grows to h_surf 2^level >= the requested far field): a thin body with a shell several
        // cells thick (delta / cell > 2) folds at its trailing edge, which a cell size drifting below h_surf with the level rounding caused
        side = h_surf * (1u64 << level) as f64;
    }
    let origin = c.domain_origin.unwrap_or_else(|| [0, 1, 2].map(|d| 0.5 * (lo[d] + hi[d]) - side / 2.0));
    if c.domain_size.is_some() || c.box_max.is_some() {
        check_domain(origin, side, lo, hi, delta, c.root_plane.is_some(), c.box_max)?;
    }
    let sizing = checks::sizing_findings(&geom, &tris, h_surf, delta);
    if c.report_only {
        let md = report::input_markdown(&input, &geom, Some(&sizing));
        if !c.out.as_os_str().is_empty() {
            std::fs::create_dir_all(&c.out).map_err(|e| e.to_string())?;
            std::fs::write(c.out.join("mantle_report.md"), &md).map_err(|e| e.to_string())?;
        }
        print!("{md}");
        if geom.has_errors() {
            return Err("input checks found fatal problems".into());
        }
        return Ok(());
    }
    let dy0_req = c.dy0.or_else(|| c.yplus.zip(c.re).map(|(y, re)| y * lb * (2.0 / (0.026 * re.powf(-1.0 / 7.0))).sqrt() / re));
    let mut n = c.layers.unwrap_or(12);
    let mut note = cap.clone();
    if c.domain_size.is_some() {
        if !note.is_empty() {
            note += "; ";
        }
        let spacing = side / (1u64 << level) as f64;
        note += &format!("domain origin {origin:?}, side {side:e}, level spacing {spacing:e}");
    }
    if let Some(d) = dy0_req {
        if d >= delta {
            return Err(format!("first cell {d:.3e} >= delta {delta:.3e}: increase --delta or reduce y+/dy0"));
        }
        let n0 = n;

        while growth_needed(delta, n, d) > 1.3 && n < 60 {
            n += 1;
        }
        if n != n0 {
            if !note.is_empty() {
                note += "; ";
            }
            note += &format!("layers raised {n0} -> {n} (dy0 {d:.3e} needs growth <= 1.3 to fill delta {delta:.3e})");
        }
        if growth_needed(delta, n, d) > 1.3 {
            note += &format!("; warning: growth {:.2} still > 1.3 at the 60-layer cap", growth_needed(delta, n, d));
        }
    }
    if !note.is_empty() && !c.quiet && !c.json {
        eprintln!("note: {note}");
    }
    let spec = MeshSpec {
        origin,
        size: side,
        lmax: level,
        h_surf,
        grade: c.grade,
        h_max: c.h_max,
        repair_sj: c.repair_sj,
        root_plane: c.root_plane,
        root_tol: c.root_tol,
        box_max: c.box_max,
        delta,
        opt: Options { fillet: c.fillet, graded_shell: c.graded, pillow_init: c.pillow_init, untangler: c.untangler, shell_centroid: c.shell_centroid, ..Options::default() },
        nlayers: n,
        dy0: dy0_req.unwrap_or(-1.0),
        growth: c.growth,
        feature_angle: c.angle,
        edge_nodes: c.edge_nodes,
        phong: c.phong,
        layer_untangle: c.untangle_layers,
        relax_first: c.relax_first,
        curvature: c.curvature,
        grade_z: c.grade_z,
        grade_fac: c.grade_fac,
        edge_refine: c.edge_refine,
        fan_split: c.fan_split,
        fan_align: c.fan_align,
        fan_bend: c.fan_bend,
        fan_refine: c.fan_refine,
        no_layers: c.no_layers.clone(),
        curv: CurvOptions { c: c.curv_c, h_min: c.h_min.unwrap_or(0.0), ..CurvOptions::default() },
        write_foam: c.foam,
        write_su2: c.su2,
        ..MeshSpec::default()
    };
    let r = pipeline::run_with(&tris, &spec, &c.out, Some(&geom))?;
    let params = report::Params {
        input: input.replace('\\', "/"),
        preset: if c.h_surf.is_some() { format!("{} (h_surf set explicitly)", c.preset) } else { c.preset.clone() },
        h_surf,
        delta,
        dy0: r.dy0,
        layers: n,
        growth: c.growth,
        growth_used: r.growth_used,
        fillet: c.fillet,
        level,
        domain: side,
        note: if c.graded { format!("{}{}graded shell: {} faces with odd hanging parity, {} join edges (longest path {}), templates T0/Tc/Ts/T4 {}/{}/{}/{}, {} transition cells, {} shell levels, {} cells removed for parity", note, if note.is_empty() { "" } else { "; " }, r.hc.odd_faces, r.hc.tjoin_edges, r.hc.tjoin_max_path, r.hc.tpl_count[0], r.hc.tpl_count[1], r.hc.tpl_count[2], r.hc.tpl_count[3], r.hc.transition_cells, r.hc.shell_levels, r.hc.removed_parity) } else { note.clone() },
        cells: r.cells,
        hex: r.hex_cells,
        poly: r.poly_cells,
        prism: r.n_prism,
        pyramid: r.n_pyramid,
        points: r.n_points,
        core: r.core_cells,
        pillow: r.pillow_hexes,
        layer_cells: r.layer_cells,
        orphan_faces: r.orphan_faces,
        layer_nonpositive: r.layer_nonpositive,
        folds: r.folds,
        layer_sj_min: r.layer_sj_min,
        su2_nonpositive: r.su2_nonpositive,
        first: [r.first_min, r.first_median, r.first_max],
        volume: r.volume,
    };
    let full = report::Full { geom: &geom, sizing: &sizing, params: &params, mesh: &r.mesh, treated: &r.treated };
    let verdict = report::verdict(&full).text().to_string();
    std::fs::create_dir_all(&c.out).map_err(|e| e.to_string())?;
    let act = rcore::exp::active();
    let mut md = report::markdown(&full);
    if let Some(half) = &r.half_domain {
        md += &half.markdown();
    }
    if !act.is_empty() {
        let line = format!("Experimental features on: {} (not validated as defaults; see `mantle --list-exp`)\n\n", act.join(", "));
        md = md.replacen("## Summary\n\n", &format!("## Summary\n\n{line}"), 1);
    }
    std::fs::write(c.out.join("mantle_report.md"), md).map_err(|e| e.to_string())?;
    let curv_json = r.curv.as_ref().map_or("null".to_string(), |s| format!("{{\"c\": {}, \"h_min\": {:e}, \"h_max\": {:e}, \"refined_tris\": {}, \"sharp_tris\": {}, \"r_min\": {:e}}}", c.curv_c, s.h_min_used, s.h_max_used, s.n_refined, s.n_sharp_tris, s.r_min));
    let exp_json = format!("[{}]", act.iter().map(|n| format!("\"{n}\"")).collect::<Vec<_>>().join(", "));
    let hdr = format!(
        "{{\"experimental\": {}, \"input\": \"{}\", \"n_tris\": {}, \"bbox\": [[{:e}, {:e}, {:e}], [{:e}, {:e}, {:e}]], \"length\": {:e}, \"preset\": \"{}\", \"h_surf\": {:e}, \"delta\": {:e}, \"dy0\": {:e}, \"layers\": {}, \"growth\": {}, \"fillet\": {}, \"level\": {}, \"domain_side\": {:e}, \"cells\": {}, \"hex\": {}, \"poly\": {}, \"prism\": {}, \"pyramid\": {}, \"n_points\": {}, \"nonpositive_cells\": {}, \"orphan_faces\": {}, \"layer_nonpositive\": {}, \"layer_sj_min\": {:e}, \"core_sj_min\": {:e}, \"first_cell\": [{:e}, {:e}, {:e}], \"t\": {{\"octree\": {:.3}, \"hexcore\": {:.3}, \"layers\": {:.3}, \"foam\": {:.3}, \"su2\": {:.3}, \"total\": {:.3}}}, \"verdict\": \"{}\", \"curvature\": {}, \"leaves_per_level\": {:?}, \"pipeline\": ",
        exp_json, c.input.display().to_string().replace('\\', "/").replace('"', "'"), tris.len(), lo[0], lo[1], lo[2], hi[0], hi[1], hi[2], lb, c.preset, h_surf, delta, r.dy0, n, c.growth, c.fillet, level, side, r.cells, r.hex_cells, r.poly_cells, r.n_prism, r.n_pyramid, r.n_points, r.nonpositive_cells, r.orphan_faces, r.layer_nonpositive, r.layer_sj_min, r.sj_min_core, r.first_min, r.first_median, r.first_max, r.t_octree, r.t_hexcore, r.t_layers, r.t_foam, r.t_su2, r.t_total, verdict.replace('"', "'"), curv_json, r.leaves_per_level
    );
    let half = r.half_domain.as_ref().map_or_else(String::new, |h| format!(", \"half_domain\": {}", h.json()));
    let json = format!("{hdr}{}, {}, {}{half}}}\n", r.json, domain_fields(&spec), report::json_fields(&full));
    std::fs::write(c.out.join("mantle_summary.json"), &json).map_err(|e| e.to_string())?;
    if c.json {
        print!("{json}");
    } else if !c.quiet {
        print_text(c, &r, tris.len(), lo, hi, [lb, h_surf, delta, side], n, level, &note);
        print!("{}", report::terminal(&full));
        println!("report file {}", c.out.join("mantle_report.md").display());
    }
    if r.half_domain.as_ref().is_some_and(|h| h.invalid_cells > 0) {
        return Err("root hold left invalid cells, see mantle_summary.json".into());
    }
    if r.orphan_faces > 0 {
        return Err(format!("{} orphan boundary faces (outputs written, but the mesh has holes)", r.orphan_faces));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn print_text(c: &Cli, r: &Summary, nt: usize, lo: [f64; 3], hi: [f64; 3], g: [f64; 4], n: usize, level: u8, note: &str) {
    let [lb, h, d, side] = g;
    println!("input      {} ({nt} triangles)", c.input.display());
    println!("bbox       [{:.4e} {:.4e} {:.4e}] .. [{:.4e} {:.4e} {:.4e}]  (length {lb:.4e})", lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]);
    println!("preset     {}\nparams     h_surf {h:.4e}  delta {d:.4e}  dy0 {:.4e}  layers {n}  growth {} (used {:.3}..{:.3})  fillet {}  level {level}  domain {side:.4e}", if c.h_surf.is_some() { format!("{} (h_surf set explicitly)", c.preset) } else { c.preset.clone() }, r.dy0, c.growth, r.growth_used[0], r.growth_used[1], c.fillet);
    if !note.is_empty() {
        println!("note       {note}");
    }
    println!("cells      {} total: {} hex, {} polyhedra (SU2: {} prism, {} pyramid); core {} + pillow {} + layers {}", r.cells, r.hex_cells, r.poly_cells, r.n_prism, r.n_pyramid, r.core_cells, r.pillow_hexes, r.layer_cells);
    match &r.curv {
        Some(s) => println!("curvature  on (c {}): surface size {:.4e} .. {:.4e} (h_surf {h:.4e}), {} of {} triangles refined, {} touch sharp edges, min R {:.3e}; leaves/level {:?}", c.curv_c, s.h_min_used, s.h_max_used, s.n_refined, s.n_tris, s.n_sharp_tris, s.r_min, r.leaves_per_level),
        None => println!("curvature  off; leaves/level {:?}", r.leaves_per_level),
    }
    println!("quality    non-positive cells {} (layers {}); layer min scaled Jacobian {:.3}; core min scaled Jacobian {:.3}", r.nonpositive_cells, r.layer_nonpositive, r.layer_sj_min, r.sj_min_core);
    println!("first cell min/median/max {:.4e} / {:.4e} / {:.4e}", r.first_min, r.first_median, r.first_max);
    println!("timings    octree {}  hexcore {}  layers {}  foam {}  su2 {}  total {}", t(r.t_octree), t(r.t_hexcore), t(r.t_layers), t(r.t_foam), t(r.t_su2), t(r.t_total));
    println!("output     {}", Path::new(&c.out).display());
}

fn triple(v: &str, option: &str) -> Result<[f64; 3], String> {
    let x: Vec<f64> = v.split(',').filter_map(|x| x.parse::<f64>().ok().filter(|x| x.is_finite())).collect();
    match (x.as_slice(), v.split(',').count()) {
        (&[a, b, c], 3) => Ok([a, b, c]),
        _ => Err(format!("{option}: need X,Y,Z, got '{v}'")),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match parse_args(&args) {
        Ok(None) => println!("{HELP}"),
        Ok(Some(c)) if c.list_exp => print!("{}", rcore::exp::listing()),
        Ok(Some(c)) => {
            if let Err(e) = rcore::exp::set(&c.exps).and_then(|_| run(&c)) {
                eprintln!("mantle: error: {e}");
                std::process::exit(1);
            }
        }
        Err(e) => {
            eprintln!("mantle: {e}");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod domain_tests {
    use super::*;

    #[test]
    fn explicit_domain_args() {
        let args = ["input.stl", "-o", "case", "--domain-origin", "-2,-1,0",
                    "--domain-size", "4", "--level", "6", "--grade", "0.5", "--h-max", "0.25",
                    "--repair-sj", "0"].map(String::from);
        let c = parse_args(&args).unwrap().unwrap();
        assert_eq!(c.domain_origin, Some([-2.0, -1.0, 0.0]));
        assert_eq!(c.domain_size, Some(4.0));
        assert_eq!(c.grade, 0.5);
        assert_eq!(c.h_max, 0.25);
        assert_eq!(c.repair_sj, 0.0);
    }

    #[test]
    fn checks_shell_clearance_on_every_face() {
        let check = |o| check_domain(o, 2.0, [0.0; 3], [1.0; 3], 0.5, false, None);
        assert!(check([-0.5; 3]).is_ok());
        for d in 0..3 {
            for x in [-0.49, -0.51] {
                let mut o = [-0.5; 3];
                o[d] = x;
                assert!(check(o).unwrap_err().contains("clearance"));
            }
        }
    }

    #[test]
    fn half_domain_relaxes_only_the_lower_y_clearance() {
        let check = |origin, crop| check_domain(origin, 4.0, [-0.5; 3], [0.5; 3], 0.25, true, crop);
        let origin = [-2.0, 0.0, -2.0];
        assert!(check(origin, Some([2.0; 3])).is_ok());
        assert!(check([-0.6, 0.0, -2.0], None).is_err());
        assert!(check([-2.0, -1.0, -2.0], None).is_err());
        assert!(check(origin, Some([2.0, 0.6, 2.0])).is_err());
        for plane in ["0.02", "0.1"] {
            let args = ["input.stl", "-o", "case", "--domain-origin", "-2,0,-2",
                        "--domain-size", "4", "--level", "6", "--root-plane", plane].map(String::from);
            assert!(matches!(parse_args(&args), Err(err) if err.contains("lower y face")));
        }
    }

    #[test]
    fn summary_records_effective_domain_and_overrides() {
        let spec = MeshSpec { origin: [-1.0; 3], size: 4.0, lmax: 6, grade: 0.5, h_max: 0.25, repair_sj: 0.0, ..MeshSpec::default() };
        let fields = domain_fields(&spec);
        for item in ["\"domain_origin\": [-1.0, -1.0, -1.0]", "\"level_spacing\": 6.25e-2", "\"grade\": 0.5", "\"h_max\": 0.25", "\"repair_sj\": 0"] {
            assert!(fields.contains(item), "{fields}");
        }
        assert!(!domain_fields(&MeshSpec::default()).contains("h_max"));
    }

    #[test]
    fn rejects_bad_domain_args() {
        for (flag, value) in [("--domain-origin", "0,1"), ("--domain-size", "-1"),
                              ("--domain-origin", "0,1,2"), ("--domain-size", "4"),
                              ("--repair-sj", "NaN"), ("--repair-sj", "-1"), ("--repair-sj", "1.01")] {
            let args = ["input.stl", "-o", "case", flag, value].map(String::from);
            assert!(parse_args(&args).is_err());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// closed axis-aligned box as 12 outward triangles
    fn boxtris(lo: V3, hi: V3) -> Vec<Tri> {
        let p = |i: usize| [if i & 1 == 0 { lo[0] } else { hi[0] }, if i & 2 == 0 { lo[1] } else { hi[1] }, if i & 4 == 0 { lo[2] } else { hi[2] }];
        let quads = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
        quads.iter().flat_map(|q| [[p(q[0]), p(q[1]), p(q[2])], [p(q[0]), p(q[2]), p(q[3])]]).collect()
    }

    #[test]
    fn thin_part_next_to_thick_body_sets_the_scale() {
        // a unit cube and, apart from it, a 0.05 thick plate: the whole-body median sees the cube, the plate's faces are a thin part
        let mut tris = boxtris([0.0; 3], [1.0; 3]);
        tris.extend(boxtris([2.0, 0.0, 0.0], [3.0, 1.0, 0.05]));
        let glob = thickness(&tris, 1.0);
        let (ps, share) = part_thickness(&tris, 60.0, 0.05).expect("parts");
        assert!(glob >= 1.0 - 1e-9, "{glob}");
        assert!((ps - 0.1).abs() < 1e-9 && share > 0.05, "{ps} {share}");
        // a single box: every face is a part, none thinner than the box itself
        let one = boxtris([0.0; 3], [1.0, 1.0, 0.5]);
        let (ps, _) = part_thickness(&one, 60.0, 0.5).expect("parts");
        assert!(ps >= 1.0 - 1e-9, "{ps}");
    }
}
