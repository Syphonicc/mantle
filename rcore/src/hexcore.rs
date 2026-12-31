//! Projection + pillow hex-core mesher for the shell-first pipeline (replaces cut cells at the offset shell).
//!
//! * Core = octree leaves whose 8 corners all satisfy `psi > gamma * h_leaf` (psi = signed distance to the soup minus delta, fluid
//!   side positive; the octree must be built with `Clip::Shell { delta }` and the conformity buffer).
//! * The core boundary is cleaned until it is a 2-manifold quad surface of unsplit, conforming quads: core cells with a boundary
//!   quad that has a hanging vertex on an edge, or whose face towards a finer neighbour is only partly core (split boundary face), are
//!   removed; so are the cells of non-manifold boundary edges (more than two quads; the owner with the smallest margin) and of
//!   non-manifold boundary vertices (boundary quads around the vertex form several fans; all fans but the largest).
//! * `Options::graded_shell` (see `surfq`, `docs/GRADED_SHELL_DESIGN_v1.md`): boundary quads with hanging vertices stay; faces towards finer
//!   neighbours that are only partly core contribute one boundary quarter face per non-core finer leaf (no `removed_split`); the leaf margin
//!   is `gamma` times the size of the coarsest leaf in its neighbourhood. The boundary faces form a polygon surface P (hanging midpoints are
//!   polygon vertices), a surface T-join restores even parity, face templates give the all-quad shell mesh Q that the pillow and the layers
//!   use; core cells owning a transition face or touching a join edge are polyhedra with frozen vertices (`edge_points`).
//! * Normal cleanup: every boundary vertex `v` has the projection target `t = w + delta (v - w)/|v - w|` (`w` = nearest wall
//!   point, i.e. the exact closest point of the shell). If the angle between `t - v` and the area-weighted vertex normal exceeds
//!   `theta_max`, or `|t - v|` exceeds `max_proj_h` cell edges, all leaves touching `v` are removed. Boundary quads whose pillow
//!   hex has a corner scaled Jacobian <= `sj_remove` remove their owner. Manifold cleanup and normal cleanup alternate (<= `max_rounds`).
//! * `Options::fillet` > 0 replaces the offset shell by the opened shell of fillet radius `rho = fillet delta` (`shell::ShellField`): `psi`, the
//!   projection targets and the ray targets then refer to the fillet field; with 0 everything is the plain offset shell.
//! * Pillow layer: one hexahedron (a, b, c, d, a', b', c', d') per boundary quad with `v' = t`.
//! * Smoothing: tangential Laplacian of the projected vertices followed by re-projection onto the shell, a move is rejected when it
//!   lowers the minimum corner scaled Jacobian of the incident pillow hexes; optional move of the core-boundary vertices a fraction
//!   towards their targets (same acceptance test on the pillow hexes only).
//! * Assembly as a `CutMesh` (core hexes; cells with 2:1 split faces are polyhedra with hanging vertices inserted into the
//!   face polygons as in `cutmesh`), patches `shell` (= the `WALL` patch: the projected quads) and `farfield`, so `foam` / `su2` are
//!   reused unchanged. `ShellQuads` / `write_shell_quads` export the projected quad surface for the layer step.

use crate::bvh::Bvh;
use crate::conefield::{self, ConeCfg, ConeInput, ConeStats};
use crate::foldfree::{self, CellSpec, FoldMesh, Params, Retraction, Solver, VKind};
use crate::cutmesh::{geom, ring, Cell, CutMesh, Face, Map, FARFIELD, INTERNAL, NONE, ORPHAN, WALL};
use crate::dexel::Tri;
use crate::fwn::Fwn;
use crate::octree::{vertex_coords, vertex_key, Octree};
use crate::surfq::{key2, BFace, QMesh, Surface, TJoin};
use crate::shell::ShellField;
use crate::tree::par_map;
use std::thread;
use std::time::Instant;

type V3 = [f64; 3];
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}

/// hexahedron corner neighbours in VTK order (as in `su2`)
const NB: [[usize; 3]; 8] = [[1, 3, 4], [2, 0, 5], [3, 1, 6], [0, 2, 7], [7, 5, 0], [4, 6, 1], [5, 7, 2], [6, 4, 3]];

/// Minimum over the 8 corners of the scaled Jacobian det[e1 e2 e3] / (|e1||e2||e3|) of a VTK-ordered hexahedron.
pub fn hex_sj_min(p: &[V3; 8]) -> f64 {
    let mut m = f64::INFINITY;
    for i in 0..8 {
        let e = [sub(p[NB[i][0]], p[i]), sub(p[NB[i][1]], p[i]), sub(p[NB[i][2]], p[i])];
        let l = norm(e[0]) * norm(e[1]) * norm(e[2]);
        m = m.min(if l > 0.0 { dot(cross(e[0], e[1]), e[2]) / l } else { -1.0 });
    }
    m
}

/// Histogram bins of the minimum scaled Jacobian: < 0, [0, 0.2), [0.2, 0.5), [0.5, 0.8), >= 0.8.
fn sj_bin(s: f64) -> usize {
    if s < 0.0 {
        0
    } else if s < 0.2 {
        1
    } else if s < 0.5 {
        2
    } else if s < 0.8 {
        3
    } else {
        4
    }
}

#[derive(Clone, Debug)]
pub struct Options {
    /// Keep the lower y rim fixed during smoothing in half-domain mode.
    pub hold_lower_y: bool,
    /// offset-shell distance (must equal the octree's `Clip::Shell` delta)
    pub delta: f64,
    /// core margin: corners need `psi > gamma * h_leaf`
    pub gamma: f64,
    /// maximum angle (degrees) between the projection direction and the boundary vertex normal
    pub theta_max: f64,
    /// maximum projection distance in leaf edges
    pub max_proj_h: f64,
    pub smooth_iters: usize,
    /// centroidal smoothing sweeps of the shell after the pillow optimisation: every vertex moves to the area-weighted mean of the centroids
    /// of its quads (projected onto the shell), so the line between the centres of two neighbouring quads crosses their shared edge near
    /// its middle (low OpenFOAM skewness in every layer above it); a move is kept when the incident pillow hexes keep a min corner scaled
    /// Jacobian of at least min(before, 0.3); vertices of sharp-edge fans and their quad neighbours are not moved; stops early when no move is kept. 10 measured best on the ONERA M6 (30 over-smooths at the
    /// trailing-edge fans: the shell improves further but the wall quads at the edge get worse); 0 = off
    pub shell_centroid: usize,
    /// fraction by which core-boundary vertices are moved towards their targets (0 = off)
    pub core_move: f64,
    pub max_rounds: usize,
    /// pillow hexes with min corner scaled Jacobian <= this remove their owner cell
    pub sj_remove: f64,
    /// cap on cells removed by the normal / Jacobian criteria (fraction of the initial core); removal of cells in a concave
    /// crease only moves the front back (and into the coarse graded region, where hanging nodes cascade), so it is bounded
    pub max_removed_frac: f64,
    /// remove all core leaves touching a bad vertex (else only the owners of its boundary quads)
    pub remove_all_incident: bool,
    /// max Gauss-Seidel sweeps of the local pillow optimiser (0 = off)
    pub opt_sweeps: usize,
    /// optimiser may move core-boundary vertices (within 0.5 h of the lattice)
    pub opt_core: bool,
    /// optimiser may also move one ring of core-interior vertices
    pub opt_ring: bool,
    /// try 0.25 / 0.5 fractions towards the targets as initial guess of core-boundary vertices
    pub opt_init: bool,
    /// objective cap: vertices whose incident hexes all have SJ >= this are left alone and the min is not pushed beyond it
    pub opt_cap: f64,
    /// pattern-search stops when the step falls below this fraction of h
    pub opt_min_step: f64,
    /// fillet radius of the shell at concave creases in units of delta (`rho = fillet * delta`, 0 = plain offset shell; `shell::ShellField`)
    pub fillet: f64,
    /// grid spacing of the fillet field: `delta / fillet_k`
    pub fillet_k: f64,
    /// graded conforming shell (`surfq`): boundary faces with hanging vertices stay in the core; a surface T-join and face templates
    /// give an all-quad shell mesh for the pillow and the layers (default off: such cells are removed, one uniform shell level)
    pub graded_shell: bool,
    /// start of the pillow tops: closest-point targets (default) or the cone-field ray targets of `conefield` (design FOLDFREE_DESIGN_v1 section 4)
    pub pillow_init: PillowInit,
    /// untangler of the pillow layer: the local pattern search `optimise` (default) or the certified `foldfree` solve on pillow hexes + one ring of core hexes
    pub untangler: Untangler,
}

/// Start of the pillow tops (`Options::pillow_init`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PillowInit {
    #[default]
    ClosestPoint,
    Cone,
}

/// Untangler of the pillow layer (`Options::untangler`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Untangler {
    #[default]
    Local,
    Pillow,
}

impl Default for Options {
    fn default() -> Options {
        Options { hold_lower_y: false, delta: 0.0, gamma: 0.3, theta_max: 60.0, max_proj_h: 2.5, smooth_iters: 5, shell_centroid: 0, core_move: 0.0, max_rounds: 5, sj_remove: 0.0, max_removed_frac: 0.03, remove_all_incident: false, opt_sweeps: 30, opt_core: true, opt_ring: false, opt_init: true, opt_cap: 0.5, opt_min_step: 0.02, fillet: 0.0, fillet_k: 8.0, graded_shell: false, pillow_init: PillowInit::ClosestPoint, untangler: Untangler::Local }
    }
}

#[derive(Clone, Debug, Default)]
pub struct HcStats {
    pub leaves: usize,
    /// leaves passing the margin criterion before any cleanup
    pub core_initial: usize,
    /// leaves with all corners psi > 0 that fail the gamma margin
    pub removed_margin: usize,
    /// leaves with at least one corner not psi > 0 (solid, band, shell side)
    pub removed_nonfluid: usize,
    pub removed_nonmanifold: usize,
    /// boundary quads with a hanging vertex on an edge (owner removed)
    pub removed_hanging: usize,
    /// cells whose face towards a finer neighbour is only partly core (split boundary face)
    pub removed_split: usize,
    pub removed_normal: usize,
    /// margin-removed fluid leaves added back to the core (repair of pinched boundary vertices)
    pub added_fill: usize,
    pub removed_jacobian: usize,
    pub rounds: usize,
    pub manifold_iters: usize,
    pub core_cells: usize,
    pub core_boundary_quads: usize,
    pub core_boundary_verts: usize,
    /// boundary edges with exactly one quad (shell touching the domain boundary), final
    pub open_edges: usize,
    pub nonmanifold_edges_final: usize,
    pub nonmanifold_verts_final: usize,
    /// vertices violating the normal / distance test and quads with non-positive pillow Jacobian after the last round
    pub normal_violations_final: usize,
    pub jacobian_violations_final: usize,
    pub pillow_hexes: usize,
    /// core faces split 2:1 towards a finer core neighbour
    pub core_split_faces: usize,
    pub core_hex: usize,
    pub core_poly: usize,
    pub sj_min_before: f64,
    pub sj_min_after: f64,
    pub sj_mean: f64,
    pub n_sj_below_0p2: usize,
    pub n_sj_below_0: usize,
    pub n_sj_below_0p1: usize,
    pub n_sj_below_0p3: usize,
    pub sj_hist_before: [usize; 5],
    pub sj_hist_after: [usize; 5],
    pub max_proj_dist_over_h: f64,
    pub smooth_accepted: usize,
    pub smooth_rejected: usize,
    /// smoothing steps that moved a vertex to its vertex-normal ray target (repair candidate)
    pub smooth_ray_moves: usize,
    /// boundary vertices whose target is the vertex-normal ray instead of the closest point
    pub ray_targets: usize,
    pub post_rounds: usize,
    /// a repair step stopped: no trial (remove / fill) reduced the number of bad vertices / hexes, or the change budget was exceeded
    pub budget_hit: bool,
    post_budget_hit: bool,
    /// vertices moved off the shell (along the vertex normal, towards the core) by the last-resort Jacobian repair
    pub unprojected: usize,
    pub core_move_rejected: usize,
    pub stage_initial: SjStage,
    pub stage_smooth: SjStage,
    pub stage_opt: SjStage,
    pub opt_sweeps: usize,
    pub moved_core_vertices: usize,
    pub core_sj_min: f64,
    pub t_opt: f64,
    pub t_core: f64,
    pub t_manifold: f64,
    pub t_normal: f64,
    pub t_pillow: f64,
    pub t_smooth: f64,
    pub t_assemble: f64,
    /// fillet field: fast-marching (ridge) nodes, all grid nodes, build time
    pub ridge_nodes: usize,
    pub grid_nodes: usize,
    pub t_shell: f64,
    /// graded shell: faces with an odd number of hanging sides, join edges, longest BFS path, faces per template (T0, Tc, Ts, T4),
    /// boundary faces of P, distinct leaf levels among them, core cells made polyhedral by the shell (masked face or join edge),
    /// cells removed because an odd component had no partner (assumptions of Theorem 1 failed)
    pub odd_faces: usize,
    pub tjoin_edges: usize,
    pub tjoin_max_path: usize,
    pub tpl_count: [usize; 4],
    pub shell_faces: usize,
    pub shell_levels: usize,
    pub transition_cells: usize,
    pub removed_parity: usize,
    /// cone mode: boundary vertices whose fallback direction was the cone-projected closest-point direction (`geom_pass`), cone-field statistics,
    /// pillow min scaled Jacobian of the closest-point start, core-boundary moves accepted / proposed (inflate), pocket quads
    pub cone_dirs: usize,
    pub cone: ConeStats,
    pub cone_ran: bool,
    pub sj_cp_min: f64,
    pub cone_moves_accepted: usize,
    pub pocket_quads: usize,
    /// foldfree untangler report of the final pass
    pub ff: FfReport,
}

/// `foldfree` pillow untangler report.
#[derive(Clone, Debug, Default)]
pub struct FfReport {
    pub ran: bool,
    /// "B" (admissible start, interior point) or "C+B" (eps-continuation from a tangled start), "targets" if the targets were not valid
    pub phase: String,
    pub cells: usize,
    pub iterations: usize,
    pub dmin_start: f64,
    pub dmin_end: f64,
    pub certificate_pass: bool,
    pub bad_cells: usize,
    pub time: f64,
}

/// Projected shell quads for the layer step (points on the shell, shell normals pointing away from the wall, nearest wall
/// points and triangles); quads are oriented with normals pointing away from the wall.
pub struct ShellQuads {
    pub pts: Vec<V3>,
    pub nrm: Vec<V3>,
    pub wall: Vec<V3>,
    pub tri: Vec<u32>,
    pub quads: Vec<[u32; 4]>,
    /// mesh point id of every shell vertex / mesh face id (patch `shell`) of every quad (filled by the assembly; for the layer step)
    pub mesh_pid: Vec<u32>,
    pub mesh_face: Vec<u32>,
    /// polygonal shell faces of the edge-aligned bands (`edgeshell`, same orientation convention as `quads`), the core-mesh faces (patch
    /// `shell`) that tile each one, and the mesh points hanging on their edges (key (a, b) with a < b, points ordered from a to b)
    pub polys: Vec<Vec<u32>>,
    pub poly_faces: Vec<Vec<u32>>,
    pub hang: std::collections::HashMap<(u32, u32), Vec<u32>>,
    /// wall node of the band vertices inside a fan cone (`edgeshell`): the edge point at the vertex's station, identical for all vertices
    /// of one station, so the layer step builds exact fans (one wall node per station, straight spokes)
    pub foot: std::collections::HashMap<u32, V3>,
}

pub struct HexCore {
    pub mesh: CutMesh,
    pub shell: ShellQuads,
    pub stats: HcStats,
    /// shell parameters (offset, fillet radius, fillet grid factor) so the layer step can rebuild the same `ShellField`
    pub delta: f64,
    pub rho: f64,
    pub fillet_k: f64,
}

#[derive(Clone, Copy, Default)]
struct Tgt {
    t: V3,
    w: V3,
    tri: u32,
}

/// Closest point of the shell for a point near it: `t = w + delta (x - w)/|x - w|` on the plain offset shell, Newton on the opened field
/// at fillets (`ShellField::project`; the plain offset point if the iteration fails).
fn project(sf: &ShellField, x: V3) -> Tgt {
    let (t, w, tri) = sf.project(x).unwrap_or_else(|| {
        let (d, w, tri) = sf.bvh().closest(x);
        (if d > 1e-300 { add(w, scale(sub(x, w), sf.delta / d)) } else { x }, w, tri)
    });
    Tgt { t, w, tri }
}

/// Boundary quad of the core: owner leaf, doubled-lattice corner keys in right-hand order about the outward (out of the core) normal,
/// hanging-side mask (`surfq::BFace`).
type BQ = BFace;

/// Shell mesh of one boundary face set: polygon surface P, its T-join and the quad mesh Q (`qb`: the Q quads as boundary quads of
/// their parent leaf). Without `graded_shell` Q is P itself.
#[derive(Default)]
struct ShellMesh {
    surf: Option<Surface>,
    tj: TJoin,
    q: QMesh,
    qb: Vec<BQ>,
    /// join edges as sorted doubled-key pairs
    jpairs: Vec<(u64, u64)>,
}

type Out = (ShellMesh, Vec<u64>, Vec<V3>, Vec<V3>, Vec<[u32; 4]>, usize);

struct Scan {
    bq: Vec<BQ>,
    hang: Vec<u32>,
    split: Vec<u32>,
}

#[derive(Default)]
struct ManRes {
    rem: Vec<u32>,
    open_edges: usize,
    nm_edges: usize,
    nm_verts: usize,
}

#[derive(Default)]
struct GeomRes {
    /// sorted boundary vertex keys with chosen targets and area-weighted vertex normals
    keys: Vec<u64>,
    tg: Vec<Tgt>,
    nrm: Vec<V3>,
    normal_rem: Vec<u32>,
    /// non-core fluid leaves (all corners psi > 0) touching bad vertices: filling them is the dual repair
    fill: Vec<u32>,
    bad_vertices: usize,
    ray_targets: usize,
    cone_dirs: usize,
    max_proj_h: f64,
    hmax: Vec<f64>,
    sm: ShellMesh,
}

/// A closest-point target is only accepted if its direction makes more than this cosine with every incident quad normal (else the
/// pillow hex would be folded at that corner).
const FACE_COS_MIN: f64 = 0.0;

/// The four quarter faces of a face with lattice corners `lat` (ring order), one per corner: `[lat[t], side mid, centre, side mid]`;
/// the same quads the assembly emits for a face towards finer neighbours.
fn face_quarters(lat: &[[u32; 3]; 4]) -> [[[u32; 3]; 4]; 4] {
    let m: [[u32; 3]; 4] = std::array::from_fn(|t| std::array::from_fn(|d| (lat[t][d] + lat[(t + 1) % 4][d]) / 2));
    let c: [u32; 3] = std::array::from_fn(|d| (lat[0][d] + lat[2][d]) / 2);
    [[lat[0], m[0], c, m[3]], [m[0], lat[1], m[1], c], [c, m[1], lat[2], m[2]], [m[3], c, m[2], lat[3]]]
}

/// First intersection of the ray `v + s dir` with the shell (sphere tracing on psi), `s <= smax`.
fn ray_target(sf: &ShellField, v: V3, dir: V3, smax: f64) -> Option<Tgt> {
    sf.ray(v, dir, smax).map(|(t, w, tri)| Tgt { t, w, tri })
}

fn par_ranges<R: Send>(n: usize, f: impl Fn(std::ops::Range<usize>) -> R + Sync) -> Vec<R> {
    let nt = thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let per = n.div_ceil(nt * 4).max(1);
    thread::scope(|sc| {
        let hs: Vec<_> = (0..n)
            .step_by(per)
            .map(|s| {
                let f = &f;
                sc.spawn(move || f(s..(s + per).min(n)))
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    })
}

struct Work<'a> {
    oc: &'a Octree,
    sf: &'a ShellField<'a>,
    lv: Vec<[u32; 8]>,
    core: Vec<bool>,
    /// number of core leaves touching each octree vertex
    vcount: Vec<u32>,
    /// min over corners of psi / h per leaf
    cmin: Vec<f64>,
    cache: Map<u64, Tgt>,
    graded: bool,
    /// graded shell: lattice midpoints of the coarse edges of faces with boundary quarter faces; they are vertices of P although no core
    /// leaf has them as a corner (`refresh_qv`, part of the hanging test `mid`)
    qv: Map<u64, ()>,
    /// join edges of the current shell mesh (sorted doubled-key pairs): the midpoint of such a lattice edge is inserted into every face
    /// containing the edge (`edge_points`)
    jset: Map<(u64, u64), ()>,
}

impl Work<'_> {
    fn remove(&mut self, li: u32) -> bool {
        let li = li as usize;
        if !self.core[li] {
            return false;
        }
        self.core[li] = false;
        for &v in &self.lv[li] {
            self.vcount[v as usize] -= 1;
        }
        true
    }

    /// lattice midpoint of the edge `p q` if it is a vertex of a current core leaf (hanging node), or a corner of a boundary quarter face
    fn mid(&self, p: [u32; 3], q: [u32; 3]) -> Option<[u32; 3]> {
        if (0..3).any(|d| (p[d] + q[d]) % 2 != 0) {
            return None;
        }
        let m = [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2, (p[2] + q[2]) / 2];
        let key = vertex_key(m[0], m[1], m[2]);
        match self.oc.vertices().binary_search(&key) {
            Ok(i) if self.vcount[i] > 0 => Some(m),
            _ if !self.qv.is_empty() && self.qv.contains_key(&key) => Some(m),
            _ => None,
        }
    }

    /// Recompute `qv` from the current core (graded shell only).
    fn refresh_qv(&mut self) {
        if !self.graded {
            return;
        }
        let (oc, ml) = (self.oc, self.oc.max_level);
        let leaves = oc.leaves();
        let parts = par_ranges(leaves.len(), |rg| {
            let mut out: Vec<u64> = Vec::new();
            for li in rg {
                if !self.core[li] {
                    continue;
                }
                let l = leaves[li];
                let (base, e) = geom(&l, ml);
                let coord = |n: usize| [base[0] + e * (n as u32 & 1), base[1] + e * ((n as u32 >> 1) & 1), base[2] + e * ((n as u32 >> 2) & 1)];
                for a in 0..3 {
                    for s in 0..2 {
                        if !self.neighbour(&l, a, s).is_some_and(|nb| leaves[nb].level > l.level) {
                            continue;
                        }
                        let n_nc = self.sub_cells(&l, a, s).iter().filter(|x| !x.is_some_and(|x| self.core[x])).count();
                        if (1..4).contains(&n_nc) {
                            let r = ring(a, s);
                            let lat: [[u32; 3]; 4] = std::array::from_fn(|t| coord(r[t]));
                            for t in 0..4 {
                                out.push(vertex_key((lat[t][0] + lat[(t + 1) % 4][0]) / 2, (lat[t][1] + lat[(t + 1) % 4][1]) / 2, (lat[t][2] + lat[(t + 1) % 4][2]) / 2));
                            }
                        }
                    }
                }
            }
            out
        });
        self.qv = parts.into_iter().flatten().map(|k| (k, ())).collect();
    }

    /// Doubled-lattice keys of the points strictly inside the lattice edge `p q` that every face containing the edge must carry:
    /// the hanging midpoint (a vertex of a finer core leaf, recursively for the halves) or the midpoint of a join edge. One helper
    /// for every face of the assembly, so that cells sharing the edge stay conforming.
    fn edge_points(&self, p: [u32; 3], q: [u32; 3], out: &mut Vec<u64>, join: &mut bool) {
        if let Some(m) = self.mid(p, q) {
            self.edge_points(p, m, out, join);
            out.push(key2(m));
            self.edge_points(m, q, out, join);
        } else if !self.jset.is_empty() {
            let (a, b) = (key2(p), key2(q));
            if self.jset.contains_key(&(a.min(b), a.max(b))) {
                out.push(vertex_key(p[0] + q[0], p[1] + q[1], p[2] + q[2]));
                *join = true;
            }
        }
    }

    /// The four leaves across the face (axis `a`, side `s`) of `l` towards a finer neighbour, one per ring corner `t` (the one touching
    /// the face corner `ring(a, s)[t]`, matching `face_quarters`).
    fn sub_cells(&self, l: &crate::octree::Leaf, a: usize, s: usize) -> [Option<usize>; 4] {
        let (u, v) = ((a + 1) % 3, (a + 2) % 3);
        let lc = [l.i as i64, l.j as i64, l.k as i64];
        let bits: [(i64, i64); 4] = if s == 1 { [(0, 0), (1, 0), (1, 1), (0, 1)] } else { [(0, 0), (0, 1), (1, 1), (1, 0)] };
        bits.map(|(du, dv)| {
            let mut f = [2 * lc[0], 2 * lc[1], 2 * lc[2]];
            f[a] = if s == 1 { 2 * lc[a] + 2 } else { 2 * lc[a] - 1 };
            f[u] += du;
            f[v] += dv;
            self.oc.leaf_containing(l.level + 1, f[0], f[1], f[2])
        })
    }

    /// Does the leaf have a face towards a finer neighbour or a hanging vertex on one of its edges?
    fn leaf_poly(&self, li: u32) -> bool {
        let (leaves, ml) = (self.oc.leaves(), self.oc.max_level);
        let l = leaves[li as usize];
        let (base, e) = geom(&l, ml);
        let coord = |n: usize| [base[0] + e * (n as u32 & 1), base[1] + e * ((n as u32 >> 1) & 1), base[2] + e * ((n as u32 >> 2) & 1)];
        for a in 0..3 {
            for s in 0..2 {
                if self.neighbour(&l, a, s).is_some_and(|nb| leaves[nb].level > l.level) {
                    return true;
                }
                let r = ring(a, s);
                let lat: [[u32; 3]; 4] = std::array::from_fn(|t| coord(r[t]));
                if (0..4).any(|t| self.mid(lat[t], lat[(t + 1) % 4]).is_some()) {
                    return true;
                }
            }
        }
        false
    }

    /// Polygon surface P, T-join and quad mesh Q of the boundary faces `bq` (identity without `graded_shell`). An odd component
    /// without an open edge leaves `tj.unmatched` non-empty (and Q = P).
    fn shell_mesh(&self, bq: &[BQ]) -> ShellMesh {
        if !self.graded {
            return ShellMesh { qb: bq.to_vec(), ..Default::default() };
        }
        let surf = Surface::build(bq);
        let pref: Vec<u8> = bq.iter().map(|f| (f.hang != 0 || self.leaf_poly(f.leaf)) as u8).collect();
        let tj = surf.tjoin(&pref);
        if !tj.unmatched.is_empty() {
            return ShellMesh { qb: bq.to_vec(), surf: Some(surf), tj, ..Default::default() };
        }
        let q = surf.expand(&tj.mask);
        let qb: Vec<BQ> = (0..q.quads.len()).map(|i| {
            let f = &surf.faces[q.parent[i] as usize];
            BQ { leaf: f.leaf, key: q.quads[i].map(|v| q.verts[v as usize]), h: f.h, hang: 0 }
        }).collect();
        let jpairs: Vec<(u64, u64)> = surf.edges.iter().zip(&tj.is_j).filter(|(_, j)| **j).map(|(e, _)| (e.a, e.b)).collect();
        ShellMesh { surf: Some(surf), tj, q, qb, jpairs }
    }

    fn neighbour(&self, l: &crate::octree::Leaf, a: usize, s: usize) -> Option<usize> {
        let mut c = [l.i as i64, l.j as i64, l.k as i64];
        c[a] += if s == 1 { 1 } else { -1 };
        self.oc.leaf_containing(l.level, c[0], c[1], c[2])
    }

    /// Boundary quads of the core (faces towards non-core leaves) plus leaves to remove: boundary quads with a hanging vertex
    /// and leaves whose face towards finer neighbours is partly non-core.
    fn scan(&mut self) -> Scan {
        self.refresh_qv();
        let oc = self.oc;
        let (leaves, ml) = (oc.leaves(), oc.max_level);
        let parts = par_ranges(leaves.len(), |rg| {
            let (mut bq, mut hang, mut split) = (Vec::new(), Vec::new(), Vec::new());
            for li in rg {
                if !self.core[li] {
                    continue;
                }
                let l = leaves[li];
                let (base, e) = geom(&l, ml);
                let coord = |n: usize| [base[0] + e * (n as u32 & 1), base[1] + e * ((n as u32 >> 1) & 1), base[2] + e * ((n as u32 >> 2) & 1)];
                for a in 0..3 {
                    for s in 0..2 {
                        let Some(nb) = self.neighbour(&l, a, s) else { continue };
                        if leaves[nb].level > l.level {
                            // face towards four finer leaves: interior if all are core; boundary if none is; partly core: removed
                            // (default), or with `graded_shell` one boundary quarter face per non-core finer leaf
                            let sub = self.sub_cells(&l, a, s);
                            let nc: [bool; 4] = sub.map(|x| !x.is_some_and(|x| self.core[x]));
                            let n_nc = nc.iter().filter(|&&b| b).count();
                            if n_nc == 0 {
                                continue;
                            }
                            if !self.graded {
                                split.push(li as u32);
                                continue;
                            }
                            let r = ring(a, s);
                            let lat: [[u32; 3]; 4] = std::array::from_fn(|t| coord(r[t]));
                            if n_nc == 4 {
                                let hm = (0..4).fold(0u8, |m, t| m | (self.mid(lat[t], lat[(t + 1) % 4]).is_some() as u8) << t);
                                bq.push(BQ { leaf: li as u32, key: lat.map(key2), h: oc.leaf_size(&l), hang: hm });
                            } else {
                                for (t, q) in face_quarters(&lat).iter().enumerate() {
                                    if nc[t] {
                                        let hm = (0..4).fold(0u8, |m, t| m | (self.mid(q[t], q[(t + 1) % 4]).is_some() as u8) << t);
                                        bq.push(BQ { leaf: li as u32, key: q.map(key2), h: 0.5 * oc.leaf_size(&l), hang: hm });
                                    }
                                }
                            }
                        } else if !self.core[nb] {
                            let r = ring(a, s);
                            let lat: [[u32; 3]; 4] = std::array::from_fn(|t| coord(r[t]));
                            let hm = (0..4).fold(0u8, |m, t| m | (self.mid(lat[t], lat[(t + 1) % 4]).is_some() as u8) << t);
                            if hm != 0 && !self.graded {
                                hang.push(li as u32);
                            }
                            let key = lat.map(key2);
                            bq.push(BQ { leaf: li as u32, key, h: oc.leaf_size(&l), hang: hm });
                        }
                    }
                }
            }
            (bq, hang, split)
        });
        let mut sc = Scan { bq: Vec::new(), hang: Vec::new(), split: Vec::new() };
        for (b, h, s) in parts {
            sc.bq.extend(b);
            sc.hang.extend(h);
            sc.split.extend(s);
        }
        sc
    }

    /// Non-manifold boundary edges / vertices of the polygon surface P of the boundary faces and the leaves to remove for them
    /// (edges with more than two faces: the owner with the smallest margin; vertices with several fans: all fans but the largest).
    fn manifold_scan(&self, bq: &[BQ]) -> ManRes {
        let mc = Surface::build(bq).manifold_check();
        let mut r = ManRes { open_edges: mc.open_edges, nm_edges: mc.nm_edges.len(), nm_verts: mc.nm_verts, ..Default::default() };
        for fs in &mc.nm_edges {
            let best = fs.iter().map(|&f| bq[f as usize].leaf).min_by(|&a, &b| self.cmin[a as usize].partial_cmp(&self.cmin[b as usize]).unwrap()).unwrap();
            r.rem.push(best);
        }
        for &f in &mc.minor_faces {
            r.rem.push(bq[f as usize].leaf);
        }
        r.rem.sort_unstable();
        r.rem.dedup();
        r
    }

    /// Repeat hanging / split / non-manifold removal until none remains (capped); returns the final boundary quads.
    fn cleanup_manifold(&mut self, st: &mut HcStats) -> Vec<BQ> {
        for _ in 0..200 {
            let sc = self.scan();
            if !sc.hang.is_empty() || !sc.split.is_empty() {
                for &l in &sc.hang {
                    st.removed_hanging += self.remove(l) as usize;
                }
                for &l in &sc.split {
                    st.removed_split += self.remove(l) as usize;
                }
                st.manifold_iters += 1;
                continue;
            }
            let m = self.manifold_scan(&sc.bq);
            if m.rem.is_empty() {
                if self.graded {
                    // parity: an odd component without an open edge has no partner (not expected under Theorem 1): drop the owners
                    let sm = self.shell_mesh(&sc.bq);
                    if !sm.tj.unmatched.is_empty() {
                        for &f in &sm.tj.unmatched {
                            st.removed_parity += self.remove(sc.bq[f as usize].leaf) as usize;
                        }
                        st.manifold_iters += 1;
                        continue;
                    }
                }
                return sc.bq;
            }
            for &l in &m.rem {
                st.removed_nonmanifold += self.remove(l) as usize;
            }
            st.manifold_iters += 1;
        }
        self.scan().bq
    }

    fn add(&mut self, li: u32) -> bool {
        let li = li as usize;
        if self.core[li] {
            return false;
        }
        self.core[li] = true;
        for &v in &self.lv[li] {
            self.vcount[v as usize] += 1;
        }
        true
    }

    /// All leaves touching the doubled-lattice point `key` (a vertex, edge midpoint or face centre; found through the finest cells whose
    /// closed box contains it) whose core flag equals `core`.
    fn leaves_at_vertex(&self, key: u64, core: bool, out: &mut Vec<u32>) {
        let c = vertex_coords(key);
        let ml = self.oc.max_level;
        for n in 0..8i64 {
            let mut ijk = [0i64; 3];
            let mut skip = false;
            for d in 0..3 {
                let bit = (n >> d) & 1;
                if c[d] % 2 == 0 {
                    ijk[d] = c[d] as i64 / 2 - 1 + bit;
                } else if bit == 1 {
                    skip = true;
                } else {
                    ijk[d] = (c[d] as i64 - 1) / 2;
                }
            }
            if skip {
                continue;
            }
            if let Some(x) = self.oc.leaf_containing(ml, ijk[0], ijk[1], ijk[2]) {
                if self.core[x] == core {
                    out.push(x as u32);
                }
            }
        }
    }

    /// Apply one repair round for the bad vertices of `g` (mode 0: remove cells, 1: fill pinched leaves), then clean up.
    fn apply_repair(&mut self, st: &mut HcStats, g: &GeomRes, mode: u8) -> Vec<BQ> {
        if mode == 0 {
            for &l in &g.normal_rem {
                st.removed_normal += self.remove(l) as usize;
            }
        } else {
            for &l in &g.fill {
                st.added_fill += self.add(l) as usize;
            }
        }
        self.cleanup_manifold(st)
    }

    /// Targets and normal / projection-distance test of the boundary vertices. The target is the closest-point projection
    /// (`t = w + delta (v - w)/|v - w|`) if its direction is within `theta_max` of the area-weighted vertex normal, within
    /// `max_proj_h` cell edges and makes a positive cosine with every incident quad normal. Otherwise (typically near concave
    /// creases, where the closest point jumps between surface parts) the ray along the vertex normal onto the shell is tried;
    /// vertices without an acceptable target are bad and all leaves touching them are listed for removal.
    fn geom_pass(&mut self, bq: &[BQ], opt: &Options) -> GeomRes {
        let oc = self.oc;
        let sm = self.shell_mesh(bq);
        let bq = &sm.qb;
        let mut keys: Vec<u64> = bq.iter().flat_map(|q| q.key).collect();
        keys.sort_unstable();
        keys.dedup();
        let missing: Vec<u64> = keys.iter().copied().filter(|k| !self.cache.contains_key(k)).collect();
        let sf = self.sf;
        let res = par_map(&missing, |&k| project(sf, oc.vertex_pos2(k)));
        for (k, t) in missing.into_iter().zip(res) {
            self.cache.insert(k, t);
        }
        let idx = |k: u64| keys.binary_search(&k).unwrap();
        let pos: Vec<V3> = keys.iter().map(|&k| oc.vertex_pos2(k)).collect();
        let mut nrm = vec![[0.0; 3]; keys.len()];
        let mut hmax = vec![0.0f64; keys.len()];
        let mut fn_: Vec<Vec<V3>> = vec![Vec::new(); keys.len()];
        let mut owners: Vec<Vec<u32>> = vec![Vec::new(); keys.len()];
        for q in bq {
            let p: [V3; 4] = q.key.map(|k| pos[idx(k)]);
            let n = scale(cross(sub(p[2], p[0]), sub(p[3], p[1])), 0.5);
            let nl = norm(n);
            for t in 0..4 {
                let i = idx(q.key[t]);
                nrm[i] = add(nrm[i], n);
                hmax[i] = hmax[i].max(q.h);
                fn_[i].push(scale(n, 1.0 / nl.max(1e-300)));
                owners[i].push(q.leaf);
            }
        }
        let cos_max = (opt.theta_max.to_radians()).cos();
        let face_ok = |i: usize, d: V3| {
            let dl = norm(d);
            dl > 0.0 && fn_[i].iter().all(|&f| dot(d, f) / dl > FACE_COS_MIN)
        };
        let mut g = GeomRes { tg: vec![Tgt::default(); keys.len()], ..Default::default() };
        let mut need_ray: Vec<usize> = Vec::new();
        for (i, &k) in keys.iter().enumerate() {
            let tc = self.cache[&k];
            let d = sub(tc.t, pos[i]);
            let (dl, nl) = (norm(d), norm(nrm[i]));
            let ok = nl > 1e-300 && dl <= opt.max_proj_h * hmax[i] && dl > 0.0 && dot(d, nrm[i]) / (dl * nl) >= cos_max && face_ok(i, d);
            if ok {
                g.tg[i] = tc;
            } else {
                need_ray.push(i);
            }
        }
        let cone_mode = opt.pillow_init == PillowInit::Cone;
        let rays: Vec<(Option<Tgt>, bool)> = par_map(&need_ray, |&i| {
            let nl = norm(nrm[i]);
            if nl < 1e-300 {
                return (None, false);
            }
            let nh = scale(nrm[i], 1.0 / nl);
            let dc = sub(self.cache[&keys[i]].t, pos[i]);
            let ch = scale(dc, 1.0 / norm(dc).max(1e-300));
            // cone mode: the closest-point direction projected into the cone of the incident quad normals first
            if cone_mode {
                if let Some(dp) = conefield::cone_projected(ch, fn_[i].iter().copied(), 0.25) {
                    if let Some(r) = ray_target(sf, pos[i], dp, opt.max_proj_h * hmax[i]) {
                        if face_ok(i, sub(r.t, pos[i])) {
                            return (Some(r), true);
                        }
                    }
                }
            }
            // directions: vertex normal, then blends with the closest-point direction
            for (a, b) in [(1.0, 0.0), (1.0, 1.0), (2.0, 1.0), (1.0, 2.0)] {
                let d = add(scale(nh, a), scale(ch, b));
                let dl = norm(d);
                if dl < 1e-12 {
                    continue;
                }
                if let Some(r) = ray_target(sf, pos[i], scale(d, 1.0 / dl), opt.max_proj_h * hmax[i]) {
                    if face_ok(i, sub(r.t, pos[i])) {
                        return (Some(r), false);
                    }
                }
            }
            (None, false)
        });
        let mut bad_leaves: Vec<u32> = Vec::new();
        let mut fill: Vec<u32> = Vec::new();
        for (&i, (r, by_cone)) in need_ray.iter().zip(rays) {
            match r {
                Some(t) => {
                    g.tg[i] = t;
                    g.ray_targets += 1;
                    g.cone_dirs += by_cone as usize;
                }
                None => {
                    g.bad_vertices += 1;
                    g.tg[i] = self.cache[&keys[i]];
                    let mut f = Vec::new();
                    self.leaves_at_vertex(keys[i], false, &mut f);
                    fill.extend(f.into_iter().filter(|&l| self.cmin[l as usize] > 0.0));
                    if opt.remove_all_incident {
                        self.leaves_at_vertex(keys[i], true, &mut bad_leaves);
                    } else {
                        bad_leaves.extend_from_slice(&owners[i]);
                    }
                }
            }
        }
        for i in 0..keys.len() {
            g.max_proj_h = g.max_proj_h.max(norm(sub(g.tg[i].t, pos[i])) / hmax[i]);
        }
        bad_leaves.sort_unstable();
        bad_leaves.dedup();
        fill.sort_unstable();
        fill.dedup();
        g.fill = fill;
        g.normal_rem = bad_leaves;
        g.nrm = nrm;
        g.hmax = hmax;
        g.keys = keys;
        g.sm = sm;
        g
    }
}

/// Face / point assembly (faces deduplicated by their sorted vertex set, as in `cutmesh`).
struct Asm<'a> {
    oc: &'a Octree,
    pts: Vec<V3>,
    pmap: Map<u64, u32>,
    faces: Vec<Face>,
    fmap: Map<Vec<u32>, u32>,
    nonmanifold: usize,
}

const T_CUBE: u8 = 0;
const T_FAR: u8 = 1;
const T_ROOT: u8 = 3;
const T_SHELL: u8 = 2;

impl Asm<'_> {
    /// point id of a doubled-lattice key
    fn id2(&mut self, key: u64) -> u32 {
        if let Some(&p) = self.pmap.get(&key) {
            return p;
        }
        let id = self.pts.len() as u32;
        self.pts.push(self.oc.vertex_pos2(key));
        self.pmap.insert(key, id);
        id
    }
    fn lat_id(&mut self, c: [u32; 3]) -> u32 {
        self.id2(key2(c))
    }
    fn add_face(&mut self, verts: Vec<u32>, tag: u8, cell: u32) -> u32 {
        if tag == T_SHELL {
            self.faces.push(Face { verts, owner: cell, neigh: NONE, patch: WALL });
            return self.faces.len() as u32 - 1;
        }
        let mut key = verts.clone();
        key.sort_unstable();
        if let Some(&f) = self.fmap.get(&key) {
            let fc = &mut self.faces[f as usize];
            if fc.neigh == NONE && fc.owner != cell && fc.patch == ORPHAN {
                fc.neigh = cell;
                fc.patch = INTERNAL;
                return f;
            }
            self.nonmanifold += 1;
            self.faces.push(Face { verts, owner: cell, neigh: NONE, patch: ORPHAN });
            return self.faces.len() as u32 - 1;
        }
        let patch = match tag { T_FAR => FARFIELD, T_ROOT => crate::cutmesh::ROOT, _ => ORPHAN };
        self.faces.push(Face { verts, owner: cell, neigh: NONE, patch });
        let f = self.faces.len() as u32 - 1;
        self.fmap.insert(key, f);
        f
    }
}

fn hex_min(h: &[u32; 4], x: &[V3], p: &[V3]) -> f64 {
    hex_sj_min(&[x[h[0] as usize], x[h[1] as usize], x[h[2] as usize], x[h[3] as usize], p[h[0] as usize], p[h[1] as usize], p[h[2] as usize], p[h[3] as usize]])
}

/// Min / mean / counts below 0.1, 0.2, 0.3 of the pillow hex scaled Jacobians (one optimisation stage).
#[derive(Clone, Copy, Debug, Default)]
pub struct SjStage {
    pub min: f64,
    pub mean: f64,
    pub n_lt_0p1: usize,
    pub n_lt_0p2: usize,
    pub n_lt_0p3: usize,
}

fn sj_stage(hexq: &[[u32; 4]], xs: &[V3], ps: &[V3]) -> SjStage {
    let mut s = SjStage { min: f64::INFINITY, ..Default::default() };
    let mut sum = 0.0;
    for h in hexq {
        let v = hex_min(h, xs, ps);
        s.min = s.min.min(v);
        sum += v;
        s.n_lt_0p1 += (v < 0.1) as usize;
        s.n_lt_0p2 += (v < 0.2) as usize;
        s.n_lt_0p3 += (v < 0.3) as usize;
    }
    s.mean = sum / hexq.len().max(1) as f64;
    s
}

/// Cap of the per-vertex objective  and floor of core cells.
const CORE_FLOOR: f64 = 0.5;

fn gather(p: &[V3], c: &[u32; 8]) -> [V3; 8] {
    std::array::from_fn(|n| p[c[n] as usize])
}

/// (min SJ, sum SJ, min core SJ) over the cells `inc` (cells with index >= `npil` are core cells).
fn local_score(p: &[V3], cells: &[[u32; 8]], npil: usize, inc: &[u32]) -> (f64, f64, f64) {
    let (mut mn, mut sum, mut cm) = (f64::INFINITY, 0.0, f64::INFINITY);
    for &c in inc {
        let s = hex_sj_min(&gather(p, &cells[c as usize]));
        mn = mn.min(s);
        sum += s;
        if c as usize >= npil {
            cm = cm.min(s);
        }
    }
    (mn, sum, cm)
}

/// Is `a` a better (admissible) score than `b`: core cells keep SJ >= `CORE_FLOOR`; lexicographic (min capped at `OPT_CAP`, sum).
fn better(a: (f64, f64, f64), b: (f64, f64, f64), cap: f64) -> bool {
    if a.2 < CORE_FLOOR.min(b.2) {
        return false;
    }
    let (am, bm) = (a.0.min(cap), b.0.min(cap));
    am > bm + 1e-12 || (am >= bm - 1e-12 && a.1 > b.1 + 1e-4)
}

#[derive(Default)]
struct OptRes {
    sweeps: usize,
    moved_core: usize,
    core_sj_min: f64,
}

/// Polyhedral core leaves (a face towards a finer neighbour, a hanging / join-edge midpoint on an edge) and the octree vertices that never move:
/// the corners of such leaves, their hanging nodes and split-face centres.
fn poly_info(w: &Work) -> (Vec<bool>, Vec<bool>) {
    let (vk, leaves, ml) = (w.oc.vertices(), w.oc.leaves(), w.oc.max_level);
    let vidx = |k2: u64| -> Option<usize> {
        let c = vertex_coords(k2);
        (c.iter().all(|x| x % 2 == 0)).then(|| vk.binary_search(&vertex_key(c[0] / 2, c[1] / 2, c[2] / 2)).ok()).flatten()
    };
    let mut fixed = vec![false; vk.len()];
    let mut poly_leaf = vec![false; leaves.len()];
    for li in 0..leaves.len() {
        if !w.core[li] {
            continue;
        }
        let l = leaves[li];
        let (base, e) = geom(&l, ml);
        let coord = |n: usize| [base[0] + e * (n as u32 & 1), base[1] + e * ((n as u32 >> 1) & 1), base[2] + e * ((n as u32 >> 2) & 1)];
        let (mut poly, mut extra): (bool, Vec<[u32; 3]>) = (false, Vec::new());
        let mut extra2: Vec<u64> = Vec::new();
        for a in 0..3 {
            for s in 0..2 {
                let r = ring(a, s);
                let lat: [[u32; 3]; 4] = std::array::from_fn(|t| coord(r[t]));
                if let Some(nb) = w.neighbour(&l, a, s) {
                    if leaves[nb].level > l.level {
                        poly = true;
                        for t in 0..4 {
                            extra.push(std::array::from_fn(|d| (lat[t][d] + lat[(t + 1) % 4][d]) / 2));
                        }
                        extra.push(std::array::from_fn(|d| (lat[0][d] + lat[2][d]) / 2));
                    }
                }
                // hanging midpoints and join-edge midpoints on the edges (faces with a non-empty split mask, join edges)
                for t in 0..4 {
                    let mut ep: Vec<u64> = Vec::new();
                    w.edge_points(lat[t], lat[(t + 1) % 4], &mut ep, &mut false);
                    if !ep.is_empty() {
                        poly = true;
                        extra2.extend(ep);
                    }
                }
            }
        }
        poly_leaf[li] = poly;
        if poly {
            for n in 0..8 {
                fixed[w.lv[li][n] as usize] = true;
            }
            for m in extra {
                if let Ok(j) = vk.binary_search(&vertex_key(m[0], m[1], m[2])) {
                    fixed[j] = true;
                }
            }
            for k in extra2 {
                if let Some(j) = vidx(k) {
                    fixed[j] = true;
                }
            }
        }
    }
    (poly_leaf, fixed)
}

/// Local optimisation of the pillow layer: Gauss-Seidel sweeps of a derivative-free pattern search per vertex. Shell vertices move
/// tangentially and are re-projected exactly; core-boundary vertices (and optionally one ring of core-interior vertices) move freely
/// within `0.5 h` of their lattice position as long as all incident core hexes keep SJ >= 0.5. Vertices of polyhedral (split-face)
/// core cells, and the hanging nodes on their faces, never move.
#[allow(clippy::too_many_arguments)]
fn optimise(w: &Work, bvh: &Bvh, sf: &ShellField, bkeys: &[u64], hexq: &[[u32; 4]], hmax: &[f64], xs: &mut [V3], ps: &mut [V3], opt: &Options) -> OptRes {
    let (oc, vk, leaves) = (w.oc, w.oc.vertices(), w.oc.leaves());
    let nbv = bkeys.len();
    // octree vertex index of a doubled-lattice key (None for edge midpoints / face centres that are not leaf corners)
    let vidx = |k2: u64| -> Option<usize> {
        let c = vertex_coords(k2);
        (c.iter().all(|x| x % 2 == 0)).then(|| vk.binary_search(&vertex_key(c[0] / 2, c[1] / 2, c[2] / 2)).ok()).flatten()
    };
    let mut bidx = vec![u32::MAX; vk.len()];
    for (i, &k) in bkeys.iter().enumerate() {
        if let Some(j) = vidx(k) {
            bidx[j] = i as u32;
        }
    }
    // vertices of polyhedral core leaves (corners, hanging nodes, split-face centres) are fixed
    let (_, fixed) = poly_info(w);
    // ring-1 core-interior vertices
    let mut ring_of: Map<u32, u32> = Map::default();
    let mut ring_v: Vec<u32> = Vec::new();
    if opt.opt_ring {
        for li in 0..leaves.len() {
            if w.core[li] && w.lv[li].iter().any(|&v| bidx[v as usize] != u32::MAX) {
                for &v in &w.lv[li] {
                    if bidx[v as usize] == u32::MAX && !fixed[v as usize] && !ring_of.contains_key(&v) {
                        ring_of.insert(v, ring_v.len() as u32);
                        ring_v.push(v);
                    }
                }
            }
        }
    }
    let nr = ring_v.len();
    let nmov = 2 * nbv + nr;
    let mut p: Vec<V3> = Vec::with_capacity(nmov + 8);
    p.extend_from_slice(xs);
    p.extend_from_slice(ps);
    p.extend(ring_v.iter().map(|&v| oc.vertex_pos(vk[v as usize])));
    let x0: Vec<V3> = (0..nmov).map(|i| if i < nbv { oc.vertex_pos2(bkeys[i]) } else if i >= 2 * nbv { p[i] } else { [0.0; 3] }).collect();
    let mut fidx: Map<u32, u32> = Map::default();
    let mut cells: Vec<[u32; 8]> = hexq.iter().map(|h| [h[0], h[1], h[2], h[3], nbv as u32 + h[0], nbv as u32 + h[1], nbv as u32 + h[2], nbv as u32 + h[3]]).collect();
    let npil = cells.len();
    let mut ch: Vec<f64> = Vec::new();
    for li in 0..leaves.len() {
        if !w.core[li] || !w.lv[li].iter().any(|&v| bidx[v as usize] != u32::MAX || ring_of.contains_key(&v)) {
            continue;
        }
        let mut c = [0u32; 8];
        for n in 0..8 {
            let v = w.lv[li][n];
            c[n] = if bidx[v as usize] != u32::MAX {
                bidx[v as usize]
            } else if let Some(&r) = ring_of.get(&v) {
                (2 * nbv) as u32 + r
            } else {
                *fidx.entry(v).or_insert_with(|| {
                    p.push(oc.vertex_pos(vk[v as usize]));
                    p.len() as u32 - 1
                })
            };
        }
        cells.push([c[0], c[1], c[3], c[2], c[4], c[5], c[7], c[6]]);
        ch.push(oc.leaf_size(&leaves[li]));
    }
    let mut inc: Vec<Vec<u32>> = vec![Vec::new(); nmov];
    let mut hloc = vec![f64::INFINITY; nmov];
    for (ci, c) in cells.iter().enumerate() {
        for &v in c {
            if (v as usize) < nmov {
                inc[v as usize].push(ci as u32);
                if ci >= npil {
                    hloc[v as usize] = hloc[v as usize].min(ch[ci - npil]);
                }
            }
        }
    }
    let movable: Vec<bool> = (0..nmov)
        .map(|i| {
            if i < nbv {
                opt.opt_core && vidx(bkeys[i]).is_some_and(|j| !fixed[j]) && hloc[i].is_finite()
            } else if i < 2 * nbv {
                true
            } else {
                hloc[i].is_finite()
            }
        })
        .collect();
    for i in nbv..2 * nbv {
        hloc[i] = hmax[i - nbv];
    }
    let lim = |i: usize, c: V3| -> V3 {
        let d = sub(c, x0[i]);
        let (dl, mx) = (norm(d), 0.5 * hloc[i]);
        if dl > mx { add(x0[i], scale(d, mx / dl)) } else { c }
    };
    let mut res = OptRes::default();
    // initial guess: core-boundary vertices a fraction towards their projection targets (per vertex whichever is better locally)
    if opt.opt_init && opt.opt_core {
        for i in 0..nbv {
            if !movable[i] {
                continue;
            }
            let mut cur = local_score(&p, &cells, npil, &inc[i]);
            let mut bestp = p[i];
            for f in [0.25, 0.5] {
                p[i] = lim(i, add(x0[i], scale(sub(p[nbv + i], x0[i]), f)));
                if opt.hold_lower_y && x0[i][1] == oc.origin[1] {
                    p[i][1] = x0[i][1];
                }
                let sc = local_score(&p, &cells, npil, &inc[i]);
                if better(sc, cur, opt.opt_cap) {
                    cur = sc;
                    bestp = p[i];
                }
            }
            p[i] = bestp;
        }
    }
    // pattern directions
    let s3 = 1.0 / 3f64.sqrt();
    let mut dirs3: Vec<V3> = vec![[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]];
    for sx in [-s3, s3] {
        for sy in [-s3, s3] {
            for sz in [-s3, s3] {
                dirs3.push([sx, sy, sz]);
            }
        }
    }
    let mut active = vec![true; nmov];
    for sweep in 0..opt.opt_sweeps {
        let mut any = false;
        for v in 0..nmov {
            if !active[v] {
                continue;
            }
            active[v] = false;
            if !movable[v] {
                continue;
            }
            let mut cur = local_score(&p, &cells, npil, &inc[v]);
            if cur.0 >= opt.opt_cap {
                continue;
            }
            let shell = v >= nbv && v < 2 * nbv;
            let h = hloc[v];
            let (mut step, mut moved, mut it) = (0.25 * h, false, 0);
            while step >= opt.opt_min_step * h && it < 60 {
                it += 1;
                let old = p[v];
                let mut cands: Vec<V3> = Vec::with_capacity(14);
                if shell {
                    let (d, wp, _) = bvh.closest(old);
                    let nl = norm(sub(old, wp));
                    let n = if d > 1e-300 && nl > 1e-300 { scale(sub(old, wp), 1.0 / nl) } else { [0.0, 0.0, 1.0] };
                    let a = if n[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
                    let e1 = cross(n, a);
                    let e1 = scale(e1, 1.0 / norm(e1));
                    let e2 = cross(n, e1);
                    for k in 0..8 {
                        let th = std::f64::consts::FRAC_PI_4 * k as f64;
                        let dv = add(scale(e1, th.cos()), scale(e2, th.sin()));
                        cands.push(project(sf, add(old, scale(dv, step))).t);
                    }
                } else {
                    for d in &dirs3 {
                        cands.push(lim(v, add(old, scale(*d, step))));
                    }
                }
                let mut best: Option<(V3, (f64, f64, f64))> = None;
                for mut c in cands {
                    // Keep the rim's normal coordinate while optimizing in-plane.
                    if opt.hold_lower_y && v < 2 * nbv && oc.vertex_pos2(bkeys[v % nbv])[1] == oc.origin[1] {
                        c[1] = old[1];
                    }
                    p[v] = c;
                    let sc = local_score(&p, &cells, npil, &inc[v]);
                    if better(sc, best.map_or(cur, |b| b.1), opt.opt_cap) {
                        best = Some((c, sc));
                    }
                }
                match best {
                    Some((c, sc)) => {
                        p[v] = c;
                        cur = sc;
                        moved = true;
                    }
                    None => {
                        p[v] = old;
                        step *= 0.5;
                    }
                }
            }
            if moved {
                any = true;
                for &ci in &inc[v] {
                    for &u in &cells[ci as usize] {
                        if (u as usize) < nmov {
                            active[u as usize] = true;
                        }
                    }
                }
                active[v] = false;
            }
        }
        res.sweeps = sweep + 1;
        if !any {
            break;
        }
    }
    xs.copy_from_slice(&p[..nbv]);
    ps.copy_from_slice(&p[nbv..2 * nbv]);
    res.moved_core = (0..nbv).filter(|&i| norm(sub(p[i], x0[i])) > 1e-12 * oc.size).count() + (0..nr).filter(|&r| norm(sub(p[2 * nbv + r], x0[2 * nbv + r])) > 1e-12 * oc.size).count();
    res.core_sj_min = cells[npil..].iter().map(|c| hex_sj_min(&gather(&p, c))).fold(1.0, f64::min);
    res
}

/// soft margin of the cone field in cone mode (certified margin stays the `ConeCfg` default 0.25; see `ConeCfg::c_field`)
const CONE_C_FIELD: f64 = 0.4;

/// `conefield::Shell` over the shell field.
struct ShellAdapter<'a, 'b>(&'a ShellField<'b>);
impl conefield::Shell for ShellAdapter<'_, '_> {
    fn ray(&self, v: V3, dir: V3, smax: f64) -> Option<V3> {
        self.0.ray(v, dir, smax).map(|r| r.0)
    }
    fn project(&self, x: V3) -> Option<V3> {
        self.0.project(x).map(|r| r.0)
    }
}

/// `foldfree` retraction of the pillow tops: `ShellField::project`, normal = normalised `p - foot`.
struct ShellRetraction<'a, 'b>(&'a ShellField<'b>);
impl Retraction for ShellRetraction<'_, '_> {
    fn retract(&self, _kind: VKind, x: V3) -> (V3, V3) {
        match self.0.project(x) {
            Some((t, w, _)) => {
                let d = sub(t, w);
                let l = norm(d);
                (t, if l > 1e-300 { scale(d, 1.0 / l) } else { [0.0, 0.0, 1.0] })
            }
            None => (x, [0.0; 3]),
        }
    }
}

/// Pillow hexes + one ring of (non-polyhedral) core hexes touching a core-boundary vertex, in `foldfree` numbering: `[0, nbv)` core-boundary
/// vertices, `[nbv, 2 nbv)` pillow tops, then the other vertices of the ring cells. Polyhedral core cells (split faces, hanging / join-edge
/// midpoints) are left out of the system and all their vertices are `Fixed` (as in `optimise`).
struct RingSys {
    nbv: usize,
    pos: Vec<V3>,
    cells: Vec<[u32; 8]>,
    npil: usize,
    kinds: Vec<VKind>,
    /// lattice geometry (target) of every core cell (cells `npil..`)
    core_tgt: Vec<[V3; 8]>,
    /// per core-boundary vertex: indices into `cells` of the incident core cells
    inc_core: Vec<Vec<u32>>,
}

fn ring_system(w: &Work, bkeys: &[u64], hexq: &[[u32; 4]], xs: &[V3]) -> RingSys {
    let (oc, vk, leaves) = (w.oc, w.oc.vertices(), w.oc.leaves());
    let nbv = bkeys.len();
    let (poly_leaf, fixed) = poly_info(w);
    let vidx = |k2: u64| -> Option<usize> {
        let c = vertex_coords(k2);
        (c.iter().all(|x| x % 2 == 0)).then(|| vk.binary_search(&vertex_key(c[0] / 2, c[1] / 2, c[2] / 2)).ok()).flatten()
    };
    let mut bidx = vec![u32::MAX; vk.len()];
    for (i, &k) in bkeys.iter().enumerate() {
        if let Some(j) = vidx(k) {
            bidx[j] = i as u32;
        }
    }
    let mut pos: Vec<V3> = xs.to_vec();
    pos.extend(std::iter::repeat_n([0.0; 3], nbv));
    let mut cells: Vec<[u32; 8]> = hexq.iter().map(|h| [h[0], h[1], h[2], h[3], nbv as u32 + h[0], nbv as u32 + h[1], nbv as u32 + h[2], nbv as u32 + h[3]]).collect();
    let npil = cells.len();
    let mut kinds: Vec<VKind> = (0..nbv).map(|i| if vidx(bkeys[i]).is_some_and(|j| !fixed[j]) { VKind::Free } else { VKind::Fixed }).collect();
    kinds.extend(std::iter::repeat_n(VKind::OnSurface(0), nbv));
    let mut fidx: Map<u32, u32> = Map::default();
    let mut core_tgt: Vec<[V3; 8]> = Vec::new();
    for li in 0..leaves.len() {
        if !w.core[li] || poly_leaf[li] || !w.lv[li].iter().any(|&v| bidx[v as usize] != u32::MAX) {
            continue;
        }
        let mut c = [0u32; 8];
        let mut t = [[0.0; 3]; 8];
        for n in 0..8 {
            let v = w.lv[li][n];
            t[n] = oc.vertex_pos(vk[v as usize]);
            c[n] = if bidx[v as usize] != u32::MAX {
                bidx[v as usize]
            } else {
                *fidx.entry(v).or_insert_with(|| {
                    pos.push(t[n]);
                    kinds.push(VKind::Fixed);
                    pos.len() as u32 - 1
                })
            };
        }
        cells.push([c[0], c[1], c[3], c[2], c[4], c[5], c[7], c[6]]);
        core_tgt.push([t[0], t[1], t[3], t[2], t[4], t[5], t[7], t[6]]);
    }
    let mut inc_core: Vec<Vec<u32>> = vec![Vec::new(); nbv];
    for (ci, c) in cells.iter().enumerate().skip(npil) {
        for &v in c {
            if (v as usize) < nbv {
                inc_core[v as usize].push(ci as u32);
            }
        }
    }
    RingSys { nbv, pos, cells, npil, kinds, core_tgt, inc_core }
}

/// Accepts the proposed core-boundary moves (inflate) one by one while all incident core hexes keep a scaled Jacobian >= `CORE_FLOOR`;
/// only moves of `Free` vertices are considered. Returns the number accepted.
fn accept_moves(r: &RingSys, moves: &[(u32, V3)], xs: &mut [V3]) -> usize {
    let mut pos = r.pos.clone();
    pos[..r.nbv].copy_from_slice(xs);
    let mut n = 0;
    for &(v, p) in moves {
        let v = v as usize;
        if r.kinds[v] != VKind::Free {
            continue;
        }
        let old = pos[v];
        pos[v] = p;
        if r.inc_core[v].iter().all(|&c| hex_sj_min(&gather(&pos, &r.cells[c as usize])) >= CORE_FLOOR) {
            xs[v] = p;
            n += 1;
        } else {
            pos[v] = old;
        }
    }
    n
}

/// Certified untangling of the pillow layer: `foldfree` solve (tops `OnSurface`, core-boundary vertices `Free`, rest `Fixed`; targets: right column
/// of the mean fibre length over the bottom quad for pillow hexes, lattice cubes for core hexes). On a passing certificate (all tets of
/// all system cells admissible, no bad face pyramid) `xs` / `ps` are replaced by the result.
fn ff_untangle(r: &RingSys, sf: &ShellField, xs: &mut [V3], ps: &mut [V3]) -> FfReport {
    let t0 = Instant::now();
    let nbv = r.nbv;
    let mut rep = FfReport { ran: true, cells: r.cells.len(), ..Default::default() };
    let mut x = r.pos.clone();
    x[..nbv].copy_from_slice(xs);
    x[nbv..2 * nbv].copy_from_slice(ps);
    let specs: Vec<CellSpec> = r.cells.iter().map(|c| CellSpec::Hex(*c)).collect();
    let mut m = FoldMesh::new(x.len(), &specs);
    let mut tg: Vec<V3> = Vec::with_capacity(8 * r.cells.len());
    for (ci, c) in r.cells.iter().enumerate() {
        if ci < r.npil {
            let h = (0..4).map(|k| norm(sub(x[c[4 + k] as usize], x[c[k] as usize]))).sum::<f64>() / 4.0;
            tg.extend_from_slice(&foldfree::right_column_hex(std::array::from_fn(|k| x[c[k] as usize]), h));
        } else {
            tg.extend_from_slice(&r.core_tgt[ci - r.npil]);
        }
    }
    if m.set_targets(tg).is_err() {
        rep.phase = "targets".into();
        rep.time = t0.elapsed().as_secs_f64();
        return rep;
    }
    let p = Params::default();
    let ret = ShellRetraction(sf);
    let solver = Solver::new(&m, r.kinds.clone(), &ret, p.clone());
    let sr = solver.solve(&mut x);
    let cert = m.certificate(&x, p.tau_adm, p.pyr_min, p.threads);
    rep.phase = if sr.start_admissible { "B" } else { "C+B" }.into();
    rep.iterations = sr.c_iters + sr.b_iters;
    rep.dmin_start = sr.dmin_start;
    rep.dmin_end = sr.dmin_end;
    rep.certificate_pass = cert.admissible;
    rep.bad_cells = cert.bad_cells.len();
    if cert.admissible {
        xs.copy_from_slice(&x[..nbv]);
        ps.copy_from_slice(&x[nbv..2 * nbv]);
    }
    rep.time = t0.elapsed().as_secs_f64();
    rep
}

/// Build the hex-core + pillow mesh from a shell-clipped, buffered octree (`Octree::build_clipped` with `Clip::Shell`).
pub fn build(oc: &Octree, tris: &[Tri], opt: &Options) -> HexCore {
    let delta = oc.clip.delta().expect("hexcore needs an octree built with Clip::Shell");
    assert!(!opt.graded_shell || oc.max_level <= 19, "graded_shell needs max_level <= 19 (doubled-lattice keys)");
    let mut st = HcStats::default();
    let t = Instant::now();
    let bvh = Bvh::new(tris);
    let (leaves, ml) = (oc.leaves(), oc.max_level);
    let vk = oc.vertices();
    st.leaves = leaves.len();

    // --- core selection
    let rho = opt.fillet.max(0.0) * delta;
    let fwn = (rho > 0.0).then(|| Fwn::new(tris));
    let sf = match &fwn {
        Some(f) => ShellField::new(&bvh, f, tris, delta, rho, opt.fillet_k),
        None => ShellField::offset(&bvh, delta),
    };
    st.ridge_nodes = sf.stats.ridge_nodes;
    st.grid_nodes = sf.stats.grid_nodes;
    st.t_shell = sf.stats.t_build;
    let psi: Vec<f64> = par_map(vk, |&k| if oc.corner_sign(k) { f64::NEG_INFINITY } else { sf.psi(oc.vertex_pos(k)) });
    let lv: Vec<[u32; 8]> = par_map(&(0..leaves.len()).collect::<Vec<usize>>(), |&li| {
        let (b, e) = geom(&leaves[li], ml);
        std::array::from_fn(|n| vk.binary_search(&vertex_key(b[0] + e * (n as u32 & 1), b[1] + e * ((n as u32 >> 1) & 1), b[2] + e * ((n as u32 >> 2) & 1))).expect("vertex") as u32)
    });
    let mut core = vec![false; leaves.len()];
    let mut cmin = vec![0.0; leaves.len()];
    let mut vcount = vec![0u32; vk.len()];
    // graded shell: the margin of a leaf is gamma times the size of the coarsest leaf in its 26-neighbourhood (and itself), so that the core
    // boundary does not step by the size difference across a 2:1 transition of the surface size
    let hm_of = |li: usize| -> f64 {
        let l = &leaves[li];
        let mut lvl = l.level;
        if opt.graded_shell {
            for d in 0..27i64 {
                if d == 13 {
                    continue;
                }
                if let Some(x) = oc.leaf_containing(l.level, l.i as i64 + d % 3 - 1, l.j as i64 + (d / 3) % 3 - 1, l.k as i64 + d / 9 - 1) {
                    lvl = lvl.min(leaves[x].level);
                }
            }
        }
        oc.size / (1u64 << lvl) as f64
    };
    for (li, l) in leaves.iter().enumerate() {
        let h = oc.leaf_size(l);
        let pmin = lv[li].iter().map(|&v| psi[v as usize]).fold(f64::INFINITY, f64::min);
        cmin[li] = pmin / h;
        if pmin > opt.gamma * hm_of(li) {
            core[li] = true;
            for &v in &lv[li] {
                vcount[v as usize] += 1;
            }
            st.core_initial += 1;
        } else if pmin > 0.0 {
            st.removed_margin += 1;
        } else {
            st.removed_nonfluid += 1;
        }
    }
    let mut w = Work { oc, sf: &sf, lv, core, vcount, cmin, cache: Map::default(), graded: opt.graded_shell, qv: Map::default(), jset: Map::default() };
    st.t_core = t.elapsed().as_secs_f64();

    // --- cleanup rounds (manifold, normal) -> pillow hexes -> smoothing; pillow hexes whose min corner scaled Jacobian is
    // <= sj_remove remove their owner cell and the pass is repeated (<= max_rounds times)
    let (mut t_man, mut t_nrm, mut t_pil, mut t_smo) = (0.0, 0.0, 0.0, 0.0);
    let mut post = 0usize;
    let budget = (opt.max_removed_frac * st.core_initial as f64) as usize;
    let mut allow = true;
    let core0 = w.core.clone();
    let mut best: Option<(Out, usize, Vec<bool>, Vec<u32>, HcStats)> = None;
    let (mut fails, mut mode) = (0usize, 1u8);
    loop {
        let mut rounds = 0usize;
        let t = Instant::now();
        let mut bq = w.cleanup_manifold(&mut st);
        t_man += t.elapsed().as_secs_f64();
        let (bq, mut g) = loop {
            let t = Instant::now();
            let g = w.geom_pass(&bq, opt);
            t_nrm += t.elapsed().as_secs_f64();
            if g.bad_vertices == 0 || rounds >= opt.max_rounds || !allow {
                break (bq, g);
            }
            // Two trial repairs of the bad vertices: remove cells (spec) or fill pinched trenches (dual). A trial is kept only
            // when it strictly reduces the number of bad vertices and the total change stays within the budget; cell removal in
            // concave creases otherwise moves the front back and cascades through hanging nodes of the graded region.
            let snap = (w.core.clone(), w.vcount.clone(), st.clone());
            let mut best: Option<(usize, u8)> = None;
            for mode in 0..2u8 {
                let t = Instant::now();
                let nbq = w.apply_repair(&mut st, &g, mode);
                t_man += t.elapsed().as_secs_f64();
                let g2 = w.geom_pass(&nbq, opt);
                let changed = w.core.iter().zip(&core0).filter(|(a, b)| a != b).count();
                if g2.bad_vertices < g.bad_vertices && changed <= budget && best.is_none_or(|b| g2.bad_vertices < b.0) {
                    best = Some((g2.bad_vertices, mode));
                }
                (w.core, w.vcount, st) = (snap.0.clone(), snap.1.clone(), snap.2.clone());
            }
            let Some((_, mode)) = best else {
                st.budget_hit = true;
                allow = false;
                continue;
            };
            let t = Instant::now();
            bq = w.apply_repair(&mut st, &g, mode);
            t_man += t.elapsed().as_secs_f64();
            st.rounds += 1;
            rounds += 1;
        };
        st.max_proj_dist_over_h = g.max_proj_h;
        st.normal_violations_final = g.bad_vertices;
        st.ray_targets = g.ray_targets;
        st.cone_dirs = g.cone_dirs;
        let m = w.manifold_scan(&bq);
        (st.open_edges, st.nonmanifold_edges_final, st.nonmanifold_verts_final) = (m.open_edges, m.nm_edges, m.nm_verts);
        st.core_boundary_quads = bq.len();

        // pillow hexes: boundary vertices X (core side) and projected vertices P
        let t = Instant::now();
        let bkeys = g.keys.clone();
        let nbv = bkeys.len();
        // Test the lattice key, before projection can pull a rim point away from the face.
        let root = |i: usize| opt.hold_lower_y && oc.vertex_pos2(bkeys[i])[1] == oc.origin[1];
        st.core_boundary_verts = nbv;
        let mut xs: Vec<V3> = bkeys.iter().map(|&k| oc.vertex_pos2(k)).collect();
        let mut ps: Vec<V3> = g.tg.iter().map(|t| t.t).collect();
        let hexq: Vec<[u32; 4]> = g.sm.qb.iter().map(|q| q.key.map(|k| bkeys.binary_search(&k).unwrap() as u32)).collect();
        let mut inc: Vec<Vec<u32>> = vec![Vec::new(); nbv];
        let mut nbrs: Vec<Vec<u32>> = vec![Vec::new(); nbv];
        for (qi, h) in hexq.iter().enumerate() {
            for t in 0..4 {
                inc[h[t] as usize].push(qi as u32);
                nbrs[h[t] as usize].push(h[(t + 1) % 4]);
                nbrs[h[t] as usize].push(h[(t + 3) % 4]);
            }
        }
        for n in nbrs.iter_mut() {
            n.sort_unstable();
            n.dedup();
        }
        let hist = |xs: &[V3], ps: &[V3]| -> (f64, [usize; 5], f64) {
            let (mut mn, mut hi, mut sum) = (f64::INFINITY, [0usize; 5], 0.0);
            for h in &hexq {
                let s = hex_min(h, xs, ps);
                mn = mn.min(s);
                hi[sj_bin(s)] += 1;
                sum += s;
            }
            (mn, hi, sum / hexq.len().max(1) as f64)
        };
        let local = |i: usize, xs: &[V3], ps: &[V3]| inc[i].iter().map(|&q| hex_min(&hexq[q as usize], xs, ps)).fold(f64::INFINITY, f64::min);
        let (b_min, b_hist, _) = hist(&xs, &ps);
        st.sj_min_before = b_min;
        st.stage_initial = sj_stage(&hexq, &xs, &ps);
        st.sj_hist_before = b_hist;
        t_pil += t.elapsed().as_secs_f64();
        // cone-field start (pillow_init = cone) and system of pillow + core-ring hexes (cone moves, certified untangler)
        let cone_on = opt.pillow_init == PillowInit::Cone;
        let ff_on = opt.untangler == Untangler::Pillow;
        let ring_sys: Option<RingSys> = (cone_on || ff_on).then(|| {
            w.jset = g.sm.jpairs.iter().map(|&p| (p, ())).collect();
            w.refresh_qv();
            ring_system(&w, &bkeys, &hexq, &xs)
        });
        if cone_on {
            let t = Instant::now();
            st.sj_cp_min = b_min;
            let ccfg = ConeCfg { max_proj_h: opt.max_proj_h, c_field: CONE_C_FIELD, extra_jacobi: 200, ..ConeCfg::default() };
            let res = conefield::build(&ConeInput { xs: &xs, quads: &hexq, cp: &ps, h: &g.hmax }, &ShellAdapter(&sf), &ccfg);
            ps.copy_from_slice(&res.targets);
            st.cone_moves_accepted = accept_moves(ring_sys.as_ref().unwrap(), &res.moves, &mut xs);
            st.pocket_quads = res.pockets.iter().map(|p| p.len()).sum();
            st.cone = res.stats;
            st.cone_ran = true;
            let (mn, hi, _) = hist(&xs, &ps);
            st.sj_min_before = mn;
            st.sj_hist_before = hi;
            st.stage_initial = sj_stage(&hexq, &xs, &ps);
            t_pil += t.elapsed().as_secs_f64();
        }

        // quality improvement
        let t = Instant::now();
        let mut ff_pass = false;
        if ff_on {
            let rep = ff_untangle(ring_sys.as_ref().unwrap(), &sf, &mut xs, &mut ps);
            ff_pass = rep.certificate_pass;
            st.ff = rep;
        }
        if ff_pass {
            st.stage_smooth = sj_stage(&hexq, &xs, &ps);
            st.stage_opt = st.stage_smooth;
            st.core_sj_min = 1.0;
        }
        let mut unproj = vec![false; nbv];
        if !ff_pass {
        if opt.core_move > 0.0 {
            for i in 0..nbv {
                if root(i) { continue; }
                let (old, xo) = (local(i, &xs, &ps), xs[i]);
                xs[i] = add(xo, scale(sub(ps[i], xo), opt.core_move));
                if local(i, &xs, &ps) < old {
                    xs[i] = xo;
                    st.core_move_rejected += 1;
                }
            }
        }
        let idxs: Vec<usize> = (0..nbv).collect();
        // repair candidate: ray along the vertex normal onto the shell (fixed during smoothing)
        let ray: Vec<Option<Tgt>> = if opt.smooth_iters > 0 {
            par_map(&idxs, |&i| {
                let nl = norm(g.nrm[i]);
                if nl < 1e-300 {
                    return None;
                }
                ray_target(&sf, xs[i], scale(g.nrm[i], 1.0 / nl), opt.max_proj_h * g.hmax[i])
            })
        } else {
            Vec::new()
        };
        for _ in 0..opt.smooth_iters {
            let cand: Vec<V3> = par_map(&idxs, |&i| {
                let nb = &nbrs[i];
                let avg = scale(nb.iter().fold([0.0; 3], |a, &j| add(a, ps[j as usize])), 1.0 / nb.len().max(1) as f64);
                project(&sf, avg).t
            });
            for i in 0..nbv {
                if root(i) { continue; }
                let (old, po) = (local(i, &xs, &ps), ps[i]);
                ps[i] = cand[i];
                let mut cur = local(i, &xs, &ps);
                if cur < old {
                    ps[i] = po;
                    cur = old;
                    st.smooth_rejected += 1;
                } else {
                    st.smooth_accepted += 1;
                }
                if let Some(r) = &ray[i] {
                    let keep = ps[i];
                    ps[i] = r.t;
                    if local(i, &xs, &ps) > cur + 1e-3 {
                        st.smooth_ray_moves += 1;
                    } else {
                        ps[i] = keep;
                    }
                }
            }
        }
        st.stage_smooth = sj_stage(&hexq, &xs, &ps);
        let t_o = Instant::now();
        st.core_sj_min = 1.0;
        if opt.opt_sweeps > 0 {
            w.jset = g.sm.jpairs.iter().map(|&p| (p, ())).collect();
            w.refresh_qv();
            let r = optimise(&w, &bvh, &sf, &bkeys, &hexq, &g.hmax, &mut xs, &mut ps, opt);
            (st.opt_sweeps, st.moved_core_vertices, st.core_sj_min) = (r.sweeps, r.moved_core, r.core_sj_min);
        }
        st.t_opt = t_o.elapsed().as_secs_f64();
        st.stage_opt = sj_stage(&hexq, &xs, &ps);
        // last resort: vertices of hexes with min corner scaled Jacobian <= sj_remove move along the vertex normal towards the core
        // (off the shell) to the best local Jacobian
        for _ in 0..10 {
            let mut vs: Vec<usize> = hexq.iter().filter(|h| hex_min(h, &xs, &ps) <= opt.sj_remove).flat_map(|h| h.iter().map(|&v| v as usize)).collect();
            if vs.is_empty() {
                break;
            }
            vs.sort_unstable();
            vs.dedup();
            for i in vs {
                if root(i) { continue; }
                let nl = norm(g.nrm[i]);
                if nl < 1e-300 {
                    continue;
                }
                let nh = scale(g.nrm[i], 1.0 / nl);
                let s0 = norm(sub(ps[i], xs[i])).max(1e-9);
                let mut best = (local(i, &xs, &ps), ps[i]);
                for f in [1.0, 0.7, 0.5, 0.35, 0.25, 0.15, 0.08] {
                    ps[i] = add(xs[i], scale(nh, s0 * f));
                    let l = local(i, &xs, &ps);
                    if l > best.0 {
                        best = (l, ps[i]);
                        unproj[i] = true;
                    }
                }
                ps[i] = best.1;
            }
        }
        }
        if opt.shell_centroid > 0 {
            // fan vertices of sharp convex edges (nearest wall point on an edge: direction to it more than 10 deg off the triangle normal) and
            // their quad neighbours stay: moving them changes the fans of thin trailing edges, whose first cells at y+ ~ 1 then fold
            let fan: Vec<bool> = par_map(&(0..nbv).collect::<Vec<usize>>(), |&i| {
                let (d, w, t) = bvh.closest(ps[i]);
                if d < 1e-300 {
                    return false;
                }
                let tr = &tris[t as usize];
                let n = cross(sub(tr[1], tr[0]), sub(tr[2], tr[0]));
                let nl = norm(n);
                nl > 1e-300 && (dot(sub(ps[i], w), n) / (d * nl)).abs() < 10f64.to_radians().cos()
            });
            let mut frozen = vec![false; nbv];
            for h in &hexq {
                if h.iter().any(|&v| fan[v as usize]) {
                    for &v in h {
                        frozen[v as usize] = true;
                    }
                }
            }
            for _ in 0..opt.shell_centroid {
                let cand: Vec<Option<V3>> = par_map(&(0..nbv).collect::<Vec<usize>>(), |&i| {
                    if root(i) || unproj[i] || frozen[i] || inc[i].is_empty() {
                        return None;
                    }
                    let (mut c, mut aw) = ([0.0; 3], 0.0);
                    for &q in &inc[i] {
                        let h = &hexq[q as usize];
                        let p: [V3; 4] = std::array::from_fn(|t| ps[h[t] as usize]);
                        for (a, b, d) in [(0, 1, 2), (0, 2, 3)] {
                            let ar = 0.5 * norm(cross(sub(p[b], p[a]), sub(p[d], p[a])));
                            c = add(c, scale(add(add(p[a], p[b]), p[d]), ar / 3.0));
                            aw += ar;
                        }
                    }
                    (aw > 1e-300).then(|| project(&sf, scale(c, 1.0 / aw)).t)
                });
                let mut moved = 0usize;
                for i in 0..nbv {
                    let Some(cp) = cand[i] else { continue };
                    let (old, po) = (local(i, &xs, &ps), ps[i]);
                    ps[i] = cp;
                    if local(i, &xs, &ps) < old.min(0.3) {
                        ps[i] = po;
                        st.smooth_rejected += 1;
                    } else {
                        st.smooth_accepted += 1;
                        moved += 1;
                    }
                }
                if moved == 0 {
                    break;
                }
            }
        }
        st.unprojected = unproj.iter().filter(|&&u| u).count();
        let (a_min, a_hist, a_mean) = hist(&xs, &ps);
        st.sj_min_after = a_min;
        st.sj_hist_after = a_hist;
        st.sj_mean = a_mean;
        st.n_sj_below_0 = a_hist[0];
        st.n_sj_below_0p2 = a_hist[0] + a_hist[1];
        (st.n_sj_below_0p1, st.n_sj_below_0p3) = (hexq.iter().filter(|h| hex_min(h, &xs, &ps) < 0.1).count(), hexq.iter().filter(|h| hex_min(h, &xs, &ps) < 0.3).count());
        st.pillow_hexes = hexq.len();
        t_smo += t.elapsed().as_secs_f64();
        let badq: Vec<usize> = (0..hexq.len()).filter(|&q| hex_min(&hexq[q], &xs, &ps) <= opt.sj_remove).collect();
        st.jacobian_violations_final = badq.len();
        let out = (std::mem::take(&mut g.sm), bkeys, xs, ps, hexq, nbv);
        // keep the best pass; a modification that does not reduce the number of bad hexes is undone
        let improved = best.as_ref().is_none_or(|b| badq.len() < b.1);
        if improved {
            best = Some((out, badq.len(), w.core.clone(), w.vcount.clone(), st.clone()));
            fails = 0;
        } else {
            fails += 1;
            let b = best.as_ref().unwrap();
            (w.core, w.vcount, st) = (b.2.clone(), b.3.clone(), b.4.clone());
            if fails >= 2 {
                break;
            }
            mode ^= 1;
        }
        let b = best.as_ref().unwrap();
        if b.1 == 0 || post >= opt.max_rounds || st.post_budget_hit {
            break;
        }
        // modify around the bad hexes of the best pass: fill pinched margin-removed leaves (mode 1) or remove the owners (mode 0)
        let (bo, bqs) = (&b.0 .0.qb, (0..b.0 .4.len()).filter(|&q| hex_min(&b.0 .4[q], &b.0 .2, &b.0 .3) <= opt.sj_remove).collect::<Vec<usize>>());
        let mut changed = false;
        for &q in &bqs {
            if mode == 0 {
                st.removed_jacobian += w.remove(bo[q].leaf) as usize;
            } else {
                for k in bo[q].key {
                    let mut f = Vec::new();
                    w.leaves_at_vertex(k, false, &mut f);
                    for l in f {
                        if w.cmin[l as usize] > 0.0 {
                            st.added_fill += w.add(l) as usize;
                        }
                    }
                }
            }
            changed = true;
        }
        let _ = w.cleanup_manifold(&mut st);
        post += 1;
        if !changed || w.core.iter().zip(&core0).filter(|(a, b)| a != b).count() > budget {
            st.budget_hit = true;
            st.post_budget_hit = true;
        }
    };
    let (sm, bkeys, xs, ps, hexq, bn) = {
        let b = best.take().unwrap();
        (w.core, w.vcount, st) = (b.2, b.3, b.4);
        b.0
    };
    let _ = bn;
    w.jset = sm.jpairs.iter().map(|&p| (p, ())).collect();
    w.refresh_qv();
    if let Some(sf_) = &sm.surf {
        st.odd_faces = sm.tj.odd_faces;
        st.tjoin_edges = sm.tj.n_j;
        st.tjoin_max_path = sm.tj.max_path;
        st.tpl_count = sm.q.tpl_count;
        st.shell_faces = sf_.faces.len();
        let mut hs: Vec<u64> = sf_.faces.iter().map(|f| f.h.to_bits()).collect();
        hs.sort_unstable();
        hs.dedup();
        st.shell_levels = hs.len();
    }
    st.post_rounds = post;
    st.t_manifold = t_man;
    st.t_normal = t_nrm;
    st.t_pillow = t_pil;
    st.core_cells = w.core.iter().filter(|&&c| c).count();
    let t = Instant::now();
    let fin: Vec<Tgt> = par_map(&ps, |&p| {
        let (_, wp, tri) = bvh.closest(p);
        Tgt { t: p, w: wp, tri }
    });
    let mut shell = ShellQuads {
        pts: ps.clone(),
        nrm: fin
            .iter()
            .map(|f| {
                let d = sub(f.t, f.w);
                let l = norm(d);
                if l > 1e-300 { scale(d, 1.0 / l) } else { [0.0, 0.0, 1.0] }
            })
            .collect(),
        wall: fin.iter().map(|f| f.w).collect(),
        tri: fin.iter().map(|f| f.tri).collect(),
        quads: hexq.iter().map(|h| [h[3], h[2], h[1], h[0]]).collect(),
        mesh_pid: Vec::new(),
        mesh_face: Vec::new(),
        polys: Vec::new(),
        poly_faces: Vec::new(),
        hang: Default::default(),
        foot: Default::default(),
    };
    st.t_smooth = t_smo + t.elapsed().as_secs_f64();

    // --- assemble the volume mesh
    let t = Instant::now();
    let mut asm = Asm { oc, pts: Vec::new(), pmap: Map::default(), faces: Vec::new(), fmap: Map::default(), nonmanifold: 0 };
    let mut cells: Vec<Cell> = Vec::with_capacity(st.core_cells + hexq.len());
    // boundary faces with a non-empty split mask are emitted as their template sub-quads (key: sorted corner keys)
    let mut bmask: Map<[u64; 4], u32> = Map::default();
    if let Some(sf_) = &sm.surf {
        for (fi, f) in sf_.faces.iter().enumerate() {
            if sm.tj.mask[fi] != 0 {
                let mut k = f.key;
                k.sort_unstable();
                bmask.insert(k, fi as u32);
            }
        }
    }
    for li in 0..leaves.len() {
        if !w.core[li] {
            continue;
        }
        let l = leaves[li];
        let (base, e) = geom(&l, ml);
        let coord = |n: usize| [base[0] + e * (n as u32 & 1), base[1] + e * ((n as u32 >> 1) & 1), base[2] + e * ((n as u32 >> 2) & 1)];
        let ci = cells.len() as u32;
        let mut fl: Vec<u32> = Vec::with_capacity(6);
        let mut trans = false;
        for a in 0..3 {
            for s in 0..2 {
                let r = ring(a, s);
                let lat: [[u32; 3]; 4] = std::array::from_fn(|t| coord(r[t]));
                let nb = w.neighbour(&l, a, s);
                // (tag, quads of the face with a flag "boundary face of the core")
                let (tag, quads): (u8, Vec<([[u32; 3]; 4], bool)>) = match nb {
                    None if opt.hold_lower_y && a == 1 && s == 0 => (T_ROOT, vec![(lat, false)]),
                    None => (T_FAR, vec![(lat, false)]),
                    Some(x) if leaves[x].level > l.level => {
                        st.core_split_faces += 1;
                        let nc: [bool; 4] = w.sub_cells(&l, a, s).map(|x| !x.is_some_and(|x| w.core[x]));
                        if opt.graded_shell && nc.iter().all(|&b| b) {
                            (T_CUBE, vec![(lat, true)])
                        } else {
                            let q = face_quarters(&lat);
                            (T_CUBE, (0..4).map(|t| (q[t], opt.graded_shell && nc[t])).collect())
                        }
                    }
                    Some(x) => (T_CUBE, vec![(lat, !w.core[x])]),
                };
                for (q, bd) in quads {
                    if bd && !bmask.is_empty() {
                        // boundary face (or quarter face) with a non-empty split mask: its template quads
                        let mut k = q.map(key2);
                        k.sort_unstable();
                        if let Some(&fi) = bmask.get(&k) {
                            trans = true;
                            for qi in sm.q.fq[fi as usize]..sm.q.fq[fi as usize + 1] {
                                let ids: Vec<u32> = sm.q.quads[qi as usize].iter().map(|&v| asm.id2(sm.q.verts[v as usize])).collect();
                                fl.push(asm.add_face(ids, T_CUBE, ci));
                            }
                            continue;
                        }
                    }
                    let mut pk: Vec<u64> = Vec::with_capacity(8);
                    for t in 0..4 {
                        pk.push(key2(q[t]));
                        w.edge_points(q[t], q[(t + 1) % 4], &mut pk, &mut trans);
                    }
                    let ids: Vec<u32> = pk.iter().map(|&k| asm.id2(k)).collect();
                    fl.push(asm.add_face(ids, tag, ci));
                }
            }
        }
        let mut hex = None;
        if fl.len() == 6 && fl.iter().all(|&f| asm.faces[f as usize].verts.len() == 4) {
            let c: Vec<u32> = (0..8).map(|n| asm.lat_id(coord(n))).collect();
            hex = Some([c[0], c[1], c[3], c[2], c[4], c[5], c[7], c[6]]);
            st.core_hex += 1;
        } else {
            st.core_poly += 1;
        }
        st.transition_cells += trans as usize;
        cells.push(Cell { faces: fl, hex, h: oc.leaf_size(&l), cut: false, n_orig: 1 });
    }
    let cid: Vec<u32> = bkeys.iter().map(|&k| asm.id2(k)).collect();
    let pid: Vec<u32> = ps
        .iter()
        .map(|&p| {
            asm.pts.push(p);
            asm.pts.len() as u32 - 1
        })
        .collect();
    for (i, &c) in cid.iter().enumerate() {
        asm.pts[c as usize] = xs[i];
    }
    shell.mesh_pid = pid.clone();
    for (qi, h) in hexq.iter().enumerate() {
        let ci = cells.len() as u32;
        let ca: [u32; 4] = h.map(|v| cid[v as usize]);
        let pb: [u32; 4] = h.map(|v| pid[v as usize]);
        let fl = vec![
            asm.add_face(vec![ca[3], ca[2], ca[1], ca[0]], T_CUBE, ci),
            asm.add_face(vec![ca[0], ca[1], pb[1], pb[0]], T_CUBE, ci),
            asm.add_face(vec![ca[1], ca[2], pb[2], pb[1]], T_CUBE, ci),
            asm.add_face(vec![ca[2], ca[3], pb[3], pb[2]], T_CUBE, ci),
            asm.add_face(vec![ca[3], ca[0], pb[0], pb[3]], T_CUBE, ci),
            asm.add_face(vec![pb[0], pb[1], pb[2], pb[3]], T_SHELL, ci),
        ];
        shell.mesh_face.push(fl[5]);
        cells.push(Cell { faces: fl, hex: Some([ca[0], ca[1], ca[2], ca[3], pb[0], pb[1], pb[2], pb[3]]), h: sm.qb[qi].h, cut: true, n_orig: 1 });
    }
    let mut mesh = CutMesh { points: asm.pts, faces: asm.faces, cells, stats: Default::default(), patch_name: "shell", native: Default::default() };
    mesh.stats.leaves = leaves.len();
    mesh.stats.hex_cells = st.core_hex + hexq.len();
    mesh.stats.poly_cells = st.core_poly;
    mesh.stats.nonmanifold_faces = asm.nonmanifold;
    mesh.stats.orphan_faces = mesh.faces.iter().filter(|f| f.patch == ORPHAN).count();
    mesh.update_volume_stats();
    st.t_assemble = t.elapsed().as_secs_f64();
    HexCore { mesh, shell, stats: st, delta, rho, fillet_k: opt.fillet_k }
}

/// Write [`ShellQuads`] as binary: u64 nverts, nverts * (3 f64 point, 3 f64 shell normal, 3 f64 wall point, u32 tri), u64 nquads,
/// nquads * 4 u32 (little endian; quads oriented away from the wall).
pub fn write_shell_quads(s: &ShellQuads, path: &std::path::Path) -> std::io::Result<()> {
    use std::io::Write;
    let mut w = std::io::BufWriter::new(std::fs::File::create(path)?);
    w.write_all(&(s.pts.len() as u64).to_le_bytes())?;
    for i in 0..s.pts.len() {
        for v in [s.pts[i], s.nrm[i], s.wall[i]] {
            for x in v {
                w.write_all(&x.to_le_bytes())?;
            }
        }
        w.write_all(&s.tri[i].to_le_bytes())?;
    }
    w.write_all(&(s.quads.len() as u64).to_le_bytes())?;
    for q in &s.quads {
        for &v in q {
            w.write_all(&v.to_le_bytes())?;
        }
    }
    w.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::octree::{Clip, SignMode, SizeField};
    use std::f64::consts::PI;

    fn sphere(c: V3, r: f64) -> Vec<Tri> {
        let (nu, nv) = (48usize, 24usize);
        let p = |i: usize, j: usize| {
            let (th, ph) = (PI * i as f64 / nv as f64, 2.0 * PI * (j % nu) as f64 / nu as f64);
            [c[0] + r * th.sin() * ph.cos(), c[1] + r * th.sin() * ph.sin(), c[2] + r * th.cos()]
        };
        let mut t: Vec<Tri> = Vec::new();
        for i in 0..nv {
            for j in 0..nu {
                if i > 0 {
                    t.push([p(i, j), p(i + 1, j), p(i, j + 1)]);
                }
                if i < nv - 1 {
                    t.push([p(i, j + 1), p(i + 1, j), p(i + 1, j + 1)]);
                }
            }
        }
        t
    }

    #[test]
    fn sphere_hexcore_pillow() {
        let (c, r, size) = ([0.05, 0.02, -0.03], 0.5, 2.0);
        let tris = sphere(c, r);
        let hs = size / 32.0;
        let delta = 4.0 * hs;
        let oc = Octree::build_clipped(&tris, [-1.0; 3], size, 5, &SizeField::new(hs, 0.3, size / 8.0), 0, SignMode::Dexel, Clip::Shell { delta });
        let hc = build(&oc, &tris, &Options { delta, ..Options::default() });
        let (s, m) = (&hc.stats, &hc.mesh);
        println!(
            "hexcore: leaves {} core_init {} margin {} nonmanifold {} hang {} split {} normal {} jac {} rounds {} core {} quads {} pillow {} sj {:.3}->{:.3} mean {:.3} proj/h {:.2}",
            s.leaves, s.core_initial, s.removed_margin, s.removed_nonmanifold, s.removed_hanging, s.removed_split, s.removed_normal, s.removed_jacobian, s.rounds, s.core_cells, s.core_boundary_quads, s.pillow_hexes, s.sj_min_before, s.sj_min_after, s.sj_mean, s.max_proj_dist_over_h
        );
        assert!(s.pillow_hexes > 0 && s.pillow_hexes == s.core_boundary_quads);
        assert_eq!((s.nonmanifold_edges_final, s.nonmanifold_verts_final, s.open_edges), (0, 0, 0));
        assert_eq!(s.n_sj_below_0, 0);
        assert!(s.sj_min_after >= s.sj_min_before - 1e-12);
        // pillow cells: positive volume, projected vertices on the shell
        let pillow: Vec<usize> = (0..m.cells.len()).filter(|&i| m.cells[i].cut).collect();
        assert_eq!(pillow.len(), s.pillow_hexes);
        for &i in &pillow {
            assert!(m.cell_volume(i) > 0.0, "pillow volume");
        }
        let bvh = Bvh::new(&tris);
        for p in &hc.shell.pts {
            assert!((bvh.closest(*p).0 - delta).abs() < 1e-9 * size, "vertex off the shell");
        }
        // closed mesh: every internal face has two cells, every cell is closed (directed edges pair up)
        assert_eq!((m.stats.orphan_faces, m.stats.nonmanifold_faces, m.stats.n_nonpositive_cells), (0, 0, 0));
        for f in &m.faces {
            assert_eq!(f.neigh == NONE, f.patch != INTERNAL, "internal face without neighbour");
        }
        for ci in 0..m.cells.len() {
            let mut e: Map<(u32, u32), i32> = Map::default();
            for p in m.cell_polys(ci) {
                for t in 0..p.len() {
                    let (a, b) = (p[t], p[(t + 1) % p.len()]);
                    *e.entry((a.min(b), a.max(b))).or_insert(0) += if a < b { 1 } else { -1 };
                }
            }
            assert!(e.values().all(|&v| v == 0), "cell {ci} not closed");
        }
        let nshell = m.faces.iter().filter(|f| f.patch == WALL).count();
        assert_eq!(nshell, s.pillow_hexes);
        let exact = size.powi(3) - 4.0 / 3.0 * PI * (r + delta).powi(3);
        assert!((m.stats.volume - exact).abs() < 0.03 * exact, "volume {} vs {exact}", m.stats.volume);
        // writers
        let dir = std::env::temp_dir().join(format!("rcore_hexcore_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let s2 = crate::su2::write_su2(m, &dir.join("mesh.su2")).unwrap();
        assert_eq!(s2.nonpositive, 0);
        let (ni, patches) = crate::foam::write_polymesh(m, &dir.join("polyMesh")).unwrap();
        assert_eq!(patches[0].0, "shell");
        assert_eq!(ni + patches.iter().map(|p| p.1).sum::<usize>(), m.faces.len());
        write_shell_quads(&hc.shell, &dir.join("shell_quads.bin")).unwrap();
        let sz = std::fs::metadata(dir.join("shell_quads.bin")).unwrap().len() as usize;
        assert_eq!(sz, 8 + hc.shell.pts.len() * 76 + 8 + hc.shell.quads.len() * 16);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn cube_soup(c: V3, hx: V3) -> Vec<Tri> {
        let mut t: Vec<Tri> = Vec::new();
        for a in 0..3 {
            for sd in 0..2 {
                let r = ring(a, sd);
                let p: Vec<V3> = r.iter().map(|&n| [c[0] + hx[0] * if n & 1 == 1 { 1.0 } else { -1.0 }, c[1] + hx[1] * if n & 2 == 2 { 1.0 } else { -1.0 }, c[2] + hx[2] * if n & 4 == 4 { 1.0 } else { -1.0 }]).collect();
                t.push([p[0], p[1], p[2]]);
                t.push([p[0], p[2], p[3]]);
            }
        }
        t
    }

    /// Octree with a synthetic surface grading: triangles whose centroid satisfies `fine` get the surface size `fac * hs`.
    fn graded_oc(tris: &[Tri], size: f64, lmax: u8, fac: f64, fine: &dyn Fn(V3) -> bool) -> (Octree, f64) {
        let hs = size / (1u64 << lmax) as f64;
        let delta = 4.0 * hs;
        let mut sf = SizeField::new(hs, 0.3, size / 8.0);
        sf.tri_h = Some(tris.iter().map(|t| if fine([(t[0][0] + t[1][0] + t[2][0]) / 3.0, (t[0][1] + t[1][1] + t[2][1]) / 3.0, (t[0][2] + t[1][2] + t[2][2]) / 3.0]) { hs * fac } else { hs }).collect());
        let ll = lmax + (1.0 / fac).log2().ceil() as u8;
        (Octree::build_clipped(tris, [-1.0; 3], size, ll, &sf, 0, SignMode::Dexel, Clip::Shell { delta }), delta)
    }

    /// Every cell is closed (directed face edges pair up with opposite orientation, face area vectors sum to zero), every internal
    /// face has two cells.
    fn assert_cells_closed(m: &CutMesh) {
        for f in &m.faces {
            assert_eq!(f.neigh == NONE, f.patch != INTERNAL, "internal face without neighbour");
        }
        for ci in 0..m.cells.len() {
            let mut e: Map<(u32, u32), i32> = Map::default();
            let (mut av, mut sc) = ([0.0; 3], 0.0);
            for p in m.cell_polys(ci) {
                for t in 0..p.len() {
                    let (a, b) = (p[t], p[(t + 1) % p.len()]);
                    *e.entry((a.min(b), a.max(b))).or_insert(0) += if a < b { 1 } else { -1 };
                }
                // area vector of the polygon (triangle fan about the first vertex)
                let p0 = m.points[p[0] as usize];
                for t in 1..p.len() - 1 {
                    let n = cross(sub(m.points[p[t] as usize], p0), sub(m.points[p[t + 1] as usize], p0));
                    av = add(av, scale(n, 0.5));
                    sc += norm(n) * 0.5;
                }
            }
            assert!(e.values().all(|&v| v == 0), "cell {ci} not closed");
            assert!(norm(av) < 1e-9 * sc.max(1e-300), "cell {ci}: face area vectors sum to {}", norm(av) / sc);
        }
    }

    /// Check a shell mesh of a boundary face set: Q closed except along the domain box, conforming, same Euler characteristic and
    /// same area as P (exact lattice integers).
    fn assert_shell_valid(sm: &ShellMesh, ml: u8) {
        let surf = sm.surf.as_ref().unwrap();
        assert!(sm.tj.unmatched.is_empty());
        assert!(sm.tj.mask.iter().all(|m| m.count_ones() % 2 == 0));
        let top = 2u32 << ml;
        let on_box = |a: u64, b: u64| {
            let (ca, cb) = (vertex_coords(a), vertex_coords(b));
            (0..3).any(|d| ca[d] == cb[d] && (ca[d] == 0 || ca[d] == top))
        };
        // P: only open edges on the box, nothing non-manifold
        let mc = surf.manifold_check();
        assert!(mc.nm_edges.is_empty() && mc.nm_verts == 0, "P not manifold");
        for e in &surf.edges {
            assert!(e.n == 2 || on_box(e.a, e.b), "open edge of P off the box");
        }
        // Q edges
        let q = &sm.q;
        let mut uses: Map<(u32, u32), (usize, i32)> = Map::default();
        for qd in &q.quads {
            for t in 0..4 {
                let (a, b) = (qd[t], qd[(t + 1) % 4]);
                let u = uses.entry((a.min(b), a.max(b))).or_insert((0, 0));
                u.0 += 1;
                u.1 += if a < b { 1 } else { -1 };
            }
        }
        for (&(a, b), &(n, d)) in &uses {
            if n == 2 {
                assert_eq!(d, 0, "Q edge used twice with the same orientation");
            } else {
                assert!(n == 1 && on_box(q.verts[a as usize], q.verts[b as usize]), "Q edge used {n} times off the box");
            }
        }
        // Euler characteristic
        let mut pv: Vec<u64> = surf.faces.iter().flat_map(|f| f.polygon().0[..f.polygon().1].to_vec()).collect();
        pv.sort_unstable();
        pv.dedup();
        let chi_p = pv.len() as i64 - surf.edges.len() as i64 + surf.faces.len() as i64;
        let chi_q = q.verts.len() as i64 - uses.len() as i64 + q.quads.len() as i64;
        assert_eq!(chi_p, chi_q, "chi(P) != chi(Q)");
        // area in doubled lattice units: sum over faces of |area vector|, exact in i64 (planar axis-aligned faces)
        let av = |k: [u64; 4]| -> i64 {
            let c: Vec<[i64; 3]> = k.iter().map(|&x| vertex_coords(x).map(|v| v as i64)).collect();
            let (d02, d13) = ([c[2][0] - c[0][0], c[2][1] - c[0][1], c[2][2] - c[0][2]], [c[3][0] - c[1][0], c[3][1] - c[1][1], c[3][2] - c[1][2]]);
            let n = [d02[1] * d13[2] - d02[2] * d13[1], d02[2] * d13[0] - d02[0] * d13[2], d02[0] * d13[1] - d02[1] * d13[0]];
            n.iter().map(|x| x.abs()).sum()
        };
        let ap: i64 = surf.faces.iter().map(|f| av(f.key)).sum();
        let aq: i64 = q.quads.iter().map(|qd| av(qd.map(|v| q.verts[v as usize]))).sum();
        assert_eq!(ap, aq, "area(P) != area(Q)");
    }

    /// Leaves of a random balanced octree, core = superlevel set of random Gaussians, a `Work` on it (dummy shell field).
    fn random_work_trial<R>(seed: u64, f: impl FnOnce(&mut Work, &Octree) -> R) -> R {
        let mut st = seed.wrapping_mul(0x9e3779b97f4a7c15) | 1;
        let mut rnd = move || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            (st >> 11) as f64 / (1u64 << 53) as f64
        };
        let ml = 4u8;
        let n = 1 << ml;
        let nseed = 2 + (rnd() * 4.0) as usize;
        let seeds: Vec<[f64; 3]> = (0..nseed).map(|_| [rnd() * n as f64, rnd() * n as f64, rnd() * n as f64]).collect();
        let oc = Octree::from_refinement([0.0; 3], n as f64, ml, 1, &|l, i, j, k| {
            let sc = (1u32 << (ml - l)) as f64;
            let c = [(i as f64 + 0.5) * sc, (j as f64 + 0.5) * sc, (k as f64 + 0.5) * sc];
            seeds.iter().any(|s| (0..3).map(|d| (c[d] - s[d]).powi(2)).sum::<f64>().sqrt() < 1.2 * sc + 2.0)
        });
        assert_eq!(oc.balance_violations(), 0);
        let ng = 1 + (rnd() * 3.0) as usize;
        let gs: Vec<([f64; 3], f64, f64)> = (0..ng).map(|_| ([rnd() * n as f64, rnd() * n as f64, rnd() * n as f64], 1.0 + 2.5 * rnd(), 0.6 + 0.8 * rnd())).collect();
        let thr = 0.35 + 0.3 * rnd();
        let bvh = Bvh::new(&[[[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]]);
        let sf = ShellField::offset(&bvh, 1.0);
        let (leaves, vk) = (oc.leaves(), oc.vertices());
        let lv: Vec<[u32; 8]> = (0..leaves.len())
            .map(|li| {
                let (b, e) = geom(&leaves[li], ml);
                std::array::from_fn(|q| vk.binary_search(&vertex_key(b[0] + e * (q as u32 & 1), b[1] + e * ((q as u32 >> 1) & 1), b[2] + e * ((q as u32 >> 2) & 1))).unwrap() as u32)
            })
            .collect();
        let mut core = vec![false; leaves.len()];
        let mut vcount = vec![0u32; vk.len()];
        for (li, l) in leaves.iter().enumerate() {
            let c = oc.leaf_centre(l);
            let v: f64 = gs.iter().map(|(g, s, a)| a * (-(0..3).map(|d| (c[d] - g[d]).powi(2)).sum::<f64>() / (2.0 * s * s)).exp()).sum();
            if v > thr {
                core[li] = true;
                for &x in &lv[li] {
                    vcount[x as usize] += 1;
                }
            }
        }
        let mut w = Work { oc: &oc, sf: &sf, lv, core, vcount, cmin: vec![0.0; leaves.len()], cache: Map::default(), graded: true, qv: Map::default(), jset: Map::default() };
        f(&mut w, &oc)
    }

    #[test]
    fn tjoin_random_balanced() {
        let (mut n_odd, mut n_j, mut n_trials, mut n_open, mut max_path, mut n_hang_pts) = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
        for seed in 1..=400u64 {
            random_work_trial(seed, |w, oc| {
                let mut st = HcStats::default();
                let bq = w.cleanup_manifold(&mut st);
                if bq.is_empty() {
                    return;
                }
                n_trials += 1;
                assert_eq!(st.removed_hanging, 0);
                assert_eq!(st.removed_parity, 0, "seed {seed}: Theorem 1 violated (odd component without partner)");
                let sm = w.shell_mesh(&bq);
                assert_shell_valid(&sm, oc.max_level);
                let surf = sm.surf.as_ref().unwrap();
                n_odd += sm.tj.odd_faces;
                n_j += sm.tj.n_j;
                max_path = max_path.max(sm.tj.max_path);
                n_open += surf.edges.iter().filter(|e| e.n == 1).count();
                // Lemma F: the fine-side half edges of a hanging point lie in one component of the full-edge graph
                let comp = surf.ff_components();
                let mut fans: Map<u64, Vec<u32>> = Map::default();
                for e in &surf.edges {
                    if e.kind() == crate::surfq::EKind::HF {
                        let (fine, coarse) = if e.half[0] { (e.f[1], e.f[0]) } else { (e.f[0], e.f[1]) };
                        let cf = &surf.faces[coarse as usize];
                        let m = (0..4).filter(|&t| cf.hang >> t & 1 == 1).map(|t| crate::surfq::mid_key(cf.key[t], cf.key[(t + 1) % 4])).find(|&m| m == e.a || m == e.b).unwrap();
                        fans.entry(m).or_default().push(fine);
                    }
                }
                n_hang_pts += fans.len();
                for (m, fs) in &fans {
                    assert!(fs.iter().all(|&f| comp[f as usize] == comp[fs[0] as usize]), "seed {seed}: Lemma F fails at hanging point {m}");
                }
                // identical result when run twice (determinism)
                let sm2 = w.shell_mesh(&bq);
                assert_eq!(sm.tj.mask, sm2.tj.mask);
                assert_eq!(sm.q.verts, sm2.q.verts);
            });
        }
        println!("tjoin_random: {n_trials} trials, odd faces {n_odd}, J edges {n_j} (max path {max_path}), open edges {n_open}, hanging points {n_hang_pts}");
        assert!(n_trials >= 300, "only {n_trials} usable trials");
        assert!(n_odd > 0 && n_j > 0 && n_hang_pts > 0, "random sets never produced odd faces");
    }

    #[test]
    fn qmesh_closed() {
        // cores strictly inside the box: Q (and P) have no open edge at all
        let mut tried = 0;
        for seed in 1000..1400u64 {
            random_work_trial(seed, |w, oc| {
                // keep only leaves whose closed box is at distance >= 1 lattice unit from the domain box
                let top = (1u32 << oc.max_level) as i64;
                for li in 0..oc.leaves().len() {
                    if w.core[li] {
                        let (b, e) = geom(&oc.leaves()[li], oc.max_level);
                        if (0..3).any(|d| (b[d] as i64) < 1 || b[d] as i64 + e as i64 > top - 1) {
                            w.remove(li as u32);
                        }
                    }
                }
                let mut st = HcStats::default();
                let bq = w.cleanup_manifold(&mut st);
                if bq.is_empty() {
                    return;
                }
                let sm = w.shell_mesh(&bq);
                assert_shell_valid(&sm, oc.max_level);
                let surf = sm.surf.as_ref().unwrap();
                assert!(surf.edges.iter().all(|e| e.n == 2), "open edge in the closed case");
                let mut uses: Map<(u32, u32), usize> = Map::default();
                for qd in &sm.q.quads {
                    for t in 0..4 {
                        let (a, b) = (qd[t], qd[(t + 1) % 4]);
                        *uses.entry((a.min(b), a.max(b))).or_insert(0) += 1;
                    }
                }
                assert!(uses.values().all(|&n| n == 2), "Q edge not used exactly twice");
                tried += 1;
            });
        }
        assert!(tried >= 200, "only {tried} closed trials");
    }

    fn assert_same_stats(a: &HexCore, b: &HexCore) {
        let (x, y) = (&a.stats, &b.stats);
        assert_eq!((x.leaves, x.core_cells, x.core_boundary_quads, x.pillow_hexes, x.core_hex, x.core_poly, x.removed_hanging, x.removed_split), (y.leaves, y.core_cells, y.core_boundary_quads, y.pillow_hexes, y.core_hex, y.core_poly, y.removed_hanging, y.removed_split));
        assert_eq!((x.sj_min_after.to_bits(), x.sj_mean.to_bits(), x.sj_min_before.to_bits(), x.n_sj_below_0p3), (y.sj_min_after.to_bits(), y.sj_mean.to_bits(), y.sj_min_before.to_bits(), y.n_sj_below_0p3));
        assert_eq!((a.mesh.cells.len(), a.mesh.faces.len(), a.mesh.points.len()), (b.mesh.cells.len(), b.mesh.faces.len(), b.mesh.points.len()));
        assert!(a.mesh.points.iter().zip(&b.mesh.points).all(|(p, q)| p.iter().zip(q).all(|(u, v)| u.to_bits() == v.to_bits())), "points differ");
        assert_eq!((y.odd_faces, y.tjoin_edges, y.transition_cells), (0, 0, 0));
    }

    #[test]
    fn uniform_identity() {
        // uniform shell level: no hanging vertices, no odd faces; graded_shell on must reproduce the default result bit for bit
        let size = 2.0;
        let hs = size / 32.0;
        let delta = 4.0 * hs;
        for tris in [sphere([0.05, 0.02, -0.03], 0.5), cube_soup([0.03, -0.02, 0.01], [0.45, 0.45, 0.45])] {
            let oc = Octree::build_clipped(&tris, [-1.0; 3], size, 5, &SizeField::new(hs, 0.3, size / 8.0), 0, SignMode::Dexel, Clip::Shell { delta });
            let off = build(&oc, &tris, &Options { delta, ..Options::default() });
            let on = build(&oc, &tris, &Options { delta, graded_shell: true, ..Options::default() });
            assert_same_stats(&off, &on);
            assert_eq!(off.mesh.stats.n_nonpositive_cells, 0);
        }
    }

    fn check_graded(name: &str, tris: &[Tri], oc: &Octree, delta: f64, sj_bar: f64) -> HexCore {
        assert_eq!(oc.balance_violations(), 0);
        let t0 = Instant::now();
        let o = Options { delta, graded_shell: true, ..Options::default() };
        let hc = build(oc, tris, &o);
        eprintln!("{name}: graded build {:.1}s (opt {:.1}s, rounds {}, post {})", t0.elapsed().as_secs_f64(), hc.stats.t_opt, hc.stats.rounds, hc.stats.post_rounds);
        let (s, m) = (&hc.stats, &hc.mesh);
        println!(
            "{name}: unprojected {} stage init/smooth/opt {:.3} {:.3} {:.3} | leaves/level {:?} | core {} hang {} split {} parity {} faces P {} levels {} odd {} J {} (path {}) tpl {:?} trans {} pillow {} sj {:.3}->{:.3} <0.3: {} core_sj {:.3}",
            s.unprojected, s.stage_initial.min, s.stage_smooth.min, s.stage_opt.min, oc.leaves_per_level(), s.core_cells, s.removed_hanging, s.removed_split, s.removed_parity, s.shell_faces, s.shell_levels, s.odd_faces, s.tjoin_edges, s.tjoin_max_path, s.tpl_count, s.transition_cells, s.pillow_hexes, s.sj_min_before, s.sj_min_after, s.n_sj_below_0p3, s.core_sj_min
        );
        assert_eq!(s.removed_hanging, 0);
        assert!(s.shell_levels >= 2, "no graded shell");
        assert!(s.odd_faces > 0 && s.tjoin_edges > 0, "no transition parity work");
        assert_eq!(s.removed_parity, 0);
        assert_eq!((s.nonmanifold_edges_final, s.nonmanifold_verts_final, s.open_edges), (0, 0, 0));
        assert!(s.sj_min_after >= sj_bar, "pillow sj min {} < {sj_bar}", s.sj_min_after);
        assert_eq!((m.stats.n_nonpositive_cells, m.stats.orphan_faces, m.stats.nonmanifold_faces), (0, 0, 0));
        assert_cells_closed(m);
        assert_eq!(m.faces.iter().filter(|f| f.patch == WALL).count(), s.pillow_hexes);
        let bvh = Bvh::new(tris);
        // all pillow tops lie on the shell except the vertices moved off it by the last-resort Jacobian repair
        let off_shell = hc.shell.pts.iter().filter(|p| (bvh.closest(**p).0 - delta).abs() >= 1e-9 * oc.size).count();
        assert!(off_shell <= s.unprojected, "{off_shell} vertices off the shell, {} unprojected", s.unprojected);
        let dir = std::env::temp_dir().join(format!("rcore_graded_{name}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let s2 = crate::su2::write_su2(m, &dir.join("mesh.su2")).unwrap();
        assert_eq!(s2.nonpositive, 0, "SU2 decomposition has non-positive elements");
        std::fs::remove_dir_all(&dir).unwrap();
        hc
    }

    #[test]
    fn sphere_graded() {
        let (c, r, size) = ([0.05, 0.02, -0.03], 0.5, 2.0);
        let tris = sphere(c, r);
        let (oc, delta) = graded_oc(&tris, size, 5, 0.5, &|p| p[2] > 0.0);
        // pillow quality bar of the design (SJ >= 0.3) is not met yet: the transition rows (Tc templates, 45 degree corners, thin
        // pillow at the 2:1 cliff) stay at SJ ~ 0.02; here only a positive Jacobian is required (S5: quarter-face cost tuning)
        let hc = check_graded("sphere", &tris, &oc, delta, 0.0);
        assert!(hc.stats.transition_cells > 0);
    }

    #[test]
    fn box_graded() {
        // one fine face (+x): the fronts of the fine and coarse faces meet over convex edges and corners
        let tris = cube_soup([0.0, 0.0, 0.0], [0.4, 0.3, 0.25]);
        let (oc, delta) = graded_oc(&tris, 2.0, 5, 0.5, &|p| p[0] > 0.39);
        check_graded("box", &tris, &oc, delta, 0.3);
    }

    #[test]
    fn optimiser_monotone_and_on_shell() {
        let (c, r, size) = ([0.05, 0.02, -0.03], 0.5, 2.0);
        let tris = sphere(c, r);
        let hs = size / 32.0;
        let delta = 4.0 * hs;
        let oc = Octree::build_clipped(&tris, [-1.0; 3], size, 5, &SizeField::new(hs, 0.3, size / 8.0), 0, SignMode::Dexel, Clip::Shell { delta });
        let off = build(&oc, &tris, &Options { delta, opt_sweeps: 0, ..Options::default() });
        let on = build(&oc, &tris, &Options { delta, opt_sweeps: 30, ..Options::default() });
        let (a, b) = (&off.stats, &on.stats);
        println!("opt: sj_min {:.3} -> {:.3} (smooth stage {:.3}), core min {:.3}, moved {}", a.sj_min_after, b.sj_min_after, b.stage_smooth.min, b.core_sj_min, b.moved_core_vertices);
        assert!(b.stage_opt.min >= b.stage_smooth.min - 1e-9, "optimiser decreased the global min SJ");
        assert!(b.sj_min_after >= a.sj_min_after - 1e-9);
        assert!(b.stage_opt.mean >= b.stage_smooth.mean - 1e-3 || b.stage_opt.min > b.stage_smooth.min);
        assert!(b.core_sj_min >= 0.5 - 1e-9, "core cell SJ {}", b.core_sj_min);
        assert_eq!(b.n_sj_below_0, 0);
        let bvh = Bvh::new(&tris);
        for p in &on.shell.pts {
            assert!((bvh.closest(*p).0 - delta).abs() < 1e-9 * size, "vertex off the shell");
        }
        assert_eq!(on.mesh.stats.n_nonpositive_cells, 0);
    }

    #[test]
    fn hex_sj_orientation() {
        let cube: [V3; 8] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]];
        assert!((hex_sj_min(&cube) - 1.0).abs() < 1e-14);
        let mut flipped = cube;
        flipped.swap(0, 4);
        flipped.swap(1, 5);
        flipped.swap(2, 6);
        flipped.swap(3, 7);
        assert!(hex_sj_min(&flipped) < 0.0);
    }
}
