//! Certified untangling of the boundary layers (design `docs/FOLDFREE_DESIGN_v1.md` §5/§6, stage S6): the layer cells around invalid cells are
//! re-solved with the fold-free optimiser (`foldfree`) instead of being repaired by merging columns.
//!
//! * Cells: one per shell quad and layer, rebuilt from the column node table `LayerMesh::nodes` (hexahedra, collapsed cells as polyhedra with the
//!   faces of `layers::hex_faces`).
//! * Targets: the ideal column cell. Base = the shell quad scaled about its centroid by `rho(z)`, interpolated between the wall-quad scale and 1
//!   over the column height (columns converge onto convex walls), height = the cell's mean column spacing (dy0 and growth of that column).
//!   Collapsed cells take the mean target position of the slots that share a node. Cells whose target is not positive are left out and their
//!   nodes frozen.
//! * Active set: columns of invalid cells (any of the 32 tets of the solver-matched quadrature non-positive, or a bad face pyramid) plus `rings`
//!   rings of neighbouring columns. Free: interior column nodes of active columns. Wall nodes of single columns slide on the wall (retraction to
//!   the nearest wall point, Phong normal) unless they lie on a sharp edge; merged wall nodes (fans), sharp-edge nodes and shell nodes are fixed.
//! * Result: positions written back only if the number of invalid cells does not increase.

use crate::bvh::Bvh;
use crate::foldfree::{CellSpec, FoldMesh, Params, Retraction, Solver, VKind};
use crate::hexcore::HexCore;
use crate::layers::LayerMesh;
use crate::wallnormal::WallNormals;
use std::time::Instant;

type V3 = [f64; 3];

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot3(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn norm(a: V3) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

#[derive(Clone, Debug, Default)]
pub struct FixStats {
    pub bad_before: usize,
    pub bad_after: usize,
    pub active_columns: usize,
    pub free_nodes: usize,
    pub sliding_wall_nodes: usize,
    pub cells: usize,
    pub skipped_cells: usize,
    pub admissible: bool,
    pub iters: usize,
    pub applied: bool,
    pub seconds: f64,
}

impl FixStats {
    pub fn json(&self) -> String {
        format!(
            "{{\"bad_before\": {}, \"bad_after\": {}, \"active_columns\": {}, \"free_nodes\": {}, \"sliding_wall_nodes\": {}, \"cells\": {}, \"skipped_cells\": {}, \"admissible\": {}, \"iters\": {}, \"applied\": {}, \"seconds\": {:.3}}}",
            self.bad_before, self.bad_after, self.active_columns, self.free_nodes, self.sliding_wall_nodes, self.cells, self.skipped_cells, self.admissible, self.iters, self.applied, self.seconds
        )
    }
}

struct WallRet<'a> {
    bvh: &'a Bvh,
    wn: &'a WallNormals,
}
impl Retraction for WallRet<'_> {
    fn retract(&self, kind: VKind, x: V3) -> (V3, V3) {
        match kind {
            VKind::OnSurface(_) => {
                let (_, w, t) = self.bvh.closest(x);
                (w, self.wn.normal(t, w))
            }
            _ => (x, [0.0; 3]),
        }
    }
}

/// One layer cell: shell quad, layer (1 = at the wall), the 8 slot point ids.
struct LCell {
    q: usize,
    k: usize,
    l: [u32; 4],
    u: [u32; 4],
}

fn spec_of(c: &LCell) -> Option<(CellSpec, Vec<u32>)> {
    let (l, u) = (c.l, c.u);
    let ldist = (0..4).all(|i| (i + 1..4).all(|j| l[i] != l[j]));
    let udist = (0..4).all(|i| (i + 1..4).all(|j| u[i] != u[j]));
    if !udist || (0..4).any(|i| u.contains(&l[i])) {
        return None;
    }
    if ldist {
        let v = [l[0], l[1], l[2], l[3], u[0], u[1], u[2], u[3]];
        return Some((CellSpec::Hex(v), v.to_vec()));
    }
    let faces = crate::layers::hex_faces_pub(l, u);
    let mut verts: Vec<u32> = Vec::new();
    for (_, f) in &faces {
        for &p in f {
            if !verts.contains(&p) {
                verts.push(p);
            }
        }
    }
    let lf: Vec<Vec<u32>> = faces.iter().map(|(_, f)| f.iter().map(|p| verts.iter().position(|v| v == p).unwrap() as u32).collect()).collect();
    if lf.len() < 4 {
        return None;
    }
    Some((CellSpec::Poly { verts: verts.clone(), faces: lf }, verts))
}

/// Untangle the layer cells around invalid cells of `lm` in place. `rings`: neighbour rings of columns added to the active set.
pub fn untangle(hc: &HexCore, lm: &mut LayerMesh, bvh: &Bvh, wn: &WallNormals, rings: usize, max_cols: usize) -> FixStats {
    let t0 = Instant::now();
    let mut st = FixStats::default();
    let sh = &hc.shell;
    let nv = sh.pts.len();
    let n = lm.stats.layers;
    let dy0 = lm.stats.dy0;
    if lm.nodes.len() != nv * (n + 1) || n == 0 {
        return st;
    }
    // quad-cell pass: not defined on the band polygons of `edgeshell` (MANTLE_E3)
    if !sh.polys.is_empty() {
        return st;
    }
    let pts0: Vec<V3> = lm.mesh.points.clone();
    let pts = &pts0;
    let node = |i: usize, k: usize| lm.nodes[i * (n + 1) + k];
    // all layer cells
    let mut cells: Vec<LCell> = Vec::with_capacity(sh.quads.len() * n);
    for (q, qd) in sh.quads.iter().enumerate() {
        for k in 1..=n {
            let l = qd.map(|i| node(i as usize, k - 1));
            let u = qd.map(|i| node(i as usize, k));
            cells.push(LCell { q, k, l, u });
        }
    }
    // column use count of every wall node (merged fans share one)
    let mut wall_use: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    for i in 0..nv {
        *wall_use.entry(node(i, 0)).or_insert(0) += 1;
    }
    // ideal cell (8 slot positions) of a layer cell
    let ideal = |c: &LCell| -> [V3; 8] {
        let qd = sh.quads[c.q];
        let top: [V3; 4] = qd.map(|i| pts[node(i as usize, n) as usize]);
        let bot: [V3; 4] = qd.map(|i| pts[node(i as usize, 0) as usize]);
        let area = |p: &[V3; 4]| 0.5 * norm(cross(sub(p[2], p[0]), sub(p[3], p[1])));
        let (at, ab) = (area(&top), area(&bot));
        let rho_w = (ab.max(0.01 * at) / at.max(1e-300)).sqrt().min(1.0);
        // column lengths and cumulative heights
        let mut zlo = 0.0;
        let mut zhi = 0.0;
        let mut len = 0.0;
        for &i in &qd {
            let i = i as usize;
            let mut cum = 0.0;
            for kk in 1..=n {
                let d = norm(sub(pts[node(i, kk) as usize], pts[node(i, kk - 1) as usize]));
                if kk == c.k {
                    zlo += cum;
                    zhi += cum + d;
                }
                cum += d;
            }
            len += cum;
        }
        let (zlo, zhi, len) = (zlo / 4.0, zhi / 4.0, (len / 4.0).max(1e-300));
        let h = (zhi - zlo).max(0.5 * dy0).max(1e-9 * len);
        let rho = |z: f64| rho_w + (1.0 - rho_w) * (z / len).clamp(0.0, 1.0);
        let cen = [0, 1, 2].map(|d| 0.25 * (top[0][d] + top[1][d] + top[2][d] + top[3][d]));
        let nrm = cross(sub(top[2], top[0]), sub(top[3], top[1]));
        let nl = norm(nrm).max(1e-300);
        let nh = nrm.map(|x| x / nl);
        let mut out = [[0.0; 3]; 8];
        for j in 0..4 {
            let r = sub(top[j], cen);
            let (r0, r1) = (rho(zlo), rho(zhi));
            out[j] = [0, 1, 2].map(|d| r0 * r[d] + nh[d] * zlo);
            out[j + 4] = [0, 1, 2].map(|d| r1 * r[d] + nh[d] * (zlo + h));
        }
        out
    };
    // target slot positions per point id for a cell spec
    let targets_of = |c: &LCell, verts: &[u32]| -> Vec<V3> {
        let id = ideal(c);
        let slots = [c.l[0], c.l[1], c.l[2], c.l[3], c.u[0], c.u[1], c.u[2], c.u[3]];
        verts
            .iter()
            .map(|&p| {
                let (mut s, mut m) = ([0.0; 3], 0.0);
                for (j, &sp) in slots.iter().enumerate() {
                    if sp == p {
                        for d in 0..3 {
                            s[d] += id[j][d];
                        }
                        m += 1.0;
                    }
                }
                s.map(|x| x / m)
            })
            .collect()
    };
    // validity of every cell: 32-tet certificate against its own ideal target (target positive by construction for hexes)
    let specs: Vec<Option<(CellSpec, Vec<u32>)>> = crate::tree::par_map(&cells, spec_of);
    let cell_ok = |sel: &[usize]| -> (Vec<bool>, usize) {
        // returns per selected cell: valid; and number of cells whose target was not positive (treated as valid, not optimised)
        let mut ok = vec![true; sel.len()];
        let mut skipped = 0;
        let res: Vec<Option<bool>> = crate::tree::par_map(sel, |&ci| {
            let (sp, verts) = specs[ci].as_ref()?;
            let loc: Vec<u32> = (0..verts.len() as u32).collect();
            let lsp = match sp {
                CellSpec::Hex(_) => CellSpec::Hex(std::array::from_fn(|j| j as u32)),
                CellSpec::Poly { faces, .. } => CellSpec::Poly { verts: loc, faces: faces.clone() },
                _ => return None,
            };
            let mut fm = FoldMesh::new(verts.len(), &[lsp]);
            if fm.set_targets(targets_of(&cells[ci], verts)).is_err() {
                return None;
            }
            let x: Vec<V3> = verts.iter().map(|&p| pts[p as usize]).collect();
            Some(fm.certificate(&x, 1e-9, -1e-15, 1).admissible)
        });
        for (i, r) in res.into_iter().enumerate() {
            match r {
                Some(v) => ok[i] = v,
                None => skipped += 1,
            }
        }
        (ok, skipped)
    };
    let all: Vec<usize> = (0..cells.len()).collect();
    let (ok_all, _) = cell_ok(&all);
    let bad: Vec<usize> = (0..cells.len()).filter(|&c| !ok_all[c]).collect();
    st.bad_before = bad.len();
    if bad.is_empty() {
        st.bad_after = 0;
        st.seconds = t0.elapsed().as_secs_f64();
        return st;
    }
    // active columns: columns of bad cells + rings
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); nv];
    for qd in &sh.quads {
        for t in 0..4 {
            let (a, b) = (qd[t], qd[(t + 1) % 4]);
            if a != b && !adj[a as usize].contains(&b) {
                adj[a as usize].push(b);
                adj[b as usize].push(a);
            }
        }
    }
    let mut act = vec![false; nv];
    let mut front: Vec<usize> = Vec::new();
    for &c in &bad {
        for &i in &sh.quads[cells[c].q] {
            if !act[i as usize] {
                act[i as usize] = true;
                front.push(i as usize);
            }
        }
    }
    for _ in 0..rings {
        let mut next = Vec::new();
        for &u in &front {
            for &v in &adj[u] {
                if !act[v as usize] {
                    act[v as usize] = true;
                    next.push(v as usize);
                }
            }
        }
        front = next;
    }
    st.active_columns = act.iter().filter(|&&a| a).count();
    if st.active_columns > max_cols {
        st.bad_after = st.bad_before;
        st.seconds = t0.elapsed().as_secs_f64();
        return st;
    }
    // free / sliding nodes (global point ids)
    let tol = 1e-7 * {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in &sh.pts {
            for d in 0..3 {
                lo[d] = lo[d].min(p[d]);
                hi[d] = hi[d].max(p[d]);
            }
        }
        (0..3).map(|d| hi[d] - lo[d]).fold(0.0, f64::max)
    };
    let mut kind_of: std::collections::HashMap<u32, VKind> = std::collections::HashMap::new();
    for i in 0..nv {
        if !act[i] {
            continue;
        }
        for k in 1..n {
            kind_of.insert(node(i, k), VKind::Free);
        }
        let w = node(i, 0);
        if wall_use[&w] == 1 {
            let p = pts[w as usize];
            let (_, _, t) = bvh.closest(p);
            if !wn.near_sharp(t, p, tol) {
                kind_of.insert(w, VKind::OnSurface(0));
            }
        }
    }
    // a node of an inactive column is never free (shared ids only at merged wall nodes, which are fixed anyway)
    for i in 0..nv {
        if !act[i] {
            for k in 0..=n {
                kind_of.remove(&node(i, k));
            }
        }
    }
    st.free_nodes = kind_of.values().filter(|k| **k == VKind::Free).count();
    st.sliding_wall_nodes = kind_of.values().filter(|k| matches!(k, VKind::OnSurface(_))).count();
    // cells touching a movable node
    let sel: Vec<usize> = (0..cells.len())
        .filter(|&c| {
            let cl = &cells[c];
            cl.l.iter().chain(cl.u.iter()).any(|p| kind_of.contains_key(p))
        })
        .collect();
    // drop cells without a positive target: freeze their nodes (repeat until stable)
    let mut keep: Vec<usize> = Vec::new();
    loop {
        keep.clear();
        let mut changed = false;
        for &c in &sel {
            // collapsed (fan) cells: their averaged targets can be nearly degenerate, so they are not optimised and their nodes stay fixed
            let good = specs[c].as_ref().is_some_and(|(sp, _)| matches!(sp, CellSpec::Hex(_))) && specs[c].as_ref().is_some_and(|(sp, verts)| {
                let loc: Vec<u32> = (0..verts.len() as u32).collect();
                let lsp = match sp {
                    CellSpec::Hex(_) => CellSpec::Hex(std::array::from_fn(|j| j as u32)),
                    CellSpec::Poly { faces, .. } => CellSpec::Poly { verts: loc, faces: faces.clone() },
                    _ => return false,
                };
                FoldMesh::new(verts.len(), &[lsp]).set_targets(targets_of(&cells[c], verts)).is_ok()
            });
            if good {
                keep.push(c);
            } else {
                st.skipped_cells += 1;
                let cl = &cells[c];
                for p in cl.l.iter().chain(cl.u.iter()) {
                    if kind_of.remove(p).is_some() {
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
        st.skipped_cells = 0;
    }
    let keep: Vec<usize> = keep.into_iter().filter(|&c| {
        let cl = &cells[c];
        cl.l.iter().chain(cl.u.iter()).any(|p| kind_of.contains_key(p))
    }).collect();
    st.cells = keep.len();
    // local numbering
    let mut lid: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let mut gid: Vec<u32> = Vec::new();
    let mut lspecs: Vec<CellSpec> = Vec::with_capacity(keep.len());
    let mut tg: Vec<V3> = Vec::new();
    for &c in &keep {
        let (sp, verts) = specs[c].as_ref().unwrap();
        let mut map = |p: u32| -> u32 {
            *lid.entry(p).or_insert_with(|| {
                gid.push(p);
                (gid.len() - 1) as u32
            })
        };
        let ls = match sp {
            CellSpec::Hex(v) => CellSpec::Hex(v.map(&mut map)),
            CellSpec::Poly { verts: vv, faces } => CellSpec::Poly { verts: vv.iter().map(|&p| map(p)).collect(), faces: faces.clone() },
            _ => unreachable!(),
        };
        lspecs.push(ls);
        tg.extend(targets_of(&cells[c], verts));
    }
    let mut fm = FoldMesh::new(gid.len(), &lspecs);
    if fm.set_targets(tg).is_err() {
        st.bad_after = st.bad_before;
        st.seconds = t0.elapsed().as_secs_f64();
        return st;
    }
    let kinds: Vec<VKind> = gid.iter().map(|p| *kind_of.get(p).unwrap_or(&VKind::Fixed)).collect();
    let mut x: Vec<V3> = gid.iter().map(|&p| pts[p as usize]).collect();
    let ret = WallRet { bvh, wn };
    let p = Params { lambda: 1.0, max_outer_c: 40, ..Params::default() };
    let rep = Solver::new(&fm, kinds, &ret, p).solve(&mut x);
    st.admissible = rep.admissible;
    st.iters = rep.b_iters + rep.c_iters;
    // write back if the number of invalid cells does not grow
    let old: Vec<V3> = gid.iter().map(|&p| lm.mesh.points[p as usize]).collect();
    for (j, &p) in gid.iter().enumerate() {
        lm.mesh.points[p as usize] = x[j];
    }
    let (ok2, _) = {
        // recompute validity of all cells (positions changed)
        let lm_pts = &lm.mesh.points;
        let res: Vec<bool> = crate::tree::par_map(&all, |&ci| {
            let Some((sp, verts)) = specs[ci].as_ref() else { return true };
            let loc: Vec<u32> = (0..verts.len() as u32).collect();
            let lsp = match sp {
                CellSpec::Hex(_) => CellSpec::Hex(std::array::from_fn(|j| j as u32)),
                CellSpec::Poly { faces, .. } => CellSpec::Poly { verts: loc, faces: faces.clone() },
                _ => return true,
            };
            let mut fm = FoldMesh::new(verts.len(), &[lsp]);
            // targets from the ORIGINAL ideal (independent of the moved nodes would be better; the ideal uses shell/wall/column spacing)
            if fm.set_targets(targets_of(&cells[ci], verts)).is_err() {
                return true;
            }
            let xx: Vec<V3> = verts.iter().map(|&p| lm_pts[p as usize]).collect();
            fm.certificate(&xx, 1e-9, -1e-15, 1).admissible
        });
        (res, 0)
    };
    st.bad_after = ok2.iter().filter(|&&b| !b).count();
    if st.bad_after > st.bad_before {
        for (j, &p) in gid.iter().enumerate() {
            lm.mesh.points[p as usize] = old[j];
        }
        st.bad_after = st.bad_before;
    } else {
        st.applied = true;
    }
    st.seconds = t0.elapsed().as_secs_f64();
    st
}

#[derive(Clone, Debug, Default)]
pub struct RelaxStats {
    pub bad_before: usize,
    pub bad_after: usize,
    pub lifted_columns: usize,
    pub max_factor: f64,
    pub rounds: usize,
    /// invalid cells with a column whose interior nodes are shared (not movable here)
    pub bad_fixed_cols: usize,
    /// column lowerings accepted by the de-lift pass
    pub delifted: usize,
    /// layer cells failing OpenFOAM's validity tests before / after; the relaxation is undone unless it lowers this number
    pub foam_bad_before: usize,
    pub foam_bad_after: usize,
    pub kept: bool,
    pub seconds: f64,
}

impl RelaxStats {
    pub fn json(&self) -> String {
        format!(
            "{{\"bad_before\": {}, \"bad_after\": {}, \"lifted_columns\": {}, \"max_factor\": {}, \"rounds\": {}, \"bad_fixed_cols\": {}, \"delifted\": {}, \"foam_bad_before\": {}, \"foam_bad_after\": {}, \"kept\": {}, \"seconds\": {:.3}}}",
            self.bad_before, self.bad_after, self.lifted_columns, self.max_factor, self.rounds, self.bad_fixed_cols, self.delifted, self.foam_bad_before, self.foam_bad_after, self.kept, self.seconds
        )
    }
}

pub(crate) fn relax_configured(hc: &HexCore, lm: &mut LayerMesh) -> RelaxStats {
    let r = crate::exp::relaxation().unwrap_or_default();
    relax_first_height(hc, lm, r.step, r.max_factor, r.rounds)
}

/// Local first-height relaxation (layer "stopping" in the sense of advancing-layer meshers, without changing the topology): a layer cell whose base
/// is warped by more than its height cannot be valid at the requested first height (thin cells over feature corners / thin trailing edges). The
/// columns of invalid cells get their first height multiplied by `step` per round (their one-ring neighbours by `sqrt(step)`, so heights vary
/// smoothly), nodes re-placed along each column's original polyline with the same layer count, until every cell passes the solver-matched 32-tet
/// test or `max_factor` is reached. Columns not involved are untouched. Rounds that do not reduce the number of invalid cells are undone.
pub fn relax_first_height(hc: &HexCore, lm: &mut LayerMesh, step: f64, max_factor: f64, max_rounds: usize) -> RelaxStats {
    let t0 = Instant::now();
    let mut st = RelaxStats::default();
    let sh = &hc.shell;
    let nv = sh.pts.len();
    let n = lm.stats.layers;
    if lm.nodes.len() != nv * (n + 1) || n < 2 {
        return st;
    }
    let first_layer = lm.mesh.cells.len() - lm.cell_layer.len();
    st.foam_bad_before = foam_invalid(&lm.mesh, first_layer).iter().filter(|&&b| b).count();
    let dy0 = lm.stats.dy0;
    let growth = lm.stats.growth;
    let nodes = lm.nodes.clone();
    let node = |i: usize, k: usize| nodes[i * (n + 1) + k];
    // interior column nodes must be owned by one column (merged / zipped nodes are left alone)
    let mut use_cnt: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    for i in 0..nv {
        for k in 1..n {
            *use_cnt.entry(node(i, k)).or_insert(0) += 1;
        }
    }
    // band columns stay as built, except those shared with plain quads (band ends and band boundary): their quad cells need the relaxation
    // too, and the final OpenFOAM count over the whole mesh keeps a lift only when it helps
    let mut frozen = crate::layers::band_columns(sh);
    for q in &sh.quads {
        for &i in q {
            frozen[i as usize] = false;
        }
    }
    let own_col: Vec<bool> = (0..nv).map(|i| !frozen[i] && (1..n).all(|k| use_cnt[&node(i, k)] == 1) && node(i, 1) != node(i, 0)).collect();
    let orig: Vec<Vec<V3>> = (0..nv).map(|i| (0..=n).map(|k| lm.mesh.points[node(i, k) as usize]).collect()).collect();
    // cells per column
    let mut cells: Vec<LCell> = Vec::with_capacity(sh.quads.len() * n);
    for (q, qd) in sh.quads.iter().enumerate() {
        for k in 1..=n {
            cells.push(LCell { q, k, l: qd.map(|i| node(i as usize, k - 1)), u: qd.map(|i| node(i as usize, k)) });
        }
    }
    let mut col_cells: Vec<Vec<u32>> = vec![Vec::new(); nv];
    for (c, cl) in cells.iter().enumerate() {
        for &i in &sh.quads[cl.q] {
            if col_cells[i as usize].last() != Some(&(c as u32)) {
                col_cells[i as usize].push(c as u32);
            }
        }
    }
    let specs: Vec<Option<(CellSpec, Vec<u32>)>> = crate::tree::par_map(&cells, spec_of);
    // validity: all tets positive against a right-column reference of the cell's own size (orientation and positivity only)
    // OpenFOAM's tests on the cell as a polyhedron: every face pyramid (face fan triangles + cell centre) positive, hence positive volume
    let foam_ok = |pts: &[V3], c: usize| -> bool {
        let cl = &cells[c];
        let faces = crate::layers::hex_faces_pub(cl.l, cl.u);
        let mut vs: Vec<u32> = faces.iter().flat_map(|(_, f)| f.iter().copied()).collect();
        vs.sort_unstable();
        vs.dedup();
        let cc = vs.iter().fold([0.0; 3], |a, &p| [a[0] + pts[p as usize][0], a[1] + pts[p as usize][1], a[2] + pts[p as usize][2]]).map(|x| x / vs.len() as f64);
        faces.iter().all(|(_, f)| {
            let fc = f.iter().fold([0.0; 3], |a, &p| [a[0] + pts[p as usize][0], a[1] + pts[p as usize][1], a[2] + pts[p as usize][2]]).map(|x| x / f.len() as f64);
            let mut v = 0.0;
            for t in 0..f.len() {
                let (a, b) = (pts[f[t] as usize], pts[f[(t + 1) % f.len()] as usize]);
                let n = cross(sub(a, fc), sub(b, fc));
                let d = sub(fc, cc);
                v += n[0] * d[0] + n[1] * d[1] + n[2] * d[2];
            }
            v > 0.0
        })
    };
    let valid = |pts: &[V3], c: usize| -> bool {
        if !foam_ok(pts, c) {
            return false;
        }
        let Some((sp, verts)) = specs[c].as_ref() else { return true };
        let loc: Vec<u32> = (0..verts.len() as u32).collect();
        let lsp = match sp {
            CellSpec::Hex(_) => CellSpec::Hex(std::array::from_fn(|j| j as u32)),
            CellSpec::Poly { faces, .. } => CellSpec::Poly { verts: loc, faces: faces.clone() },
            _ => return true,
        };
        let mut fm = FoldMesh::new(verts.len(), &[lsp]);
        // reference: unit right column for hexes; for collapsed cells the averaged slots of a unit column
        let cl = &cells[c];
        let unit: [V3; 8] = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.], [0., 0., 1.], [1., 0., 1.], [1., 1., 1.], [0., 1., 1.]];
        let slots = [cl.l[0], cl.l[1], cl.l[2], cl.l[3], cl.u[0], cl.u[1], cl.u[2], cl.u[3]];
        let tg: Vec<V3> = verts
            .iter()
            .map(|&p| {
                let (mut s, mut m) = ([0.0; 3], 0.0);
                for (j, &sp) in slots.iter().enumerate() {
                    if sp == p {
                        for d in 0..3 {
                            s[d] += unit[j][d];
                        }
                        m += 1.0;
                    }
                }
                s.map(|x| x / m)
            })
            .collect();
        if fm.set_targets(tg).is_err() {
            return true;
        }
        let x: Vec<V3> = verts.iter().map(|&p| pts[p as usize]).collect();
        let ce = fm.certificate(&x, 0.0, -1e-15, 1);
        ce.n_bad_corner + ce.n_bad_fan == 0 && ce.n_pyr_bad == 0
    };
    let all: Vec<usize> = (0..cells.len()).collect();
    let mut ok: Vec<bool> = {
        let pts = &lm.mesh.points;
        crate::tree::par_map(&all, |&c| valid(pts, c))
    };
    st.bad_before = ok.iter().filter(|&&b| !b).count();
    // Experimental `relax-need`: OpenFOAM validity of every layer cell at the requested first height
    let need_rule = crate::exp::on("relax-need");
    // global OpenFOAM test (the one the keep decision uses); layer cell c of this pass is mesh cell first_layer + c when the counts agree
    let foam0: Vec<bool> = if need_rule { foam_invalid(&lm.mesh, first_layer) } else { Vec::new() };
    let gmap = need_rule && lm.mesh.cells.len() - first_layer == cells.len();
    let mut mult = vec![1.0f64; nv];
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); nv];
    for qd in &sh.quads {
        for t in 0..4 {
            let (a, b) = (qd[t], qd[(t + 1) % 4]);
            if a != b && !adj[a as usize].contains(&b) {
                adj[a as usize].push(b);
                adj[b as usize].push(a);
            }
        }
    }
    let place = |i: usize, m: f64| -> Vec<V3> {
        let pl = &orig[i];
        let cum: Vec<f64> = std::iter::once(0.0).chain(pl.windows(2).scan(0.0, |a, w| {
            *a += norm(sub(w[1], w[0]));
            Some(*a)
        })).collect();
        let len = cum[n];
        let (s, _, _, _) = crate::layers::column_heights(len, n, (dy0 * m).min(len / n as f64 * 0.999), growth);
        (1..n)
            .map(|k| {
                let t = s[k].clamp(0.0, len);
                let j = cum.partition_point(|&c| c < t).clamp(1, n);
                let f = if cum[j] > cum[j - 1] { (t - cum[j - 1]) / (cum[j] - cum[j - 1]) } else { 0.0 };
                [0, 1, 2].map(|d| pl[j - 1][d] + f * (pl[j][d] - pl[j - 1][d]))
            })
            .collect()
    };
    let mut best = (st.bad_before, mult.clone());
    st.bad_fixed_cols = (0..cells.len()).filter(|&c| !ok[c] && sh.quads[cells[c].q].iter().any(|&i| !own_col[i as usize])).count();
    for _round in 0..max_rounds {
        let bad: Vec<usize> = (0..cells.len()).filter(|&c| !ok[c]).collect();
        if bad.is_empty() {
            break;
        }
        let mut cols: Vec<usize> = bad.iter().flat_map(|&c| sh.quads[cells[c].q].iter().map(|&i| i as usize)).filter(|&i| own_col[i]).collect();
        cols.sort_unstable();
        cols.dedup();
        let old_mult = mult.clone();
        let mut changed: Vec<usize> = Vec::new();
        for &i in &cols {
            let m = (mult[i] * step).min(max_factor);
            if m > mult[i] {
                mult[i] = m;
                changed.push(i);
            }
        }
        for &i in &cols {
            for &j in &adj[i] {
                let j = j as usize;
                let m = mult[i].sqrt();
                if own_col[j] && m > mult[j] {
                    mult[j] = m;
                    changed.push(j);
                }
            }
        }
        changed.sort_unstable();
        changed.dedup();
        if changed.is_empty() {
            break;
        }
        st.rounds += 1;
        let saved: Vec<(usize, Vec<V3>)> = changed.iter().map(|&i| (i, (1..n).map(|k| lm.mesh.points[node(i, k) as usize]).collect())).collect();
        for &i in &changed {
            let p = place(i, mult[i]);
            for k in 1..n {
                lm.mesh.points[node(i, k) as usize] = p[k - 1];
            }
        }
        let mut touched: Vec<usize> = changed.iter().flat_map(|&i| col_cells[i].iter().map(|&c| c as usize)).collect();
        touched.sort_unstable();
        touched.dedup();
        let res: Vec<bool> = {
            let pts = &lm.mesh.points;
            crate::tree::par_map(&touched, |&c| valid(pts, c))
        };
        let _ = (&saved, &old_mult);
        for (j, &c) in touched.iter().enumerate() {
            ok[c] = res[j];
        }
        let nb = ok.iter().filter(|&&b| !b).count();
        if nb < best.0 {
            best = (nb, mult.clone());
        }
    }
    // keep the best round: columns re-placed with the multipliers of the best state (original positions where it is 1)
    if best.1 != mult {
        mult = best.1.clone();
        for i in 0..nv {
            if own_col[i] {
                let p = if mult[i] > 1.0 { place(i, mult[i]) } else { orig[i][1..n].to_vec() };
                for k in 1..n {
                    lm.mesh.points[node(i, k) as usize] = p[k - 1];
                }
            }
        }
        let pts = &lm.mesh.points;
        ok = crate::tree::par_map(&all, |&c| valid(pts, c));
    }
    // De-lift: the rounds lift every column of every invalid cell, including columns whose cells never become valid and neighbours lifted only
    // for smoothness, so the kept state raises the first cell over far more wall than the invalid cells need. Every lifted column is lowered
    // again, straight to the requested height if that keeps all of its cells valid, else by factors of `step`. Only columns whose cells are all
    // valid are lowered (lowering a column of an invalid cell makes that cell, and its SU2 sub-elements, more distorted). Largest lifts first;
    // repeated until nothing changes.
    {
        let mut order: Vec<usize> = (0..nv).filter(|&i| own_col[i] && mult[i] > 1.0).collect();
        order.sort_by(|&a, &b| mult[b].partial_cmp(&mult[a]).unwrap().then(a.cmp(&b)));
        for _pass in 0..3 {
            let mut lowered = 0usize;
            for &i in &order {
                if mult[i] <= 1.0 {
                    continue;
                }
                let cur = mult[i];
                let before: Vec<bool> = col_cells[i].iter().map(|&c| ok[c as usize]).collect();
                // a column with an invalid cell keeps its lift: lowering it would make that cell (SU2: its sub-elements) more distorted
                if before.iter().any(|&b| !b) {
                    continue;
                }
                let saved: Vec<V3> = (1..n).map(|k| lm.mesh.points[node(i, k) as usize]).collect();
                // candidates: the requested height, then cur / step, cur / step^2, ... (largest reduction first)
                let mut cands = vec![1.0f64];
                let mut m = cur / step;
                while m > 1.0 + 1e-12 {
                    cands.push(m);
                    m /= step;
                }
                cands.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let mut done = false;
                for &m in &cands {
                    if m >= cur {
                        break;
                    }
                    let p = if m > 1.0 { place(i, m) } else { orig[i][1..n].to_vec() };
                    for k in 1..n {
                        lm.mesh.points[node(i, k) as usize] = p[k - 1];
                    }
                    let after: Vec<bool> = col_cells[i].iter().map(|&c| valid(&lm.mesh.points, c as usize)).collect();
                    if before.iter().zip(&after).all(|(&b, &a)| a || !b) {
                        for (j, &c) in col_cells[i].iter().enumerate() {
                            ok[c as usize] = after[j];
                        }
                        mult[i] = m;
                        lowered += 1;
                        done = true;
                        break;
                    }
                }
                if !done {
                    for k in 1..n {
                        lm.mesh.points[node(i, k) as usize] = saved[k - 1];
                    }
                }
            }
            st.delifted += lowered;
            if lowered == 0 {
                break;
            }
        }
    }
    // Experimental `relax-need`: a lift costs wall resolution (y+) over the column's wall face; it is worth that only where it made a cell
    // pass OpenFOAM's tests that failed at the requested height. Lifted columns without such a cell of their own, and more than
    // MANTLE_EXP_RELAX_RING (default 1) shell-edge rings away from one, are restored. Not working yet: the fixes rely on the broad lift.
    if need_rule {
        // columns whose lift fixed one of their own cells, grown by `ring` shell-edge rings (the gradual neighbour lifts those fixes rely on)
        let ring: usize = std::env::var("MANTLE_EXP_RELAX_RING").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
        let mut keep: Vec<bool> = {
            let fa = foam_invalid(&lm.mesh, first_layer);
            if !gmap {
                eprintln!("EXPRELAX no cell map: layer cells {} vs {}", lm.mesh.cells.len() - first_layer, cells.len());
            }
            (0..nv).map(|i| own_col[i] && mult[i] > 1.0 && (!gmap || col_cells[i].iter().any(|&c| foam0[first_layer + c as usize] && !fa[first_layer + c as usize]))).collect()
        };
        for _ in 0..ring {
            let cur = keep.clone();
            for i in 0..nv {
                if cur[i] {
                    for &j in &adj[i] {
                        keep[j as usize] = true;
                    }
                }
            }
        }
        let mut restored = 0usize;
        for i in 0..nv {
            if own_col[i] && mult[i] > 1.0 && !keep[i] {
                for k in 1..n {
                    lm.mesh.points[node(i, k) as usize] = orig[i][k];
                }
                mult[i] = 1.0;
                restored += 1;
            }
        }
        let pts = &lm.mesh.points;
        ok = crate::tree::par_map(&all, |&c| valid(pts, c));
        eprintln!("EXPRELAX restored={} still_lifted={}", restored, mult.iter().filter(|&&m| m > 1.0).count());
    }
    // The relaxation exists to make cells valid for the solvers: keep it only when it lowers the number of cells failing OpenFOAM's tests
    // (its own certificate also flags cells OpenFOAM and SU2 accept, and lifting those can break neighbours); otherwise restore the requested
    // first height everywhere.
    st.foam_bad_after = foam_invalid(&lm.mesh, first_layer).iter().filter(|&&b| b).count();
    st.kept = st.foam_bad_after < st.foam_bad_before;
    if !st.kept {
        for i in 0..nv {
            if own_col[i] && mult[i] > 1.0 {
                for k in 1..n {
                    lm.mesh.points[node(i, k) as usize] = orig[i][k];
                }
                mult[i] = 1.0;
            }
        }
        st.foam_bad_after = st.foam_bad_before;
        let pts = &lm.mesh.points;
        ok = crate::tree::par_map(&all, |&c| valid(pts, c));
    }
    st.bad_after = ok.iter().filter(|&&b| !b).count();
    st.lifted_columns = mult.iter().filter(|&&m| m > 1.0).count();
    st.max_factor = mult.iter().cloned().fold(1.0, f64::max);
    st.seconds = t0.elapsed().as_secs_f64();
    st
}

#[derive(Clone, Debug, Default)]
pub struct MergeStats {
    pub bad_before: usize,
    pub bad_after: usize,
    pub merges: usize,
    pub unmergeable: usize,
    pub passes: usize,
}

impl MergeStats {
    pub fn json(&self) -> String {
        format!("{{\"bad_before\": {}, \"bad_after\": {}, \"merges\": {}, \"unmergeable\": {}, \"passes\": {}}}", self.bad_before, self.bad_after, self.merges, self.unmergeable, self.passes)
    }
}

/// Layer cells failing OpenFOAM's own tests (non-positive volume, or a face pyramid of the cell inverted), as a mask over all cells.
fn foam_invalid(m: &crate::cutmesh::CutMesh, first_layer_cell: usize) -> Vec<bool> {
    let (fg, cg) = m.foam_geom();
    let mut bad = vec![false; m.cells.len()];
    for (c, b) in bad.iter_mut().enumerate().skip(first_layer_cell) {
        *b = cg[c].1 <= 0.0;
    }
    for (f, fc) in m.faces.iter().enumerate() {
        let (sf, cf) = fg[f];
        let d = |c: usize| (cf[0] - cg[c].0[0]) * sf[0] + (cf[1] - cg[c].0[1]) * sf[1] + (cf[2] - cg[c].0[2]) * sf[2];
        let o = fc.owner as usize;
        if o >= first_layer_cell && d(o) <= 0.0 {
            bad[o] = true;
        }
        if fc.neigh != crate::cutmesh::NONE {
            let nb = fc.neigh as usize;
            if nb >= first_layer_cell && d(nb) >= 0.0 {
                bad[nb] = true;
            }
        }
    }
    bad
}

/// Local layer termination by agglomeration: every layer cell that fails OpenFOAM's validity tests is merged with a face neighbour (the existing
/// validated merge pass: the union must be closed, pass OpenFOAM's cell check and decompose for SU2), at most `cap` original cells per union and
/// `passes` passes. This is what advancing-layer meshers do when layers collide (fewer layers locally), restricted to the invalid cells.
/// Call last: point ids are kept, cell ids change (SU2 native cells and the layer index table are remapped).
pub fn merge_invalid_layer_cells(lm: &mut LayerMesh, cap: u32, passes: usize) -> MergeStats {
    let mut st = MergeStats::default();
    let nlay = lm.cell_layer.len();
    let mut nb = lm.mesh.cells.len() - nlay;
    for pass in 0..passes {
        let bad = foam_invalid(&lm.mesh, nb);
        let nbad = bad.iter().filter(|&&b| b).count();
        if pass == 0 {
            st.bad_before = nbad;
        }
        st.bad_after = nbad;
        if nbad == 0 {
            break;
        }
        st.passes += 1;
        let nc_old = lm.mesh.cells.len();
        let (merges, um, newid) = lm.mesh.merge_marked(&bad, cap);
        st.merges += merges;
        st.unmergeable = um;
        if merges == 0 {
            break;
        }
        // remap: SU2 native cells (dropped when merged), layer index per new cell (smallest member layer; 0 = core / pillow)
        let nnew = lm.mesh.cells.len();
        let mut size = vec![0u32; nnew];
        let mut layer = vec![u8::MAX; nnew];
        for c in 0..nc_old {
            let j = newid[c] as usize;
            size[j] += 1;
            let l = if c >= nb { lm.cell_layer[c - nb] } else { 0 };
            layer[j] = layer[j].min(l);
        }
        let native = std::mem::take(&mut lm.mesh.native);
        for (c, v) in native {
            let j = newid[c as usize];
            if size[j as usize] == 1 {
                lm.mesh.native.insert(j, v);
            }
        }
        let nb_new = (0..nnew).take_while(|&j| layer[j] == 0).count();
        lm.cell_layer = layer[nb_new..].to_vec();
        nb = nb_new;
    }
    let bad = foam_invalid(&lm.mesh, nb);
    st.bad_after = bad.iter().filter(|&&b| b).count();
    st
}

/// One place where the fallback ladder changed the layers, for the report.
#[derive(Clone, Debug)]
pub struct FallbackSite {
    /// centre of the wall faces of the treated quads
    pub at: V3,
    /// "straightened" | "stack merged" | "region merged" | "unresolved"
    pub action: &'static str,
    pub quads: usize,
    /// wall area under the treated quads
    pub wall_area: f64,
    /// layer range (1 = at the wall) merged into one cell; (0, 0) when none
    pub layers: (u8, u8),
    /// mean height of the wall cell over the treated columns after the change
    pub first_h: f64,
    /// some treated quad has a wall face oriented against its shell quad (folded wall face: no merge can fix it)
    pub flipped: bool,
}

#[derive(Clone, Debug, Default)]
pub struct FallbackStats {
    pub bad_before: usize,
    pub straightened_cols: usize,
    pub straight_ring: i32,
    pub bad_after_straight: usize,
    pub relax_again: bool,
    /// wall nodes moved along the wall to unfold folded wall faces, the largest move, and OpenFOAM's count after it
    pub wall_nodes_moved: usize,
    pub wall_move_max: f64,
    pub bad_after_nudge: usize,
    /// node relaxation (step 1c): nodes moved, invalid cells after it
    pub relaxed_nodes: usize,
    pub bad_after_relax: usize,
    pub stack_merges: usize,
    pub region_merges: usize,
    /// region merges that needed pillow / core cells (step 4)
    pub grown_merges: usize,
    pub merged_cells: usize,
    /// quads with layers removed on request (`--no-layers-at`), and those skipped because their stack was not a valid cell
    pub user_quads: usize,
    pub user_skipped: usize,
    /// points dropped after the merges (inside merged regions)
    pub dropped_points: usize,
    pub bad_after: usize,
    pub seconds: f64,
    pub sites: Vec<FallbackSite>,
    /// final ids of the cells the fallback changed (merged cells, cells of straightened columns)
    pub cells: Vec<u32>,
}

impl FallbackStats {
    pub fn json(&self) -> String {
        format!(
            "{{\"bad_before\": {}, \"straightened_cols\": {}, \"straight_ring\": {}, \"bad_after_straight\": {}, \"relax_again\": {}, \"wall_nodes_moved\": {}, \"wall_move_max\": {:e}, \"bad_after_nudge\": {}, \"relaxed_nodes\": {}, \"bad_after_relax\": {}, \"stack_merges\": {}, \"region_merges\": {}, \"grown_merges\": {}, \"merged_cells\": {}, \"user_quads\": {}, \"user_skipped\": {}, \"dropped_points\": {}, \"bad_after\": {}, \"sites\": {}, \"seconds\": {:.3}}}",
            self.bad_before, self.straightened_cols, self.straight_ring, self.bad_after_straight, self.relax_again, self.wall_nodes_moved, self.wall_move_max, self.bad_after_nudge, self.relaxed_nodes, self.bad_after_relax, self.stack_merges, self.region_merges, self.grown_merges, self.merged_cells, self.user_quads, self.user_skipped, self.dropped_points, self.bad_after, self.sites.len(), self.seconds
        )
    }
}

/// Remap the layer tables after `CutMesh::merge_groups` / `merge_marked` (SU2 native cells of merged cells dropped; layer index per new cell =
/// smallest member layer, 0 = core / pillow). Returns the new index of the first layer cell.
fn remap_after_merge(lm: &mut LayerMesh, newid: &[u32], nb: usize, nc_old: usize) -> usize {
    let nnew = lm.mesh.cells.len();
    let mut size = vec![0u32; nnew];
    let mut layer = vec![u8::MAX; nnew];
    for c in 0..nc_old {
        let j = newid[c] as usize;
        size[j] += 1;
        let l = if c >= nb { lm.cell_layer[c - nb] } else { 0 };
        layer[j] = layer[j].min(l);
    }
    let native = std::mem::take(&mut lm.mesh.native);
    for (c, v) in native {
        let j = newid[c as usize];
        if size[j as usize] == 1 {
            lm.mesh.native.insert(j, v);
        }
    }
    let nb_new = (0..nnew).take_while(|&j| layer[j] == 0).count();
    lm.cell_layer = layer[nb_new..].to_vec();
    nb_new
}

/// Guaranteed-run fallback for the layer cells still invalid after the repair rounds and the first-height relaxation (OpenFOAM's tests), a ladder
/// from the mildest change to the strongest, each step only where the previous one left invalid cells:
///   1. straighten: the columns of invalid cells (grown by 0, 1 or 2 shell-edge rings, the best of the three) become straight spokes from their
///      wall node to their shell vertex, nodes at the column's current first height and growth; kept only when OpenFOAM's count drops, then the
///      first-height relaxation runs again on the straight columns;
///   2. stack merge: per shell quad, the layer cells from the lowest to the highest invalid one become one cell, widened up to the whole stack
///      until the union is a valid cell (closed, OpenFOAM's cell checks, decomposable for SU2): fewer layers there, the wall face unchanged;
///   3. region merge: connected invalid quads (with 0..2 rings of neighbours) merge their whole stacks into one polyhedron (no layers there).
/// Every treated place is returned as a site for the report. Point ids are kept, cell ids change (tables remapped as in the merge pass).
pub fn fallback(hc: &HexCore, lm: &mut LayerMesh, bvh: &Bvh, no_layers: &[(V3, f64)]) -> FallbackStats {
    let t0 = Instant::now();
    let mut st = FallbackStats::default();
    let sh = &hc.shell;
    let nv = sh.pts.len();
    let nq = sh.quads.len();
    let n = lm.stats.layers;
    let first = lm.mesh.cells.len() - lm.cell_layer.len();
    if lm.nodes.len() != nv * (n + 1) || n < 2 || lm.cell_layer.len() < nq * n {
        st.bad_before = foam_invalid(&lm.mesh, first).iter().filter(|&&b| b).count();
        st.bad_after = st.bad_before;
        return st;
    }
    let nodes = lm.nodes.clone();
    let node = |i: usize, k: usize| nodes[i * (n + 1) + k] as usize;
    let cell = |q: usize, k: usize| first + q * n + (k - 1);
    let bad_quads = |lm: &LayerMesh| -> Vec<Vec<u8>> {
        let bad = foam_invalid(&lm.mesh, first);
        (0..nq).map(|q| (1..=n).filter(|&k| bad[cell(q, k)]).map(|k| k as u8).collect()).collect()
    };
    let count = |lm: &LayerMesh| foam_invalid(&lm.mesh, first).iter().filter(|&&b| b).count();
    st.bad_before = count(lm);
    st.bad_after = st.bad_before;
    if st.bad_before == 0 && no_layers.is_empty() {
        st.seconds = t0.elapsed().as_secs_f64();
        return st;
    }
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); nv];
    let mut vq: Vec<Vec<u32>> = vec![Vec::new(); nv];
    for (qi, qd) in sh.quads.iter().enumerate() {
        for t in 0..4 {
            vq[qd[t] as usize].push(qi as u32);
            let (a, b) = (qd[t], qd[(t + 1) % 4]);
            if a != b && !adj[a as usize].contains(&b) {
                adj[a as usize].push(b);
                adj[b as usize].push(a);
            }
        }
    }
    // own columns: interior nodes used by this column only
    let mut use_cnt: std::collections::HashMap<usize, u32> = std::collections::HashMap::new();
    for i in 0..nv {
        for k in 1..n {
            *use_cnt.entry(node(i, k)).or_insert(0) += 1;
        }
    }
    let own_col: Vec<bool> = (0..nv).map(|i| (1..n).all(|k| use_cnt[&node(i, k)] == 1) && node(i, 1) != node(i, 0)).collect();
    let wall_area = |q: usize, pts: &[V3]| -> f64 {
        let p: Vec<V3> = sh.quads[q].iter().map(|&i| pts[node(i as usize, 0)]).collect();
        0.5 * norm(cross(sub(p[2], p[0]), sub(p[3], p[1])))
    };
    let centre = |qs: &[usize], pts: &[V3]| -> V3 {
        let mut c = [0.0; 3];
        let mut m = 0.0f64;
        for &q in qs {
            for &i in &sh.quads[q] {
                let p = pts[node(i as usize, 0)];
                for d in 0..3 {
                    c[d] += p[d];
                }
                m += 1.0;
            }
        }
        c.map(|x| x / m.max(1.0))
    };
    let level_h = |qs: &[usize], k: usize, pts: &[V3]| -> f64 {
        let mut a = 0.0;
        let mut m = 0.0f64;
        for &q in qs {
            for &i in &sh.quads[q] {
                a += norm(sub(pts[node(i as usize, k)], pts[node(i as usize, 0)]));
                m += 1.0;
            }
        }
        a / m.max(1.0)
    };
    let flipped = |q: usize, pts: &[V3]| -> bool {
        let pw: Vec<V3> = sh.quads[q].iter().map(|&i| pts[node(i as usize, 0)]).collect();
        let ps: Vec<V3> = sh.quads[q].iter().map(|&i| pts[node(i as usize, n)]).collect();
        dot3(cross(sub(pw[2], pw[0]), sub(pw[3], pw[1])), cross(sub(ps[2], ps[0]), sub(ps[3], ps[1]))) <= 0.0
    };
    let mut changed_cells: Vec<usize> = Vec::new();
    // 0. user regions (`--no-layers-at`): the columns whose wall node is within the radius get evenly spaced nodes (growth 1: no resolved
    //    boundary layer, well-shaped hexes); the next two rings of columns blend the first height geometrically (sqrt, fourth root) so the
    //    cells between them stay valid. Columns are re-placed along their own path; reverted if OpenFOAM's invalid count rises.
    if !no_layers.is_empty() {
        let before = count(lm);
        let dy0 = lm.stats.dy0;
        let growth = lm.stats.growth;
        let mut mult = vec![1.0f64; nv];
        let mut inside = vec![false; nv];
        for i in 0..nv {
            let w = lm.mesh.points[node(i, 0)];
            if own_col[i] && no_layers.iter().any(|(p, r)| norm(sub(w, *p)) <= *r) {
                let len: f64 = (0..n).map(|k| norm(sub(lm.mesh.points[node(i, k + 1)], lm.mesh.points[node(i, k)]))).sum();
                mult[i] = (len / n as f64 / dy0.max(1e-300)).max(1.0);
                inside[i] = true;
            }
        }
        for pw in [0.5, 0.25] {
            let cur = mult.clone();
            for i in 0..nv {
                if !own_col[i] {
                    continue;
                }
                for &j in &adj[i] {
                    let m = cur[j as usize].powf(pw);
                    if cur[j as usize] > 1.0 && (m > mult[i]) && !inside[i] {
                        mult[i] = m;
                    }
                }
            }
        }
        let saved: Vec<(usize, Vec<V3>)> = (0..nv).filter(|&i| mult[i] > 1.0).map(|i| (i, (0..=n).map(|k| lm.mesh.points[node(i, k)]).collect())).collect();
        for (i, pl) in &saved {
            let cum: Vec<f64> = std::iter::once(0.0).chain(pl.windows(2).scan(0.0, |a, w| {
                *a += norm(sub(w[1], w[0]));
                Some(*a)
            })).collect();
            let len = cum[n];
            let (sv, _, _, _) = crate::layers::column_heights(len, n, (dy0 * mult[*i]).min(len / n as f64), growth);
            for k in 1..n {
                let t = sv[k].clamp(0.0, len);
                let j = cum.partition_point(|&c| c < t).clamp(1, n);
                let f = if cum[j] > cum[j - 1] { (t - cum[j - 1]) / (cum[j] - cum[j - 1]) } else { 0.0 };
                lm.mesh.points[node(*i, k)] = [0, 1, 2].map(|d| pl[j - 1][d] + f * (pl[j][d] - pl[j - 1][d]));
            }
        }
        let after = count(lm);
        let cols_in = inside.iter().filter(|&&b| b).count();
        if after > before {
            for (i, pl) in &saved {
                for k in 1..n {
                    lm.mesh.points[node(*i, k)] = pl[k];
                }
            }
            st.user_skipped = cols_in;
        } else if cols_in > 0 {
            st.user_quads = cols_in;
            let qs: Vec<usize> = (0..nq).filter(|&q| sh.quads[q].iter().all(|&i| inside[i as usize])).collect();
            let area: f64 = qs.iter().map(|&q| wall_area(q, &lm.mesh.points)).sum();
            st.sites.push(FallbackSite { at: centre(&qs, &lm.mesh.points), action: "no layers (user)", quads: qs.len(), wall_area: area, layers: (1, n as u8), first_h: level_h(&qs, 1, &lm.mesh.points), flipped: false });
            changed_cells.extend(qs.iter().flat_map(|&q| (1..=n).map(move |k| first + q * n + (k - 1))));
        }
        st.bad_after = after.min(before);
        st.bad_before = st.bad_before.min(before);
    }
    // 1. straighten
    if st.bad_before > 0 {
        let bq = bad_quads(lm);
        let mut seed: Vec<bool> = vec![false; nv];
        for q in 0..nq {
            if !bq[q].is_empty() {
                for &i in &sh.quads[q] {
                    seed[i as usize] = true;
                }
            }
        }
        // originals of the seeds and their two rings (the largest straightened set)
        let mut near = seed.clone();
        for _ in 0..2 {
            let cur = near.clone();
            for i in 0..nv {
                if cur[i] {
                    for &j in &adj[i] {
                        near[j as usize] = true;
                    }
                }
            }
        }
        let orig: Vec<Vec<V3>> = (0..nv).map(|i| if near[i] { (0..=n).map(|k| lm.mesh.points[node(i, k)]).collect() } else { Vec::new() }).collect();
        let restore = |lm: &mut LayerMesh, cols: &[usize]| {
            for &i in cols {
                for k in 1..n {
                    lm.mesh.points[node(i, k)] = orig[i][k];
                }
            }
        };
        let straighten = |lm: &mut LayerMesh, cols: &[usize]| {
            for &i in cols {
                let (w, v) = (lm.mesh.points[node(i, 0)], lm.mesh.points[node(i, n)]);
                let len = norm(sub(v, w));
                let first_h = norm(sub(orig[i][1], orig[i][0])).max(1e-300);
                let (s, _, _, _) = crate::layers::column_heights(len, n, first_h.min(len / n as f64 * 0.999), lm.stats.growth);
                for k in 1..n {
                    let t = (s[k] / len.max(1e-300)).clamp(0.0, 1.0);
                    lm.mesh.points[node(i, k)] = [0, 1, 2].map(|d| w[d] + t * (v[d] - w[d]));
                }
            }
        };
        // per ring: (invalid count, columns); the smallest ring with at least 80 % of the best reduction wins (fewer columns changed)
        let mut tried: Vec<(usize, Vec<usize>)> = Vec::new();
        let mut set = seed.clone();
        for ring in 0..3 {
            if ring > 0 {
                let cur = set.clone();
                for i in 0..nv {
                    if cur[i] {
                        for &j in &adj[i] {
                            set[j as usize] = true;
                        }
                    }
                }
            }
            let cols: Vec<usize> = (0..nv).filter(|&i| set[i] && own_col[i] && !orig[i].is_empty()).collect();
            straighten(lm, &cols);
            let c = count(lm);
            restore(lm, &cols);
            tried.push((c, cols));
        }
        let cmin = tried.iter().map(|t| t.0).min().unwrap_or(st.bad_before);
        let mut best: (usize, i32, Vec<usize>) = (st.bad_before, -1, Vec::new());
        if cmin < st.bad_before {
            let need = st.bad_before - ((st.bad_before - cmin) as f64 * 0.8).ceil() as usize;
            if let Some(r) = tried.iter().position(|t| t.0 <= need) {
                best = (tried[r].0, r as i32, tried[r].1.clone());
            }
        }
        if best.1 >= 0 {
            straighten(lm, &best.2);
            st.straightened_cols = best.2.len();
            st.straight_ring = best.1;
            let qs: Vec<usize> = {
                let on: std::collections::HashSet<usize> = best.2.iter().copied().collect();
                (0..nq).filter(|&q| sh.quads[q].iter().any(|&i| on.contains(&(i as usize)))).collect()
            };
            let area: f64 = qs.iter().map(|&q| wall_area(q, &lm.mesh.points)).sum();
            let r = relax_configured(hc, lm);
            st.relax_again = r.kept;
            st.sites.push(FallbackSite { at: centre(&qs, &lm.mesh.points), action: "straightened", quads: qs.len(), wall_area: area, layers: (0, 0), first_h: level_h(&qs, 1, &lm.mesh.points), flipped: false });
            changed_cells.extend(qs.iter().flat_map(|&q| (1..=n).map(move |k| first + q * n + (k - 1))));
        }
        st.bad_after_straight = count(lm);
    }
    // 1b. folded wall faces: the wall nodes of a quad whose wall face points against its shell quad are moved along the wall (pattern search,
    //     projected back onto the surface, at most half the local wall edge) until the first-layer cells around them pass the face-pyramid test.
    //     No merge can fix a folded wall face.
    {
        let bq = bad_quads(lm);
        let folded: Vec<usize> = (0..nq).filter(|&q| !bq[q].is_empty() && flipped(q, &lm.mesh.points)).collect();
        if !folded.is_empty() {
            let mut by_wall: std::collections::HashMap<usize, Vec<usize>> = std::collections::HashMap::new();
            for i in 0..nv {
                by_wall.entry(node(i, 0)).or_default().push(i);
            }
            let cell_ok = |pts: &[V3], q: usize, k: usize| -> bool {
                let qd = &sh.quads[q];
                let l: [u32; 4] = std::array::from_fn(|t| node(qd[t] as usize, k - 1) as u32);
                let u: [u32; 4] = std::array::from_fn(|t| node(qd[t] as usize, k) as u32);
                let faces = crate::layers::hex_faces_pub(l, u);
                let mut vs: Vec<u32> = faces.iter().flat_map(|(_, f)| f.iter().copied()).collect();
                vs.sort_unstable();
                vs.dedup();
                let cc = vs.iter().fold([0.0; 3], |a, &p| [a[0] + pts[p as usize][0], a[1] + pts[p as usize][1], a[2] + pts[p as usize][2]]).map(|x| x / vs.len() as f64);
                faces.iter().all(|(_, f)| {
                    let fc = f.iter().fold([0.0; 3], |a, &p| [a[0] + pts[p as usize][0], a[1] + pts[p as usize][1], a[2] + pts[p as usize][2]]).map(|x| x / f.len() as f64);
                    let mut v = 0.0;
                    for t in 0..f.len() {
                        let (a, b) = (pts[f[t] as usize], pts[f[(t + 1) % f.len()] as usize]);
                        v += dot3(cross(sub(a, fc), sub(b, fc)), sub(fc, cc));
                    }
                    v > 0.0
                })
            };
            let mut dirs: Vec<V3> = Vec::new();
            for a in -1i32..=1 {
                for b in -1i32..=1 {
                    for c in -1i32..=1 {
                        if a != 0 || b != 0 || c != 0 {
                            let v = [a as f64, b as f64, c as f64];
                            let l = norm(v);
                            dirs.push(v.map(|x| x / l));
                        }
                    }
                }
            }
            let mut wn: Vec<usize> = folded.iter().flat_map(|&q| sh.quads[q].iter().map(|&i| node(i as usize, 0))).collect();
            wn.sort_unstable();
            wn.dedup();
            let orig_w: Vec<(usize, V3)> = wn.iter().map(|&p| (p, lm.mesh.points[p])).collect();
            let before = count(lm);
            let mut moved_max = 0.0f64;
            let mut moved = 0usize;
            for _sweep in 0..3 {
                let mut any = false;
                for &p in &wn {
                    // first-layer cells (and the second layer, whose bottom moves with collapsed fans) of every quad around this wall node
                    let mut qs: Vec<usize> = by_wall[&p].iter().flat_map(|&i| vq[i].iter().map(|&q| q as usize)).collect();
                    qs.sort_unstable();
                    qs.dedup();
                    let bad_n = |pts: &[V3]| qs.iter().map(|&q| (!cell_ok(pts, q, 1)) as usize + (!cell_ok(pts, q, 2)) as usize).sum::<usize>();
                    let mut cur = bad_n(&lm.mesh.points);
                    if cur == 0 {
                        continue;
                    }
                    let p0 = lm.mesh.points[p];
                    let hloc = qs.iter().map(|&q| (0..4).map(|t| norm(sub(lm.mesh.points[node(sh.quads[q][t] as usize, 0)], lm.mesh.points[node(sh.quads[q][(t + 1) % 4] as usize, 0)]))).fold(0.0, f64::max)).fold(0.0, f64::max);
                    for step in [0.5, 0.25, 0.12, 0.06] {
                        let base = lm.mesh.points[p];
                        let mut best: Option<(usize, V3)> = None;
                        for d in &dirs {
                            let tgt = [0, 1, 2].map(|k| base[k] + step * hloc * d[k]);
                            let cand = bvh.closest(tgt).1;
                            if norm(sub(cand, p0)) > 0.5 * hloc {
                                continue;
                            }
                            lm.mesh.points[p] = cand;
                            let b = bad_n(&lm.mesh.points);
                            if b < cur && best.is_none_or(|x| b < x.0) {
                                best = Some((b, cand));
                            }
                        }
                        lm.mesh.points[p] = base;
                        if let Some((b, cand)) = best {
                            lm.mesh.points[p] = cand;
                            cur = b;
                            any = true;
                        }
                        if cur == 0 {
                            break;
                        }
                    }
                    let dm = norm(sub(lm.mesh.points[p], p0));
                    if dm > 0.0 {
                        moved += 1;
                        moved_max = moved_max.max(dm);
                    }
                }
                if !any {
                    break;
                }
            }
            // keep only if OpenFOAM's count drops
            let c = count(lm);
            if c < before {
                st.wall_nodes_moved = moved;
                st.wall_move_max = moved_max;
                let qs: Vec<usize> = folded.clone();
                st.sites.push(FallbackSite { at: centre(&qs, &lm.mesh.points), action: "wall nodes moved", quads: qs.len(), wall_area: qs.iter().map(|&q| wall_area(q, &lm.mesh.points)).sum(), layers: (0, 0), first_h: moved_max, flipped: false });
                st.bad_after_nudge = c;
            } else {
                // undo: restore the wall nodes
                for &(p, x) in &orig_w {
                    lm.mesh.points[p] = x;
                }
            }
        }
    }
    // 1c. node relaxation (Freitag & Plassmann 2000 style local optimisation; Amenta, Bern & Eppstein 1999 for the per-node problem): the
    //     layer nodes of the columns around every quad that still holds an invalid cell (one ring wider; wall nodes stay on the surface,
    //     shell nodes are fixed) are moved one at a time. Cell score: the cosine between the face area vector and the cell-centre-to-face-
    //     centre vector, worst face (positive exactly when OpenFOAM's face-pyramid test passes, bounded and scale free), min with SU2's.
    //     Objective per node: minus the sum of squared shortfalls below 0.05 over its cells, plus a negative-volume term for fully inverted
    //     cells; no valid cell may become invalid. Pattern search per node, Gauss-Seidel sweeps; each group of points that shares no cell
    //     with another is kept only if the stack merges will leave it better (below). Fixes cells without merging them, so the layers
    //     stay. A/B: MANTLE_NO_NODE_RELAX
    // 1b'. spikes: an interior column node far off the line through its neighbours below and above (wing2 y+1 tip fan: level-2 nodes
    //     5e-3 sideways with layer steps of 1e-5, left by the build's untangle) inverts its cells, and neither the lateral-only relaxation
    //     nor a merge repairs it. Such a node goes back onto that line (at its axial fraction, clamped); per column, kept only if its cells
    //     have no more negative-volume and no more OpenFOAM-invalid cells. A/B: MANTLE_NO_SPIKE
    if std::env::var_os("MANTLE_NO_SPIKE").is_none() {
        let bq = bad_quads(lm);
        let mut cols: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
        for q in 0..nq {
            if !bq[q].is_empty() {
                for &i in &sh.quads[q] {
                    cols.insert(i as usize);
                }
            }
        }
        let mut fixed = 0usize;
        for &i in &cols {
            if !own_col[i] {
                continue;
            }
            let mut moves: Vec<(usize, V3, V3)> = Vec::new();
            for k in 1..n {
                let (a, p, b) = (lm.mesh.points[node(i, k - 1)], lm.mesh.points[node(i, k)], lm.mesh.points[node(i, k + 1)]);
                let e = sub(b, a);
                let l = norm(e);
                if l <= 0.0 {
                    continue;
                }
                let e = e.map(|x| x / l);
                let t = dot3(sub(p, a), e);
                let lat = norm(sub(sub(p, a), e.map(|x| x * t)));
                if lat > 2.0 * l {
                    let t = (t / l).clamp(0.1, 0.9);
                    let np = [0, 1, 2].map(|d| a[d] + t * l * e[d]);
                    moves.push((node(i, k), p, np));
                }
            }
            if moves.is_empty() {
                continue;
            }
            let mut cs: Vec<usize> = vq[i].iter().flat_map(|&q| (1..=n).map(move |k| cell(q as usize, k))).collect();
            cs.sort_unstable();
            cs.dedup();
            let key = |m: &crate::cutmesh::CutMesh| -> (usize, usize) { (cs.iter().filter(|&&c| m.cell_volume(c) <= 0.0).count(), cs.iter().filter(|&&c| m.foam_cell_score(c) <= 0.0).count()) };
            let was = key(&lm.mesh);
            for &(p, _, np) in &moves {
                lm.mesh.points[p] = np;
            }
            let now = key(&lm.mesh);
            if now <= was && now != was {
                fixed += moves.len();
            } else {
                for &(p, op, _) in &moves {
                    lm.mesh.points[p] = op;
                }
            }
        }
        if std::env::var_os("MANTLE_DBG_FALLBACK").is_some() {
            eprintln!("SPIKE nodes fixed {} bad {} -> {}", fixed, bq.iter().filter(|b| !b.is_empty()).count(), bad_quads(lm).iter().filter(|b| !b.is_empty()).count());
        }
    }
    // debug (MANTLE_DBG_COLS="x,y,z,r"): bad quads near a point before the node relaxation, with their columns' nodes at levels 0..3
    if let Some(v) = std::env::var("MANTLE_DBG_COLS").ok() {
        let a: Vec<f64> = v.split(',').filter_map(|t| t.parse().ok()).collect();
        if a.len() == 4 {
            let bq = bad_quads(lm);
            for q in 0..nq {
                let c = centre(&[q], &lm.mesh.points);
                if bq[q].is_empty() || norm(sub(c, [a[0], a[1], a[2]])) > a[3] {
                    continue;
                }
                eprintln!("DBGQ {} bad {:?} flipped {} cell2 {} vol2 {:.3e}", q, bq[q], flipped(q, &lm.mesh.points), cell(q, 2), lm.mesh.cell_volume(cell(q, 2)));
                for &i in &sh.quads[q] {
                    let i = i as usize;
                    let ids: Vec<usize> = (0..4.min(n + 1)).map(|k| node(i, k)).collect();
                    let xs: Vec<String> = ids.iter().map(|&p| { let x = lm.mesh.points[p]; format!("({:.5},{:.5},{:.5})", x[0], x[1], x[2]) }).collect();
                    eprintln!("   col {} ids {:?} {}", i, ids, xs.join(" "));
                }
            }
        }
    }
    if std::env::var_os("MANTLE_NO_NODE_RELAX").is_none() {
        let bq = bad_quads(lm);
        let badq: Vec<usize> = (0..nq).filter(|&q| !bq[q].is_empty()).collect();
        if !badq.is_empty() {
            let mut cols: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
            for &q in &badq {
                for &i in &sh.quads[q] {
                    cols.insert(i as usize);
                    for &b in &adj[i as usize] {
                        cols.insert(b as usize);
                    }
                }
            }
            let mut wall_cols: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
            for &q in &badq {
                for &i in &sh.quads[q] {
                    wall_cols.insert(i as usize);
                }
            }
            // free points: interior layer nodes of the region columns, wall nodes of the bad quads' columns
            let mut free: Vec<(usize, bool)> = Vec::new();
            let mut seen: std::collections::HashSet<usize> = std::collections::HashSet::new();
            // column axis per free interior / shell node: moves are restricted to the plane across it, so the node keeps its height along the
            // column and the first-cell height stays as built (unrestricted moves cost the cylinder y+1 21 % of its wall on target)
            let mut axis: std::collections::HashMap<usize, V3> = std::collections::HashMap::new();
            let col_axis = |i: usize, k: usize| -> Option<V3> {
                let (lo, hi) = (node(i, k.saturating_sub(1)), node(i, (k + 1).min(n)));
                if lo == crate::cutmesh::NONE as usize || hi == crate::cutmesh::NONE as usize || lo == hi {
                    return None;
                }
                let d = sub(lm.mesh.points[hi], lm.mesh.points[lo]);
                let l = norm(d);
                (l > 0.0).then(|| d.map(|x| x / l))
            };
            for &i in &cols {
                for k in 1..n {
                    let p = node(i, k);
                    if p != crate::cutmesh::NONE as usize && seen.insert(p) {
                        free.push((p, false));
                        if let Some(ax) = col_axis(i, k) {
                            axis.insert(p, ax);
                        }
                    }
                }
            }
            for &i in &wall_cols {
                // wall nodes move along the surface, but a move may change the first-cell height of no adjacent wall cell by more than a
                // factor 1.43 (unchecked slides sheared the first cells: cylinder y+1 lost 7 % of its wall on target; fixed wall nodes left
                // the junction tip invalid). MANTLE_NO_RELAX_WALL=1 keeps them fixed
                let p = node(i, 0);
                if std::env::var_os("MANTLE_NO_RELAX_WALL").is_none() && p != crate::cutmesh::NONE as usize && seen.insert(p) {
                    free.push((p, true));
                }
                // shell vertices of the bad quads too (fan columns converge on them at corners); scored against every cell they touch,
                // pillow / core cells included
                let p = node(i, n);
                if p != crate::cutmesh::NONE as usize && seen.insert(p) {
                    free.push((p, false));
                    if let Some(ax) = col_axis(i, n) {
                        axis.insert(p, ax);
                    }
                }
            }
            // first-cell height of a wall cell, as the wall metric measures it: twice the distance from the wall face plane to the cell centre
            let first_h = |m: &crate::cutmesh::CutMesh, c: usize| -> f64 {
                let cl = &m.cells[c];
                let mut vs: Vec<u32> = cl.faces.iter().flat_map(|&f| m.faces[f as usize].verts.iter().copied()).collect();
                vs.sort_unstable();
                vs.dedup();
                let cc = vs.iter().fold([0.0; 3], |a, &q| { let x = m.points[q as usize]; [a[0] + x[0], a[1] + x[1], a[2] + x[2]] }).map(|x| x / vs.len() as f64);
                for &fi in &cl.faces {
                    let fc_ = &m.faces[fi as usize];
                    if fc_.patch == crate::cutmesh::WALL {
                        let k = fc_.verts.len();
                        let fc = fc_.verts.iter().fold([0.0; 3], |a, &q| { let x = m.points[q as usize]; [a[0] + x[0], a[1] + x[1], a[2] + x[2]] }).map(|x| x / k as f64);
                        let mut nv = [0.0; 3];
                        for t in 0..k {
                            let (a, b) = (m.points[fc_.verts[t] as usize], m.points[fc_.verts[(t + 1) % k] as usize]);
                            let cr = cross(sub(a, fc), sub(b, fc));
                            nv = [nv[0] + cr[0], nv[1] + cr[1], nv[2] + cr[2]];
                        }
                        let l = norm(nv);
                        return if l > 0.0 { 2.0 * dot3(sub(cc, fc), nv).abs() / l } else { 0.0 };
                    }
                }
                f64::INFINITY
            };
            // wall direction and distance of the interior / shell free nodes (sideways moves keep the wall distance)
            let mut wall_dir: std::collections::HashMap<usize, V3> = std::collections::HashMap::new();
            let mut wall_dist: std::collections::HashMap<usize, f64> = std::collections::HashMap::new();
            for &(p, on_wall) in &free {
                if on_wall {
                    continue;
                }
                let x = lm.mesh.points[p];
                let (d, w, _) = bvh.closest(x);
                let v = sub(x, w);
                let l = norm(v);
                if l > 0.0 {
                    wall_dir.insert(p, v.map(|c| c / l));
                    wall_dist.insert(p, d);
                }
            }
            // incident layer cells of every free point, from the real mesh faces
            let mut inc: std::collections::HashMap<usize, Vec<u32>> = std::collections::HashMap::new();
            for c in 0..lm.mesh.cells.len() {
                for &fi in &lm.mesh.cells[c].faces {
                    for &v in &lm.mesh.faces[fi as usize].verts {
                        if seen.contains(&(v as usize)) {
                            let e = inc.entry(v as usize).or_default();
                            if e.last() != Some(&(c as u32)) && !e.contains(&(c as u32)) {
                                e.push(c as u32);
                            }
                        }
                    }
                }
            }
            // worst of OpenFOAM's score and the SU2 element score (a node move must not invert the elements SU2 gets: OpenFOAM-only scoring
            // gave 0 negative cells but 1,912 negative SU2 tets and an earlier divergence on the junction)
            let mut wall_cells: std::collections::HashMap<usize, Vec<(u32, f64)>> = std::collections::HashMap::new();
            for &(p, on_wall) in &free {
                if !on_wall {
                    continue;
                }
                if let Some(cs) = inc.get(&p) {
                    // only valid cells are protected: an invalid first cell may change height to become valid
                    let v: Vec<(u32, f64)> = cs.iter().filter_map(|&c| { let h = first_h(&lm.mesh, c as usize); (h.is_finite() && h > 0.0 && lm.mesh.foam_cell_score(c as usize) > 0.0).then_some((c, h)) }).collect();
                    wall_cells.insert(p, v);
                }
            }
            let cell_q = |m: &crate::cutmesh::CutMesh, c: usize| -> f64 { m.foam_cell_score(c).min(m.su2_cell_score(c)) };
            let mut dirs: Vec<V3> = Vec::new();
            for a in -1i32..=1 {
                for b in -1i32..=1 {
                    for c in -1i32..=1 {
                        if a != 0 || b != 0 || c != 0 {
                            let v = [a as f64, b as f64, c as f64];
                            let l = norm(v);
                            dirs.push(v.map(|x| x / l));
                        }
                    }
                }
            }
            let orig: Vec<(usize, V3)> = free.iter().map(|&(p, _)| (p, lm.mesh.points[p])).collect();
            // all cells: shell-node moves can affect pillow / core cells too
            let count_all = |lm: &LayerMesh| foam_invalid(&lm.mesh, 0).iter().filter(|&&b| b).count();
            let before = count_all(lm);
            let mut moved = 0usize;
            // objective: smooth sum of squared shortfalls below 0.05 over the incident cells, with no valid cell allowed to become invalid
            // (Knupp-style untangling). The max-min objective (A/B: MANTLE_RELAX_MAXMIN=1) cannot move a node whose worst cell is held by other
            // nodes (a column inverted at every level), so the stage made no move there: hard set H1-H4 (docs) kept 0 moves with it.
            let sum0 = std::env::var_os("MANTLE_RELAX_MAXMIN").is_none();
            let mut sum_mode = sum0;
            // max-min finish (MANTLE_RELAX_MM_SWEEPS, sweeps after the smooth ones): the smooth objective spreads the shortfall and can stall
            // with one cell of a repaired column still inverted (junction y+1 layer 3); max-min then pushes on that worst cell
            let mm_sweeps: usize = if sum0 { std::env::var("MANTLE_RELAX_MM_SWEEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(0) } else { 0 };
            let mut mm_from = usize::MAX;
            let vol_pen = std::env::var_os("MANTLE_RELAX_NO_VOLPEN").is_none();
            let max_sweeps: usize = std::env::var("MANTLE_RELAX_SWEEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(12);
            let mut sweeps_used = 0;
            // axial freedom (MANTLE_RELAX_AXIAL=1, plan v4 item 3): a node still touching an invalid cell after 4 sweeps may move in 3D (not
            // only across its column) with its wall distance within 50 %; the lateral-only search leaves single cells of a re-tangled
            // column inverted (junction y+1, layer 3 of a column that was inverted at every level)
            let axial = std::env::var_os("MANTLE_RELAX_AXIAL").is_some();
            // level-1 nodes set the first-cell height: they keep the lateral-only rule (axial moves there cost the cylinder y+1 2 % of its
            // wall on target)
            let lvl1: std::collections::HashSet<usize> = cols.iter().map(|&i| node(i, 1)).collect();
            for _sweep in 0..max_sweeps + mm_sweeps {
                sweeps_used += 1;
                let mut gain = false;
                for &(p, on_wall) in &free {
                    let Some(cs) = inc.get(&p) else { continue };
                    let score = |m: &crate::cutmesh::CutMesh| cs.iter().map(|&c| cell_q(m, c as usize)).fold(f64::INFINITY, f64::min);
                    // a candidate only matters if every incident cell beats `bar`: stop at the first that does not, and skip the SU2
                    // decomposition test when OpenFOAM's score already fails (most candidates fail on the first, worst, cell)
                    let mut order: Vec<u32> = cs.clone();
                    let above = |m: &crate::cutmesh::CutMesh, order: &[u32], bar: f64| -> Option<f64> {
                        let mut w = f64::INFINITY;
                        for &c in order {
                            let f = m.foam_cell_score(c as usize);
                            if f <= bar {
                                return None;
                            }
                            let s = f.min(m.su2_cell_score(c as usize));
                            if s <= bar {
                                return None;
                            }
                            w = w.min(s);
                        }
                        Some(w)
                    };
                    let mut cur = score(&lm.mesh);
                    if cur > 0.2 {
                        continue;
                    }
                    let valid0: Vec<bool> = cs.iter().map(|&c| cell_q(&lm.mesh, c as usize) > 0.0).collect();
                    // the score saturates at -1, so a fully inverted cell costs nothing to invert further and was sacrificed for its
                    // neighbours (junction y+1: layer 3 went from -1.7e-8 to -4.4e-8 and stayed negative); its negative volume, scaled by the
                    // mean incident cell volume, keeps a gradient (A/B: MANTLE_RELAX_NO_VOLPEN=1)
                    let vref = if vol_pen { cs.iter().map(|&c| lm.mesh.cell_volume(c as usize).abs()).sum::<f64>() / cs.len().max(1) as f64 } else { 0.0 };
                    let sobj = |m: &crate::cutmesh::CutMesh| -> Option<f64> {
                        let mut acc = 0.0;
                        for (j, &c) in cs.iter().enumerate() {
                            let q = cell_q(m, c as usize);
                            if valid0[j] && q <= 0.0 {
                                return None;
                            }
                            acc -= (0.05 - q.max(-1.0)).max(0.0).powi(2);
                            if vol_pen && q <= -0.99 && vref > 0.0 {
                                let v = m.cell_volume(c as usize);
                                if v < 0.0 {
                                    acc -= (v / vref).powi(2);
                                }
                            }
                        }
                        Some(acc)
                    };
                    if sum_mode {
                        cur = sobj(&lm.mesh).unwrap_or(f64::NEG_INFINITY);
                    }
                    order.sort_by(|&a, &b| cell_q(&lm.mesh, a as usize).total_cmp(&cell_q(&lm.mesh, b as usize)));
                    // local lengths: shortest and longest edge from p within its cells (near the wall the column edges are ~dy0, the
                    // lateral ones a surface cell: steps on both scales)
                    let x0 = lm.mesh.points[p];
                    let mut h = f64::INFINITY;
                    let mut hmax = 0.0f64;
                    for &c in cs {
                        for &fi in &lm.mesh.cells[c as usize].faces {
                            let vs = &lm.mesh.faces[fi as usize].verts;
                            for t in 0..vs.len() {
                                let (a, b) = (vs[t] as usize, vs[(t + 1) % vs.len()] as usize);
                                if a == p || b == p {
                                    let l = norm(sub(lm.mesh.points[a], lm.mesh.points[b]));
                                    if l > 0.0 {
                                        h = h.min(l);
                                        hmax = hmax.max(l);
                                    }
                                }
                            }
                        }
                    }
                    if !h.is_finite() {
                        continue;
                    }
                    let stuck = axial && _sweep >= 4 && !on_wall && !lvl1.contains(&p) && score(&lm.mesh) <= 0.0;
                    let steps: Vec<f64> = [0.5, 0.25, 0.12, 0.06].iter().map(|f| f * hmax).chain([0.6, 0.3, 0.15, 0.07].iter().map(|f| f * h)).collect();
                    for &stp in &steps {
                        let base = lm.mesh.points[p];
                        let mut best: Option<(f64, V3)> = None;
                        for d0 in &dirs {
                            // interior / shell nodes move parallel to the wall (perpendicular to the direction to their nearest wall point),
                            // and a candidate must keep the wall distance within 10 %: at y+ 1 a sideways move of a surface cell along a
                            // column that leans by a few degrees changes a 1e-6 first height by orders of magnitude
                            let wn = (!on_wall).then(|| wall_dir.get(&p).copied()).flatten();
                            let d = match if stuck { None } else { wn.or_else(|| axis.get(&p).copied()) }.as_ref() {
                                Some(ax) => {
                                    let t = dot3(*d0, *ax);
                                    let l = [d0[0] - t * ax[0], d0[1] - t * ax[1], d0[2] - t * ax[2]];
                                    let ln = norm(l);
                                    if ln < 0.3 {
                                        continue;
                                    }
                                    l.map(|x| x / ln)
                                }
                                None => *d0,
                            };
                            let mut cand = [0, 1, 2].map(|k| base[k] + stp * d[k]);
                            if on_wall {
                                cand = bvh.closest(cand).1;
                                lm.mesh.points[p] = cand;
                                let ok = wall_cells.get(&p).is_none_or(|v| v.iter().all(|&(c, h0)| {
                                    let h = first_h(&lm.mesh, c as usize);
                                    h > 0.7 * h0 && h < h0 / 0.7
                                }));
                                lm.mesh.points[p] = base;
                                if !ok {
                                    continue;
                                }
                            } else if let Some(&d0w) = wall_dist.get(&p) {
                                let dw = bvh.closest(cand).0;
                                if (dw - d0w).abs() > if stuck { 0.5 } else { 0.1 } * d0w {
                                    continue;
                                }
                            }
                            lm.mesh.points[p] = cand;
                            if sum_mode {
                                let bar = best.map_or(cur + 1e-12, |x: (f64, V3)| x.0);
                                if let Some(sc) = sobj(&lm.mesh).filter(|&v| v > bar) {
                                    best = Some((sc, cand));
                                }
                            } else {
                                let bar = best.map_or(cur + 1e-9, |x: (f64, V3)| x.0);
                                if let Some(sc) = above(&lm.mesh, &order, bar) {
                                    best = Some((sc, cand));
                                }
                            }
                        }
                        lm.mesh.points[p] = base;
                        if let Some((sc, cand)) = best {
                            lm.mesh.points[p] = cand;
                            cur = sc;
                            gain = true;
                            // worst cell first for the next candidates
                            order.sort_by(|&a, &b| cell_q(&lm.mesh, a as usize).total_cmp(&cell_q(&lm.mesh, b as usize)));
                        }
                    }
                    if norm(sub(lm.mesh.points[p], x0)) > 0.0 {
                        moved += 1;
                    }
                }
                let stop = !gain && (!axial || _sweep >= 4);
                if sum_mode && mm_sweeps > 0 && (stop || _sweep + 1 >= max_sweeps) {
                    sum_mode = false;
                    mm_from = _sweep + 1;
                    continue;
                }
                if stop || (mm_from == usize::MAX && _sweep + 1 >= max_sweeps) || (mm_from != usize::MAX && _sweep + 1 >= mm_from + mm_sweeps) {
                    break;
                }
            }
            // per-site acceptance (A/B: MANTLE_RELAX_GLOBAL=1 for all-or-nothing): the free points split into groups that share no cell; each group is kept only if
            // its cells have fewer OpenFOAM-invalid cells and no more SU2-invalid ones than before, else its points go back. Exact and
            // independent per group (a cell's points all belong to one group); one bad site no longer vetoes the others.
            let mut site_kept = 0usize;
            let mut site_reverted = 0usize;
            let vol_guard = std::env::var_os("MANTLE_RELAX_NO_VOLGUARD").is_none();
            if std::env::var_os("MANTLE_RELAX_GLOBAL").is_none() {
                let mut par: Vec<usize> = (0..free.len()).collect();
                fn find(par: &mut [usize], mut x: usize) -> usize {
                    while par[x] != x {
                        par[x] = par[par[x]];
                        x = par[x];
                    }
                    x
                }
                let mut cell_pts: std::collections::BTreeMap<u32, Vec<usize>> = std::collections::BTreeMap::new();
                for (j, &(p, _)) in free.iter().enumerate() {
                    if let Some(cs) = inc.get(&p) {
                        for &c in cs {
                            cell_pts.entry(c).or_default().push(j);
                        }
                    }
                }
                for js in cell_pts.values() {
                    for w in js.windows(2) {
                        let (a, b) = (find(&mut par, w[0]), find(&mut par, w[1]));
                        if a != b {
                            par[a.max(b)] = a.min(b);
                        }
                    }
                }
                let mut groups: std::collections::BTreeMap<usize, (Vec<usize>, Vec<u32>)> = std::collections::BTreeMap::new();
                for j in 0..free.len() {
                    let r = find(&mut par, j);
                    groups.entry(r).or_default().0.push(j);
                }
                for (c, js) in &cell_pts {
                    let r = find(&mut par, js[0]);
                    groups.get_mut(&r).unwrap().1.push(*c);
                }
                // merge-aware acceptance (A/B: MANTLE_RELAX_NO_MERGEAWARE=1): the stack merge after this stage fixes a bad quad whose bad
                // levels merge into one valid cell, so a group is judged by what the merges will leave: (negative-volume cells in quads no stack
                // merge fixes, such quads, OpenFOAM-invalid cells), compared lexicographically. Junction y+1: fewer invalid cells but a mergeable
                // stack turned into an unmergeable negative cell (0 -> 1 negative) under the plain count.
                let merge_aware = std::env::var_os("MANTLE_RELAX_NO_MERGEAWARE").is_none();
                let (fg_now, fg_was) = if merge_aware {
                    let relaxed: Vec<V3> = orig.iter().map(|&(p, _)| lm.mesh.points[p]).collect();
                    let a = lm.mesh.foam_geom().0;
                    for &(p, x) in &orig {
                        lm.mesh.points[p] = x;
                    }
                    let b = lm.mesh.foam_geom().0;
                    for (t, &(p, _)) in orig.iter().enumerate() {
                        lm.mesh.points[p] = relaxed[t];
                    }
                    (a, b)
                } else {
                    (Vec::new(), Vec::new())
                };
                let unres = |m: &crate::cutmesh::CutMesh, fg: &[(V3, V3)], cells: &[u32]| -> (usize, usize) {
                    let mut qs: Vec<usize> = cells.iter().filter_map(|&c| { let c = c as usize; (c >= first && c < first + nq * n && m.foam_cell_score(c) <= 0.0).then(|| (c - first) / n) }).collect();
                    qs.sort_unstable();
                    qs.dedup();
                    let (mut nneg, mut nu) = (0usize, 0usize);
                    for &q in &qs {
                        let badk: Vec<usize> = (1..=n).filter(|&k| m.foam_cell_score(cell(q, k)) <= 0.0).collect();
                        let (lo0, hi0) = (badk[0], *badk.last().unwrap());
                        let mut ok = false;
                        for grow in [0usize, 1, 3, 8, n] {
                            let (lo, hi) = (lo0.saturating_sub(grow).max(1), (hi0 + grow).min(n));
                            if lo == hi && grow == 0 {
                                continue;
                            }
                            let rc: Vec<u32> = (lo..=hi).map(|k| cell(q, k) as u32).collect();
                            if m.group_valid(&rc, fg) {
                                ok = true;
                                break;
                            }
                            if lo == 1 && hi == n {
                                break;
                            }
                        }
                        if !ok {
                            nu += 1;
                            nneg += badk.iter().filter(|&&k| m.cell_volume(cell(q, k)) <= 0.0).count();
                        }
                    }
                    (nneg, nu)
                };
                for (js, cells) in groups.values() {
                    // (OpenFOAM-invalid, SU2-invalid, non-positive volume): a face-pyramid error must not turn into a negative cell
                    let bad = |m: &crate::cutmesh::CutMesh| -> (usize, usize, usize) {
                        (cells.iter().filter(|&&c| m.foam_cell_score(c as usize) <= 0.0).count(), cells.iter().filter(|&&c| !m.su2_cell_ok(c as usize)).count(), if vol_guard { cells.iter().filter(|&&c| m.cell_volume(c as usize) <= 0.0).count() } else { 0 })
                    };
                    let now = bad(&lm.mesh);
                    let u_now = if merge_aware { unres(&lm.mesh, &fg_now, cells) } else { (0, 0) };
                    let cur: Vec<V3> = js.iter().map(|&j| lm.mesh.points[orig[j].0]).collect();
                    for &j in js {
                        lm.mesh.points[orig[j].0] = orig[j].1;
                    }
                    let was = bad(&lm.mesh);
                    let u_was = if merge_aware { unres(&lm.mesh, &fg_was, cells) } else { (0, 0) };
                    let better = if merge_aware { (u_now.0, u_now.1, now.0) < (u_was.0, u_was.1, was.0) && now.1 <= was.1 } else { now.0 < was.0 && now.1 <= was.1 && now.2 <= was.2 };
                    if better {
                        for (t, &j) in js.iter().enumerate() {
                            lm.mesh.points[orig[j].0] = cur[t];
                        }
                        site_kept += 1;
                    } else if cur.iter().zip(js).any(|(x, &j)| *x != orig[j].1) {
                        site_reverted += 1;
                    }
                }
            }
            if std::env::var_os("MANTLE_DBG_FALLBACK").is_some() {
                eprintln!("NODE_RELAX sweeps {} groups kept {} reverted {}", sweeps_used, site_kept, site_reverted);
            }
            let after = count_all(lm);
            let su2_bad = |m: &crate::cutmesh::CutMesh| { let mut cs: Vec<u32> = free.iter().filter_map(|(p, _)| inc.get(p)).flatten().copied().collect(); cs.sort_unstable(); cs.dedup(); cs.iter().filter(|&&c| !m.su2_cell_ok(c as usize)).count() };
            let su2_after = su2_bad(&lm.mesh);
            let su2_before = {
                let mut m2 = lm.mesh.points.clone();
                std::mem::swap(&mut lm.mesh.points, &mut m2);
                for &(p, x) in &orig {
                    lm.mesh.points[p] = x;
                }
                let b = su2_bad(&lm.mesh);
                std::mem::swap(&mut lm.mesh.points, &mut m2);
                b
            };
            if std::env::var_os("MANTLE_DBG_FALLBACK").is_some() {
                eprintln!("NODE_RELAX su2-invalid cells {} -> {}", su2_before, su2_after);
            }
            if std::env::var_os("MANTLE_DBG_FALLBACK").is_some() {
                let worst = |m: &crate::cutmesh::CutMesh| free.iter().filter_map(|(p, _)| inc.get(p)).flatten().map(|&c| cell_q(m, c as usize)).fold(f64::INFINITY, f64::min);
                let now = worst(&lm.mesh);
                let mut m2 = lm.mesh.points.clone();
                std::mem::swap(&mut lm.mesh.points, &mut m2);
                for &(p, x) in &orig {
                    lm.mesh.points[p] = x;
                }
                let was = worst(&lm.mesh);
                std::mem::swap(&mut lm.mesh.points, &mut m2);
                let nneg = |m: &crate::cutmesh::CutMesh| { let mut cs: Vec<u32> = free.iter().filter_map(|(p, _)| inc.get(p)).flatten().copied().collect(); cs.sort_unstable(); cs.dedup(); cs.iter().filter(|&&c| cell_q(m, c as usize) <= 0.0).count() };
                eprintln!("NODE_RELAX free {} moved {} worst {:.3} -> {:.3} neg-score cells now {} foam count {} -> {}", free.len(), moved, was, now, nneg(&lm.mesh), before, after);
            }
            if after < before && su2_after <= su2_before {
                st.relaxed_nodes = moved;
                st.bad_after_relax = count(lm);
                st.sites.push(FallbackSite { at: centre(&badq, &lm.mesh.points), action: "nodes relaxed", quads: badq.len(), wall_area: badq.iter().map(|&q| wall_area(q, &lm.mesh.points)).sum(), layers: (0, 0), first_h: level_h(&badq, 1, &lm.mesh.points), flipped: false });
            } else {
                for &(p, x) in &orig {
                    lm.mesh.points[p] = x;
                }
                st.bad_after_relax = count(lm);
            }
        }
    }
    // 2. stack merges, 3. region merges (checked on the unmerged mesh, applied together)
    let bq = bad_quads(lm);
    let (fg, _) = lm.mesh.foam_geom();
    let range_cells = |q: usize, lo: usize, hi: usize| -> Vec<u32> { (lo..=hi).map(|k| cell(q, k) as u32).collect() };
    let bad_list: Vec<usize> = (0..nq).filter(|&q| !bq[q].is_empty()).collect();
    // partial stack merges (A/B: MANTLE_NO_PARTIAL_STACK=1): when no union over the whole bad range is valid (e.g. it holds the wall cell
    // of a folded wall face, which no merge fixes), the bad levels are merged in short pieces, each a valid union; what no piece covers is
    // left for the region merges (junction y+1: a repaired column kept one negative cell at layer 3 because its bad range began at layer 1)
    let partial_on = std::env::var_os("MANTLE_NO_PARTIAL_STACK").is_none();
    let partial_try = |q: usize| -> Vec<(usize, usize)> {
        let mut out: Vec<(usize, usize)> = Vec::new();
        if !partial_on {
            return out;
        }
        let mut covered = 0usize;
        for &k in &bq[q] {
            let k = k as usize;
            if k <= covered {
                continue;
            }
            for (a, b) in [(0usize, 1usize), (1, 0), (1, 1), (0, 2), (2, 0), (1, 2), (2, 1), (2, 2)] {
                if k < a + 1 || k - a <= covered || k + b > n {
                    continue;
                }
                let (lo, hi) = (k - a, k + b);
                if lm.mesh.group_valid(&range_cells(q, lo, hi), &fg) {
                    out.push((lo, hi));
                    covered = hi;
                    break;
                }
            }
        }
        out
    };
    let stack_try: Vec<Option<(usize, usize)>> = crate::tree::par_map(&bad_list, |&q| {
        let lo0 = *bq[q].iter().min().unwrap() as usize;
        let hi0 = *bq[q].iter().max().unwrap() as usize;
        for grow in [0usize, 1, 3, 8, n] {
            let (lo, hi) = (lo0.saturating_sub(grow).max(1), (hi0 + grow).min(n));
            if lo == hi && grow == 0 {
                continue; // a single cell is the invalid cell itself
            }
            if lm.mesh.group_valid(&range_cells(q, lo, hi), &fg) {
                return Some((lo, hi));
            }
            if lo == 1 && hi == n {
                break;
            }
        }
        None
    });
    let mut groups: Vec<Vec<u32>> = Vec::new();
    let mut group_q: Vec<Vec<usize>> = vec![Vec::new(); nq];
    let mut is_partial: Vec<bool> = Vec::new();
    let mut left: Vec<usize> = Vec::new();
    for (j, &q) in bad_list.iter().enumerate() {
        match stack_try[j] {
            Some((lo, hi)) => {
                group_q[q].push(groups.len());
                groups.push(range_cells(q, lo, hi));
                is_partial.push(false);
                st.stack_merges += 1;
                st.sites.push(FallbackSite { at: centre(&[q], &lm.mesh.points), action: "stack merged", quads: 1, wall_area: wall_area(q, &lm.mesh.points), layers: (lo as u8, hi as u8), first_h: level_h(&[q], if lo == 1 { hi } else { 1 }, &lm.mesh.points), flipped: false });
            }
            None => {
                for (lo, hi) in partial_try(q) {
                    group_q[q].push(groups.len());
                    groups.push(range_cells(q, lo, hi));
                    is_partial.push(true);
                    st.stack_merges += 1;
                    st.sites.push(FallbackSite { at: centre(&[q], &lm.mesh.points), action: "stack merged", quads: 1, wall_area: wall_area(q, &lm.mesh.points), layers: (lo as u8, hi as u8), first_h: level_h(&[q], 1, &lm.mesh.points), flipped: false });
                }
                left.push(q);
            }
        }
    }
    // user regions (`--no-layers-at`): handled before the merges by `even_layers` (hex cells kept); nothing to merge here
    // connected components of the remaining quads (shell-edge adjacency through shared vertices)
    let mut comp = vec![usize::MAX; nq];
    let mut comps: Vec<Vec<usize>> = Vec::new();
    let is_left: std::collections::HashSet<usize> = left.iter().copied().collect();
    for &q in &left {
        if comp[q] != usize::MAX {
            continue;
        }
        let id = comps.len();
        let mut stack = vec![q];
        let mut members = Vec::new();
        comp[q] = id;
        while let Some(a) = stack.pop() {
            members.push(a);
            for &i in &sh.quads[a] {
                for &b in &vq[i as usize] {
                    let b = b as usize;
                    if is_left.contains(&b) && comp[b] == usize::MAX {
                        comp[b] = id;
                        stack.push(b);
                    }
                }
            }
        }
        comps.push(members);
    }
    let mut dropped: Vec<bool> = vec![false; groups.len()];
    let mut taken: Vec<bool> = vec![false; nq];
    // cells taken by grown unions (step 4), so later unions stay disjoint
    let mut used_cells: std::collections::HashSet<u32> = std::collections::HashSet::new();
    for members in &comps {
        let mut qs: Vec<usize> = members.clone();
        let mut ok = None;
        let mut grown = false;
        for ring in 0..3 {
            if ring > 0 {
                let cur = qs.clone();
                for &a in &cur {
                    for &i in &sh.quads[a] {
                        for &b in &vq[i as usize] {
                            if !qs.contains(&(b as usize)) {
                                qs.push(b as usize);
                            }
                        }
                    }
                }
            }
            if qs.len() > 60 || qs.iter().any(|&a| taken[a]) {
                break;
            }
            let un: Vec<u32> = qs.iter().flat_map(|&a| range_cells(a, 1, n)).collect();
            if lm.mesh.group_valid(&un, &fg) {
                ok = Some(un);
                break;
            }
        }
        // 4. still no valid union: grow it through face neighbours of any kind (pillow / core cells too) for up to 4 rounds, unless a wall
        //    face is folded (a boundary face pointing into the cell can never pass)
        if ok.is_none() && !members.iter().any(|&a| flipped(a, &lm.mesh.points)) {
            let mut base: Vec<usize> = members.clone();
            for &a in members {
                for &i in &sh.quads[a] {
                    for &b in &vq[i as usize] {
                        if !base.contains(&(b as usize)) {
                            base.push(b as usize);
                        }
                    }
                }
            }
            if !base.iter().any(|&a| taken[a]) {
                let mut un: std::collections::BTreeSet<u32> = base.iter().flat_map(|&a| range_cells(a, 1, n)).collect();
                let grow_any = std::env::var_os("MANTLE_GROW_ANY").is_some();
                // columns within three shell-edge rings of `base` may give up their layers to the union (reported as part of the site)
                let mut near: std::collections::HashSet<usize> = base.iter().copied().collect();
                for _ in 0..3 {
                    let cur: Vec<usize> = near.iter().copied().collect();
                    for a in cur {
                        for &i in &sh.quads[a] {
                            near.extend(vq[i as usize].iter().map(|&b| b as usize));
                        }
                    }
                }
                let in_group: std::collections::HashSet<u32> = groups.iter().zip(&dropped).filter(|(_, d)| !**d).flat_map(|(g, _)| g.iter().copied()).collect();
                for _round in 0..4 {
                    let cur: Vec<u32> = un.iter().copied().collect();
                    let mut grew = false;
                    for &c in &cur {
                        for &f in &lm.mesh.cells[c as usize].faces {
                            let fc = &lm.mesh.faces[f as usize];
                            for o in [fc.owner, fc.neigh] {
                                // only pillow / core cells and the stacks of `base`: taking the layer cells of other columns removes their
                                // layers without them being reported (cylinder y+1: 2,700 extra cells, 4 % of the wall). A/B: MANTLE_GROW_ANY
                                let other_layer = (o as usize) >= first && o != crate::cutmesh::NONE && !near.contains(&((o as usize - first) / n));
                                if other_layer && !grow_any {
                                    continue;
                                }
                                if o != crate::cutmesh::NONE && !un.contains(&o) && !in_group.contains(&o) && !used_cells.contains(&o) {
                                    un.insert(o);
                                    grew = true;
                                }
                            }
                        }
                    }
                    if !grew || un.len() > if grow_any { 4000 } else { 2000 } {
                        break;
                    }
                    let v: Vec<u32> = un.iter().copied().collect();
                    if lm.mesh.group_valid(&v, &fg) {
                        ok = Some(v);
                        break;
                    }
                }
                if let Some(v) = &ok {
                    used_cells.extend(v.iter().copied());
                    // every column with a layer cell in the union lost (part of) its layers: report them all
                    let mut cols: Vec<usize> = v.iter().filter(|&&c| (c as usize) >= first).map(|&c| (c as usize - first) / n).collect();
                    cols.sort_unstable();
                    cols.dedup();
                    qs = cols;
                    grown = true;
                }
            }
        }
        match ok {
            Some(un) => {
                for &a in &qs {
                    taken[a] = true;
                    // a ring union holds whole stacks and replaces their stack merges; a grown union left those cells out
                    // (partial pieces of a quad are dropped for grown unions too: the union may hold their cells)
                    for &g in &group_q[a] {
                        if !grown || is_partial[g] {
                            dropped[g] = true;
                        }
                    }
                }
                groups.push(un);
                dropped.push(false);
                is_partial.push(false);
                st.region_merges += 1;
                let area: f64 = qs.iter().map(|&a| wall_area(a, &lm.mesh.points)).sum();
                st.grown_merges += grown as usize;
                st.sites.push(FallbackSite { at: centre(&qs, &lm.mesh.points), action: "region merged", quads: qs.len(), wall_area: area, layers: (1, n as u8), first_h: level_h(&qs, n, &lm.mesh.points), flipped: false });
            }
            None => {
                if std::env::var_os("MANTLE_DBG_FALLBACK").is_some() {
                    for &a in members {
                        let pw: Vec<V3> = sh.quads[a].iter().map(|&i| lm.mesh.points[node(i as usize, 0)]).collect();
                        let ps: Vec<V3> = sh.quads[a].iter().map(|&i| lm.mesh.points[node(i as usize, n)]).collect();
                        let nw = cross(sub(pw[2], pw[0]), sub(pw[3], pw[1]));
                        let ns = cross(sub(ps[2], ps[0]), sub(ps[3], ps[1]));
                        let distinct = { let mut w: Vec<usize> = sh.quads[a].iter().map(|&i| node(i as usize, 0)).collect(); w.sort_unstable(); w.dedup(); w.len() };
                        let stack_ok = lm.mesh.group_valid(&range_cells(a, 1, n), &fg);
                        eprintln!("FALLBACK unresolved quad {a}: bad layers {:?} wall nodes {distinct} |nw|/|ns| {:.3e} cos(nw,ns) {:.3} stack_valid {stack_ok}", bq[a], norm(nw) / norm(ns).max(1e-300), dot3(nw, ns) / (norm(nw) * norm(ns)).max(1e-300));
                    }
                }
                let area: f64 = members.iter().map(|&a| wall_area(a, &lm.mesh.points)).sum();
                st.sites.push(FallbackSite { at: centre(members, &lm.mesh.points), action: "unresolved", quads: members.len(), wall_area: area, layers: (0, 0), first_h: level_h(members, 1, &lm.mesh.points), flipped: members.iter().any(|&a| flipped(a, &lm.mesh.points)) });
            }
        }
    }
    let groups: Vec<Vec<u32>> = groups.into_iter().zip(dropped).filter(|(_, d)| !d).map(|(g, _)| g).collect();
    st.merged_cells = groups.iter().map(|g| g.len()).sum();
    if !groups.is_empty() {
        let nc_old = lm.mesh.cells.len();
        let newid = lm.mesh.merge_groups(&groups);
        let nb = remap_after_merge(lm, &newid, first, nc_old);
        st.bad_after = foam_invalid(&lm.mesh, nb).iter().filter(|&&b| b).count();
        // points inside merged regions are no longer on any face: drop them (SU2 fails on unreferenced points); column nodes that went with
        // them become NONE in the node table
        let pm = lm.mesh.compact_points_map();
        if pm.len() != lm.mesh.points.len() {
            for x in lm.nodes.iter_mut() {
                *x = pm[*x as usize];
            }
            st.dropped_points = pm.iter().filter(|&&x| x == crate::cutmesh::NONE).count();
        }
        let mut ids: Vec<u32> = changed_cells.iter().map(|&c| newid[c]).chain(groups.iter().map(|g| newid[g[0] as usize])).collect();
        ids.sort_unstable();
        ids.dedup();
        st.cells = ids;
    } else {
        st.bad_after = count(lm);
        st.cells = changed_cells.iter().map(|&c| c as u32).collect();
    }
    st.seconds = t0.elapsed().as_secs_f64();
    st
}
