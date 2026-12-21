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
