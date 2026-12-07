//! Edge-aligned shell, stage E3 of `docs/EDGE_SHELL_DESIGN_v1.md`: the band grids of `edgeband` applied to the hex core.
//!
//! * **Band mesh.** The band keeps its boundary loop exactly (so nothing outside the band changes and no hanging node appears there). Grid
//!   nodes of the band grid that lie inside the band and at least `keep * h` from its boundary are kept; grid edges between kept nodes stay,
//!   and a grid edge that leaves the kept set is replaced by an edge from its kept node to the nearer end of the boundary edge it crosses
//!   (snapped edge; crossing or overlong snapped edges are dropped). Dangling edges, bridges and islands are removed and the faces of the
//!   resulting planar graph are the new shell faces (structured quads in the cone, polygons along the band boundary). Faces smaller than
//!   `small * h^2` are merged into a neighbour.
//! * **Arrangement.** In the chart, the old band quads (the pillow tops) and the new faces are overlaid as one planar graph: old and new
//!   edges are split at their crossings and where a vertex of one lies on an edge of the other. Its faces (pieces) are assigned to one old
//!   quad and one new face each, with area balance checks.
//! * **Geometry.** New shell vertices are mapped with `Frame::to_3d` and projected onto the real shell (`ShellField`); crossings are placed
//!   on the new edges, and old band vertices that are no longer shell vertices are moved onto the new face they lie in (mean value
//!   coordinates), so every new shell face is tiled exactly by its pieces.
//! * **Core mesh.** The shell face of a pillow cell in the band is replaced by its pieces; the pillow side faces get the split points of
//!   their shell edge. The shell gets polygon faces (`ShellQuads::polys`, with the pieces in `poly_faces` and the points hanging on their
//!   edges in `hang`); old interior band vertices leave the shell (they stay as pillow points).
//!
//! Every band is planned completely before the mesh is touched; a band that fails a check is skipped and reported.

use crate::bvh::Bvh;
use crate::cutmesh::{Cell, CutMesh, Face, INTERNAL, NONE};
use crate::dexel::Tri;
use crate::edgeband::{self, Band, Frame, GridOptions};
use crate::features::{FeatureOptions, Features};
use crate::fwn::Fwn;
use crate::hexcore::{HexCore, ShellQuads};
use crate::overlay::{self, P2};
use crate::shell::ShellField;
use std::collections::{HashMap, HashSet};
use std::time::Instant;

type V3 = [f64; 3];

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn mul(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn dot3(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn norm(a: V3) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}
fn unit(a: V3) -> V3 {
    let l = norm(a);
    if l > 1e-300 { mul(a, 1.0 / l) } else { [0.0, 0.0, 1.0] }
}
fn lerp(a: V3, b: V3, t: f64) -> V3 {
    add(mul(a, 1.0 - t), mul(b, t))
}
fn d2(a: P2, b: P2) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}
fn ek(a: u32, b: u32) -> (u32, u32) {
    (a.min(b), a.max(b))
}

/// Distance of `p` from segment a-b and the parameter of its projection.
fn dist_seg(p: P2, a: P2, b: P2) -> (f64, f64) {
    let r = [b[0] - a[0], b[1] - a[1]];
    let l2 = r[0] * r[0] + r[1] * r[1];
    let t = if l2 > 1e-300 { (((p[0] - a[0]) * r[0] + (p[1] - a[1]) * r[1]) / l2).clamp(0.0, 1.0) } else { 0.0 };
    (d2(p, [a[0] + t * r[0], a[1] + t * r[1]]), t)
}

/// Crossing of segments p0-p1 and q0-q1 with both parameters strictly inside (eps, 1 - eps).
fn cross(p0: P2, p1: P2, q0: P2, q1: P2, eps: f64) -> Option<(f64, f64)> {
    let r = [p1[0] - p0[0], p1[1] - p0[1]];
    let s = [q1[0] - q0[0], q1[1] - q0[1]];
    let den = r[0] * s[1] - r[1] * s[0];
    if den.abs() < 1e-300 {
        return None;
    }
    let w = [q0[0] - p0[0], q0[1] - p0[1]];
    let a = (w[0] * s[1] - w[1] * s[0]) / den;
    let b = (w[0] * r[1] - w[1] * r[0]) / den;
    (a > eps && a < 1.0 - eps && b > eps && b < 1.0 - eps).then_some((a, b))
}

fn inside(p: P2, poly: &[P2]) -> bool {
    let mut c = false;
    let n = poly.len();
    for i in 0..n {
        let (a, b) = (poly[i], poly[(i + 1) % n]);
        if (a[1] > p[1]) != (b[1] > p[1]) {
            let x = a[0] + (p[1] - a[1]) / (b[1] - a[1]) * (b[0] - a[0]);
            if p[0] < x {
                c = !c;
            }
        }
    }
    c
}

/// Mean value coordinates of `x` strictly inside polygon `p`.
fn mvc(x: P2, p: &[P2]) -> Vec<f64> {
    let n = p.len();
    let r: Vec<P2> = p.iter().map(|q| [q[0] - x[0], q[1] - x[1]]).collect();
    let l: Vec<f64> = r.iter().map(|v| (v[0] * v[0] + v[1] * v[1]).sqrt()).collect();
    if let Some(k) = l.iter().position(|&d| d < 1e-300) {
        return (0..n).map(|i| if i == k { 1.0 } else { 0.0 }).collect();
    }
    let tanh: Vec<f64> = (0..n)
        .map(|i| {
            let (a, b) = (r[i], r[(i + 1) % n]);
            let cr = a[0] * b[1] - a[1] * b[0];
            let dt = a[0] * b[0] + a[1] * b[1];
            let ang = cr.atan2(dt);
            (ang / 2.0).tan()
        })
        .collect();
    let mut w: Vec<f64> = (0..n).map(|i| (tanh[(i + n - 1) % n] + tanh[i]) / l[i]).collect();
    let s: f64 = w.iter().sum();
    for x in w.iter_mut() {
        *x /= s;
    }
    w
}

/// Uniform bucket grid over segment / polygon bounding boxes in the chart.
struct Grid {
    cs: f64,
    cells: HashMap<(i64, i64), Vec<usize>>,
}
impl Grid {
    fn new(cs: f64) -> Grid {
        Grid { cs: cs.max(1e-300), cells: HashMap::new() }
    }
    fn range(&self, lo: P2, hi: P2) -> (i64, i64, i64, i64) {
        ((lo[0] / self.cs).floor() as i64, (lo[1] / self.cs).floor() as i64, (hi[0] / self.cs).floor() as i64, (hi[1] / self.cs).floor() as i64)
    }
    fn insert(&mut self, id: usize, pts: &[P2]) {
        let (lo, hi) = bbox(pts, 0.0);
        let (x0, y0, x1, y1) = self.range(lo, hi);
        for x in x0..=x1 {
            for y in y0..=y1 {
                self.cells.entry((x, y)).or_default().push(id);
            }
        }
    }
    fn query(&self, pts: &[P2], pad: f64) -> Vec<usize> {
        let (lo, hi) = bbox(pts, pad);
        let (x0, y0, x1, y1) = self.range(lo, hi);
        let mut out: Vec<usize> = Vec::new();
        for x in x0..=x1 {
            for y in y0..=y1 {
                if let Some(v) = self.cells.get(&(x, y)) {
                    out.extend_from_slice(v);
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }
}
fn bbox(p: &[P2], pad: f64) -> (P2, P2) {
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for q in p {
        for k in 0..2 {
            lo[k] = lo[k].min(q[k]);
            hi[k] = hi[k].max(q[k]);
        }
    }
    ([lo[0] - pad, lo[1] - pad], [hi[0] + pad, hi[1] + pad])
}

/// Faces of a planar straight-line graph: the left face of every half-edge, as vertex loops (bounded faces counter-clockwise, positive
/// area; the outer face of every component negative). `edges` must be unique.
fn trace(pts: &[P2], edges: &[(u32, u32)]) -> Vec<Vec<u32>> {
    let n = pts.len();
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n];
    for &(a, b) in edges {
        adj[a as usize].push(b);
        adj[b as usize].push(a);
    }
    for (v, nb) in adj.iter_mut().enumerate() {
        let pv = pts[v];
        let ang = |w: u32| (pts[w as usize][1] - pv[1]).atan2(pts[w as usize][0] - pv[0]);
        nb.sort_by(|&a, &b| ang(a).total_cmp(&ang(b)).then(a.cmp(&b)));
    }
    let mut seen: HashSet<(u32, u32)> = HashSet::new();
    let mut out = Vec::new();
    for v in 0..n {
        for k in 0..adj[v].len() {
            let s = (v as u32, adj[v][k]);
            if seen.contains(&s) {
                continue;
            }
            let mut lp = Vec::new();
            let (mut a, mut b) = s;
            loop {
                seen.insert((a, b));
                lp.push(a);
                let nb = &adj[b as usize];
                let i = nb.iter().position(|&x| x == a).unwrap();
                let c = nb[(i + nb.len() - 1) % nb.len()];
                a = b;
                b = c;
                if (a, b) == s || lp.len() > 2 * edges.len() + 4 {
                    break;
                }
            }
            out.push(lp);
        }
    }
    out
}

fn loop_area(pts: &[P2], lp: &[u32]) -> f64 {
    let p: Vec<P2> = lp.iter().map(|&i| pts[i as usize]).collect();
    overlay::area(&p)
}

#[derive(Clone, Debug)]
pub struct E3Options {
    pub grid: GridOptions,
    /// grid nodes closer than `keep * h` to the band boundary are dropped
    pub keep: f64,
    /// new faces below `small * h^2` are merged into a neighbour
    pub small: f64,
}
impl Default for E3Options {
    fn default() -> E3Options {
        E3Options { grid: GridOptions::default(), keep: 0.35, small: 0.25 }
    }
}

#[derive(Clone, Debug, Default)]
pub struct E3Stats {
    pub bands: usize,
    pub skipped: Vec<(usize, String)>,
    pub faces: usize,
    pub faces_quad: usize,
    pub faces_poly: usize,
    pub max_verts: usize,
    pub face_area_min: f64,
    pub snapped: usize,
    pub merged: usize,
    pub new_verts: usize,
    pub identified: usize,
    pub merged_verts: usize,
    pub crossings: usize,
    pub pieces: usize,
    pub piece_area_min: f64,
    pub pieces_tiny: usize,
    pub area_err_max: f64,
    pub moved_verts: usize,
    pub pillow_polys: usize,
    /// shell vertices inside a fan cone with an explicit station wall node (`ShellQuads::foot`)
    pub station_cols: usize,
    /// band boundary vertices inside a cone (band ends) snapped to a station; largest arc offset (in h); offsets above 0.25 h
    pub end_cols: usize,
    pub end_off_max: f64,
    pub end_off_gt25: usize,
    pub split_sides: usize,
    pub shell_removed: usize,
    /// bands whose pillow cells were rebuilt under the new faces (one pillow cell per new face); open side faces after the rebuild
    pub rebuilt: usize,
    pub rebuild_open: usize,
    /// groups of pieces whose joint pillow cell failed the face-pyramid test (split into one pillow cell per piece)
    pub rebuild_split: usize,
    /// old pillow cells kept whole (piece imprint on their top) because one of their pieces failed as a cell of its own
    pub rebuild_fallback: usize,
    /// band faces split because they spanned more than 1.5 fan sectors (band ends)
    pub fan_splits: usize,
    pub seconds: f64,
}
impl E3Stats {
    pub fn json(&self) -> String {
        let sk: Vec<String> = self.skipped.iter().map(|(c, w)| format!("[{c}, \"{w}\"]")).collect();
        format!(
            "{{\"bands\": {}, \"skipped\": [{}], \"faces\": {}, \"faces_quad\": {}, \"faces_poly\": {}, \"max_verts\": {}, \"face_area_min_h2\": {:.4}, \"snapped\": {}, \"merged\": {}, \"new_verts\": {}, \"identified\": {}, \"merged_verts\": {}, \"crossings\": {}, \"pieces\": {}, \"piece_area_min_h2\": {:.2e}, \"pieces_lt_0p01h2\": {}, \"area_err_max\": {:e}, \"moved_verts\": {}, \"pillow_polys\": {}, \"station_cols\": {}, \"end_cols\": {}, \"end_off_max_h\": {:.3}, \"end_off_gt25\": {}, \"split_sides\": {}, \"shell_removed\": {}, \"rebuilt\": {}, \"rebuild_open\": {}, \"rebuild_split\": {}, \"rebuild_fallback\": {}, \"fan_splits\": {}, \"seconds\": {:.3}}}",
            self.bands, sk.join(", "), self.faces, self.faces_quad, self.faces_poly, self.max_verts, self.face_area_min, self.snapped, self.merged, self.new_verts, self.identified, self.merged_verts, self.crossings, self.pieces, self.piece_area_min, self.pieces_tiny, self.area_err_max, self.moved_verts, self.pillow_polys, self.station_cols, self.end_cols, self.end_off_max, self.end_off_gt25, self.split_sides, self.shell_removed, self.rebuilt, self.rebuild_open, self.rebuild_split, self.rebuild_fallback, self.fan_splits, self.seconds
        )
    }
}

/// New mesh of one band in the chart: vertices 0..nb are the boundary loop.
struct NewMesh {
    pts: Vec<P2>,
    /// old shell vertex of a new vertex (boundary, or a grid node identified with an old interior vertex)
    old: Vec<Option<u32>>,
    faces: Vec<Vec<u32>>,
    snapped: usize,
    merged: usize,
}

fn band_mesh(b: &Band, opt: &E3Options) -> Result<NewMesh, String> {
    let h = b.h;
    let nb = b.boundary.len();
    let poly: Vec<P2> = b.boundary.iter().map(|v| b.uv[v]).collect();
    let mut pts: Vec<P2> = poly.clone();
    let mut old: Vec<Option<u32>> = b.boundary.iter().map(|&v| Some(v)).collect();
    let mut bg = Grid::new(h);
    for e in 0..nb {
        bg.insert(e, &[poly[e], poly[(e + 1) % nb]]);
    }
    let bdist = |p: P2, r: f64| -> (f64, usize) {
        let mut best = (f64::INFINITY, usize::MAX);
        for e in bg.query(&[p], r) {
            let dd = dist_seg(p, poly[e], poly[(e + 1) % nb]).0;
            if dd < best.0 {
                best = (dd, e);
            }
        }
        best
    };
    let bset: HashSet<u32> = b.boundary.iter().copied().collect();
    let mut inner: Vec<(u32, P2)> = b.uv.iter().filter(|(v, _)| !bset.contains(v)).map(|(&v, &p)| (v, p)).collect();
    inner.sort_by_key(|x| x.0);
    let mut og = Grid::new(h);
    for (k, x) in inner.iter().enumerate() {
        og.insert(k, &[x.1]);
    }
    let tid = 1e-3 * h;
    let (ni, nr) = (b.nodes.len(), b.nodes[0].len());
    let mut gid: Vec<Vec<Option<u32>>> = vec![vec![None; nr]; ni];
    let mut used_old: HashSet<u32> = HashSet::new();
    for i in 0..ni {
        for j in 0..nr {
            let p = b.nodes[i][j];
            if !inside(p, &poly) || bdist(p, opt.keep * h).0 < opt.keep * h {
                continue;
            }
            let id = og.query(&[p], tid).into_iter().find(|&k| d2(inner[k].1, p) < tid && !used_old.contains(&inner[k].0));
            match id {
                Some(k) => {
                    used_old.insert(inner[k].0);
                    pts.push(inner[k].1);
                    old.push(Some(inner[k].0));
                }
                None => {
                    pts.push(p);
                    old.push(None);
                }
            }
            gid[i][j] = Some(pts.len() as u32 - 1);
        }
    }
    let crosses_boundary = |a: P2, c: P2, skip: Option<u32>| -> bool {
        bg.query(&[a, c], 0.0).into_iter().any(|e| {
            let (e0, e1) = (e as u32, ((e + 1) % nb) as u32);
            if skip == Some(e0) || skip == Some(e1) {
                return false;
            }
            cross(a, c, poly[e], poly[(e + 1) % nb], 0.0).is_some()
        })
    };
    let mut edges: HashSet<(u32, u32)> = HashSet::new();
    for e in 0..nb {
        edges.insert(ek(e as u32, ((e + 1) % nb) as u32));
    }
    let mut ng = Grid::new(h);
    let mut nl: Vec<(u32, u32)> = Vec::new();
    for i in 0..ni {
        for j in 0..nr {
            let Some(q) = gid[i][j] else { continue };
            for (ii, jj) in [(i + 1, j), (i, j + 1)] {
                if ii >= ni || jj >= nr {
                    continue;
                }
                if let Some(r) = gid[ii][jj] {
                    if !crosses_boundary(pts[q as usize], pts[r as usize], None) && edges.insert(ek(q, r)) {
                        ng.insert(nl.len(), &[pts[q as usize], pts[r as usize]]);
                        nl.push((q, r));
                    }
                }
            }
        }
    }
    // snapped edges
    let mut cands: Vec<(f64, u32, u32)> = Vec::new();
    for i in 0..ni {
        for j in 0..nr {
            let Some(q) = gid[i][j] else { continue };
            let pq = pts[q as usize];
            let nbrs = [(i as i64 + 1, j as i64), (i as i64 - 1, j as i64), (i as i64, j as i64 + 1), (i as i64, j as i64 - 1)];
            for (ii, jj) in nbrs {
                if ii < 0 || jj < 0 || ii as usize >= ni || jj as usize >= nr || gid[ii as usize][jj as usize].is_some() {
                    continue;
                }
                let r = b.nodes[ii as usize][jj as usize];
                let mut best: Option<(f64, usize)> = None;
                for e in bg.query(&[pq, r], 0.0) {
                    if let Some((s, _)) = cross(pq, r, poly[e], poly[(e + 1) % nb], 0.0) {
                        if best.is_none_or(|x| s < x.0) {
                            best = Some((s, e));
                        }
                    }
                }
                let (x, e) = match best {
                    Some((s, e)) => ([pq[0] + s * (r[0] - pq[0]), pq[1] + s * (r[1] - pq[1])], e),
                    None => {
                        let (dd, e) = bdist(r, 2.0 * h);
                        if !dd.is_finite() {
                            continue;
                        }
                        (r, e)
                    }
                };
                let (e0, e1) = (e, (e + 1) % nb);
                let a = if d2(poly[e0], x) <= d2(poly[e1], x) { e0 } else { e1 } as u32;
                let l = d2(pq, poly[a as usize]);
                if l < 2.5 * h {
                    cands.push((l, q, a));
                }
            }
        }
    }
    cands.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
    let mut snapped = 0;
    for (_, q, a) in cands {
        if edges.contains(&ek(q, a)) {
            continue;
        }
        let (pq, pa) = (pts[q as usize], pts[a as usize]);
        if crosses_boundary(pq, pa, Some(a)) {
            continue;
        }
        let hit = ng.query(&[pq, pa], 0.0).into_iter().any(|k| {
            let (c, d) = nl[k];
            if c == q || c == a || d == q || d == a {
                return false;
            }
            cross(pq, pa, pts[c as usize], pts[d as usize], 0.0).is_some()
        });
        // an edge through an existing vertex (collinear touch) is rejected too
        let touch = ng.query(&[pq, pa], 1e-6 * h).into_iter().any(|k| {
            let (c, d) = nl[k];
            [c, d].iter().any(|&v| v != q && v != a && dist_seg(pts[v as usize], pq, pa).0 < 1e-6 * h)
        });
        if hit || touch {
            continue;
        }
        edges.insert(ek(q, a));
        ng.insert(nl.len(), &[pq, pa]);
        nl.push((q, a));
        snapped += 1;
    }
    // clean-up and face extraction
    let nbu = nb as u32;
    let is_b = |a: u32, c: u32| a < nbu && c < nbu && ((a + 1) % nbu == c || (c + 1) % nbu == a);
    let mut merged = 0;
    let mut guard = 0;
    loop {
        guard += 1;
        if guard > 20000 {
            return Err("band mesh clean-up does not converge".into());
        }
        // islands (components without a boundary vertex) and dangling edges
        loop {
            let mut adj: HashMap<u32, Vec<u32>> = HashMap::new();
            for &(a, c) in &edges {
                adj.entry(a).or_default().push(c);
                adj.entry(c).or_default().push(a);
            }
            let mut reach: HashSet<u32> = HashSet::new();
            let mut st: Vec<u32> = vec![0];
            reach.insert(0);
            while let Some(v) = st.pop() {
                for &w in adj.get(&v).map_or(&[][..], |x| &x[..]) {
                    if reach.insert(w) {
                        st.push(w);
                    }
                }
            }
            let before = edges.len();
            edges.retain(|&(a, c)| reach.contains(&a) && reach.contains(&c) && (a < nbu || adj[&a].len() > 1) && (c < nbu || adj[&c].len() > 1));
            if edges.len() == before {
                break;
            }
        }
        let mut el: Vec<(u32, u32)> = edges.iter().copied().collect();
        el.sort_unstable();
        let loops = trace(&pts, &el);
        // bridges: an edge with the same face on both sides
        let mut fix: Option<(u32, u32)> = None;
        for lp in &loops {
            let n = lp.len();
            let dir: HashSet<(u32, u32)> = (0..n).map(|k| (lp[k], lp[(k + 1) % n])).collect();
            if let Some(k) = (0..n).find(|&k| dir.contains(&(lp[(k + 1) % n], lp[k])) && !is_b(lp[k], lp[(k + 1) % n])) {
                fix = Some(ek(lp[k], lp[(k + 1) % n]));
                break;
            }
            // pinch vertex: remove the longest interior edge at it
            let mut cnt: HashMap<u32, usize> = HashMap::new();
            for &v in lp {
                *cnt.entry(v).or_default() += 1;
            }
            if let Some((&v, _)) = cnt.iter().filter(|x| *x.1 > 1).min_by_key(|x| *x.0) {
                let mut best: Option<(f64, (u32, u32))> = None;
                for k in 0..n {
                    let (a, c) = (lp[k], lp[(k + 1) % n]);
                    if (a == v || c == v) && !is_b(a, c) {
                        let l = d2(pts[a as usize], pts[c as usize]);
                        if best.is_none_or(|x| l > x.0) {
                            best = Some((l, ek(a, c)));
                        }
                    }
                }
                match best {
                    Some((_, e)) => {
                        fix = Some(e);
                        break;
                    }
                    None => return Err("pinched band face".into()),
                }
            }
        }
        if let Some(e) = fix {
            edges.remove(&e);
            continue;
        }
        let neg = loops.iter().filter(|lp| loop_area(&pts, lp) <= 0.0).count();
        if neg != 1 {
            return Err(format!("band mesh has {neg} outer loops"));
        }
        let faces: Vec<Vec<u32>> = loops.into_iter().filter(|lp| loop_area(&pts, lp) > 0.0).collect();
        // smallest face below the threshold: merge across its longest interior edge
        let small = faces.iter().map(|f| (loop_area(&pts, f), f)).filter(|x| x.0 < opt.small * h * h).min_by(|x, y| x.0.total_cmp(&y.0));
        if let Some((_, f)) = small {
            let n = f.len();
            let best = (0..n).filter(|&k| !is_b(f[k], f[(k + 1) % n])).max_by(|&x, &y| {
                let lx = d2(pts[f[x] as usize], pts[f[(x + 1) % n] as usize]);
                let ly = d2(pts[f[y] as usize], pts[f[(y + 1) % n] as usize]);
                lx.total_cmp(&ly)
            });
            if let Some(k) = best {
                edges.remove(&ek(f[k], f[(k + 1) % n]));
                merged += 1;
                continue;
            }
        }
        let a: f64 = faces.iter().map(|f| loop_area(&pts, f)).sum();
        let ab = overlay::area(&poly);
        if (a - ab).abs() > 1e-9 * ab {
            return Err(format!("band mesh area {a:e} != band area {ab:e}"));
        }
        // drop unused vertices (pruned grid nodes) by renumbering
        let mut map: Vec<u32> = vec![u32::MAX; pts.len()];
        let (mut np, mut no) = (Vec::new(), Vec::new());
        let mut on = vec![false; pts.len()];
        for &(a, c) in &edges {
            on[a as usize] = true;
            on[c as usize] = true;
        }
        for (k, m) in map.iter_mut().enumerate() {
            if k < nb || on[k] {
                *m = np.len() as u32;
                np.push(pts[k]);
                no.push(old[k]);
            }
        }
        let faces = faces.into_iter().map(|f| f.into_iter().map(|v| map[v as usize]).collect()).collect();
        return Ok(NewMesh { pts: np, old: no, faces, snapped, merged });
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum AK {
    Old(u32),
    New(u32),
    X,
}

/// Arrangement of the old band quads and the new faces in the chart.
struct Arr {
    pts: Vec<P2>,
    kind: Vec<AK>,
    /// new mesh vertex -> arrangement vertex
    nm_av: Vec<u32>,
    sid_av: HashMap<u32, u32>,
    /// pieces: (position in `Band::quads`, new face, arrangement vertex loop, counter-clockwise)
    pieces: Vec<(usize, usize, Vec<u32>)>,
    /// split points of old / new segments (key (a, b) arrangement vertices with a < b): (parameter from a, vertex), sorted
    osplit: HashMap<(u32, u32), Vec<(f64, u32)>>,
    nsplit: HashMap<(u32, u32), Vec<(f64, u32)>>,
    /// orientation of the shell quads in the chart (+1 / -1)
    sign: f64,
    /// old vertices merged with a new grid vertex: placed (and projected onto the shell) at the grid position
    reproj: HashSet<u32>,
    area_err: f64,
}

fn qloop(q: [u32; 4]) -> Vec<u32> {
    let mut p: Vec<u32> = Vec::with_capacity(4);
    for t in 0..4 {
        if t == 0 || q[t] != q[t - 1] {
            p.push(q[t]);
        }
    }
    if p.len() > 1 && p[0] == p[p.len() - 1] {
        p.pop();
    }
    p
}

fn arrange(b: &Band, sh: &ShellQuads, nm: &NewMesh) -> Result<Arr, String> {
    let h = b.h;
    let (eon, et) = (1e-7 * h, 1e-9);
    let mut sids: Vec<u32> = b.uv.keys().copied().collect();
    sids.sort_unstable();
    let mut pts: Vec<P2> = Vec::new();
    let mut kind: Vec<AK> = Vec::new();
    let mut sid_av: HashMap<u32, u32> = HashMap::new();
    for &s in &sids {
        sid_av.insert(s, pts.len() as u32);
        pts.push(b.uv[&s]);
        kind.push(AK::Old(s));
    }
    // old band vertices that leave the shell are free: merge them with a nearby new vertex (they become that shell vertex, at its position)
    // or move them onto a nearby new edge, so that nearly coincident grids give no sliver pieces; moves that fold an old quad are undone
    let shell_old: HashSet<u32> = nm.old.iter().flatten().copied().collect();
    let free: Vec<u32> = sids.iter().copied().filter(|s| !shell_old.contains(s)).collect();
    let mut vq: HashMap<u32, Vec<usize>> = HashMap::new();
    for (k, &qi) in b.quads.iter().enumerate() {
        for s in qloop(sh.quads[qi]) {
            vq.entry(s).or_default().push(k);
        }
    }
    let qarea = |k: usize, cpos: &HashMap<u32, P2>| -> f64 {
        let l: Vec<P2> = qloop(sh.quads[b.quads[k]]).iter().map(|s| *cpos.get(s).unwrap_or(&b.uv[s])).collect();
        overlay::area(&l)
    };
    let sign0 = if b.quads.iter().enumerate().all(|(k, _)| qarea(k, &HashMap::new()) > 0.0) { 1.0 } else { -1.0 };
    let amin = 0.05 * h * h;
    // the moved vertex must stay in the kernel of its star: every triangle (vertex, edge of its link) keeps its orientation
    let tmin = 0.01 * h * h;
    let star_ok = |s: u32, cpos: &HashMap<u32, P2>| -> bool {
        let at = |x: u32| *cpos.get(&x).unwrap_or(&b.uv[&x]);
        vq.get(&s).is_none_or(|qs| {
            qs.iter().all(|&k| {
                let l = qloop(sh.quads[b.quads[k]]);
                let n = l.len();
                let i = l.iter().position(|&x| x == s).unwrap();
                sign0 * qarea(k, cpos) > amin && (1..n - 1).all(|j| sign0 * overlay::area(&[at(s), at(l[(i + j) % n]), at(l[(i + j + 1) % n])]) > tmin)
            })
        })
    };
    let ok_move = |s: u32, p: P2, cpos: &mut HashMap<u32, P2>| -> bool {
        let prev = cpos.insert(s, p);
        let good = star_ok(s, cpos);
        if !good {
            match prev {
                Some(x) => cpos.insert(s, x),
                None => cpos.remove(&s),
            };
        }
        good
    };
    let newv: Vec<usize> = (0..nm.pts.len()).filter(|&k| nm.old[k].is_none()).collect();
    let mut ngr = Grid::new(h);
    for (i, &k) in newv.iter().enumerate() {
        ngr.insert(i, &[nm.pts[k]]);
    }
    let rv = 0.25 * h;
    let mut pairs: Vec<(f64, u32, usize)> = Vec::new();
    for &s in &free {
        let p = b.uv[&s];
        for i in ngr.query(&[p], rv) {
            let dd = d2(p, nm.pts[newv[i]]);
            if dd < rv {
                pairs.push((dd, s, newv[i]));
            }
        }
    }
    pairs.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
    let mut cpos: HashMap<u32, P2> = HashMap::new();
    let mut merged_k: HashMap<usize, u32> = HashMap::new();
    let mut merged_s: HashSet<u32> = HashSet::new();
    for (_, s, k) in pairs {
        if merged_s.contains(&s) || merged_k.contains_key(&k) {
            continue;
        }
        if ok_move(s, nm.pts[k], &mut cpos) {
            merged_s.insert(s);
            merged_k.insert(k, s);
        }
    }
    let mut reproj: HashSet<u32> = HashSet::new();
    let nm_av: Vec<u32> = (0..nm.pts.len())
        .map(|k| match nm.old[k].or_else(|| merged_k.get(&k).copied()) {
            Some(s) => {
                if merged_k.contains_key(&k) {
                    pts[sid_av[&s] as usize] = nm.pts[k];
                    reproj.insert(sid_av[&s]);
                }
                sid_av[&s]
            }
            None => {
                pts.push(nm.pts[k]);
                kind.push(AK::New(k as u32));
                pts.len() as u32 - 1
            }
        })
        .collect();
    // free vertices near a new edge: onto the edge
    {
        let mut eg = Grid::new(h);
        let mut es: Vec<(u32, u32)> = Vec::new();
        for f in &nm.faces {
            for k in 0..f.len() {
                let (va, vc) = (f[k] as usize, f[(k + 1) % f.len()] as usize);
                let nb = b.boundary.len();
                let (a, c) = (nm_av[va], nm_av[vc]);
                // interior edges once (from the side where a < c); boundary edges are never targets
                if a < c && !(va < nb && vc < nb) {
                    eg.insert(es.len(), &[pts[a as usize], pts[c as usize]]);
                    es.push((a, c));
                }
            }
        }
        let re = 0.1 * h;
        for &s in &free {
            if merged_s.contains(&s) {
                continue;
            }
            let av = sid_av[&s];
            let p = pts[av as usize];
            let mut best: Option<(f64, P2)> = None;
            for i in eg.query(&[p], re) {
                let (a, c) = es[i];
                let (pa, pc) = (pts[a as usize], pts[c as usize]);
                let (dd, t) = dist_seg(p, pa, pc);
                if dd < re && t > 0.05 && t < 0.95 && best.is_none_or(|x| dd < x.0) {
                    best = Some((dd, [pa[0] + t * (pc[0] - pa[0]), pa[1] + t * (pc[1] - pa[1])]));
                }
            }
            if let Some((_, q)) = best {
                if ok_move(s, q, &mut cpos) {
                    pts[av as usize] = q;
                }
            }
        }
    }
    let oq: Vec<Vec<u32>> = b.quads.iter().map(|&qi| qloop(sh.quads[qi]).into_iter().map(|s| sid_av[&s]).collect()).collect();
    let oa: Vec<f64> = oq.iter().map(|l| loop_area(&pts, l)).collect();
    let sign = if oa.iter().all(|&a| a > 0.0) {
        1.0
    } else if oa.iter().all(|&a| a < 0.0) {
        -1.0
    } else {
        return Err("band quads with mixed orientation in the chart".into());
    };
    let nf: Vec<Vec<u32>> = nm.faces.iter().map(|f| f.iter().map(|&v| nm_av[v as usize]).collect()).collect();
    let segs = |ls: &[Vec<u32>]| -> Vec<(u32, u32)> {
        let mut s: Vec<(u32, u32)> = ls.iter().flat_map(|l| (0..l.len()).map(move |k| ek(l[k], l[(k + 1) % l.len()]))).collect();
        s.sort_unstable();
        s.dedup();
        s
    };
    let os = segs(&oq);
    let ns = segs(&nf);
    let nset: HashSet<(u32, u32)> = ns.iter().copied().collect();
    let oset: HashSet<(u32, u32)> = os.iter().copied().collect();
    let mut g = Grid::new(h);
    for (k, &(a, c)) in ns.iter().enumerate() {
        if !oset.contains(&(a, c)) {
            g.insert(k, &[pts[a as usize], pts[c as usize]]);
        }
    }
    let mut osplit: HashMap<(u32, u32), Vec<(f64, u32)>> = HashMap::new();
    let mut nsplit: HashMap<(u32, u32), Vec<(f64, u32)>> = HashMap::new();
    for &(a, c) in &os {
        if nset.contains(&(a, c)) {
            continue;
        }
        let (pa, pc) = (pts[a as usize], pts[c as usize]);
        for k in g.query(&[pa, pc], eon) {
            let (x, y) = ns[k];
            let shared = x == a || x == c || y == a || y == c;
            let (px, py) = (pts[x as usize], pts[y as usize]);
            let mut touch = shared;
            for v in [x, y] {
                if v == a || v == c {
                    continue;
                }
                let (dd, t) = dist_seg(pts[v as usize], pa, pc);
                if dd < eon && t > et && t < 1.0 - et {
                    osplit.entry((a, c)).or_default().push((t, v));
                    touch = true;
                }
            }
            for v in [a, c] {
                if v == x || v == y {
                    continue;
                }
                let (dd, t) = dist_seg(pts[v as usize], px, py);
                if dd < eon && t > et && t < 1.0 - et {
                    nsplit.entry((x, y)).or_default().push((t, v));
                    touch = true;
                }
            }
            if touch {
                continue;
            }
            if let Some((s, t)) = cross(pa, pc, px, py, et) {
                let xv = pts.len() as u32;
                pts.push([pa[0] + s * (pc[0] - pa[0]), pa[1] + s * (pc[1] - pa[1])]);
                kind.push(AK::X);
                osplit.entry((a, c)).or_default().push((s, xv));
                nsplit.entry((x, y)).or_default().push((t, xv));
            }
        }
    }
    for v in osplit.values_mut().chain(nsplit.values_mut()) {
        v.sort_by(|x, y| x.0.total_cmp(&y.0));
        v.dedup_by_key(|x| x.1);
    }
    let mut edges: HashSet<(u32, u32)> = HashSet::new();
    for (&(a, c), sp) in os.iter().map(|e| (e, osplit.get(e))).chain(ns.iter().map(|e| (e, nsplit.get(e)))) {
        let mut chain = vec![a];
        if let Some(sp) = sp {
            chain.extend(sp.iter().map(|x| x.1));
        }
        chain.push(c);
        for w in chain.windows(2) {
            if w[0] != w[1] {
                edges.insert(ek(w[0], w[1]));
            }
        }
    }
    let mut el: Vec<(u32, u32)> = edges.into_iter().collect();
    el.sort_unstable();
    let loops = trace(&pts, &el);
    let mut og = Grid::new(h);
    for (k, l) in oq.iter().enumerate() {
        og.insert(k, &l.iter().map(|&v| pts[v as usize]).collect::<Vec<_>>());
    }
    let mut fg = Grid::new(h);
    for (k, l) in nf.iter().enumerate() {
        fg.insert(k, &l.iter().map(|&v| pts[v as usize]).collect::<Vec<_>>());
    }
    let mut pieces: Vec<(usize, usize, Vec<u32>)> = Vec::new();
    let mut acc_o = vec![0.0f64; oq.len()];
    let mut acc_f = vec![0.0f64; nf.len()];
    let mut neg = 0;
    // a face whose boundary touches itself at a vertex (two regions meeting at a point) is split there into simple loops
    let mut simple: Vec<Vec<u32>> = Vec::new();
    for lp in loops {
        if loop_area(&pts, &lp) <= 0.0 {
            simple.push(lp);
            continue;
        }
        let mut stack: Vec<u32> = Vec::new();
        let mut pos: HashMap<u32, usize> = HashMap::new();
        for &v in lp.iter() {
            if let Some(&k) = pos.get(&v) {
                let sub: Vec<u32> = stack.drain(k + 1..).collect();
                for x in &sub {
                    pos.remove(x);
                }
                let mut l = vec![v];
                l.extend(sub);
                if l.len() >= 3 {
                    simple.push(l);
                } else if loop_area(&pts, &l).abs() > 0.0 || l.len() == 2 {
                    // a spike (edge traversed twice) has no area: it is an arrangement defect
                    return Err(format!("arrangement spike at chart point ({:.6}, {:.6})", pts[v as usize][0], pts[v as usize][1]));
                }
            } else {
                pos.insert(v, stack.len());
                stack.push(v);
            }
        }
        simple.push(stack);
    }
    for lp in simple {
        let a = loop_area(&pts, &lp);
        if a <= 0.0 {
            // sub-loops cut out of a positive face must be positive too; the outer face of the disc is the only negative one
            if lp.len() >= 3 && a < 0.0 {
                neg += 1;
            } else if lp.len() >= 3 {
                return Err("arrangement face with zero area".into());
            }
            continue;
        }
        let p: Vec<P2> = lp.iter().map(|&v| pts[v as usize]).collect();
        let tris = overlay::ear_clip(&p);
        let c = tris
            .iter()
            .map(|t| (overlay::area(&[p[t[0]], p[t[1]], p[t[2]]]), [(p[t[0]][0] + p[t[1]][0] + p[t[2]][0]) / 3.0, (p[t[0]][1] + p[t[1]][1] + p[t[2]][1]) / 3.0]))
            .max_by(|x, y| x.0.total_cmp(&y.0))
            .map(|x| x.1)
            .ok_or("arrangement face without triangles")?;
        let qo: Vec<usize> = og.query(&[c], 0.0).into_iter().filter(|&k| inside(c, &oq[k].iter().map(|&v| pts[v as usize]).collect::<Vec<_>>())).collect();
        let qf: Vec<usize> = fg.query(&[c], 0.0).into_iter().filter(|&k| inside(c, &nf[k].iter().map(|&v| pts[v as usize]).collect::<Vec<_>>())).collect();
        if qo.len() != 1 || qf.len() != 1 {
            return Err(format!("arrangement piece in {} old quads and {} new faces", qo.len(), qf.len()));
        }
        acc_o[qo[0]] += a;
        acc_f[qf[0]] += a;
        pieces.push((qo[0], qf[0], lp));
    }
    if neg != 1 {
        return Err(format!("arrangement has {neg} outer loops"));
    }
    let mut err = 0.0f64;
    let mut at: P2 = [0.0; 2];
    let mut what = "";
    let cen = |l: &[u32]| -> P2 { let n = l.len() as f64; [l.iter().map(|&v| pts[v as usize][0]).sum::<f64>() / n, l.iter().map(|&v| pts[v as usize][1]).sum::<f64>() / n] };
    for (k, l) in oq.iter().enumerate() {
        let e = (acc_o[k] - loop_area(&pts, l).abs()).abs() / (h * h);
        if e > err {
            (err, at, what) = (e, cen(l), "old quad");
        }
    }
    for (k, l) in nf.iter().enumerate() {
        let e = (acc_f[k] - loop_area(&pts, l)).abs() / (h * h);
        if e > err {
            (err, at, what) = (e, cen(l), "new face");
        }
    }
    // relative to h^2; chart coordinates reach the curve length (1e3 h and more), so round-off alone gives ~1e-7
    if err > 1e-5 {
        return Err(format!("arrangement area balance {err:e} at {what} ({:.5}, {:.5}), h {h:.3e}", at[0], at[1]));
    }
    Ok(Arr { pts, kind, nm_av, sid_av, pieces, osplit, nsplit, sign, reproj, area_err: err })
}

/// Apply the edge-aligned band meshes of all convex sharp curves to the hex core.
/// Pillow cells of a band, read before the rebuild: per band quad the pillow cell, its top (shell) face, its bottom face and the core cell
/// below; the spoke of every top point (top mesh point -> bottom mesh point); the side faces towards cells outside the band, keyed by their
/// top edge (mesh points). `None` when a pillow cell is not a plain prism of its top face (then the band keeps the piece imprint).
struct PillowPlan {
    cell: Vec<u32>,
    top: Vec<u32>,
    bottom: Vec<u32>,
    core: Vec<u32>,
    spoke: HashMap<u32, u32>,
    outer: HashMap<(u32, u32), Vec<u32>>,
    inner: Vec<u32>,
}

fn pillow_plan(mesh: &CutMesh, sh: &ShellQuads, b: &Band, ar: &Arr) -> Option<PillowPlan> {
    let mut pl = PillowPlan { cell: vec![], top: vec![], bottom: vec![], core: vec![], spoke: HashMap::new(), outer: HashMap::new(), inner: vec![] };
    let cells: HashSet<u32> = b.quads.iter().map(|&q| mesh.faces[sh.mesh_face[q] as usize].owner).collect();
    if cells.len() != b.quads.len() {
        return None;
    }
    let mut inner: HashSet<u32> = HashSet::new();
    for &q in &b.quads {
        let tf = sh.mesh_face[q];
        let c = mesh.faces[tf as usize].owner;
        let top: HashSet<u32> = mesh.faces[tf as usize].verts.iter().copied().collect();
        let mut sp: HashMap<u32, HashSet<u32>> = HashMap::new();
        for &g in &mesh.cells[c as usize].faces {
            if g == tf {
                continue;
            }
            let vs = &mesh.faces[g as usize].verts;
            for k in 0..vs.len() {
                let (x, y) = (vs[k], vs[(k + 1) % vs.len()]);
                match (top.contains(&x), top.contains(&y)) {
                    (true, false) => {
                        sp.entry(x).or_default().insert(y);
                    }
                    (false, true) => {
                        sp.entry(y).or_default().insert(x);
                    }
                    _ => {}
                }
            }
        }
        if sp.len() != top.len() || sp.values().any(|s| s.len() != 1) {
            return None;
        }
        let bots: HashSet<u32> = sp.values().map(|s| *s.iter().next().unwrap()).collect();
        for (&t, s) in &sp {
            let bv = *s.iter().next().unwrap();
            if *pl.spoke.entry(t).or_insert(bv) != bv {
                return None;
            }
        }
        let mut bottom = None;
        for &g in &mesh.cells[c as usize].faces {
            let f = &mesh.faces[g as usize];
            if g == tf {
                continue;
            }
            let nt = f.verts.iter().filter(|v| top.contains(v)).count();
            if nt == 0 {
                if f.verts.len() != bots.len() || !f.verts.iter().all(|v| bots.contains(v)) || f.patch != INTERNAL || bottom.is_some() {
                    return None;
                }
                bottom = Some((g, if f.owner == c { f.neigh } else { f.owner }));
            } else {
                let tv: Vec<u32> = f.verts.iter().copied().filter(|v| top.contains(v)).collect();
                if tv.len() != 2 {
                    return None;
                }
                let other = if f.owner == c { f.neigh } else { f.owner };
                if other != NONE && cells.contains(&other) {
                    inner.insert(g);
                } else {
                    pl.outer.entry(ek(tv[0], tv[1])).or_default().push(g);
                }
            }
        }
        let (g, core) = bottom?;
        if cells.contains(&core) {
            return None;
        }
        pl.cell.push(c);
        pl.top.push(tf);
        pl.bottom.push(g);
        pl.core.push(core);
    }
    // every old arrangement vertex needs a spoke
    for k in &ar.kind {
        if let AK::Old(s) = k {
            if !pl.spoke.contains_key(&sh.mesh_pid[*s as usize]) {
                return None;
            }
        }
    }
    let mut inner: Vec<u32> = inner.into_iter().collect();
    inner.sort_unstable();
    pl.inner = inner;
    Some(pl)
}

/// OpenFOAM's cell aspect ratio (`primitiveMeshCellAspectRatio`: sum of face area magnitudes / (6 V^(2/3))) of a cell given by outward faces.
fn aspect(pts: &[V3], faces: &[Vec<u32>]) -> f64 {
    let (mut sa, mut v) = (0.0, 0.0);
    for f in faces {
        let p0 = pts[f[0] as usize];
        let mut an = [0.0; 3];
        for k in 1..f.len() - 1 {
            let (a, b) = (sub(pts[f[k] as usize], p0), sub(pts[f[k + 1] as usize], p0));
            an = add(an, mul([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], 0.5));
        }
        sa += norm(an);
        v += dot3(an, p0) / 3.0;
    }
    if v <= 0.0 { f64::INFINITY } else { sa / (6.0 * v.powf(2.0 / 3.0)) }
}

/// Drops faces without vertices, cells without faces and unused points; renumbers the shell's references.
fn compact_mesh(hc: &mut HexCore) {
    let m = &mut hc.mesh;
    let mut cmap = vec![NONE; m.cells.len()];
    let mut k = 0u32;
    for (i, c) in m.cells.iter().enumerate() {
        if !c.faces.is_empty() {
            cmap[i] = k;
            k += 1;
        }
    }
    let mut fmap = vec![NONE; m.faces.len()];
    let mut k = 0u32;
    for (i, f) in m.faces.iter().enumerate() {
        if !f.verts.is_empty() {
            fmap[i] = k;
            k += 1;
        }
    }
    m.cells.retain(|c| !c.faces.is_empty());
    for c in m.cells.iter_mut() {
        c.faces = c.faces.iter().map(|&f| fmap[f as usize]).filter(|&f| f != NONE).collect();
    }
    m.faces.retain(|f| !f.verts.is_empty());
    for f in m.faces.iter_mut() {
        f.owner = cmap[f.owner as usize];
        if f.neigh != NONE {
            f.neigh = cmap[f.neigh as usize];
        }
    }
    let sh = &mut hc.shell;
    for f in sh.mesh_face.iter_mut() {
        *f = fmap[*f as usize];
    }
    for pf in sh.poly_faces.iter_mut() {
        for f in pf.iter_mut() {
            *f = fmap[*f as usize];
        }
    }
    let mut pmap = vec![NONE; m.points.len()];
    let mut np: Vec<V3> = Vec::with_capacity(m.points.len());
    for f in m.faces.iter_mut() {
        for v in f.verts.iter_mut() {
            if pmap[*v as usize] == NONE {
                pmap[*v as usize] = np.len() as u32;
                np.push(m.points[*v as usize]);
            }
            *v = pmap[*v as usize];
        }
    }
    for c in m.cells.iter_mut() {
        if let Some(h) = c.hex.as_mut() {
            for v in h.iter_mut() {
                *v = pmap[*v as usize];
            }
        }
    }
    for p in sh.mesh_pid.iter_mut() {
        *p = pmap[*p as usize];
    }
    for hp in sh.hang.values_mut() {
        for p in hp.iter_mut() {
            *p = pmap[*p as usize];
        }
    }
    m.points = np;
    m.stats.hex_cells = m.cells.iter().filter(|c| c.hex.is_some()).count();
    m.stats.poly_cells = m.cells.len() - m.stats.hex_cells;
}

/// Band faces that wrap around the edge. Where the band boundary crosses the fan cone (band ends), one new face can span many fan sectors
/// (from face a to face b); all its columns then start from one or two edge points and its layer cells span the whole fan, which is invalid.
/// Such faces are split along inside diagonals between existing corners (no new vertex, so nothing outside the band changes), choosing the
/// diagonal that runs most nearly along the edge and halves the face's extent in the cone, until every face spans at most 1.5 sectors.
/// Returns the number of splits.
fn split_fans(nm: &mut NewMesh, fr: &Frame, m: usize, h: f64) -> usize {
    let mut splits = 0;
    let mut work: Vec<Vec<u32>> = std::mem::take(&mut nm.faces);
    let mut done: Vec<Vec<u32>> = Vec::with_capacity(work.len());
    let pts = &nm.pts;
    // extent of a loop in the cone (v clipped to [0, d theta(u)]) and the sector width at its mean u
    let ext = |lp: &[u32]| -> (f64, f64, f64) {
        let um = lp.iter().map(|&v| pts[v as usize][0]).sum::<f64>() / lp.len() as f64;
        let top = fr.d * fr.theta(um);
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for &v in lp {
            let y = pts[v as usize][1].clamp(0.0, top);
            lo = lo.min(y);
            hi = hi.max(y);
        }
        (lo, hi, top / m.max(1) as f64)
    };
    while let Some(f) = work.pop() {
        let n = f.len();
        let (lo, hi, w) = ext(&f);
        if n < 4 || hi - lo <= 1.5 * w {
            done.push(f);
            continue;
        }
        let poly: Vec<P2> = f.iter().map(|&v| pts[v as usize]).collect();
        let target = 0.5 * (lo + hi);
        let mut best: Option<(f64, usize, usize)> = None;
        for i in 0..n {
            for j in i + 2..n {
                if i == 0 && j == n - 1 {
                    continue;
                }
                let (a, b) = (poly[i], poly[j]);
                let mid = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])];
                if !inside(mid, &poly) {
                    continue;
                }
                if (0..n).any(|k| {
                    let k1 = (k + 1) % n;
                    k != i && k1 != i && k != j && k1 != j && cross(a, b, poly[k], poly[k1], 1e-9).is_some()
                }) {
                    continue;
                }
                let pa: Vec<u32> = f[i..=j].to_vec();
                let pb: Vec<u32> = f[j..].iter().chain(f[..=i].iter()).copied().collect();
                let (aa, ab) = (loop_area(pts, &pa).abs(), loop_area(pts, &pb).abs());
                if aa < 0.02 * h * h || ab < 0.02 * h * h {
                    continue;
                }
                let (ea, eb) = (ext(&pa), ext(&pb));
                if ea.1 - ea.0 >= hi - lo - 1e-12 * h || eb.1 - eb.0 >= hi - lo - 1e-12 * h {
                    continue;
                }
                let vm = 0.5 * (a[1].clamp(lo, hi) + b[1].clamp(lo, hi));
                let cost = (vm - target).abs() + (a[1] - b[1]).abs();
                if best.is_none_or(|x| cost < x.0) {
                    best = Some((cost, i, j));
                }
            }
        }
        match best {
            Some((_, i, j)) => {
                work.push(f[i..=j].to_vec());
                work.push(f[j..].iter().chain(f[..=i].iter()).copied().collect());
                splits += 1;
            }
            None => done.push(f),
        }
    }
    nm.faces = done;
    splits
}

pub fn apply(hc: &mut HexCore, tris: &[Tri], angle_deg: f64, opt: &E3Options) -> E3Stats {
    let t0 = Instant::now();
    let mut st = E3Stats { face_area_min: f64::INFINITY, piece_area_min: f64::INFINITY, ..Default::default() };
    let feat = Features::detect(tris, &FeatureOptions { angle_deg });
    let bs = edgeband::bands_with(&hc.shell, tris, &feat, hc.delta, &opt.grid);
    // plans (no change to the mesh yet); bands must not share quads
    let mut used = vec![false; hc.shell.quads.len()];
    let mut plans: Vec<(&Band, &Frame, NewMesh, Arr)> = Vec::new();
    for b in &bs.bands {
        if b.quads.iter().any(|&q| used[q]) {
            st.skipped.push((b.curve, "overlaps another band".into()));
            continue;
        }
        let Some(fr) = bs.frames.iter().find(|f| f.curve == b.curve) else {
            st.skipped.push((b.curve, "no frame".into()));
            continue;
        };
        let mut nsplit = 0;
        let res = band_mesh(b, opt).map(|mut nm| {
            nsplit = split_fans(&mut nm, fr, b.m, b.h);
            nm
        });
        st.fan_splits += nsplit;
        match res.and_then(|nm| arrange(b, &hc.shell, &nm).map(|a| (nm, a))) {
            Ok((nm, a)) => {
                for &q in &b.quads {
                    used[q] = true;
                }
                plans.push((b, fr, nm, a));
            }
            Err(w) => st.skipped.push((b.curve, w)),
        }
    }
    if plans.is_empty() {
        st.face_area_min = 0.0;
        st.seconds = t0.elapsed().as_secs_f64();
        return st;
    }
    let bvh = Bvh::new(tris);
    let fwn = Fwn::new(tris);
    let sf = if hc.rho > 0.0 { ShellField::new(&bvh, &fwn, tris, hc.delta, hc.rho, hc.fillet_k) } else { ShellField::offset(&bvh, hc.delta) };
    let nv0 = hc.shell.pts.len();
    let mut removed_q = vec![false; hc.shell.quads.len()];
    let mut removed_v = vec![false; nv0];
    let mut polys: Vec<(Vec<u32>, Vec<u32>)> = Vec::new();
    let mut hang: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
    // wall nodes of the cone vertices (shell ids before compaction)
    let mut feet: HashMap<u32, V3> = HashMap::new();
    // pillow rebuild (default; `MANTLE_E3_PIECES=1` keeps the old piece imprint on the pillow tops) and the split points it puts on core
    // boundary edges (bottom mesh points of the edge, from its first point)
    let rebuild = std::env::var_os("MANTLE_E3_PIECES").is_none();
    let mut bsplit: HashMap<(u32, u32), (u32, Vec<u32>)> = HashMap::new();
    for (b, fr, nm, ar) in &plans {
        let h = b.h;
        let cone = |uv: P2| -> Option<V3> {
            let eps = 1e-6 * h;
            (uv[1] >= -eps && uv[1] <= fr.d * fr.theta(uv[0]) + eps).then(|| fr.edge_at(uv[0]))
        };
        st.bands += 1;
        st.snapped += nm.snapped;
        st.merged += nm.merged;
        st.area_err_max = st.area_err_max.max(ar.area_err);
        st.identified += nm.old.iter().skip(b.boundary.len()).filter(|o| o.is_some()).count();
        let na = ar.pts.len();
        // shell vertex ids of the new mesh vertices (new ones appended to the shell) and 3D positions of all arrangement vertices
        let mut p3: Vec<Option<V3>> = vec![None; na];
        let mut pid: Vec<u32> = vec![u32::MAX; na];
        let mut nm_sid: Vec<u32> = vec![0; nm.pts.len()];
        for (k, &av) in ar.nm_av.iter().enumerate() {
            match ar.kind[av as usize] {
                AK::Old(s) if ar.reproj.contains(&av) => {
                    let x0 = fr.to_3d(ar.pts[av as usize]);
                    let (p, w, t) = sf.project(x0).unwrap_or_else(|| {
                        let (_, w, t) = bvh.closest(x0);
                        (add(w, mul(unit(sub(x0, w)), hc.delta)), w, t)
                    });
                    let (sh, su) = (&mut hc.shell, s as usize);
                    sh.pts[su] = p;
                    sh.nrm[su] = unit(sub(p, w));
                    sh.wall[su] = w;
                    sh.tri[su] = t;
                    hc.mesh.points[sh.mesh_pid[su] as usize] = p;
                    nm_sid[k] = s;
                    p3[av as usize] = Some(p);
                    st.merged_verts += 1;
                    if let Some(f) = cone(nm.pts[k]) {
                        feet.insert(s, f);
                    }
                }
                AK::Old(s) => {
                    nm_sid[k] = s;
                    p3[av as usize] = Some(hc.shell.pts[s as usize]);
                }
                AK::New(_) => {
                    let x0 = fr.to_3d(nm.pts[k]);
                    let (p, w, t) = sf.project(x0).unwrap_or_else(|| {
                        let (_, w, t) = bvh.closest(x0);
                        (add(w, mul(unit(sub(x0, w)), hc.delta)), w, t)
                    });
                    let sh = &mut hc.shell;
                    sh.pts.push(p);
                    sh.nrm.push(unit(sub(p, w)));
                    sh.wall.push(w);
                    sh.tri.push(t);
                    hc.mesh.points.push(p);
                    sh.mesh_pid.push(hc.mesh.points.len() as u32 - 1);
                    nm_sid[k] = sh.pts.len() as u32 - 1;
                    if let Some(f) = cone(nm.pts[k]) {
                        feet.insert(nm_sid[k], f);
                    }
                    pid[av as usize] = hc.mesh.points.len() as u32 - 1;
                    p3[av as usize] = Some(p);
                    st.new_verts += 1;
                }
                AK::X => unreachable!(),
            }
        }
        // band boundary vertices inside the cone (where the band ends across the edge): no station foot; the layer step's edge nodes, which
        // take the stations as fixed nodes, assign them consistently with both the band and the plain shell. Recorded here: their arc offset
        // from the nearest used station
        {
            let mut us: Vec<f64> = nm.pts.iter().skip(b.boundary.len()).filter(|&&uv| cone(uv).is_some()).map(|uv| uv[0]).collect();
            us.sort_by(|a, c| a.total_cmp(c));
            us.dedup();
            for &v in &b.boundary {
                if let Some(&uv) = b.uv.get(&v).filter(|&&uv| cone(uv).is_some()) {
                    if let Some(&u) = us.iter().min_by(|a, c| (*a - uv[0]).abs().total_cmp(&(*c - uv[0]).abs())) {
                        let off = (u - uv[0]).abs() / h;
                        st.end_cols += 1;
                        st.end_off_max = st.end_off_max.max(off);
                        st.end_off_gt25 += (off > 0.25) as usize;
                    }
                }
            }
        }
        for (av, k) in ar.kind.iter().enumerate() {
            if let AK::Old(s) = k {
                pid[av] = hc.shell.mesh_pid[*s as usize];
            }
        }
        // points on new edges: crossings and old vertices lying on a new edge
        for (&(a, c), sp) in &ar.nsplit {
            let (pa, pc) = (p3[a as usize].unwrap(), p3[c as usize].unwrap());
            for &(t, v) in sp {
                p3[v as usize] = Some(lerp(pa, pc, t));
            }
        }
        // old vertices inside a new face: mean value coordinates of the face
        let mut face_of: HashMap<u32, usize> = HashMap::new();
        for (_, f, lp) in &ar.pieces {
            for &v in lp {
                face_of.entry(v).or_insert(*f);
            }
        }
        for av in 0..na {
            if p3[av].is_some() {
                continue;
            }
            let f = face_of[&(av as u32)];
            let corners: Vec<u32> = nm.faces[f].iter().map(|&v| ar.nm_av[v as usize]).collect();
            let poly: Vec<P2> = corners.iter().map(|&v| ar.pts[v as usize]).collect();
            let w = mvc(ar.pts[av], &poly);
            let mut x = [0.0; 3];
            for (k, &c) in corners.iter().enumerate() {
                x = add(x, mul(p3[c as usize].unwrap(), w[k]));
            }
            p3[av] = Some(x);
        }
        let kept_sid: HashSet<u32> = nm_sid.iter().copied().collect();
        for av in 0..na {
            match ar.kind[av] {
                AK::Old(s) => {
                    if !kept_sid.contains(&s) {
                        hc.mesh.points[pid[av] as usize] = p3[av].unwrap();
                        removed_v[s as usize] = true;
                        st.moved_verts += 1;
                    }
                }
                AK::X => {
                    hc.mesh.points.push(p3[av].unwrap());
                    pid[av] = hc.mesh.points.len() as u32 - 1;
                    st.crossings += 1;
                }
                AK::New(_) => {}
            }
        }
        let rb = if rebuild { pillow_plan(&hc.mesh, &hc.shell, b, ar) } else { None };
        let mut face_pieces: Vec<Vec<u32>> = vec![Vec::new(); nm.faces.len()];
        if let Some(pl) = rb {
            // pillow rebuild: one pillow cell per new face. Top: the new face (no hanging points); bottom: its pieces mapped through the old
            // pillow cells onto the core boundary (bilinear on each old pillow: chart position in the old top quad -> same position in its
            // bottom face); sides: the new edges above their images. The misalignment of the new faces with the octree is then met by the
            // core cells (about h thick) instead of the thin pillow cells.
            st.rebuilt += 1;
            let mesh = &mut hc.mesh;
            let sh = &mut hc.shell;
            let mut bot: Vec<u32> = vec![NONE; na];
            for (av, k) in ar.kind.iter().enumerate() {
                if let AK::Old(s) = k {
                    bot[av] = pl.spoke[&sh.mesh_pid[*s as usize]];
                }
            }
            let mut okeys: Vec<&(u32, u32)> = ar.osplit.keys().collect();
            okeys.sort_unstable();
            for key in okeys {
                let (a, c) = *key;
                let (pa, pc) = (bot[a as usize], bot[c as usize]);
                let mut chain: Vec<u32> = Vec::new();
                for &(t, v) in &ar.osplit[key] {
                    if bot[v as usize] == NONE {
                        mesh.points.push(lerp(mesh.points[pa as usize], mesh.points[pc as usize], t));
                        bot[v as usize] = mesh.points.len() as u32 - 1;
                    }
                    chain.push(bot[v as usize]);
                }
                bsplit.insert(ek(pa, pc), (pa, chain));
            }
            let mut qof = vec![usize::MAX; na];
            for (q, _, lp) in &ar.pieces {
                for &v in lp {
                    if qof[v as usize] == usize::MAX {
                        qof[v as usize] = *q;
                    }
                }
            }
            for av in 0..na {
                if bot[av] != NONE || qof[av] == usize::MAX {
                    continue;
                }
                let corners = qloop(sh.quads[b.quads[qof[av]]]);
                let poly: Vec<P2> = corners.iter().map(|s| ar.pts[ar.sid_av[s] as usize]).collect();
                let w = mvc(ar.pts[av], &poly);
                let mut x = [0.0; 3];
                for (k, s) in corners.iter().enumerate() {
                    x = add(x, mul(mesh.points[pl.spoke[&sh.mesh_pid[*s as usize]] as usize], w[k]));
                }
                mesh.points.push(x);
                bot[av] = mesh.points.len() as u32 - 1;
            }
            // outward (away from the wall) orientation in the chart, from the first old top face (owned by its pillow cell)
            let pid_av: HashMap<u32, u32> = ar.sid_av.iter().map(|(&s, &av)| (sh.mesh_pid[s as usize], av)).collect();
            let up = {
                let tv: Vec<P2> = mesh.faces[pl.top[0] as usize].verts.iter().map(|v| ar.pts[pid_av[v] as usize]).collect();
                overlay::area(&tv) > 0.0
            };
            let top_patch = mesh.faces[pl.top[0] as usize].patch;
            let hp = mesh.cells[pl.cell[0] as usize].h;
            // unit normal of each old bottom face (core boundary); pieces of one new face over coplanar bottoms share a pillow cell
            let nb: Vec<V3> = pl
                .bottom
                .iter()
                .map(|&g| {
                    let vs = &mesh.faces[g as usize].verts;
                    let mut n = [0.0; 3];
                    for k in 0..vs.len() {
                        let (p, q) = (mesh.points[vs[k] as usize], mesh.points[vs[(k + 1) % vs.len()] as usize]);
                        n = add(n, [(p[1] - q[1]) * (p[2] + q[2]), (p[2] - q[2]) * (p[0] + q[0]), (p[0] - q[0]) * (p[1] + q[1])]);
                    }
                    unit(n)
                })
                .collect();
            // old pillow cells, their top, bottom and inner side faces go
            for (k, &c) in pl.cell.iter().enumerate() {
                let (core, g) = (pl.core[k] as usize, pl.bottom[k]);
                mesh.cells[core].faces.retain(|&f| f != g);
                mesh.cells[core].hex = None;
                mesh.faces[g as usize].verts.clear();
                mesh.faces[pl.top[k] as usize].verts.clear();
                mesh.cells[c as usize].faces.clear();
                mesh.cells[c as usize].hex = None;
            }
            for &g in &pl.inner {
                mesh.faces[g as usize].verts.clear();
            }
            // pieces oriented away from the wall; groups: pieces of one new face joined across shared edges when their bottoms are coplanar
            let np = ar.pieces.len();
            let ploop: Vec<Vec<u32>> = ar
                .pieces
                .iter()
                .map(|(_, _, lp)| if (loop_area(&ar.pts, lp) > 0.0) == up { lp.clone() } else { lp.iter().rev().copied().collect() })
                .collect();
            let mut dedge: HashMap<(u32, u32), usize> = HashMap::new();
            for (k, lp) in ploop.iter().enumerate() {
                for t in 0..lp.len() {
                    dedge.insert((lp[t], lp[(t + 1) % lp.len()]), k);
                }
            }
            fn root(uf: &mut [usize], mut x: usize) -> usize {
                while uf[x] != x {
                    uf[x] = uf[uf[x]];
                    x = uf[x];
                }
                x
            }
            let cos_join = (15.0f64).to_radians().cos();
            // boundary loop of a group (one simple loop, oriented away from the wall), or None
            let group_loop = |g: &[usize]| -> Option<Vec<u32>> {
                let pl_ = &ploop;
                let inside: HashSet<(u32, u32)> = g.iter().flat_map(|&k| (0..pl_[k].len()).map(move |t| (pl_[k][t], pl_[k][(t + 1) % pl_[k].len()]))).collect();
                let mut next: HashMap<u32, u32> = HashMap::new();
                for &(a, c) in &inside {
                    if !inside.contains(&(c, a)) && next.insert(a, c).is_some() {
                        return None;
                    }
                }
                let &start = next.keys().min()?;
                let mut lp = vec![start];
                let mut v = next[&start];
                while v != start {
                    lp.push(v);
                    v = *next.get(&v)?;
                    if lp.len() > next.len() {
                        return None;
                    }
                }
                (lp.len() == next.len()).then_some(lp)
            };
            // outward faces of a group cell: top loop, side quads under its boundary segments, bottom pieces
            let cell_faces = |lp: &[u32], g: &[usize]| -> Vec<Vec<u32>> {
                let mut fs: Vec<Vec<u32>> = vec![lp.iter().map(|&v| pid[v as usize]).collect()];
                for t in 0..lp.len() {
                    let (a, c) = (lp[t] as usize, lp[(t + 1) % lp.len()] as usize);
                    fs.push(vec![pid[c], pid[a], bot[a], bot[c]]);
                }
                for &k in g {
                    fs.push(ploop[k].iter().rev().map(|&v| bot[v as usize]).collect());
                }
                fs
            };
            // grouping, repeated until every cell passes: a failing group splits into single pieces (`solo`); a failing single piece sends
            // its whole old pillow cell back to the piece imprint (`fb`: one cell, its top split into the pieces of the new faces)
            let mut solo = vec![false; np];
            let mut fb = vec![false; pl.cell.len()];
            // cells: (top faces (new face, loop), boundary loop, pieces)
            let mut cells_g: Vec<(Vec<(usize, Vec<u32>)>, Vec<u32>, Vec<usize>)>;
            loop {
                let mut uf: Vec<usize> = (0..np).collect();
                for (k, lp) in ploop.iter().enumerate() {
                    for t in 0..lp.len() {
                        if let Some(&o) = dedge.get(&(lp[(t + 1) % lp.len()], lp[t])) {
                            let (qa, qb) = (ar.pieces[k].0, ar.pieces[o].0);
                            let join = if fb[qa] || fb[qb] {
                                qa == qb
                            } else {
                                !solo[k] && !solo[o] && ar.pieces[k].1 == ar.pieces[o].1 && (qa == qb || dot3(nb[qa], nb[qb]) > cos_join)
                            };
                            if join {
                                let (ra, rb) = (root(&mut uf, k), root(&mut uf, o));
                                uf[ra] = rb;
                            }
                        }
                    }
                }
                let mut gm: HashMap<usize, Vec<usize>> = HashMap::new();
                for k in 0..np {
                    let r = root(&mut uf, k);
                    gm.entry(r).or_default().push(k);
                }
                let mut groups: Vec<Vec<usize>> = gm.into_values().collect();
                groups.sort_unstable();
                cells_g = Vec::new();
                let mut changed = false;
                for g in groups {
                    let q0 = ar.pieces[g[0]].0;
                    let lp = group_loop(&g);
                    if fb[q0] {
                        match lp {
                            Some(lp) => cells_g.push((g.iter().map(|&k| (ar.pieces[k].1, ploop[k].clone())).collect(), lp, g)),
                            // not expected (an old quad is a disc): its pieces stay single cells
                            None => {
                                for &k in &g {
                                    cells_g.push((vec![(ar.pieces[k].1, ploop[k].clone())], ploop[k].clone(), vec![k]));
                                }
                            }
                        }
                        continue;
                    }
                    let ok = lp.filter(|lp| {
                        let fs = cell_faces(lp, &g);
                        crate::layers::foam_score_faces(&mesh.points, &fs) >= 0.001 && aspect(&mesh.points, &fs) < 100.0
                    });
                    match ok {
                        Some(lp) => cells_g.push((vec![(ar.pieces[g[0]].1, lp.clone())], lp, g)),
                        None if g.len() > 1 => {
                            st.rebuild_split += 1;
                            for &k in &g {
                                solo[k] = true;
                            }
                            changed = true;
                        }
                        None => {
                            st.rebuild_fallback += 1;
                            fb[q0] = true;
                            changed = true;
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
            let base = mesh.cells.len() as u32;
            for _ in &cells_g {
                mesh.cells.push(Cell { faces: Vec::new(), hex: None, h: hp, cut: false, n_orig: 1 });
            }
            st.pillow_polys += cells_g.len();
            let old_cells: HashSet<u32> = pl.cell.iter().copied().collect();
            let mut side: HashMap<(u32, u32, u32, u32), u32> = HashMap::new();
            let mut seg_cell: HashMap<(u32, u32), usize> = HashMap::new();
            for (gi, (_, lp, _)) in cells_g.iter().enumerate() {
                for t in 0..lp.len() {
                    seg_cell.insert((lp[t], lp[(t + 1) % lp.len()]), gi);
                }
            }
            for (gi, (tops, lp, g)) in cells_g.iter().enumerate() {
                let ci = base + gi as u32;
                for (fi, tl) in tops {
                    mesh.faces.push(Face { verts: tl.iter().map(|&v| pid[v as usize]).collect(), owner: ci, neigh: NONE, patch: top_patch });
                    let tf = mesh.faces.len() as u32 - 1;
                    mesh.cells[ci as usize].faces.push(tf);
                    face_pieces[*fi].push(tf);
                }
                // side faces: one face per maximal run of boundary segments shared with the same neighbour cell (a face per segment
                // would leave short faces at the ends of the cells, highly skewed); segments on the band boundary take the old side faces
                let n = lp.len();
                let nbr = |t: usize| -> Option<usize> { seg_cell.get(&(lp[(t + 1) % n], lp[t])).copied() };
                let t0 = (0..n).find(|&t| nbr(t).is_none() || nbr(t) != nbr((t + n - 1) % n)).unwrap_or(0);
                let mut t = 0;
                while t < n {
                    let s0 = (t0 + t) % n;
                    let o = nbr(s0);
                    let mut run = vec![lp[s0]];
                    let mut e = t;
                    loop {
                        run.push(lp[(t0 + e + 1) % n]);
                        e += 1;
                        if e >= n || o.is_none() || nbr((t0 + e) % n) != o {
                            break;
                        }
                    }
                    t = e;
                    let (a, c) = (run[0], *run.last().unwrap());
                    let Some(gj) = o else {
                        let key = (u32::MAX, gi as u32, a, c);
                        if let Some(gs) = pl.outer.get(&ek(pid[a as usize], pid[c as usize])) {
                            for &f in gs {
                                let fc = &mut mesh.faces[f as usize];
                                if old_cells.contains(&fc.owner) {
                                    fc.owner = ci;
                                } else if old_cells.contains(&fc.neigh) {
                                    fc.neigh = ci;
                                }
                                mesh.cells[ci as usize].faces.push(f);
                            }
                            side.insert(key, NONE);
                        } else {
                            // open: no neighbour and no old side face
                            mesh.faces.push(Face { verts: vec![pid[c as usize], pid[a as usize], bot[a as usize], bot[c as usize]], owner: ci, neigh: NONE, patch: INTERNAL });
                            let f = mesh.faces.len() as u32 - 1;
                            mesh.cells[ci as usize].faces.push(f);
                            side.insert(key, f);
                        }
                        continue;
                    };
                    let (x, y) = ek(a, c);
                    let key = ((gi as u32).min(gj as u32), (gi as u32).max(gj as u32), x, y);
                    if let Some(&f) = side.get(&key) {
                        mesh.faces[f as usize].neigh = ci;
                        mesh.cells[ci as usize].faces.push(f);
                        continue;
                    }
                    let mut vs: Vec<u32> = run.iter().rev().map(|&v| pid[v as usize]).collect();
                    vs.extend(run.iter().map(|&v| bot[v as usize]));
                    mesh.faces.push(Face { verts: vs, owner: ci, neigh: NONE, patch: INTERNAL });
                    let f = mesh.faces.len() as u32 - 1;
                    mesh.cells[ci as usize].faces.push(f);
                    side.insert(key, f);
                }
                for &k in g {
                    let vs: Vec<u32> = ploop[k].iter().map(|&v| bot[v as usize]).collect();
                    let core = pl.core[ar.pieces[k].0];
                    mesh.faces.push(Face { verts: vs, owner: core, neigh: ci, patch: INTERNAL });
                    let f = mesh.faces.len() as u32 - 1;
                    mesh.cells[core as usize].faces.push(f);
                    mesh.cells[ci as usize].faces.push(f);
                    st.pieces += 1;
                    let pa = loop_area(&ar.pts, &ploop[k]).abs() / (h * h);
                    st.piece_area_min = st.piece_area_min.min(pa);
                    if pa < 0.01 {
                        st.pieces_tiny += 1;
                    }
                }
            }
            st.rebuild_open += side.values().filter(|&&f| f != NONE && mesh.faces[f as usize].neigh == NONE).count();
            for &qi in &b.quads {
                removed_q[qi] = true;
            }
        } else {
            // pillow side faces: split points of the old shell edges
            let mut medge: HashMap<(u32, u32), (u32, Vec<u32>)> = HashMap::new();
            for (&(a, c), sp) in &ar.osplit {
                medge.insert(ek(pid[a as usize], pid[c as usize]), (pid[a as usize], sp.iter().map(|x| pid[x.1 as usize]).collect()));
            }
            let mesh = &mut hc.mesh;
            let sh = &mut hc.shell;
            let bq: HashSet<u32> = b.quads.iter().map(|&q| sh.mesh_face[q]).collect();
            let mut seen: HashSet<u32> = HashSet::new();
            for &qi in &b.quads {
                let c = mesh.faces[sh.mesh_face[qi] as usize].owner as usize;
                for &g in &mesh.cells[c].faces.clone() {
                    if bq.contains(&g) || !seen.insert(g) {
                        continue;
                    }
                    let vs = &mesh.faces[g as usize].verts;
                    let mut out: Vec<u32> = Vec::with_capacity(vs.len() + 4);
                    let mut hit = false;
                    for k in 0..vs.len() {
                        let (x, y) = (vs[k], vs[(k + 1) % vs.len()]);
                        out.push(x);
                        if let Some((from, sp)) = medge.get(&ek(x, y)) {
                            if *from == x {
                                out.extend(sp.iter());
                            } else {
                                out.extend(sp.iter().rev());
                            }
                            hit = true;
                        }
                    }
                    if hit {
                        mesh.faces[g as usize].verts = out;
                        st.split_sides += 1;
                    }
                }
            }
            // pillow tops: pieces
            let pid_av: HashMap<u32, u32> = ar.sid_av.iter().map(|(&s, &av)| (sh.mesh_pid[s as usize], av)).collect();
            let mut by_q: Vec<Vec<usize>> = vec![Vec::new(); b.quads.len()];
            for (k, p) in ar.pieces.iter().enumerate() {
                by_q[p.0].push(k);
            }
            for (k, &qi) in b.quads.iter().enumerate() {
                let f = sh.mesh_face[qi] as usize;
                let orig: Vec<P2> = mesh.faces[f].verts.iter().map(|v| ar.pts[pid_av[v] as usize]).collect();
                let rev = overlay::area(&orig) < 0.0;
                let (owner, neigh, patch) = (mesh.faces[f].owner, mesh.faces[f].neigh, mesh.faces[f].patch);
                for (n, &pk) in by_q[k].iter().enumerate() {
                    let (_, nf, lp) = &ar.pieces[pk];
                    let mut vs: Vec<u32> = lp.iter().map(|&v| pid[v as usize]).collect();
                    if rev {
                        vs.reverse();
                    }
                    let fid = if n == 0 {
                        mesh.faces[f].verts = vs;
                        f as u32
                    } else {
                        mesh.faces.push(Face { verts: vs, owner, neigh, patch });
                        mesh.cells[owner as usize].faces.push(mesh.faces.len() as u32 - 1);
                        mesh.faces.len() as u32 - 1
                    };
                    face_pieces[*nf].push(fid);
                    st.pieces += 1;
                    let pa = loop_area(&ar.pts, lp) / (h * h);
                    st.piece_area_min = st.piece_area_min.min(pa);
                    if pa < 0.01 {
                        st.pieces_tiny += 1;
                    }
                }
                let cell = &mut mesh.cells[owner as usize];
                if cell.hex.take().is_some() {
                    mesh.stats.hex_cells = mesh.stats.hex_cells.saturating_sub(1);
                    mesh.stats.poly_cells += 1;
                    st.pillow_polys += 1;
                }
                removed_q[qi] = true;
            }
        }
        // new shell faces (shell orientation: counter-clockwise in the chart when the old quads were) and their hanging points
        for (fi, f) in nm.faces.iter().enumerate() {
            let mut sv: Vec<u32> = f.iter().map(|&v| nm_sid[v as usize]).collect();
            if ar.sign < 0.0 {
                sv.reverse();
            }
            let a = loop_area(&nm.pts, f);
            st.face_area_min = st.face_area_min.min(a / (h * h));
            st.faces += 1;
            st.max_verts = st.max_verts.max(f.len());
            if f.len() == 4 {
                st.faces_quad += 1;
            } else {
                st.faces_poly += 1;
            }
            for k in 0..f.len() {
                let (va, vc) = (f[k], f[(k + 1) % f.len()]);
                let (aa, ac) = (ar.nm_av[va as usize], ar.nm_av[vc as usize]);
                let key = ek(aa, ac);
                if let Some(sp) = ar.nsplit.get(&key) {
                    // ordered from the smaller arrangement id; re-order from the smaller shell id
                    let (sa, sc) = (nm_sid[va as usize], nm_sid[vc as usize]);
                    let from_sa = if aa < ac { sa } else { sc };
                    let mut pts_on: Vec<u32> = sp.iter().map(|x| pid[x.1 as usize]).collect();
                    if from_sa != sa.min(sc) {
                        pts_on.reverse();
                    }
                    hang.entry(ek(sa, sc)).or_insert(pts_on);
                }
            }
            polys.push((sv, std::mem::take(&mut face_pieces[fi])));
        }
    }
    // core faces along split core-boundary edges get the split points
    if !bsplit.is_empty() {
        for f in hc.mesh.faces.iter_mut() {
            let vs = &f.verts;
            if vs.len() < 3 || !(0..vs.len()).any(|k| bsplit.contains_key(&ek(vs[k], vs[(k + 1) % vs.len()]))) {
                continue;
            }
            let mut out: Vec<u32> = Vec::with_capacity(vs.len() + 4);
            for k in 0..vs.len() {
                let (x, y) = (vs[k], vs[(k + 1) % vs.len()]);
                out.push(x);
                if let Some((from, sp)) = bsplit.get(&ek(x, y)) {
                    if *from == x {
                        out.extend(sp.iter());
                    } else {
                        out.extend(sp.iter().rev());
                    }
                    st.split_sides += 1;
                }
            }
            f.verts = out;
        }
    }
    // compaction of the shell: removed quads and old interior band vertices
    let sh = &mut hc.shell;
    let nv = sh.pts.len();
    let mut map: Vec<u32> = vec![u32::MAX; nv];
    let mut k = 0u32;
    for (i, m) in map.iter_mut().enumerate() {
        if i >= nv0 || !removed_v[i] {
            *m = k;
            k += 1;
        }
    }
    st.shell_removed = nv - k as usize;
    let keep = |i: usize| i >= nv0 || !removed_v[i];
    let filt = |v: &Vec<V3>| -> Vec<V3> { v.iter().enumerate().filter(|(i, _)| keep(*i)).map(|(_, x)| *x).collect() };
    sh.pts = filt(&sh.pts);
    sh.nrm = filt(&sh.nrm);
    sh.wall = filt(&sh.wall);
    sh.tri = sh.tri.iter().enumerate().filter(|(i, _)| keep(*i)).map(|(_, x)| *x).collect();
    sh.mesh_pid = sh.mesh_pid.iter().enumerate().filter(|(i, _)| keep(*i)).map(|(_, x)| *x).collect();
    let mut quads = Vec::new();
    let mut mfaces = Vec::new();
    for (qi, q) in sh.quads.iter().enumerate() {
        if !removed_q[qi] {
            quads.push(q.map(|v| map[v as usize]));
            mfaces.push(sh.mesh_face[qi]);
        }
    }
    sh.quads = quads;
    sh.mesh_face = mfaces;
    for (sv, pf) in polys {
        sh.polys.push(sv.into_iter().map(|v| map[v as usize]).collect());
        sh.poly_faces.push(pf);
    }
    let mut hang: Vec<((u32, u32), Vec<u32>)> = hang.into_iter().collect();
    hang.sort_by_key(|x| x.0);
    for ((a, c), p) in hang {
        let (ma, mc) = (map[a as usize], map[c as usize]);
        let p = if ma < mc { p } else { p.into_iter().rev().collect() };
        sh.hang.insert(ek(ma, mc), p);
    }
    for (v, f) in feet {
        if map[v as usize] != u32::MAX {
            sh.foot.insert(map[v as usize], f);
        }
    }
    st.station_cols = sh.foot.len();
    if st.rebuilt > 0 {
        compact_mesh(hc);
    }
    debug_assert!(hc.mesh.faces.iter().all(|f| f.owner != NONE));
    hc.mesh.update_volume_stats();
    st.seconds = t0.elapsed().as_secs_f64();
    st
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cutmesh::CutMesh;
    use crate::edgeband::tests::{core, cube, wedge};

    /// Cells whose faces (outward: owner order, reversed for the neighbour) do not use every edge exactly once in each direction.
    fn open_cells(m: &CutMesh) -> usize {
        let mut cf: Vec<Vec<(u32, bool)>> = vec![Vec::new(); m.cells.len()];
        for (fi, f) in m.faces.iter().enumerate() {
            cf[f.owner as usize].push((fi as u32, true));
            if f.neigh != NONE {
                cf[f.neigh as usize].push((fi as u32, false));
            }
        }
        let mut bad = 0;
        for fl in &cf {
            let mut cnt: HashMap<(u32, u32), i32> = HashMap::new();
            for &(fi, own) in fl {
                let v = &m.faces[fi as usize].verts;
                let n = v.len();
                for k in 0..n {
                    let (a, b) = if own { (v[k], v[(k + 1) % n]) } else { (v[(k + 1) % n], v[k]) };
                    *cnt.entry((a, b)).or_default() += 1;
                }
            }
            if cnt.iter().any(|(&(a, b), &c)| c != 1 || cnt.get(&(b, a)) != Some(&1)) {
                bad += 1;
            }
        }
        bad
    }

    fn area_vec(p: &[V3]) -> V3 {
        let c = p.iter().fold([0.0; 3], |s, x| add(s, mul(*x, 1.0 / p.len() as f64)));
        let mut a = [0.0; 3];
        for i in 0..p.len() {
            let (u, v) = (sub(p[i], c), sub(p[(i + 1) % p.len()], c));
            a = add(a, mul([u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]], 0.5));
        }
        a
    }

    /// Shell after E3: closed 2-manifold of quads and polygons, every polygon tiled by its pieces (area vectors agree), pieces carry the
    /// hanging points of the polygon edges.
    fn check_shell(hc: &HexCore) {
        let sh = &hc.shell;
        let mut ec: HashMap<(u32, u32), usize> = HashMap::new();
        let faces: Vec<Vec<u32>> = sh.quads.iter().map(|q| qloop(*q)).chain(sh.polys.iter().cloned()).collect();
        for f in &faces {
            for k in 0..f.len() {
                *ec.entry(ek(f[k], f[(k + 1) % f.len()])).or_default() += 1;
            }
        }
        let bad = ec.values().filter(|&&c| c != 2).count();
        assert_eq!(bad, 0, "shell edges not shared by exactly two faces");
        for (pi, f) in sh.polys.iter().enumerate() {
            let pv: Vec<V3> = f.iter().map(|&v| sh.pts[v as usize]).collect();
            let a = area_vec(&pv);
            let mut s = [0.0; 3];
            let mut on: HashSet<u32> = HashSet::new();
            for &fi in &sh.poly_faces[pi] {
                let fv = &hc.mesh.faces[fi as usize].verts;
                on.extend(fv.iter().copied());
                // mesh faces are the reverse of the shell orientation
                s = sub(s, area_vec(&fv.iter().map(|&v| hc.mesh.points[v as usize]).collect::<Vec<_>>()));
            }
            assert!(norm(sub(a, s)) < 1e-6 * norm(a), "poly {pi}: pieces {s:?} vs face {a:?}");
            for k in 0..f.len() {
                if let Some(hp) = sh.hang.get(&ek(f[k], f[(k + 1) % f.len()])) {
                    assert!(hp.iter().all(|x| on.contains(x)), "hanging points of poly {pi} missing in its pieces");
                }
            }
        }
    }

    /// E3 on a sharp wedge (164 deg turn): the trailing-edge band is applied, the core stays closed and valid, and the fan is regular:
    /// at every station inside the band the spokes (shell vertices whose foot is on the edge) are equally spaced in angle.
    #[test]
    fn wedge_apply() {
        let tris = wedge(16.0, 1.0, 1.2);
        let (mut hc, delta) = core(&tris, [-1.4, -1.1, -0.85], 2.2, 6);
        let vol0 = hc.mesh.stats.volume;
        let st = apply(&mut hc, &tris, 60.0, &E3Options::default());
        assert!(st.rebuilt == st.bands && st.rebuild_open == 0, "rebuilt {} of {} bands, open {}", st.rebuilt, st.bands, st.rebuild_open);
        println!("{}", st.json());
        assert!(st.bands >= 1, "skipped {:?}", st.skipped);
        assert_eq!(open_cells(&hc.mesh), 0);
        assert_eq!(hc.mesh.stats.n_nonpositive_cells, 0);
        assert!((hc.mesh.stats.volume - vol0).abs() < 1e-3 * vol0, "volume {} -> {}", vol0, hc.mesh.stats.volume);
        check_shell(&hc);
        // regular fans
        let mut st_: HashMap<i64, Vec<f64>> = HashMap::new();
        let sh = &hc.shell;
        for i in 0..sh.pts.len() {
            let w = sh.wall[i];
            if w[0].abs() < 1e-9 && w[2].abs() < 1e-9 && w[1].abs() < 0.35 {
                let r = sub(sh.pts[i], w);
                st_.entry((w[1] * 1e9).round() as i64).or_default().push(r[2].atan2(r[0]));
            }
        }
        let mut checked = 0;
        for (_, mut a) in st_ {
            a.sort_by(|x, y| x.total_cmp(y));
            if a.len() < 3 {
                continue;
            }
            let d: Vec<f64> = a.windows(2).map(|w| w[1] - w[0]).collect();
            let (lo, hi) = d.iter().fold((f64::INFINITY, 0.0f64), |m, &x| (m.0.min(x), m.1.max(x)));
            assert!(hi - lo < 1e-6 * hi, "uneven fan sectors {d:?}");
            checked += 1;
        }
        println!("regular fan stations: {checked}");
        assert!(checked >= 10, "only {checked} stations checked (delta {delta})");
    }

    /// E4: boundary layers over the wedge with its bands applied: closed cells, conforming faces, no invalid band cell, one wall node per station.
    #[test]
    fn wedge_layers() {
        use crate::layers::{build, fit_dy0, Columns, LayerOptions};
        let tris = wedge(16.0, 1.0, 1.2);
        let (mut hc, delta) = core(&tris, [-1.4, -1.1, -0.85], 2.2, 6);
        let st = apply(&mut hc, &tris, 60.0, &E3Options::default());
        assert!(st.rebuilt == st.bands && st.rebuild_open == 0, "rebuilt {} of {} bands, open {}", st.rebuilt, st.bands, st.rebuild_open);
        assert!(st.bands >= 1 && st.station_cols > 0, "{}", st.json());
        let n = 8;
        let opt = LayerOptions { features: false, cont: 0, cont_rings: 3, zip: false, n, dy0: fit_dy0(delta, n, 1.2), growth: 1.2, snap: 0.4, repair_sj: 0.05, columns: Columns::Harmonic, smooth_sweeps: 25, hg_k: 8.0, feature_angle: 60.0, edge_nodes: true, phong: true, fan_bend: false };
        let lm = build(&hc, &tris, &opt);
        println!("{}", lm.stats.json());
        assert_eq!(lm.stats.band_polys, hc.shell.polys.len());
        assert_eq!(lm.stats.orient_mismatch + lm.stats.nonmanifold, 0);
        assert_eq!(lm.mesh.stats.orphan_faces, 0);
        assert_eq!(open_cells(&lm.mesh), 0);
        assert_eq!(lm.stats.band_nonpos, 0);
        // the columns of one station share their wall node, columns of different stations do not
        let sh = &hc.shell;
        let mut by_foot: HashMap<[u64; 3], u32> = HashMap::new();
        let mut nodes: HashMap<u32, [u64; 3]> = HashMap::new();
        for (&i, f) in &sh.foot {
            let w = lm.nodes[i as usize * (n + 1)];
            let key = f.map(|x| x.to_bits());
            assert_eq!(*by_foot.entry(key).or_insert(w), w, "station split over two wall nodes");
            assert_eq!(*nodes.entry(w).or_insert(key), key, "two stations on one wall node");
        }
        println!("stations: {}", by_foot.len());
    }

    /// E3 on a box: the edge bands that do not share quads (corners are a later stage) are applied; core closed and valid.
    #[test]
    fn box_apply() {
        let tris = cube(-0.5, 0.5);
        let (mut hc, _) = core(&tris, [-1.0; 3], 2.0, 5);
        let st = apply(&mut hc, &tris, 60.0, &E3Options::default());
        assert!(st.rebuilt == st.bands && st.rebuild_open == 0, "rebuilt {} of {} bands, open {}", st.rebuilt, st.bands, st.rebuild_open);
        println!("{}", st.json());
        assert!(st.bands >= 4, "skipped {:?}", st.skipped);
        assert!(st.skipped.iter().all(|s| s.1 == "overlaps another band"), "{:?}", st.skipped);
        assert_eq!(open_cells(&hc.mesh), 0);
        assert_eq!(hc.mesh.stats.n_nonpositive_cells, 0);
        check_shell(&hc);
    }
}
