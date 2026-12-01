//! Finer boundary-layer fans at sharp convex edges, inside the layers (the shell and the pillow stay as they are).
//!
//! The spokes of a fan are the columns whose wall node is an edge node; their number is set by the shell (one per shell vertex in the normal cone
//! of the edge), so a thin trailing edge gets sectors of ~30 deg and its layer surfaces are polygons. Advancing-layer meshers define the fan from the
//! wall instead: one marching direction per small sector angle (Aubry & Loehner 2008; Pointwise T-Rex). This pass does that within the existing
//! layer mesh, after all other layer steps:
//!
//! * a shell edge `(a, b)` whose two columns share their wall node `N` and whose first-layer directions differ by more than `max_deg` gets `m - 1`
//!   sub-columns (levels 1 .. `n - 1`), on the arcs about `N` between the nodes of `a` and `b` (directions by slerp, radii interpolated);
//!   `m = ceil(angle / max_deg)`, the same along each row of quads (largest of the row), at most 8;
//! * a quad with exactly two opposite such edges is split into `m` sub-sectors in every layer but the last (the same collapsed-hexahedron cells
//!   as the layer step builds, so SU2 gets native prisms / pyramids / hexahedra); a quad with other patterns keeps its cells, whose faces towards
//!   split edges are divided into the matching pieces and whose layer faces carry the sub-column points on those edges (hanging nodes, as on 2:1
//!   octree faces, so the cells stay closed);
//! * the last layer is the transition to the unchanged shell: one polyhedron per quad whose bottom / sides carry the sub-column nodes.
//!
//! Faces are rebuilt only around the changed cells and matched by vertex sets; if any face does not match, the pass leaves the mesh unchanged.

use crate::cutmesh::{Cell, Face, Map, INTERNAL, NONE};
use crate::hexcore::HexCore;
use crate::layers::LayerMesh;

type V3 = [f64; 3];

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}

#[derive(Clone, Debug, Default)]
pub struct FanRefineStats {
    pub split_edges: usize,
    pub split_quads: usize,
    pub end_quads: usize,
    /// quads with one split edge, meshed as a triangle fan
    pub fan_quads: usize,
    pub new_points: usize,
    pub new_cells: usize,
    pub dropped_quads: usize,
    pub mismatches: usize,
    pub applied: bool,
}

impl FanRefineStats {
    pub fn json(&self) -> String {
        format!(
            "{{\"split_edges\": {}, \"split_quads\": {}, \"end_quads\": {}, \"fan_quads\": {}, \"new_points\": {}, \"new_cells\": {}, \"dropped_quads\": {}, \"mismatches\": {}, \"applied\": {}}}",
            self.split_edges, self.split_quads, self.end_quads, self.fan_quads, self.new_points, self.new_cells, self.dropped_quads, self.mismatches, self.applied
        )
    }
}

/// Column reference: an original column (shell vertex) or sub-column `j` (1..m-1, counted from the smaller shell id) of a split edge.
#[derive(Clone, Copy)]
enum ColRef {
    Orig(usize),
    Sub((u32, u32), usize),
}

fn dedup(mut v: Vec<u32>) -> Option<Vec<u32>> {
    let mut t = 0;
    while t < v.len() && v.len() > 1 {
        if v[t] == v[(t + 1) % v.len()] {
            v.remove(t);
        } else {
            t += 1;
        }
    }
    (v.len() >= 3).then_some(v)
}

fn key(v: &[u32]) -> Vec<u32> {
    let mut k = v.to_vec();
    k.sort_unstable();
    k
}

/// One rebuilt cell: outward faces, layer (1 = wall), size, hexahedron corners / SU2 native element.
struct NewCell {
    faces: Vec<Vec<u32>>,
    layer: u8,
    hex: Option<[u32; 8]>,
    native: Option<(u8, [u32; 8])>,
}

pub fn refine_fans(hc: &HexCore, lm: &mut LayerMesh, max_deg: f64) -> FanRefineStats {
    let mut st = FanRefineStats::default();
    let sh = &hc.shell;
    let nv = sh.pts.len();
    let n = lm.stats.layers;
    if n < 2 || lm.nodes.len() != nv * (n + 1) {
        return st;
    }
    // quad-cell pass: not defined on the band polygons of `edgeshell` (MANTLE_E3)
    if !sh.polys.is_empty() {
        return st;
    }
    let kt = n - 1;
    let nodes = lm.nodes.clone();
    let node = |i: usize, k: usize| nodes[i * (n + 1) + k];
    let ekey = |a: usize, b: usize| (a.min(b) as u32, a.max(b) as u32);
    let pts0 = lm.mesh.points.clone();
    let p = |id: u32| pts0[id as usize];
    // candidate edges: shared wall node, distinct columns, first-layer directions apart by more than max_deg
    let cmax = max_deg.to_radians().cos();
    let mut cand: Map<(u32, u32), usize> = Map::default();
    for q in &sh.quads {
        for t in 0..4 {
            let (a, b) = (q[t] as usize, q[(t + 1) % 4] as usize);
            if a == b || cand.contains_key(&ekey(a, b)) || node(a, 0) != node(b, 0) {
                continue;
            }
            if (1..=n).any(|k| node(a, k) == node(b, k)) {
                continue;
            }
            let w = p(node(a, 0));
            let (u0, u1) = (sub(p(node(a, 1)), w), sub(p(node(b, 1)), w));
            let (l0, l1) = (norm(u0), norm(u1));
            if l0 < 1e-300 || l1 < 1e-300 {
                continue;
            }
            let c = (dot(u0, u1) / (l0 * l1)).clamp(-1.0, 1.0);
            if c < cmax {
                let m = ((c.acos() / max_deg.to_radians()).ceil() as usize).clamp(2, 8);
                cand.insert(ekey(a, b), m);
            }
        }
    }
    if cand.is_empty() {
        return st;
    }
    // layer cells by vertex set
    let first = lm.mesh.cells.len() - lm.cell_layer.len();
    let mut cell_of: Map<Vec<u32>, u32> = Map::default();
    for c in first..lm.mesh.cells.len() {
        let mut vs: Vec<u32> = lm.mesh.cells[c].faces.iter().flat_map(|&f| lm.mesh.faces[f as usize].verts.iter().copied()).collect();
        vs.sort_unstable();
        vs.dedup();
        cell_of.insert(vs, c as u32);
    }
    let lu = |q: &[u32; 4], k: usize| -> ([u32; 4], [u32; 4]) { (q.map(|i| node(i as usize, k - 1)), q.map(|i| node(i as usize, k))) };
    let find = |q: &[u32; 4], k: usize| -> Option<u32> {
        let (l, u) = lu(q, k);
        let mut vs: Vec<u32> = l.iter().chain(u.iter()).copied().collect();
        vs.sort_unstable();
        vs.dedup();
        cell_of.get(&vs).copied()
    };
    // quads touching candidate edges must have all their cells intact (not merged); otherwise their edges are dropped
    let on = |q: &[u32; 4], cand: &Map<(u32, u32), usize>| -> [bool; 4] { std::array::from_fn(|t| cand.contains_key(&ekey(q[t] as usize, q[(t + 1) % 4] as usize))) };
    loop {
        let mut drop: Vec<(u32, u32)> = Vec::new();
        for q in &sh.quads {
            let o = on(q, &cand);
            if o.iter().any(|&x| x) && (1..=n).any(|k| find(q, k).is_none()) {
                for t in 0..4 {
                    if o[t] {
                        drop.push(ekey(q[t] as usize, q[(t + 1) % 4] as usize));
                    }
                }
                st.dropped_quads += 1;
            }
        }
        if drop.is_empty() {
            break;
        }
        for k in drop {
            cand.remove(&k);
        }
    }
    if cand.is_empty() {
        return st;
    }
    // rows: one m per chain of split quads
    let split_quad = |o: &[bool; 4]| -> Option<usize> {
        if o[0] && o[2] && !o[1] && !o[3] {
            Some(0)
        } else if o[1] && o[3] && !o[0] && !o[2] {
            Some(1)
        } else {
            None
        }
    };
    {
        let mut ks: Vec<(u32, u32)> = cand.keys().copied().collect();
        ks.sort_unstable();
        let id: Map<(u32, u32), usize> = ks.iter().enumerate().map(|(i, &k)| (k, i)).collect();
        let mut par: Vec<usize> = (0..ks.len()).collect();
        fn fnd(p: &mut [usize], mut x: usize) -> usize {
            while p[x] != x {
                p[x] = p[p[x]];
                x = p[x];
            }
            x
        }
        for q in &sh.quads {
            let o = on(q, &cand);
            if let Some(r) = split_quad(&o) {
                let e0 = id[&ekey(q[r] as usize, q[r + 1] as usize)];
                let e1 = id[&ekey(q[r + 2] as usize, q[(r + 3) % 4] as usize)];
                let (a, b) = (fnd(&mut par, e0), fnd(&mut par, e1));
                if a != b {
                    par[a.max(b)] = a.min(b);
                }
            }
        }
        let mut mm: Map<usize, usize> = Map::default();
        for (i, k) in ks.iter().enumerate() {
            let r = fnd(&mut par, i);
            let e = mm.entry(r).or_insert(0);
            *e = (*e).max(cand[k]);
        }
        for (i, k) in ks.iter().enumerate() {
            let r = fnd(&mut par, i);
            cand.insert(*k, mm[&r]);
        }
    }
    st.split_edges = cand.len();
    // sub-column points
    let mut subp: Map<(u32, u32), Vec<Vec<u32>>> = Map::default();
    let mut newpts: Vec<V3> = Vec::new();
    let np0 = lm.mesh.points.len();
    {
        let mut ks: Vec<(u32, u32)> = cand.keys().copied().collect();
        ks.sort_unstable();
        for e in ks {
            let m = cand[&e];
            let (a, b) = (e.0 as usize, e.1 as usize);
            let w = p(node(a, 0));
            let mut per: Vec<Vec<u32>> = vec![Vec::new(); m - 1];
            for k in 1..=kt {
                let (u0, u1) = (sub(p(node(a, k)), w), sub(p(node(b, k)), w));
                let (l0, l1) = (norm(u0), norm(u1));
                let (d0, d1) = ([u0[0] / l0, u0[1] / l0, u0[2] / l0], [u1[0] / l1, u1[1] / l1, u1[2] / l1]);
                let th = dot(d0, d1).clamp(-1.0, 1.0).acos();
                for j in 1..m {
                    let t = j as f64 / m as f64;
                    let (ca, cb) = if th > 1e-9 { (((1.0 - t) * th).sin() / th.sin(), (t * th).sin() / th.sin()) } else { (1.0 - t, t) };
                    let r = (1.0 - t) * l0 + t * l1;
                    let x = [0, 1, 2].map(|c| w[c] + r * (ca * d0[c] + cb * d1[c]));
                    per[j - 1].push((np0 + newpts.len()) as u32);
                    newpts.push(x);
                }
            }
            subp.insert(e, per);
        }
    }
    st.new_points = newpts.len();
    // point id of a column at level k (sub-columns: wall node at level 0, own points up to kt)
    let lev = |c: ColRef, k: usize| -> u32 {
        match c {
            ColRef::Orig(i) => node(i, k),
            ColRef::Sub(e, j) => {
                if k == 0 {
                    node(e.0 as usize, 0)
                } else {
                    subp[&e][j - 1][k - 1]
                }
            }
        }
    };
    // columns along edge a -> b: a, sub-columns, b
    let seq = |a: usize, b: usize| -> Vec<ColRef> {
        let e = ekey(a, b);
        let mut v = vec![ColRef::Orig(a)];
        if let Some(&m) = cand.get(&e) {
            for j in 1..m {
                v.push(ColRef::Sub(e, if (a as u32) == e.0 { j } else { m - j }));
            }
        }
        v.push(ColRef::Orig(b));
        v
    };
    // new cell definitions per affected quad
    let mut repl: Vec<(u32, Vec<NewCell>)> = Vec::new();
    for q in &sh.quads {
        let o = on(q, &cand);
        if !o.iter().any(|&x| x) {
            continue;
        }
        let qv = q.map(|i| i as usize);
        // pieces of the quad in the layers below the transition (corner lists in shell orientation; triangles repeat their last corner):
        // two opposite split edges -> m strips (a triangle-fan template for one split edge was tried: 33 inverted cells on the M6)
        let pieces: Option<([usize; 4], Vec<[ColRef; 4]>)> = if let Some(r) = split_quad(&o) {
            st.split_quads += 1;
            let v: [usize; 4] = std::array::from_fn(|t| qv[(r + t) % 4]);
            let (sa, sb) = (seq(v[0], v[1]), seq(v[3], v[2]));
            Some((v, (0..sa.len() - 1).map(|j| [sa[j], sa[j + 1], sb[j + 1], sb[j]]).collect()))
        } else {
            None
        };
        if let Some((v, pcs)) = pieces {
            for k in 1..=kt {
                let mut cells = Vec::with_capacity(pcs.len());
                for c in &pcs {
                    let c = *c;
                    let (l, u) = (c.map(|x| lev(x, k - 1)), c.map(|x| lev(x, k)));
                    let faces: Vec<Vec<u32>> = crate::layers::hex_faces_pub(l, u).into_iter().map(|(_, f)| f).collect();
                    let (hex, native) = crate::layers::cell_kind_pub(l, u);
                    cells.push(NewCell { faces, layer: k as u8, hex, native });
                }
                repl.push((find(q, k).unwrap(), cells));
            }
            // transition (last layer)
            let u: Vec<u32> = v.iter().map(|&i| node(i, n)).collect();
            let mut faces: Vec<Vec<u32>> = Vec::new();
            for c in &pcs {
                if let Some(f) = dedup(c.iter().rev().map(|&x| lev(x, kt)).collect()) {
                    faces.push(f);
                }
            }
            if let Some(f) = dedup(u.clone()) {
                faces.push(f);
            }
            for t in 0..4 {
                let mut f: Vec<u32> = seq(v[t], v[(t + 1) % 4]).iter().map(|&x| lev(x, kt)).collect();
                f.push(u[(t + 1) % 4]);
                f.push(u[t]);
                if let Some(f) = dedup(f) {
                    faces.push(f);
                }
            }
            repl.push((find(q, n).unwrap(), vec![NewCell { faces, layer: n as u8, hex: None, native: None }]));
        } else {
            st.end_quads += 1;
            // layer surface of the quad at level k with the sub-column points of its split edges (levels 1..kt), shell orientation
            let ring = |k: usize| -> Vec<u32> {
                let mut f = Vec::new();
                for t in 0..4 {
                    let s = seq(qv[t], qv[(t + 1) % 4]);
                    let inner = if (1..=kt).contains(&k) { s.len() - 1 } else { 1 };
                    for x in &s[..inner] {
                        f.push(lev(*x, k));
                    }
                }
                f
            };
            for k in 1..=n {
                let (l, u) = lu(q, k);
                let mut faces: Vec<Vec<u32>> = Vec::new();
                if let Some(f) = dedup(ring(k - 1).into_iter().rev().collect()) {
                    faces.push(f);
                }
                if let Some(f) = dedup(ring(k)) {
                    faces.push(f);
                }
                for t in 0..4 {
                    let (a, b) = (qv[t], qv[(t + 1) % 4]);
                    if !o[t] {
                        if let Some(f) = dedup(vec![l[t], l[(t + 1) % 4], u[(t + 1) % 4], u[t]]) {
                            faces.push(f);
                        }
                        continue;
                    }
                    let s = seq(a, b);
                    if k <= kt {
                        for j in 0..s.len() - 1 {
                            if let Some(f) = dedup(vec![lev(s[j], k - 1), lev(s[j + 1], k - 1), lev(s[j + 1], k), lev(s[j], k)]) {
                                faces.push(f);
                            }
                        }
                    } else {
                        let mut f: Vec<u32> = s.iter().map(|&x| lev(x, kt)).collect();
                        f.push(u[(t + 1) % 4]);
                        f.push(u[t]);
                        if let Some(f) = dedup(f) {
                            faces.push(f);
                        }
                    }
                }
                let (hex, native) = if o.iter().any(|&x| x) { (None, None) } else { crate::layers::cell_kind_pub(l, u) };
                repl.push((find(q, k).unwrap(), vec![NewCell { faces, layer: k as u8, hex, native }]));
            }
        }
    }
    // --- rebuild
    let backup = (lm.mesh.points.len(), lm.mesh.faces.clone(), lm.mesh.cells.clone(), lm.mesh.native.clone(), lm.cell_layer.clone());
    let mesh = &mut lm.mesh;
    mesh.points.extend_from_slice(&newpts);
    let mut in_a = vec![false; mesh.cells.len()];
    for (c, _) in &repl {
        in_a[*c as usize] = true;
    }
    // faces between the region and the rest (or the boundary): key -> (other cell or NONE, patch, verts as the other cell / boundary sees them,
    // whether the region cell owned it)
    let mut border: Map<Vec<u32>, (u32, u8, Vec<u32>, bool)> = Map::default();
    let mut removed = vec![false; mesh.faces.len()];
    for (f, fc) in mesh.faces.iter().enumerate() {
        let oa = in_a[fc.owner as usize];
        let na = fc.neigh != NONE && in_a[fc.neigh as usize];
        if !oa && !na {
            continue;
        }
        removed[f] = true;
        if oa && na {
            continue;
        }
        if oa {
            border.insert(key(&fc.verts), (fc.neigh, fc.patch, fc.verts.clone(), true));
        } else {
            border.insert(key(&fc.verts), (fc.owner, fc.patch, fc.verts.clone(), false));
        }
    }
    let mut faces: Vec<Face> = Vec::new();
    let mut pending: Map<Vec<u32>, usize> = Map::default();
    let mut mism = 0usize;
    let mut extra_cells: Vec<(Cell, u8, Option<(u8, [u32; 8])>)> = Vec::new();
    let ncell0 = mesh.cells.len() as u32;
    let mut set_cells: Vec<(u32, Option<[u32; 8]>, Option<(u8, [u32; 8])>)> = Vec::new();
    for (old, cells) in &repl {
        for (j, nc) in cells.iter().enumerate() {
            let cid = if j == 0 { *old } else { ncell0 + extra_cells.len() as u32 };
            if j > 0 {
                let h = mesh.cells[*old as usize].h;
                extra_cells.push((Cell { faces: Vec::new(), hex: nc.hex, h, cut: false, n_orig: 1 }, nc.layer, nc.native));
                st.new_cells += 1;
            } else {
                set_cells.push((cid, nc.hex, nc.native));
            }
            for v in &nc.faces {
                let kk = key(v);
                if let Some((other, patch, ov, region_owned)) = border.remove(&kk) {
                    if region_owned {
                        faces.push(Face { verts: v.clone(), owner: cid, neigh: other, patch });
                    } else {
                        faces.push(Face { verts: ov, owner: other, neigh: cid, patch });
                    }
                } else if let Some(fi) = pending.remove(&kk) {
                    let f = &mut faces[fi];
                    let nn = v.len();
                    let s = f.verts.iter().position(|&x| x == v[0]);
                    if !s.is_some_and(|s| (0..nn).all(|t| f.verts[(s + nn - t) % nn] == v[t])) {
                        mism += 1;
                    }
                    f.neigh = cid;
                } else {
                    pending.insert(kk, faces.len());
                    faces.push(Face { verts: v.clone(), owner: cid, neigh: NONE, patch: INTERNAL });
                }
            }
        }
    }
    mism += border.len() + pending.len();
    st.mismatches = mism;
    if mism > 0 {
        // restore
        let (np, f, c, nat, cl) = backup;
        mesh.points.truncate(np);
        mesh.faces = f;
        mesh.cells = c;
        mesh.native = nat;
        lm.cell_layer = cl;
        return st;
    }
    // compact: kept old faces + new faces; cell face lists rebuilt from owner / neighbour
    let mut all: Vec<Face> = mesh.faces.iter().enumerate().filter(|(f, _)| !removed[*f]).map(|(_, f)| f.clone()).collect();
    all.extend(faces);
    for (cid, hex, native) in &set_cells {
        mesh.cells[*cid as usize].hex = *hex;
        match native {
            Some(x) => {
                mesh.native.insert(*cid, *x);
            }
            None => {
                mesh.native.remove(cid);
            }
        }
    }
    for (c, layer, native) in extra_cells {
        let id = mesh.cells.len() as u32;
        mesh.cells.push(c);
        lm.cell_layer.push(layer);
        if let Some(x) = native {
            mesh.native.insert(id, x);
        }
    }
    for c in mesh.cells.iter_mut() {
        c.faces.clear();
    }
    for (f, fc) in all.iter().enumerate() {
        mesh.cells[fc.owner as usize].faces.push(f as u32);
        if fc.neigh != NONE {
            mesh.cells[fc.neigh as usize].faces.push(f as u32);
        }
    }
    mesh.faces = all;
    mesh.update_volume_stats();
    st.applied = true;
    st
}
