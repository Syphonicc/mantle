//! Finer boundary-layer fans at sharp convex edges, without changing the octree.
//!
//! The shell vertices whose nearest wall point lies on a sharp convex edge become the spokes of that edge's fan. Their number is set by the
//! shell resolution: an edge whose normals turn by `theta` gets about `theta delta / h` spokes, so a thin trailing edge (`theta` near 180 deg)
//! with `h = delta / 2` has about six, and every layer surface around it is a polygon with ~30 deg kinks. Refining the octree there (2:1
//! steps) folds the pillow; instead this pass splits the shell quads of the fan itself:
//!
//! * a shell edge is split in three when both ends are spokes, it runs across the edge (its feet are much closer together than its ends) and
//!   its spokes turn by more than `min_deg`; the new points lie on the shell at a third and two thirds of the turn (slerp of the end
//!   directions about the interpolated foot), so every sector of the fan is cut in three equal angles;
//! * a shell quad with two opposite split edges becomes three strips; a quad with one split edge (the end of a row, where the shell quads stop
//!   being aligned with the edge) becomes the standard four-quad 3-refinement template (two interior points); split patterns that have no
//!   quad template (adjacent or more than two edges) are reduced by un-splitting the edge with the smallest turn, until none is left;
//! * the shell stays a closed, conforming quad mesh, so the layer step is unchanged. The pillow cell above a split quad keeps its single core
//!   face and becomes a polyhedron (its shell side is three or four faces, its side faces get the new edge points), which both OpenFOAM and the
//!   SU2 writer (polyhedron decomposition) accept.

use crate::bvh::Bvh;
use crate::cutmesh::{Face, Map, NONE};
use crate::dexel::Tri;
use crate::fwn::Fwn;
use crate::hexcore::HexCore;
use crate::shell::ShellField;
use crate::wallnormal::WallNormals;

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
fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}
fn unit(a: V3) -> V3 {
    let l = norm(a);
    if l > 1e-300 { scale(a, 1.0 / l) } else { [0.0, 0.0, 1.0] }
}
fn lerp(a: V3, b: V3, t: f64) -> V3 {
    add(scale(a, 1.0 - t), scale(b, t))
}
/// spherical interpolation of two unit vectors
fn slerp(a: V3, b: V3, t: f64) -> V3 {
    let c = dot(a, b).clamp(-1.0, 1.0);
    let th = c.acos();
    if th < 1e-9 {
        return unit(lerp(a, b, t));
    }
    let s = th.sin();
    if s < 1e-9 {
        return unit(lerp(a, b, t));
    }
    unit(add(scale(a, ((1.0 - t) * th).sin() / s), scale(b, (t * th).sin() / s)))
}

#[derive(Clone, Debug, Default)]
pub struct FanSplitStats {
    pub spokes: usize,
    pub split_edges: usize,
    pub strip_quads: usize,
    pub end_quads: usize,
    pub new_points: usize,
    pub unsplit: usize,
}

impl FanSplitStats {
    pub fn json(&self) -> String {
        format!(
            "{{\"spokes\": {}, \"split_edges\": {}, \"strip_quads\": {}, \"end_quads\": {}, \"new_points\": {}, \"unsplit\": {}}}",
            self.spokes, self.split_edges, self.strip_quads, self.end_quads, self.new_points, self.unsplit
        )
    }
}

/// Split the shell quads of the fans at sharp convex edges (crease angle `crease_deg`) whose spokes turn by more than `min_deg`; see the
/// module notes. `hc.shell` must carry the mesh ids.
pub fn split_fans(hc: &mut HexCore, tris: &[Tri], crease_deg: f64, min_deg: f64) -> FanSplitStats {
    let mut st = FanSplitStats::default();
    let nv = hc.shell.pts.len();
    if nv == 0 || hc.shell.mesh_pid.len() != nv {
        return st;
    }
    let bvh = Bvh::new(tris);
    let wn = WallNormals::new(tris, crease_deg);
    let dist: Vec<f64> = (0..nv).map(|i| norm(sub(hc.shell.pts[i], hc.shell.wall[i]))).collect();
    let dref = {
        let mut d = dist.clone();
        d.sort_by(|a, b| a.partial_cmp(b).unwrap());
        d[d.len() / 2].max(1e-300)
    };
    let tol = 1e-4 * dref;
    let spoke: Vec<bool> = crate::tree::par_map(&(0..nv).collect::<Vec<usize>>(), |&i| wn.sharp_within(&bvh, hc.shell.wall[i], tol));
    st.spokes = spoke.iter().filter(|&&s| s).count();
    if st.spokes == 0 {
        return st;
    }
    let sh = &hc.shell;
    let cmin = min_deg.to_radians().cos();
    let ekey = |a: u32, b: u32| (a.min(b), a.max(b));
    // candidate edges with their turn angle (cosine)
    let mut cand: Map<(u32, u32), f64> = Map::default();
    for q in &sh.quads {
        for t in 0..4 {
            let (a, b) = (q[t], q[(t + 1) % 4]);
            let (ia, ib) = (a as usize, b as usize);
            if a == b || !spoke[ia] || !spoke[ib] {
                continue;
            }
            let c = dot(sh.nrm[ia], sh.nrm[ib]);
            let (dw, dp) = (norm(sub(sh.wall[ia], sh.wall[ib])), norm(sub(sh.pts[ia], sh.pts[ib])));
            if c < cmin && dw < 0.5 * dp {
                cand.insert(ekey(a, b), c);
            }
        }
    }
    // reduce to quad patterns that have a template: none, one edge, two opposite edges
    loop {
        let mut drop: Vec<(u32, u32)> = Vec::new();
        for q in &sh.quads {
            let on: [bool; 4] = std::array::from_fn(|t| cand.contains_key(&ekey(q[t], q[(t + 1) % 4])));
            let n = on.iter().filter(|&&x| x).count();
            let ok = n <= 1 || (n == 2 && on[0] == on[2]);
            if ok {
                continue;
            }
            let turn = |t: usize| cand.get(&ekey(q[t], q[(t + 1) % 4])).copied().unwrap_or(1.0);
            if n == 3 {
                // the odd one out: the split edge whose opposite edge is not split
                let t = (0..4).find(|&t| on[t] && !on[(t + 2) % 4]).unwrap();
                drop.push(ekey(q[t], q[(t + 1) % 4]));
            } else if n == 4 {
                // keep the pair with the larger turn (smaller cosine)
                let t = if turn(0) + turn(2) > turn(1) + turn(3) { 0 } else { 1 };
                drop.push(ekey(q[t], q[(t + 1) % 4]));
                drop.push(ekey(q[t + 2], q[(t + 3) % 4]));
            } else {
                // two adjacent edges: drop the one with the smaller turn
                let ts: Vec<usize> = (0..4).filter(|&t| on[t]).collect();
                let t = if turn(ts[0]) >= turn(ts[1]) { ts[0] } else { ts[1] };
                drop.push(ekey(q[t], q[(t + 1) % 4]));
            }
        }
        if drop.is_empty() {
            break;
        }
        for k in drop {
            if cand.remove(&k).is_some() {
                st.unsplit += 1;
            }
        }
    }
    if cand.is_empty() {
        return st;
    }
    st.split_edges = cand.len();
    let fwn = Fwn::new(tris);
    let sf = (hc.rho > 0.0).then(|| ShellField::new(&bvh, &fwn, tris, hc.delta, hc.rho, hc.fillet_k));
    // a point on the shell near x, at distance d from the wall where the shell is the plain offset: (point, wall point, triangle)
    let onshell = |x: V3, d: f64| -> (V3, V3, u32) {
        if let Some((p, w, t)) = sf.as_ref().and_then(|s| s.project(x)) {
            return (p, w, t);
        }
        let (_, w, t) = bvh.closest(x);
        (add(w, scale(unit(sub(x, w)), d)), w, t)
    };
    // new shell vertices
    let mut npts: Vec<(V3, V3, u32)> = Vec::new();
    let mut epts: Map<(u32, u32), [u32; 2]> = Map::default();
    let mut keys: Vec<(u32, u32)> = cand.keys().copied().collect();
    keys.sort_unstable();
    for &(a, b) in &keys {
        let (ia, ib) = (a as usize, b as usize);
        let mut ids = [0u32; 2];
        for (k, t) in [1.0 / 3.0, 2.0 / 3.0].into_iter().enumerate() {
            let w = lerp(sh.wall[ia], sh.wall[ib], t);
            let d = (1.0 - t) * dist[ia] + t * dist[ib];
            let x = add(w, scale(slerp(sh.nrm[ia], sh.nrm[ib], t), d));
            ids[k] = (nv + npts.len()) as u32;
            npts.push(onshell(x, d));
        }
        epts.insert((a, b), ids);
    }
    // point k (1 or 2) of the split edge a -> b, counted from a
    let ept = |a: u32, b: u32, k: usize| -> u32 {
        let p = epts[&ekey(a, b)];
        if a < b { p[k - 1] } else { p[2 - k] }
    };
    // sub-quads per split shell quad (shell orientation); interior points of end templates are added on the way
    let mut subs: Vec<(usize, Vec<[u32; 4]>)> = Vec::new();
    for (qi, q) in sh.quads.iter().enumerate() {
        let on: [bool; 4] = std::array::from_fn(|t| epts.contains_key(&ekey(q[t], q[(t + 1) % 4])));
        let n = on.iter().filter(|&&x| x).count();
        if n == 0 {
            continue;
        }
        let r = (0..4).find(|&t| on[t]).unwrap();
        let v: [u32; 4] = std::array::from_fn(|t| q[(r + t) % 4]);
        let (p1, p2) = (ept(v[0], v[1], 1), ept(v[0], v[1], 2));
        if n == 2 {
            let (s1, s2) = (ept(v[3], v[2], 1), ept(v[3], v[2], 2));
            subs.push((qi, vec![[v[0], p1, s1, v[3]], [p1, p2, s2, s1], [p2, v[1], v[2], s2]]));
            st.strip_quads += 1;
        } else {
            let pos = |i: u32| -> V3 { if (i as usize) < nv { sh.pts[i as usize] } else { npts[i as usize - nv].0 } };
            let dst = |i: u32| -> f64 { if (i as usize) < nv { dist[i as usize] } else { norm(sub(npts[i as usize - nv].0, npts[i as usize - nv].1)) } };
            let bil = |u: f64, w: f64| -> (V3, f64) {
                let x = lerp(lerp(pos(v[0]), pos(v[1]), u), lerp(pos(v[3]), pos(v[2]), u), w);
                let d = (1.0 - w) * ((1.0 - u) * dst(v[0]) + u * dst(v[1])) + w * ((1.0 - u) * dst(v[3]) + u * dst(v[2]));
                (x, d)
            };
            // interior points next to the unsplit side, so their columns join the fan node of that side (wedge / fan sub-quads only)
            let xs = [bil(1.0 / 3.0, 2.0 / 3.0), bil(2.0 / 3.0, 2.0 / 3.0)];
            let mut inner = [0u32; 2];
            for (k, (x, d)) in xs.into_iter().enumerate() {
                inner[k] = (nv + npts.len()) as u32;
                npts.push(onshell(x, d));
            }
            let (q1, q2) = (inner[0], inner[1]);
            subs.push((qi, vec![[v[0], p1, q1, v[3]], [p1, p2, q2, q1], [p2, v[1], v[2], q2], [q1, q2, v[2], v[3]]]));
            st.end_quads += 1;
        }
    }
    st.new_points = npts.len();
    // --- apply to the shell and the core mesh
    let mesh = &mut hc.mesh;
    let sh = &mut hc.shell;
    for &(p, w, t) in &npts {
        let d = sub(p, w);
        sh.pts.push(p);
        sh.nrm.push(unit(d));
        sh.wall.push(w);
        sh.tri.push(t);
        mesh.points.push(p);
        sh.mesh_pid.push(mesh.points.len() as u32 - 1);
    }
    let pid = sh.mesh_pid.clone();
    // faces that contain a split shell edge: the side faces of the pillow cells of the shell quads (the shell faces are rebuilt below)
    let mut shell_face = vec![false; mesh.faces.len()];
    for &f in &sh.mesh_face {
        shell_face[f as usize] = true;
    }
    let mut medge: Map<(u32, u32), (u32, u32)> = Map::default();
    for (&(a, b), _) in &epts {
        medge.insert(ekey(pid[a as usize], pid[b as usize]), (a, b));
    }
    let mut seen = vec![false; mesh.faces.len()];
    for &f in &sh.mesh_face {
        let c = mesh.faces[f as usize].owner as usize;
        for &g in &mesh.cells[c].faces.clone() {
            let g = g as usize;
            if shell_face[g] || seen[g] {
                continue;
            }
            seen[g] = true;
            let vs = &mesh.faces[g].verts;
            let mut out: Vec<u32> = Vec::with_capacity(vs.len() + 4);
            let mut hit = false;
            for k in 0..vs.len() {
                let (x, y) = (vs[k], vs[(k + 1) % vs.len()]);
                out.push(x);
                if let Some(&(a, b)) = medge.get(&ekey(x, y)) {
                    // shell ids of x -> y
                    let (sa, sb) = if pid[a as usize] == x { (a, b) } else { (b, a) };
                    out.push(pid[ept(sa, sb, 1) as usize]);
                    out.push(pid[ept(sa, sb, 2) as usize]);
                    hit = true;
                }
            }
            if hit {
                mesh.faces[g].verts = out;
            }
        }
    }
    for (qi, sq) in subs {
        let f = sh.mesh_face[qi] as usize;
        let (owner, patch, neigh) = (mesh.faces[f].owner, mesh.faces[f].patch, mesh.faces[f].neigh);
        let face_of = |s: &[u32; 4]| -> Vec<u32> { s.iter().rev().map(|&i| pid[i as usize]).collect() };
        sh.quads[qi] = sq[0];
        mesh.faces[f].verts = face_of(&sq[0]);
        for s in &sq[1..] {
            mesh.faces.push(Face { verts: face_of(s), owner, neigh, patch });
            let nf = mesh.faces.len() as u32 - 1;
            mesh.cells[owner as usize].faces.push(nf);
            sh.quads.push(*s);
            sh.mesh_face.push(nf);
        }
        let c = &mut mesh.cells[owner as usize];
        if c.hex.take().is_some() {
            mesh.stats.hex_cells = mesh.stats.hex_cells.saturating_sub(1);
            mesh.stats.poly_cells += 1;
        }
    }
    debug_assert!(mesh.faces.iter().all(|f| f.owner != NONE));
    mesh.update_volume_stats();
    st
}
