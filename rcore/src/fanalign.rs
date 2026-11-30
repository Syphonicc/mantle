//! Regular boundary-layer fans at sharp convex edges: align the shell vertices of each fan with the edge.
//!
//! Around a sharp convex edge the shell is a cylinder of radius `d` (the shell distance) about the edge, and a shell vertex whose nearest wall point
//! lies on the edge is a spoke of that edge's fan: its column runs straight from the edge to the vertex. The vertex has two natural coordinates,
//! the arc length `s` of its foot along the edge and its fan angle `phi` about the edge, measured from the normal of one face (`phi = 0`) to the
//! normal of the other (`phi = Theta`, the turn of the edge). The shell quads come from an octree, so they are not aligned with the edge: the spokes
//! of one transverse row of the shell sit at different `s` (the layer step bins them to one edge node anyway, with sheared cells) and at uneven
//! angles (sectors of different width, a polygonal fan with kinked layer surfaces). This pass moves them to the regular positions:
//!
//! * rows: spokes of one curve linked by shell edges that run across the edge (`|ds|` below half the edge length), at most `0.7` mean edge
//!   lengths long along the edge (union-find, shortest links first), as the stations of `layers::edge_nodes`;
//! * targets: every spoke of a row moves to the row's mean `s` and the row's spokes, ordered by angle, to `phi_j = Theta j / (m + 1)`, j = 1..m
//!   (equal sectors; the two face normals at the ends are the directions of the face columns next to the fan), at their own shell distance,
//!   projected onto the shell;
//! * a move is kept when the pillow hexes around the vertex keep a min corner scaled Jacobian of at least min(before, 0.3) (else half and a quarter
//!   of the move are tried), so the pillow stays as valid as it was. The vertex's wall data (nearest point, triangle, normal) is updated.

use crate::bvh::Bvh;
use crate::cutmesh::Map;
use crate::dexel::Tri;
use crate::features::{FeatureOptions, Features, Kind};
use crate::fwn::Fwn;
use crate::hexcore::{hex_sj_min, HexCore};
use crate::shell::ShellField;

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
fn unit(a: V3) -> V3 {
    let l = norm(a);
    if l > 1e-300 { scale(a, 1.0 / l) } else { [0.0; 3] }
}

#[derive(Clone, Debug, Default)]
pub struct FanAlignStats {
    pub spokes: usize,
    pub rows: usize,
    pub moved: usize,
    pub partial: usize,
    pub rejected: usize,
    /// mean |phi - phi_target| (degrees) and mean |s - s_target| / edge length before the pass
    pub phi_dev_deg: f64,
    pub s_dev: f64,
}

impl FanAlignStats {
    pub fn json(&self) -> String {
        format!(
            "{{\"spokes\": {}, \"rows\": {}, \"moved\": {}, \"partial\": {}, \"rejected\": {}, \"phi_dev_deg\": {:.3}, \"s_dev\": {:.4}}}",
            self.spokes, self.rows, self.moved, self.partial, self.rejected, self.phi_dev_deg, self.s_dev
        )
    }
}

/// Spoke data: curve, arc length, angle, edge point, frame (e1 = normal of face a, e2 = in-plane towards face b), turn, shell distance.
#[derive(Clone, Copy)]
struct Spoke {
    curve: usize,
    s: f64,
    phi: f64,
    turn: f64,
    w: V3,
    e1: V3,
    e2: V3,
    d: f64,
}

/// Align the fans of the sharp convex edges (crease angle `crease_deg`) of `hc.shell`; see the module notes.
/// `align_s`: move spokes to their row's arc length; `equal_phi`: equal fan angles within a row.
pub fn align_fans(hc: &mut HexCore, tris: &[Tri], crease_deg: f64, align_s: bool, equal_phi: bool) -> FanAlignStats {
    let mut st = FanAlignStats::default();
    let nv = hc.shell.pts.len();
    if nv == 0 || hc.shell.mesh_pid.len() != nv {
        return st;
    }
    let feat = Features::detect(tris, &FeatureOptions { angle_deg: crease_deg });
    if feat.curves.is_empty() {
        return st;
    }
    let bvh = Bvh::new(tris);
    let tn: Vec<V3> = tris.iter().map(|t| unit(cross(sub(t[1], t[0]), sub(t[2], t[0])))).collect();
    let cums: Vec<Vec<f64>> = feat
        .curves
        .iter()
        .map(|c| {
            let mut v = vec![0.0];
            for w in c.pts.windows(2) {
                v.push(v.last().unwrap() + norm(sub(w[1], w[0])));
            }
            v
        })
        .collect();
    let sh = &hc.shell;
    let dmed = {
        let mut d: Vec<f64> = (0..nv).map(|i| norm(sub(sh.pts[i], sh.wall[i]))).collect();
        d.sort_by(|a, b| a.partial_cmp(b).unwrap());
        d[d.len() / 2].max(1e-300)
    };
    let tol = 1e-4 * dmed;
    let spokes: Vec<Option<Spoke>> = crate::tree::par_map(&(0..nv).collect::<Vec<usize>>(), |&i| {
        let w = sh.wall[i];
        let h = feat.nearest_curve(w, tol)?;
        let c = &feat.curves[h.curve];
        if c.kind != Kind::Convex || c.pts.len() < 2 {
            return None;
        }
        // the two faces at the edge point: triangles touching it, the pair of normals that differ most
        let ts: Vec<u32> = bvh.within(w, tol).into_iter().filter(|&t| norm(sub(crate::bvh::closest_pt_triangle(w, &tris[t as usize]), w)) <= tol).collect();
        let (mut best, mut na, mut nb) = (2.0, [0.0; 3], [0.0; 3]);
        for (a, &ta) in ts.iter().enumerate() {
            for &tb in &ts[a + 1..] {
                let c = dot(tn[ta as usize], tn[tb as usize]);
                if c < best {
                    best = c;
                    na = tn[ta as usize];
                    nb = tn[tb as usize];
                }
            }
        }
        if best > (crease_deg.to_radians()).cos() {
            return None;
        }
        let t = unit(cross(na, nb));
        let (e1, e2) = (na, unit(cross(t, na)));
        let v = sub(sh.pts[i], w);
        let d = norm(v);
        if d < 1e-300 {
            return None;
        }
        let turn = dot(nb, e2).atan2(dot(nb, e1));
        let phi = dot(v, e2).atan2(dot(v, e1));
        if !(turn > 0.0) || phi < -1e-6 || phi > turn + 1e-6 {
            return None;
        }
        let cu = &cums[h.curve];
        Some(Spoke { curve: h.curve, s: cu[h.seg] + h.u * (cu[h.seg + 1] - cu[h.seg]), phi, turn, w, e1, e2, d })
    });
    st.spokes = spokes.iter().filter(|s| s.is_some()).count();
    if st.spokes == 0 {
        return st;
    }
    // rows (union-find over transverse shell edges between spokes of one curve)
    let mut edges: Vec<(usize, usize, f64)> = Vec::new();
    let mut elen_sum = (0.0, 0usize);
    {
        let mut seen: Map<(u32, u32), ()> = Map::default();
        for q in &sh.quads {
            for t in 0..4 {
                let (a, b) = (q[t].min(q[(t + 1) % 4]), q[t].max(q[(t + 1) % 4]));
                if a == b || seen.insert((a, b), ()).is_some() {
                    continue;
                }
                let l = norm(sub(sh.pts[a as usize], sh.pts[b as usize]));
                elen_sum.0 += l;
                elen_sum.1 += 1;
                if let (Some(sa), Some(sb)) = (spokes[a as usize], spokes[b as usize]) {
                    let ds = (sa.s - sb.s).abs();
                    if sa.curve == sb.curve && ds < 0.5 * l {
                        edges.push((a as usize, b as usize, ds));
                    }
                }
            }
        }
    }
    let hmean = elen_sum.0 / elen_sum.1.max(1) as f64;
    edges.sort_by(|x, y| x.2.partial_cmp(&y.2).unwrap());
    let mut par: Vec<usize> = (0..nv).collect();
    fn fnd(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    let mut lo: Vec<f64> = spokes.iter().map(|s| s.map_or(0.0, |s| s.s)).collect();
    let mut hi = lo.clone();
    for &(a, b, _) in &edges {
        let (ra, rb) = (fnd(&mut par, a), fnd(&mut par, b));
        if ra == rb {
            continue;
        }
        let (nl, nh) = (lo[ra].min(lo[rb]), hi[ra].max(hi[rb]));
        if nh - nl <= 0.7 * hmean {
            let (r, o) = (ra.min(rb), ra.max(rb));
            par[o] = r;
            lo[r] = nl;
            hi[r] = nh;
        }
    }
    let mut rows: Map<usize, Vec<usize>> = Map::default();
    for i in 0..nv {
        if spokes[i].is_some() {
            rows.entry(fnd(&mut par, i)).or_default().push(i);
        }
    }
    st.rows = rows.len();
    // targets
    let fwn = Fwn::new(tris);
    let sf = (hc.rho > 0.0).then(|| ShellField::new(&bvh, &fwn, tris, hc.delta, hc.rho, hc.fillet_k));
    let mut target: Vec<Option<V3>> = vec![None; nv];
    let (mut pdev, mut sdev, mut nd) = (0.0, 0.0, 0usize);
    let mut keys: Vec<usize> = rows.keys().copied().collect();
    keys.sort_unstable();
    for r in keys {
        let mut mem = rows[&r].clone();
        mem.sort_by(|&a, &b| spokes[a].unwrap().phi.partial_cmp(&spokes[b].unwrap().phi).unwrap().then(a.cmp(&b)));
        let m = mem.len();
        let s_mean = mem.iter().map(|&i| spokes[i].unwrap().s).sum::<f64>() / m as f64;
        let ci = spokes[mem[0]].unwrap().curve;
        let (c, cu) = (&feat.curves[ci], &cums[ci]);
        // edge point at the row's arc length
        let k = cu.partition_point(|&x| x < s_mean).clamp(1, cu.len() - 1);
        let f = if cu[k] > cu[k - 1] { ((s_mean - cu[k - 1]) / (cu[k] - cu[k - 1])).clamp(0.0, 1.0) } else { 0.0 };
        let w_row = add(c.pts[k - 1], scale(sub(c.pts[k], c.pts[k - 1]), f));
        for (j, &i) in mem.iter().enumerate() {
            let sp = spokes[i].unwrap();
            let phi_t = if equal_phi { sp.turn * (j + 1) as f64 / (m + 1) as f64 } else { sp.phi };
            pdev += (sp.phi - phi_t).abs().to_degrees();
            sdev += (sp.s - s_mean).abs() / hmean;
            nd += 1;
            // the frame of the spoke's own foot (the faces do not change along a straight edge piece)
            let dir = add(scale(sp.e1, phi_t.cos()), scale(sp.e2, phi_t.sin()));
            let x = add(if align_s { w_row } else { sp.w }, scale(dir, sp.d));
            target[i] = Some(match sf.as_ref().and_then(|s| s.project(x)) {
                Some((p, _, _)) => p,
                None => x,
            });
        }
    }
    st.phi_dev_deg = pdev / nd.max(1) as f64;
    st.s_dev = sdev / nd.max(1) as f64;
    // apply with the pillow guard
    let mesh = &mut hc.mesh;
    let sh = &mut hc.shell;
    let mut vcells: Vec<Vec<u32>> = vec![Vec::new(); nv];
    for (qi, q) in sh.quads.iter().enumerate() {
        let c = mesh.faces[sh.mesh_face[qi] as usize].owner;
        for &v in q {
            if !vcells[v as usize].contains(&c) {
                vcells[v as usize].push(c);
            }
        }
    }
    let pid = sh.mesh_pid.clone();
    let local = |mesh: &crate::cutmesh::CutMesh, i: usize| -> f64 {
        vcells[i]
            .iter()
            .filter_map(|&c| mesh.cells[c as usize].hex)
            .map(|h| hex_sj_min(&h.map(|p| mesh.points[p as usize])))
            .fold(f64::INFINITY, f64::min)
    };
    for i in 0..nv {
        let Some(t) = target[i] else { continue };
        let p0 = mesh.points[pid[i] as usize];
        let old = local(mesh, i);
        let mut done = false;
        for (k, fr) in [1.0, 0.5, 0.25].into_iter().enumerate() {
            let p = add(p0, scale(sub(t, p0), fr));
            mesh.points[pid[i] as usize] = p;
            if local(mesh, i) >= old.min(0.3) {
                let (_, w, tri) = bvh.closest(p);
                sh.pts[i] = p;
                sh.wall[i] = w;
                sh.tri[i] = tri;
                sh.nrm[i] = unit(sub(p, w));
                if k == 0 { st.moved += 1 } else { st.partial += 1 }
                done = true;
                break;
            }
        }
        if !done {
            mesh.points[pid[i] as usize] = p0;
            st.rejected += 1;
        }
    }
    mesh.update_volume_stats();
    st
}
