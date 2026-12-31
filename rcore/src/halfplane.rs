//! Hold the lower y boundary of a half-domain mesh and crop at existing octree faces.
use crate::cutmesh::{CutMesh, FARFIELD, INTERNAL, Map, NONE, ORPHAN, ROOT};
use crate::hexcore::HexCore;
use crate::layers::LayerMesh;

#[derive(Clone, Debug, Default)]
pub struct HalfDomain {
    pub plane: Option<f64>,
    pub max: Option<[f64; 3]>,
    pub tolerance: f64,
    pub core_nodes: usize,
    pub core_move: f64,
    pub nodes: usize,
    pub layer_move: f64,
    pub lateral_faces: usize,
    pub root_faces: usize,
    pub dropped: usize,
    pub checked_cells: usize,
    pub invalid_cells: usize,
}

impl HalfDomain {
    pub fn json(&self) -> String {
        let plane = self.plane.map_or("null".into(), |y| y.to_string());
        let max = self.max.map_or("null".into(), |m| format!("{m:?}"));
        format!(
            concat!(
                "{{\"plane_y\": {}, \"box_max\": {}, \"capture_distance\": {}, ",
                "\"core_nodes\": {}, \"nodes\": {}, \"lateral_faces\": {}, \"root_faces\": {}, ",
                "\"largest_move\": {:e}, \"layer_largest_move\": {:e}, \"core_largest_move\": {:e}, ",
                "\"cells_beyond_box_dropped_uncut\": {}, \"checked_cells\": {}, \"invalid_cells\": {}}}"
            ),
            plane, max, self.tolerance, self.core_nodes, self.nodes, self.lateral_faces, self.root_faces,
            self.layer_move.max(self.core_move), self.layer_move, self.core_move,
            self.dropped, self.checked_cells, self.invalid_cells,
        )
    }

    pub fn markdown(&self) -> String {
        let mut s = String::from("\n## Half domain and crop\n\n");
        if let Some(y) = self.plane {
            s += &format!("The root patch at y = {y} has {} faces. The largest rim correction was {:.4e} (limit {:.4e}).\n\n",
                          self.root_faces, self.core_move.max(self.layer_move), self.tolerance);
            s += &format!("Of {} cells touching the root, {} failed a volume or face-pyramid check.\n\n",
                          self.checked_cells, self.invalid_cells);
        }
        if let Some(max) = self.max {
            s += &format!("The crop at {max:?} removed {} complete cells.\n\n", self.dropped);
        }
        s += "Scaled Jacobians describe the construction stages before the final hold and crop.\n";
        s
    }
}

type Edge = (u32, u32);
fn edge(a: u32, b: u32) -> Edge {
    (a.min(b), a.max(b))
}

fn distance(y: f64, y0: f64, tol: f64) -> Result<f64, String> {
    let d = (y - y0).abs();
    if !d.is_finite() || d > tol {
        return Err(format!("open rim at y={y:e} is outside the root tolerance {tol:e} from y={y0:e}"));
    }
    Ok(d)
}

/// A valid open edge belongs to a pillow side whose opposite edge is on the
/// lower octree face. Mere proximity to the plane never establishes membership.
pub(crate) fn hold_core(hc: &mut HexCore, y0: f64, tol: f64, stats: &mut HalfDomain) -> Result<Vec<Edge>, String> {
    let sh = &mut hc.shell;
    let m = &mut hc.mesh;
    let mut counts: Map<Edge, usize> = Map::default();
    for q in &sh.quads {
        for k in 0..4 {
            *counts.entry(edge(q[k], q[(k + 1) % 4])).or_default() += 1;
        }
    }
    let open: Vec<Edge> = counts.into_iter().filter_map(|(e, n)| (n == 1).then_some(e)).collect();
    if open.is_empty() {
        return Err("--root-plane requires an open shell on the lower y face".into());
    }
    let mut lattice = vec![false; m.points.len()];
    for f in m.faces.iter().filter(|f| f.patch == ROOT && f.neigh == NONE) {
        for &v in &f.verts {
            let d = distance(m.points[v as usize][1], y0, tol)?;
            stats.core_move = stats.core_move.max(d);
            lattice[v as usize] = true;
        }
    }
    let mut pending = Map::default();
    let mut rim = vec![false; sh.pts.len()];
    for &(a, b) in &open {
        for i in [a as usize, b as usize] {
            for y in [sh.pts[i][1], sh.wall[i][1]] {
                stats.core_move = stats.core_move.max(distance(y, y0, tol)?);
            }
            rim[i] = true;
        }
        pending.insert(edge(sh.mesh_pid[a as usize], sh.mesh_pid[b as usize]), ());
    }
    let mut sides = Vec::new();
    for (i, f) in m.faces.iter().enumerate() {
        if f.neigh != NONE || f.patch != ORPHAN || f.verts.len() != 4 || (f.owner as usize) < hc.stats.core_cells {
            continue;
        }
        // Pillow sides are emitted as [core_a, core_b, shell_b, shell_a].
        let v = &f.verts;
        if lattice[v[0] as usize] && lattice[v[1] as usize] && pending.remove(&edge(v[2], v[3])).is_some() {
            sides.push(i);
        }
    }
    if !pending.is_empty() {
        return Err(format!("{} open shell edges do not meet the lower y boundary", pending.len()));
    }
    for (i, &on) in rim.iter().enumerate() {
        if on {
            sh.pts[i][1] = y0;
            sh.wall[i][1] = y0;
            lattice[sh.mesh_pid[i] as usize] = true;
        }
    }
    for (p, on) in m.points.iter_mut().zip(lattice) {
        if on {
            p[1] = y0;
            stats.core_nodes += 1;
        }
    }
    for i in sides {
        m.faces[i].patch = ROOT;
    }
    m.stats.orphan_faces = m.faces.iter().filter(|f| f.patch == ORPHAN).count();
    Ok(open)
}

/// Use column connectivity to recognize the lateral layer faces. An unmatched
/// internal face must never reach the OpenFOAM neighbour list with a NONE id.
pub(crate) fn hold_mesh(l: &mut LayerMesh, open: &[Edge], y0: f64, tol: f64, stats: &mut HalfDomain) -> Result<(), String> {
    let n = l.stats.layers;
    let m = &mut l.mesh;
    let mut lateral = Map::default();
    for &(a, b) in open {
        let node = |i: u32, k| l.nodes.get(i as usize * (n + 1) + k).copied().unwrap_or(NONE);
        for k in 0..n {
            let mut ids = vec![node(a, k), node(b, k), node(a, k + 1), node(b, k + 1)];
            ids.sort_unstable();
            ids.dedup();
            if ids.len() >= 3 && !ids.contains(&NONE) {
                lateral.insert(ids, ());
            }
        }
    }
    let mut held = vec![false; m.points.len()];
    let mut sides = Vec::new();
    for (i, f) in m.faces.iter().enumerate() {
        if f.neigh != NONE {
            continue;
        }
        if f.patch == INTERNAL {
            let mut key = f.verts.clone();
            key.sort_unstable();
            if lateral.remove(&key).is_none() {
                return Err(format!("unmatched internal face {i} outside the root rim"));
            }
            sides.push(i);
        } else if f.patch != ROOT {
            continue;
        }
        for &v in &f.verts {
            let d = distance(m.points[v as usize][1], y0, tol)?;
            stats.layer_move = stats.layer_move.max(d);
            held[v as usize] = true;
        }
    }
    if !lateral.is_empty() {
        return Err(format!("missing {} root layer faces", lateral.len()));
    }
    for (p, on) in m.points.iter_mut().zip(held) {
        if on {
            p[1] = y0;
            stats.nodes += 1;
        }
    }
    stats.lateral_faces = sides.len();
    for i in sides {
        m.faces[i].patch = ROOT;
    }
    m.stats.orphan_faces = m.faces.iter().filter(|f| f.patch == ORPHAN).count();
    m.update_volume_stats();
    Ok(())
}

/// Check every retained cell incident to a root point, including cells that
/// touch the rim at just one vertex.
pub(crate) fn check_root(m: &CutMesh, stats: &mut HalfDomain) {
    let mut on = vec![false; m.points.len()];
    for f in m.faces.iter().filter(|f| f.patch == ROOT) {
        stats.root_faces += 1;
        for &v in &f.verts {
            on[v as usize] = true;
        }
    }
    for (i, c) in m.cells.iter().enumerate() {
        if c.faces.iter().any(|&fi| m.faces[fi as usize].verts.iter().any(|&v| on[v as usize])) {
            stats.checked_cells += 1;
            let score = m.foam_cell_score(i);
            if !score.is_finite() || score <= 0.0 {
                stats.invalid_cells += 1;
            }
        }
    }
}

/// Retain complete cells and return the old-to-new cell ids for per-cell metadata.
pub(crate) fn drop_outside(l: &mut LayerMesh, max: [f64; 3], eps: f64) -> Result<Vec<u32>, String> {
    let m = &mut l.mesh;
    let nc = m.cells.len();
    let mut lo = vec![[f64::INFINITY; 3]; nc];
    let mut hi = vec![[f64::NEG_INFINITY; 3]; nc];
    for f in &m.faces {
        for &v in &f.verts {
            let q = m.points[v as usize];
            for c in [f.owner, f.neigh] {
                if c != NONE {
                    for d in 0..3 {
                        lo[c as usize][d] = lo[c as usize][d].min(q[d]);
                        hi[c as usize][d] = hi[c as usize][d].max(q[d]);
                    }
                }
            }
        }
    }
    let keep: Vec<bool> = lo.iter()
        .map(|l| (0..3).all(|d| l[d] < max[d] - eps))
        .collect();
    if !keep.iter().any(|&k| k) {
        return Err("--box-max would remove all cells".into());
    }
    if keep.iter().zip(&hi).any(|(&k, h)| k && (0..3).any(|d| h[d] > max[d] + eps)) {
        return Err("--box-max cuts through a retained cell; choose an existing octree face plane".into());
    }
    let mut id = vec![NONE; nc];
    let mut k = 0u32;
    for c in 0..nc {
        if keep[c] {
            id[c] = k;
            k += 1;
        }
    }
    let mut fid = vec![NONE; m.faces.len()];
    let mut nf = Vec::new();
    for (i, f) in m.faces.iter().enumerate() {
        let o = keep[f.owner as usize];
        let n = f.neigh != NONE && keep[f.neigh as usize];
        if !o && !n { continue; }
        let mut g = f.clone();
        if o && f.neigh != NONE && !n {
            g.neigh = NONE;
            g.patch = FARFIELD;
            g.owner = id[f.owner as usize];
        } else if !o {
            g.verts.reverse();
            g.owner = id[f.neigh as usize];
            g.neigh = NONE;
            g.patch = FARFIELD;
        } else {
            g.owner = id[f.owner as usize];
            if n { g.neigh = id[f.neigh as usize]; }
        }
        fid[i] = nf.len() as u32;
        nf.push(g);
    }
    m.faces = nf;
    let old = std::mem::take(&mut m.cells);
    for (c, mut cell) in old.into_iter().enumerate() {
        if keep[c] {
            for x in &mut cell.faces { *x = fid[*x as usize]; }
            m.cells.push(cell);
        }
    }
    for (c, data) in std::mem::take(&mut m.native) {
        if id[c as usize] != NONE {
            m.native.insert(id[c as usize], data);
        }
    }
    let pid = m.compact_points_map();
    for x in &mut l.nodes {
        if *x != NONE {
            *x = pid[*x as usize];
        }
    }
    let first = nc - l.cell_layer.len();
    l.cell_layer = l.cell_layer.iter().zip(&keep[first..]).filter_map(|(&k, &kept)| kept.then_some(k)).collect();
    m.stats.hex_cells = m.cells.iter().filter(|c| c.hex.is_some()).count();
    m.stats.poly_cells = m.cells.len() - m.stats.hex_cells;
    m.stats.orphan_faces = m.faces.iter().filter(|f| f.patch == ORPHAN).count();
    m.update_volume_stats();
    Ok(id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cutmesh::{Cell, Face};
    use crate::layers::LayerStats;

    fn two_tets() -> LayerMesh {
        let mut mesh = CutMesh {
            points: Vec::new(), faces: Vec::new(), cells: Vec::new(),
            stats: Default::default(), patch_name: "wall", native: Default::default(),
        };
        // Put the discarded cell first so both cell and point ids must change.
        for x in [2.0, 0.0] {
            let base = mesh.points.len() as u32;
            mesh.points.extend([[x, 0., 0.], [x + 1., 0., 0.], [x, 1., 0.], [x, 0., 1.]]);
            let mut faces = Vec::new();
            for verts in [[0u32, 1, 3], [0, 2, 1], [0, 3, 2], [1, 2, 3]] {
                faces.push(mesh.faces.len() as u32);
                mesh.faces.push(Face {
                    verts: verts.map(|i| base + i).to_vec(),
                    owner: mesh.cells.len() as u32, neigh: NONE, patch: FARFIELD,
                });
            }
            mesh.cells.push(Cell { faces, hex: None, h: 1.0, cut: false, n_orig: 1 });
        }
        LayerMesh { mesh, stats: LayerStats::default(), nodes: vec![0, 4, 7, NONE], cell_layer: vec![1, 2] }
    }

    #[test]
    fn crop_remaps_columns_and_rejects_split_cells() {
        let mut l = two_tets();
        assert!(drop_outside(&mut l, [0.5, 1., 1.], 1e-10).is_err());
        assert_eq!(l.mesh.cells.len(), 2);
        let ids = drop_outside(&mut l, [1.; 3], 1e-10).unwrap();
        assert_eq!(ids, [NONE, 0]);
        assert_eq!(l.nodes, [NONE, 0, 3, NONE]);
        assert_eq!(l.cell_layer, [2]);
        assert!(l.mesh.faces.iter().all(|f| f.owner == 0 && f.verts.iter().all(|&v| v < 4)));
        assert_eq!(l.mesh.stats.n_nonpositive_cells, 0);
    }

    #[test]
    fn proximity_does_not_hide_holes() {
        let mut l = two_tets();
        let mut stats = HalfDomain::default();
        l.mesh.faces[0].patch = ORPHAN;
        hold_mesh(&mut l, &[], 0., 0.01, &mut stats).unwrap();
        assert_eq!(l.mesh.faces[0].patch, ORPHAN);
        assert_eq!(l.mesh.stats.orphan_faces, 1);
        l.mesh.faces[0].patch = INTERNAL;
        assert!(hold_mesh(&mut l, &[], 0., 0.01, &mut stats).is_err());
    }

    #[test]
    fn reject_distant_root_before_moving_points_and_check_inversions() {
        let mut l = two_tets();
        let mut stats = HalfDomain::default();
        l.mesh.faces[0].patch = ROOT;
        l.mesh.points[1][1] = 0.1;
        assert!(hold_mesh(&mut l, &[], 0., 0.01, &mut stats).is_err());
        assert_eq!(l.mesh.points[1][1], 0.1);
        l.mesh.points[1][1] = 0.;
        l.mesh.points[2][1] = -1.;
        check_root(&l.mesh, &mut stats);
        assert_eq!((stats.checked_cells, stats.invalid_cells), (1, 1));
    }
}
