//! Half-domain meshing: hold the open rim of the shell in the plane `y = y0` (a wing root on a plain wall) and drop the
//! cells of the octree cube that start on or beyond the box corner `max` (each limit must be an octree face plane).
use crate::cutmesh::{CutMesh, FARFIELD, INTERNAL, NONE, ORPHAN};
use crate::hexcore::HexCore;
use std::collections::{HashMap, HashSet};
/// nodes of lateral faces (no neighbour, not wall) near the plane, with their faces tagged as outer boundary
fn rim(m: &mut CutMesh, y0: f64, tol: f64) -> (HashSet<u32>, usize) {
    let (mut s, mut n) = (HashSet::new(), 0);
    for i in 0..m.faces.len() {
        let f = &m.faces[i];
        if f.neigh != NONE || !(f.patch == FARFIELD || f.patch == ORPHAN || f.patch == INTERNAL) { continue; }
        let near = f.verts.iter().all(|&v| (m.points[v as usize][1] - y0).abs() < tol);
        // outer faces of the side walls also touch the plane: keep those whose vertices are all near it
        if !near { continue; }
        s.extend(f.verts.iter().copied());
        if f.patch != FARFIELD { m.faces[i].patch = FARFIELD; n += 1; }
    }
    (s, n)
}
/// returns (nodes held, largest move)
pub fn hold_core(hc: &mut HexCore, y0: f64, tol: f64) -> (usize, f64) {
    let mut cnt: HashMap<(u32, u32), usize> = HashMap::new();
    for q in &hc.shell.quads { for k in 0..4 { let (a, b) = (q[k], q[(k + 1) % 4]); *cnt.entry((a.min(b), a.max(b))).or_default() += 1; } }
    let open: HashSet<u32> = cnt.iter().filter(|(_, n)| **n == 1).flat_map(|(e, _)| [e.0, e.1]).collect();
    let mut mv = 0.0f64;
    for &i in &open { mv = mv.max((hc.shell.pts[i as usize][1] - y0).abs()); hc.shell.pts[i as usize][1] = y0; hc.shell.wall[i as usize][1] = y0; let p = hc.shell.mesh_pid[i as usize]; hc.mesh.points[p as usize][1] = y0; }
    let (s, _) = rim(&mut hc.mesh, y0, tol);
    for &v in &s { mv = mv.max((hc.mesh.points[v as usize][1] - y0).abs()); hc.mesh.points[v as usize][1] = y0; }
    (open.len() + s.len(), mv)
}
/// returns (nodes held, faces retagged as outer boundary, largest move)
pub fn hold_mesh(m: &mut CutMesh, y0: f64, tol: f64) -> (usize, usize, f64) {
    let (s, n) = rim(m, y0, tol);
    let mut mv = 0.0f64;
    for &v in &s { mv = mv.max((m.points[v as usize][1] - y0).abs()); m.points[v as usize][1] = y0; }
    m.stats.orphan_faces = m.faces.iter().filter(|f| f.patch == ORPHAN).count();
    m.update_volume_stats();
    (s.len(), n, mv)
}
/// Keep complete cells below the upper box corner. Return the original-cell
/// mask so callers can compact their parallel per-cell metadata.
pub fn drop_outside(m: &mut CutMesh, max: [f64; 3]) -> Result<Vec<bool>, String> {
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
        .map(|l| (0..3).all(|d| l[d] < max[d] - 1e-9))
        .collect();
    if !keep.iter().any(|&k| k) {
        return Err("--box-max would remove all cells".into());
    }
    if keep.iter().zip(&hi).any(|(&k, h)| k && (0..3).any(|d| h[d] > max[d] + 1e-9)) {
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
    // Compact points while preserving both hex and native prism/pyramid connectivity.
    let mut pid = vec![NONE; m.points.len()];
    let mut pts = Vec::new();
    for f in &mut m.faces {
        for v in &mut f.verts {
            if pid[*v as usize] == NONE {
                pid[*v as usize] = pts.len() as u32;
                pts.push(m.points[*v as usize]);
            }
            *v = pid[*v as usize];
        }
    }
    m.points = pts;
    for c in &mut m.cells {
        if let Some(h) = c.hex.as_mut() {
            for v in h { *v = pid[*v as usize]; }
        }
    }
    for (c, (ty, mut nodes)) in std::mem::take(&mut m.native) {
        if !keep[c as usize] { continue; }
        let count = if ty == 13 { 6 } else { 5 };
        for v in &mut nodes[..count] { *v = pid[*v as usize]; }
        m.native.insert(id[c as usize], (ty, nodes));
    }
    m.stats.hex_cells = m.cells.iter().filter(|c| c.hex.is_some()).count();
    m.stats.poly_cells = m.cells.len() - m.stats.hex_cells;
    m.stats.orphan_faces = m.faces.iter().filter(|f| f.patch == ORPHAN).count();
    m.update_volume_stats();
    Ok(keep)
}
