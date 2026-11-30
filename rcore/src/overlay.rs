//! Planar overlay of two polygon meshes (edge-aligned shell, stage E1 of `docs/EDGE_SHELL_DESIGN_v1.md`).
//!
//! Given two meshes `A` and `B` of the same planar region (polygons, counter-clockwise), the overlay is the set of non-empty intersections
//! `A_i ∩ B_j`. Each piece is computed by Sutherland-Hodgman clipping of `A_i` against the convex polygon `B_j`; a non-convex `B_j` is split
//! into triangles by ear clipping first (its pieces then come per triangle). Candidate pairs come from a uniform grid over the bounding boxes
//! of `B`. Pieces with an area below `eps_area` are dropped. Consistency is checked by area balance: the pieces of `A_i` sum to its area where
//! `B` covers it.

pub type P2 = [f64; 2];

fn cross(o: P2, a: P2, b: P2) -> f64 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

/// Signed area (positive for counter-clockwise).
pub fn area(p: &[P2]) -> f64 {
    let n = p.len();
    let mut s = 0.0;
    for i in 0..n {
        let (a, b) = (p[i], p[(i + 1) % n]);
        s += a[0] * b[1] - a[1] * b[0];
    }
    0.5 * s
}

/// The polygon is convex (counter-clockwise, collinear vertices allowed).
pub fn is_convex(p: &[P2]) -> bool {
    let n = p.len();
    if n < 3 {
        return false;
    }
    let scale = p.iter().fold(0.0f64, |m, q| m.max(q[0].abs()).max(q[1].abs())).max(1e-300);
    let tol = -1e-12 * scale * scale;
    (0..n).all(|i| cross(p[i], p[(i + 1) % n], p[(i + 2) % n]) >= tol)
}

/// Sutherland-Hodgman: `subject` clipped by the convex counter-clockwise polygon `clip`.
pub fn clip_convex(subject: &[P2], clip: &[P2]) -> Vec<P2> {
    let mut out: Vec<P2> = subject.to_vec();
    let n = clip.len();
    for i in 0..n {
        if out.is_empty() {
            break;
        }
        let (a, b) = (clip[i], clip[(i + 1) % n]);
        let inp = std::mem::take(&mut out);
        let m = inp.len();
        for k in 0..m {
            let (p, q) = (inp[k], inp[(k + 1) % m]);
            let (dp, dq) = (cross(a, b, p), cross(a, b, q));
            if dp >= 0.0 {
                out.push(p);
            }
            if (dp >= 0.0) != (dq >= 0.0) {
                let t = dp / (dp - dq);
                out.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]);
            }
        }
    }
    // drop consecutive near-duplicates
    let scale = subject.iter().chain(clip.iter()).fold(0.0f64, |m, q| m.max(q[0].abs()).max(q[1].abs())).max(1e-300);
    let tol = 1e-12 * scale;
    let mut res: Vec<P2> = Vec::with_capacity(out.len());
    for p in out {
        if res.last().is_none_or(|l: &P2| (l[0] - p[0]).abs() > tol || (l[1] - p[1]).abs() > tol) {
            res.push(p);
        }
    }
    while res.len() > 1 && (res[0][0] - res[res.len() - 1][0]).abs() <= tol && (res[0][1] - res[res.len() - 1][1]).abs() <= tol {
        res.pop();
    }
    res
}

/// Ear-clipping triangulation of a simple counter-clockwise polygon (indices into `p`).
pub fn ear_clip(p: &[P2]) -> Vec<[usize; 3]> {
    let mut idx: Vec<usize> = (0..p.len()).collect();
    let mut tris = Vec::new();
    let mut guard = 0;
    while idx.len() > 3 && guard < 10 * p.len() * p.len() {
        guard += 1;
        let m = idx.len();
        let mut cut = None;
        for k in 0..m {
            let (a, b, c) = (idx[(k + m - 1) % m], idx[k], idx[(k + 1) % m]);
            if cross(p[a], p[b], p[c]) <= 0.0 {
                continue;
            }
            // another vertex inside the ear or on its boundary (a reflex vertex on the diagonal) blocks it
            let same = |o: usize, x: usize| p[o][0] == p[x][0] && p[o][1] == p[x][1];
            let inside = idx.iter().any(|&o| {
                o != a && o != b && o != c && !same(o, a) && !same(o, b) && !same(o, c) && cross(p[a], p[b], p[o]) >= 0.0 && cross(p[b], p[c], p[o]) >= 0.0 && cross(p[c], p[a], p[o]) >= 0.0
            });
            if !inside {
                cut = Some(k);
                tris.push([a, b, c]);
                break;
            }
        }
        match cut {
            Some(k) => {
                idx.remove(k);
            }
            None => break,
        }
    }
    if idx.len() == 3 {
        tris.push([idx[0], idx[1], idx[2]]);
    }
    tris
}

/// One overlay piece: polygon `A[a] ∩ B[b]` (counter-clockwise).
#[derive(Clone, Debug)]
pub struct Piece {
    pub a: usize,
    pub b: usize,
    pub poly: Vec<P2>,
}

/// Overlay of two polygon meshes; see the module notes.
pub fn overlay(a: &[Vec<P2>], b: &[Vec<P2>], eps_area: f64) -> Vec<Piece> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let bbox = |p: &[P2]| -> [f64; 4] {
        p.iter().fold([f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY], |m, q| [m[0].min(q[0]), m[1].min(q[1]), m[2].max(q[0]), m[3].max(q[1])])
    };
    let bb: Vec<[f64; 4]> = b.iter().map(|p| bbox(p)).collect();
    let all = bb.iter().fold([f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY], |m, q| [m[0].min(q[0]), m[1].min(q[1]), m[2].max(q[2]), m[3].max(q[3])]);
    let mean = bb.iter().map(|q| (q[2] - q[0]).max(q[3] - q[1])).sum::<f64>() / bb.len() as f64;
    let cs = mean.max(1e-300);
    let (nx, ny) = (((all[2] - all[0]) / cs).ceil().max(1.0) as usize, ((all[3] - all[1]) / cs).ceil().max(1.0) as usize);
    let cell = |x: f64, y: f64| -> (usize, usize) { ((((x - all[0]) / cs).floor().max(0.0) as usize).min(nx - 1), (((y - all[1]) / cs).floor().max(0.0) as usize).min(ny - 1)) };
    let mut grid: Vec<Vec<usize>> = vec![Vec::new(); nx * ny];
    for (j, q) in bb.iter().enumerate() {
        let (i0, j0) = cell(q[0], q[1]);
        let (i1, j1) = cell(q[2], q[3]);
        for gy in j0..=j1 {
            for gx in i0..=i1 {
                grid[gy * nx + gx].push(j);
            }
        }
    }
    // convex pieces of B
    let bconv: Vec<Vec<Vec<P2>>> = b
        .iter()
        .map(|p| if is_convex(p) { vec![p.clone()] } else { ear_clip(p).into_iter().map(|t| vec![p[t[0]], p[t[1]], p[t[2]]]).collect() })
        .collect();
    let mut out = Vec::new();
    for (i, pa) in a.iter().enumerate() {
        let q = bbox(pa);
        let (i0, j0) = cell(q[0], q[1]);
        let (i1, j1) = cell(q[2], q[3]);
        let mut cand: Vec<usize> = Vec::new();
        for gy in j0..=j1 {
            for gx in i0..=i1 {
                cand.extend_from_slice(&grid[gy * nx + gx]);
            }
        }
        cand.sort_unstable();
        cand.dedup();
        for j in cand {
            let r = bb[j];
            if r[0] > q[2] || r[2] < q[0] || r[1] > q[3] || r[3] < q[1] {
                continue;
            }
            for cp in &bconv[j] {
                let poly = clip_convex(pa, cp);
                if poly.len() >= 3 && area(&poly) > eps_area {
                    out.push(Piece { a: i, b: j, poly });
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(nx: usize, ny: usize, h: f64, ox: f64, oy: f64, rot: f64) -> Vec<Vec<P2>> {
        let (c, s) = (rot.cos(), rot.sin());
        let tr = |x: f64, y: f64| -> P2 { [ox + c * x - s * y, oy + s * x + c * y] };
        let mut v = Vec::new();
        for j in 0..ny {
            for i in 0..nx {
                let (x, y) = (i as f64 * h, j as f64 * h);
                v.push(vec![tr(x, y), tr(x + h, y), tr(x + h, y + h), tr(x, y + h)]);
            }
        }
        v
    }

    #[test]
    fn clip_square_by_square() {
        let a = vec![[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]];
        let b = vec![[1.0, 1.0], [3.0, 1.0], [3.0, 3.0], [1.0, 3.0]];
        let p = clip_convex(&a, &b);
        assert!((area(&p) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn overlay_area_balance_rotated_grids() {
        // fine rotated grid covering a coarse axis grid: the pieces of every coarse quad sum to its area
        let a = grid(6, 5, 1.0, 0.0, 0.0, 0.0);
        let b = grid(60, 60, 0.37, -6.0, -10.0, 0.41);
        let pieces = overlay(&a, &b, 1e-14);
        let mut s = vec![0.0; a.len()];
        for p in &pieces {
            s[p.a] += area(&p.poly);
        }
        for (i, q) in a.iter().enumerate() {
            assert!((s[i] - area(q)).abs() < 1e-9, "quad {i}: {} vs {}", s[i], area(q));
        }
    }

    #[test]
    fn overlay_nonconvex_b() {
        // an L-shaped B polygon and a square A: the piece areas sum to the overlap area
        let a = vec![vec![[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]]];
        let b = vec![vec![[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [1.0, 1.0], [1.0, 2.0], [0.0, 2.0]]];
        let pieces = overlay(&a, &b, 1e-14);
        let s: f64 = pieces.iter().map(|p| area(&p.poly)).sum();
        assert!((s - 3.0).abs() < 1e-12, "{s}");
    }
}
