//! Smooth (Phong) wall normals of a triangle soup and the inverse projection that gives boundary-layer columns continuous feet.
//!
//! * Corner normals: per triangle corner, the angle-weighted mean of the normals of the triangles at the (position-welded) vertex whose normal is
//!   within the crease angle of this triangle's normal. Sharp edges (dihedral above the crease angle) therefore keep separate normals.
//! * Phong field: `N(w) = normalize(sum_i b_i N_i)` with the barycentric coordinates `b` of `w` in its triangle. It is continuous across smooth
//!   facet edges, unlike the facet normal or the nearest-point direction.
//! * Inverse projection (`foot`): the wall point `w` whose Phong normal passes through a point `q` near the wall, `q = w + s N(w)`, `s > 0`, by
//!   the fixed-point iteration `w <- closest(q - s N(w))`. Its contraction factor is about `s / R` (R = radius of curvature of the field), so it is
//!   used only close to the wall. Nearest-point feet of a faceted convex wall collapse onto facet edges (the focal set of the nearest-point map,
//!   design note L2), so first-layer cells there are degenerate; Phong feet are spread like the feet of the smooth surface the facets sample.
//!   Where the field has a gap (outside a sharp convex edge) the iteration has no solution and `foot` returns None.

use crate::bvh::Bvh;
use crate::dexel::Tri;
use std::collections::HashMap;

type V3 = [f64; 3];

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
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
    if l > 1e-300 {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        [0.0; 3]
    }
}

pub struct WallNormals {
    tris: Vec<Tri>,
    /// corner normals, three per triangle (zero for degenerate triangles)
    cn: Vec<[V3; 3]>,
    /// edge `c` (corners c, c+1) is sharp (dihedral above the crease angle) or open
    sharp: Vec<[bool; 3]>,
}

/// Outcome counters of a batch of inverse projections.
#[derive(Clone, Debug, Default)]
pub struct FootStats {
    pub tried: usize,
    pub ok: usize,
    pub no_converge: usize,
    pub far: usize,
    pub mean_shift: f64,
}

impl WallNormals {
    pub fn new(tris: &[Tri], crease_deg: f64) -> WallNormals {
        let fnrm: Vec<V3> = tris.iter().map(|t| unit(cross(sub(t[1], t[0]), sub(t[2], t[0])))).collect();
        let key = |p: V3| [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()];
        let mut ang = vec![[0.0f64; 3]; tris.len()];
        for (i, t) in tris.iter().enumerate() {
            for c in 0..3 {
                let (e1, e2) = (sub(t[(c + 1) % 3], t[c]), sub(t[(c + 2) % 3], t[c]));
                let (l1, l2) = (norm(e1), norm(e2));
                ang[i][c] = if l1 > 0.0 && l2 > 0.0 { (dot(e1, e2) / (l1 * l2)).clamp(-1.0, 1.0).acos() } else { 0.0 };
            }
        }
        let cos_c = crease_deg.to_radians().cos();
        let mut emap: HashMap<([u64; 3], [u64; 3]), Vec<u32>> = HashMap::new();
        for (i, t) in tris.iter().enumerate() {
            for c in 0..3 {
                let (a, b) = (key(t[c]), key(t[(c + 1) % 3]));
                emap.entry(if a < b { (a, b) } else { (b, a) }).or_default().push(i as u32);
            }
        }
        // smoothing wedges: the corners at a vertex are grouped across its non-sharp edges (two triangles, normals within the crease angle).
        // Grouping by edges rather than by pairwise normal angle keeps the field continuous at a vertex where the normals turn by more than the
        // crease angle over several shallow edges (e.g. the apex of a swept nose), which would otherwise leave a gap the feet cannot cross.
        let mut uf: Vec<u32> = (0..3 * tris.len() as u32).collect();
        fn find(p: &mut [u32], mut x: u32) -> u32 {
            while p[x as usize] != x {
                p[x as usize] = p[p[x as usize] as usize];
                x = p[x as usize];
            }
            x
        }
        let corner = |i: u32, p: [u64; 3]| -> u32 { 3 * i + (0..3).find(|&c| key(tris[i as usize][c]) == p).unwrap_or(0) as u32 };
        let mut ekeys: Vec<_> = emap.keys().copied().collect();
        ekeys.sort_unstable();
        for e in ekeys {
            let inc = &emap[&e];
            let (n0, n1) = (fnrm[inc[0] as usize], fnrm[inc[inc.len() - 1] as usize]);
            if inc.len() != 2 || norm(n0) == 0.0 || norm(n1) == 0.0 || dot(n0, n1) < cos_c {
                continue;
            }
            for p in [e.0, e.1] {
                let (a, b) = (find(&mut uf, corner(inc[0], p)), find(&mut uf, corner(inc[1], p)));
                if a != b {
                    uf[a.max(b) as usize] = a.min(b);
                }
            }
        }
        let mut gsum = vec![[0.0f64; 3]; 3 * tris.len()];
        for i in 0..tris.len() {
            if norm(fnrm[i]) == 0.0 {
                continue;
            }
            for c in 0..3 {
                let r = find(&mut uf, (3 * i + c) as u32) as usize;
                (0..3).for_each(|d| gsum[r][d] += ang[i][c] * fnrm[i][d]);
            }
        }
        let cn: Vec<[V3; 3]> = (0..tris.len())
            .map(|i| {
                let ni = fnrm[i];
                if norm(ni) == 0.0 {
                    return [[0.0; 3]; 3];
                }
                std::array::from_fn(|c| {
                    let u = unit(gsum[find(&mut uf, (3 * i + c) as u32) as usize]);
                    if norm(u) > 0.0 && dot(u, ni) > 0.0 {
                        u
                    } else {
                        ni
                    }
                })
            })
            .collect();
        let sharp: Vec<[bool; 3]> = tris
            .iter()
            .enumerate()
            .map(|(i, t)| {
                std::array::from_fn(|c| {
                    let (a, b) = (key(t[c]), key(t[(c + 1) % 3]));
                    let inc = &emap[&if a < b { (a, b) } else { (b, a) }];
                    inc.len() != 2 || inc.iter().any(|&j| j as usize != i && dot(fnrm[i], fnrm[j as usize]) < cos_c)
                })
            })
            .collect();
        WallNormals { tris: tris.to_vec(), cn, sharp }
    }

    /// Some sharp or open edge of a triangle within `tol` of `w` lies within `tol` of `w`.
    pub fn sharp_within(&self, bvh: &Bvh, w: V3, tol: f64) -> bool {
        bvh.within(w, tol).into_iter().any(|j| self.near_sharp(j, w, tol))
    }

    /// The point `w` of triangle `t` lies within `tol` of a sharp or open edge of that triangle.
    pub fn near_sharp(&self, t: u32, w: V3, tol: f64) -> bool {
        let tr = &self.tris[t as usize];
        (0..3).any(|c| {
            if !self.sharp[t as usize][c] {
                return false;
            }
            let (a, b) = (tr[c], tr[(c + 1) % 3]);
            let e = sub(b, a);
            let l2 = dot(e, e);
            let f = if l2 > 0.0 { (dot(sub(w, a), e) / l2).clamp(0.0, 1.0) } else { 0.0 };
            norm(sub(w, [0, 1, 2].map(|d| a[d] + f * e[d]))) <= tol
        })
    }

    /// Phong normal at the point `w` of triangle `t`.
    pub fn normal(&self, t: u32, w: V3) -> V3 {
        let tr = &self.tris[t as usize];
        let n = cross(sub(tr[1], tr[0]), sub(tr[2], tr[0]));
        let a2 = dot(n, n);
        if a2 <= 0.0 {
            return [0.0; 3];
        }
        let b1 = dot(cross(sub(tr[2], tr[1]), sub(w, tr[1])), n) / a2;
        let b2 = dot(cross(sub(tr[0], tr[2]), sub(w, tr[2])), n) / a2;
        let b = [b1.max(0.0), b2.max(0.0), (1.0 - b1 - b2).max(0.0)];
        let c = &self.cn[t as usize];
        unit([0, 1, 2].map(|d| b[0] * c[0][d] + b[1] * c[1][d] + b[2] * c[2][d]))
    }

    /// Wall point whose Phong normal passes through `q` (see the module notes). `max_shift` bounds the distance from the nearest point of `q`.
    /// Returns (foot, triangle, height s) or None when the iteration does not converge (field gap at sharp edges, too far from the wall).
    pub fn foot(&self, bvh: &Bvh, q: V3, max_shift: f64) -> Option<(V3, u32, f64)> {
        let (d0, w0, t0) = bvh.closest(q);
        if !(d0 > 0.0) {
            return None;
        }
        let tol = 1e-9 * d0;
        // fixed-point iteration w <- closest(q - s N(w)), relaxed by `alpha`. Where the normal turns fast relative to the height (small facets at
        // a nose apex) the plain map (alpha 1) overshoots and oscillates; a damped retry converges to the same fixed point.
        for alpha in [1.0, 0.5, 0.25] {
            let (mut w, mut t) = (w0, t0);
            for _ in 0..(60.0 / alpha) as usize {
                let n = self.normal(t, w);
                let s = dot(sub(q, w), n);
                if s <= 0.0 {
                    break;
                }
                let r = [0, 1, 2].map(|d| q[d] - s * n[d]);
                let (_, w1, t1) = bvh.closest(r);
                let (w1, t1) = if alpha < 1.0 {
                    let (_, w2, t2) = bvh.closest([0, 1, 2].map(|d| w[d] + alpha * (w1[d] - w[d])));
                    (w2, t2)
                } else {
                    (w1, t1)
                };
                let mv = norm(sub(w1, w));
                (w, t) = (w1, t1);
                if mv <= tol {
                    // residual: q - w must be parallel to N(w)
                    let n = self.normal(t, w);
                    let e = sub(q, w);
                    let s = dot(e, n);
                    let perp = norm(sub(e, [0, 1, 2].map(|d| s * n[d])));
                    if s > 0.0 && perp <= 1e-6 * s && norm(sub(w, w0)) <= max_shift {
                        return Some((w, t, s));
                    }
                    break;
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Faceted cylinder of radius `r` about the z axis (`m` facets around, `k` rows), outward normals.
    fn cylinder(r: f64, m: usize, k: usize) -> Vec<Tri> {
        let p = |i: usize, j: usize| {
            let a = 2.0 * std::f64::consts::PI * (i % m) as f64 / m as f64;
            [r * a.cos(), r * a.sin(), j as f64 / k as f64]
        };
        let mut t = Vec::new();
        for i in 0..m {
            for j in 0..k {
                t.push([p(i, j), p(i + 1, j), p(i + 1, j + 1)]);
                t.push([p(i, j), p(i + 1, j + 1), p(i, j + 1)]);
            }
        }
        t
    }

    #[test]
    fn phong_feet_spread_on_faceted_convex_wall() {
        // coarse facets (15 deg each): nearest-point feet of points beyond a facet edge collapse onto the edge, Phong feet do not
        let tris = cylinder(1.0, 24, 4);
        let bvh = Bvh::new(&tris);
        let wn = WallNormals::new(&tris, 25.0);
        let mut near = Vec::new();
        let mut ph = Vec::new();
        for i in 0..40 {
            let a = (i as f64 / 40.0) * 2.0 * std::f64::consts::PI / 24.0 * 2.0;
            let q = [1.2 * a.cos(), 1.2 * a.sin(), 0.5];
            near.push(bvh.closest(q).1);
            let (w, _, s) = wn.foot(&bvh, q, 0.5).expect("phong foot");
            assert!(s > 0.0);
            ph.push(w);
        }
        let ang = |p: V3| p[1].atan2(p[0]);
        // Phong feet: strictly increasing angle (no collapse), nearest feet: many coincide in angle at the facet edge
        for i in 1..40 {
            assert!(ang(ph[i]) > ang(ph[i - 1]) + 1e-6, "phong feet must not collapse ({i})");
        }
        let a_edge = 2.0 * std::f64::consts::PI / 24.0;
        let at_edge = near.iter().filter(|p| (ang(**p) - a_edge).abs() < 1e-9).count();
        assert!(at_edge >= 2, "nearest feet collapse onto the facet edge (got {at_edge})");
    }

    #[test]
    fn sharp_edge_keeps_split_normals() {
        // two faces meeting at 90 deg: the corner normals stay the face normals, a point in the gap has no Phong foot
        let tris: Vec<Tri> = vec![
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]],
            [[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
            [[1.0, 0.0, 0.0], [1.0, 0.0, -1.0], [1.0, 1.0, -1.0]],
            [[1.0, 0.0, 0.0], [1.0, 1.0, -1.0], [1.0, 1.0, 0.0]],
        ];
        let wn = WallNormals::new(&tris, 25.0);
        for c in 0..3 {
            assert!((wn.cn[0][c][2] - 1.0).abs() < 1e-12);
        }
        let bvh = Bvh::new(&tris);
        assert!(wn.foot(&bvh, [1.1, 0.5, 0.1], 1.0).is_none());
        assert!(wn.foot(&bvh, [0.5, 0.5, 0.1], 1.0).is_some());
    }
}
