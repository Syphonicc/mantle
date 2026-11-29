//! conefield: admissible start of the single pillow layer by cone-field ray directions (design FOLDFREE_DESIGN_v1 section 4, stage S4).
//!
//! The core boundary is a conforming quad surface whose quads are axis aligned (normals `+-e_i`); every boundary vertex `v` carries a fibre
//! direction `w_v` towards the shell. The bottom corner tet of a pillow hex at `v` is `t_v |e1 x e2| (n_q . w_v)` (E0), so `w_v` must lie in the
//! cone `K_c(v) = { u : n_q . u >= c for every quad q at v }`. Closest-point directions leave the cones at 2:1 risers.
//!
//! Pipeline of [`build`] (pure, deterministic, independent of the thread count):
//! 1. per-vertex cones from the distinct incident quad normals, margin `c_v = min(c, 0.9 c_H)` (Lemma H); opposite normals = no cone (recorded);
//! 2. exact projection of a direction into `K_c` (small QP, active sets of size <= 3), re-solved if the normalisation breaks the margin;
//! 3. field: violators of the closest-point directions, active region of `ceil(2T/l) + 1` rings around them, Jacobi smoothing with
//!    re-projection and Dirichlet data (the closest-point directions) on the region boundary;
//! 4. ray targets on the shell (miss: closest-point target, flagged);
//! 5. certificates per quad: E2 (cone), E3 (ray length), E4 (rotation bound, sufficient only), E5 (fibre separation, diagnostic) and the
//!    decisive one, all 32 tets of the pillow hex positive through `foldfree`;
//! 6. local fixes of failing quads in order: extra local Jacobi, inflate (thinner pillow, returned as proposed core-boundary moves), pocket list.
//!
//! `sigma_fan` evaluates the fan-tet constant of conjecture C1 numerically (fixed-seed sampling).

use crate::foldfree::{right_column_hex, CellSpec, FoldMesh};

pub type V3 = [f64; 3];

#[inline(always)]
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline(always)]
fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline(always)]
fn mul(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline(always)]
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline(always)]
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline(always)]
fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}
fn unit(a: V3) -> V3 {
    let l = norm(a);
    if l > 1e-300 { mul(a, 1.0 / l) } else { [0.0; 3] }
}

/// The shell as seen by the cone field.
pub trait Shell: Sync {
    /// first intersection of the ray `v + s dir` with the shell, `0 <= s <= smax`
    fn ray(&self, v: V3, dir: V3, smax: f64) -> Option<V3>;
    /// closest point of the shell
    fn project(&self, x: V3) -> Option<V3>;
}

/// per-quad failure bits
pub const E2: u8 = 1;
pub const E3: u8 = 2;
pub const E4: u8 = 4;
pub const CERT: u8 = 8;
pub const E5: u8 = 16;
/// bits that make a quad "not ok" (E4 is a sufficient condition only and is reported as a diagnostic)
pub const FAIL_MASK: u8 = E2 | E3 | CERT | E5;

#[derive(Clone, Debug)]
pub struct ConeCfg {
    /// cone margin c (default 0.25)
    pub c: f64,
    /// maximum ray length in units of the local length scale `h`
    pub max_proj_h: f64,
    /// rays that miss within `max_proj_h h` are retried up to `ray_ext` times that length (E3 then fails, inflate shortens them)
    pub ray_ext: f64,
    /// minimum ray length in units of `h` (E3)
    pub t_min_frac: f64,
    /// admissibility threshold of the pillow certificate (relative det J)
    pub tau: f64,
    pub threads: usize,
    pub fan_samples: usize,
    pub fan_seed: u64,
    /// cap of the Jacobi iterations
    pub max_iters: usize,
    /// extra local Jacobi iterations on the vertices of failing quads (fix a)
    pub extra_jacobi: usize,
    /// inflate fractions of the ray length (fix b)
    pub inflate: [f64; 2],
    /// pocket proximity factor (opposing quad closer than `pocket_factor c T`)
    pub pocket_factor: f64,
    /// E5: fibres of non-adjacent vertices closer than `e5_frac min(h)` fail
    pub e5_frac: f64,
    /// active region: `ceil(region_factor T / l) + 1` rings around a violator (spec: 2)
    pub region_factor: f64,
    /// soft margin of the field (>= c): projections of the field use `K_{c_field}` (clamped by Lemma H), the certified cone stays `K_c`;
    /// fix (a) relaxes the field to `K_c` where the certificates fail. Default `c` (= no soft margin).
    pub c_field: f64,
    /// rings around the failing quads relaxed by fix (a)
    pub fix_rings: usize,
    /// apply the local fixes
    pub fix: bool,
}

impl Default for ConeCfg {
    fn default() -> ConeCfg {
        ConeCfg { c: 0.25, max_proj_h: 2.5, ray_ext: 2.0, t_min_frac: 0.02, tau: 1e-6, threads: crate::foldfree::default_threads(), fan_samples: 4000, fan_seed: 12345, max_iters: 300, extra_jacobi: 50, inflate: [0.25, 0.5], pocket_factor: 2.0, e5_frac: 0.1, region_factor: 2.0, c_field: 0.25, fix_rings: 2, fix: true }
    }
}

pub struct ConeInput<'a> {
    /// core-boundary vertices
    pub xs: &'a [V3],
    /// quads, right-hand about the outward (out of the core) normal
    pub quads: &'a [[u32; 4]],
    /// closest-point targets (`d0 = normalize(cp - x)`, `T = |cp - x|`)
    pub cp: &'a [V3],
    /// per-vertex length scale (hmax)
    pub h: &'a [f64],
}

#[derive(Clone, Debug, Default)]
pub struct ConeStats {
    pub n_violators: usize,
    pub n_active: usize,
    pub iters: usize,
    pub n_projected: usize,
    pub n_lemma_h: usize,
    pub n_no_cone: usize,
    pub n_ray_miss: usize,
    pub e2_fail: usize,
    pub e3_fail: usize,
    pub e4_fail: usize,
    pub e5_fail: usize,
    pub cert_fail: usize,
    /// quads failing (E2, E3, E5 or tets) before / after the local fixes
    pub fail_initial: usize,
    pub fail_final: usize,
    /// vertices moved by inflate
    pub inflated: usize,
    pub pockets: usize,
    pub sigma: f64,
    pub sigma_fan: f64,
    /// extra-Jacobi fix accepted
    pub refined: bool,
}

#[derive(Clone, Debug, Default)]
pub struct ConeResult {
    /// fibre directions
    pub w: Vec<V3>,
    /// ray targets (closest-point target where the ray missed or the vertex is outside the active region)
    pub targets: Vec<V3>,
    /// vertex flagged: ray miss
    pub miss: Vec<bool>,
    /// per quad: no failure bit of `FAIL_MASK`
    pub quad_ok: Vec<bool>,
    /// per quad failure bits (`E2 | E3 | E4 | CERT | E5`)
    pub quad_bits: Vec<u8>,
    /// proposed core-boundary moves (vertex, new position), ascending vertex
    pub moves: Vec<(u32, V3)>,
    /// connected failing quads that look like pockets (quad indices)
    pub pockets: Vec<Vec<u32>>,
    pub stats: ConeStats,
}

// ---------------------------------------------------------------------------------------------------------------------------------
// cones and projection
// ---------------------------------------------------------------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
struct Cone {
    n: Vec<V3>,
    c: f64,
    /// soft margin of the field (>= c): the field is projected into `K_cs`, the certified cone is `K_c`
    cs: f64,
    wh: V3,
    no_cone: bool,
}

/// Distinct unit normals (within 1e-9 of each other) from a list.
fn distinct(ns: impl Iterator<Item = V3>) -> Vec<V3> {
    let mut out: Vec<V3> = Vec::new();
    for n in ns {
        if !out.iter().any(|&m| dot(m, n) > 1.0 - 1e-9) {
            out.push(n);
        }
    }
    out
}

fn make_cone(normals: Vec<V3>, c: f64, c_soft: f64) -> Cone {
    if normals.is_empty() {
        return Cone { n: normals, c: 0.0, cs: 0.0, wh: [0.0; 3], no_cone: true };
    }
    let opposite = (0..normals.len()).any(|i| (i + 1..normals.len()).any(|j| dot(normals[i], normals[j]) <= -1.0 + 1e-9));
    let s = normals.iter().fold([0.0; 3], |a, &n| add(a, n));
    let wh = unit(s);
    let ch = normals.iter().map(|&n| dot(n, wh)).fold(f64::INFINITY, f64::min);
    if opposite || norm(s) < 1e-9 || ch < 1e-6 {
        return Cone { n: normals, c: 0.0, cs: 0.0, wh, no_cone: true };
    }
    let c = c.min(0.9 * ch);
    Cone { c, cs: c_soft.max(c).min(0.9 * ch), n: normals, wh, no_cone: false }
}

fn solve3(g: [[f64; 3]; 3], r: V3) -> Option<V3> {
    let det = g[0][0] * (g[1][1] * g[2][2] - g[1][2] * g[2][1]) - g[0][1] * (g[1][0] * g[2][2] - g[1][2] * g[2][0]) + g[0][2] * (g[1][0] * g[2][1] - g[1][1] * g[2][0]);
    if det.abs() < 1e-12 {
        return None;
    }
    let cof = |i: usize, j: usize| {
        let (a, b) = ((i + 1) % 3, (i + 2) % 3);
        let (c, d) = ((j + 1) % 3, (j + 2) % 3);
        g[a][c] * g[b][d] - g[a][d] * g[b][c]
    };
    // inverse = adj / det, adj[i][j] = cof(j, i)
    let mut x = [0.0; 3];
    for i in 0..3 {
        for j in 0..3 {
            x[i] += cof(j, i) * r[j] / det;
        }
    }
    Some(x)
}

/// Exact projection of `d` onto `{ w : n_i . w >= c }` (unit `n_i`): minimiser of `|w - d|^2`, by enumeration of the active sets of size <= 3
/// (KKT: multipliers >= 0, primal feasible). `None` if the set is empty (or numerically degenerate).
pub fn project_qp(d: V3, n: &[V3], c: f64) -> Option<V3> {
    let m = n.len();
    let tol = 1e-12;
    let feasible = |w: V3| n.iter().all(|&ni| dot(ni, w) >= c - tol);
    if feasible(d) {
        return Some(d);
    }
    let mut best: Option<(f64, V3)> = None;
    let mut consider = |w: V3| {
        if feasible(w) {
            let e = dot(sub(w, d), sub(w, d));
            if best.is_none_or(|b| e < b.0) {
                best = Some((e, w));
            }
        }
    };
    for i in 0..m {
        let l = c - dot(n[i], d);
        if l >= -tol {
            consider(add(d, mul(n[i], l)));
        }
    }
    for i in 0..m {
        for j in i + 1..m {
            let g = dot(n[i], n[j]);
            let det = 1.0 - g * g;
            if det < 1e-12 {
                continue;
            }
            let (ri, rj) = (c - dot(n[i], d), c - dot(n[j], d));
            let (li, lj) = ((ri - g * rj) / det, (rj - g * ri) / det);
            if li >= -tol && lj >= -tol {
                consider(add(d, add(mul(n[i], li), mul(n[j], lj))));
            }
        }
    }
    for i in 0..m {
        for j in i + 1..m {
            for k in j + 1..m {
                let ns = [n[i], n[j], n[k]];
                let g = [[1.0, dot(ns[0], ns[1]), dot(ns[0], ns[2])], [dot(ns[0], ns[1]), 1.0, dot(ns[1], ns[2])], [dot(ns[0], ns[2]), dot(ns[1], ns[2]), 1.0]];
                let r = [c - dot(ns[0], d), c - dot(ns[1], d), c - dot(ns[2], d)];
                if let Some(l) = solve3(g, r) {
                    if l.iter().all(|&x| x >= -tol) {
                        consider(add(d, add(mul(ns[0], l[0]), add(mul(ns[1], l[1]), mul(ns[2], l[2])))));
                    }
                }
            }
        }
    }
    best.map(|b| b.1)
}

/// Projection of the unit direction `d` into the cone, normalised, with `min n . w >= c (1 - 1e-12)` verified. Returns the direction and
/// whether the Lemma-H fallback had to be used.
fn project_unit(d: V3, cone: &Cone) -> (V3, bool) {
    project_unit_m(d, cone, cone.c)
}

/// `project_unit` with margin `m` (the soft margin `cone.cs` or the certified one `cone.c`)
fn project_unit_m(d: V3, cone: &Cone, m: f64) -> (V3, bool) {
    let minc = |w: V3| cone.n.iter().map(|&n| dot(n, w)).fold(f64::INFINITY, f64::min);
    if cone.no_cone {
        return (d, false);
    }
    let ok = |w: V3| minc(w) >= m * (1.0 - 1e-12);
    if ok(d) {
        return (d, false);
    }
    // the fixed point `cm <- cm c / achieved` converges linearly with ratio about c^2 (one active constraint: cm = c / sqrt(1 - c^2))
    let mut cm = m;
    for _ in 0..30 {
        if let Some(w) = project_qp(d, &cone.n, cm) {
            let wn = unit(w);
            if norm(wn) > 0.0 && ok(wn) {
                return (wn, false);
            }
            let a = minc(wn);
            if a <= 0.0 {
                break;
            }
            cm *= m / a;
        } else {
            break;
        }
    }
    (cone.wh, true)
}

/// Closest-point-type direction `d` projected into the cone of the given (not necessarily distinct) unit quad normals with margin
/// `min(c, 0.9 c_H)`; `None` if the normals have no common cone (opposite pair).
pub fn cone_projected(d: V3, normals: impl Iterator<Item = V3>, c: f64) -> Option<V3> {
    let cone = make_cone(distinct(normals), c, c);
    if cone.no_cone {
        return None;
    }
    let l = norm(d);
    if !(l > 1e-300) {
        return Some(cone.wh);
    }
    Some(project_unit(mul(d, 1.0 / l), &cone).0)
}

// ---------------------------------------------------------------------------------------------------------------------------------
// deterministic helpers
// ---------------------------------------------------------------------------------------------------------------------------------

/// `f(i)` for `i in 0..n` on up to `threads` threads; the result does not depend on the thread count.
fn par_idx<R: Send, F: Fn(usize) -> R + Sync>(n: usize, threads: usize, f: F) -> Vec<R> {
    const CH: usize = 512;
    let nch = n.div_ceil(CH);
    let nt = threads.max(1).min(nch.max(1));
    if nt <= 1 {
        return (0..n).map(&f).collect();
    }
    let per = nch.div_ceil(nt);
    let fr = &f;
    let mut out: Vec<R> = Vec::with_capacity(n);
    std::thread::scope(|s| {
        let hs: Vec<_> = (0..nt)
            .map(|t| {
                let (a, b) = ((t * per * CH).min(n), ((t + 1) * per * CH).min(n));
                s.spawn(move || (a..b).map(fr).collect::<Vec<R>>())
            })
            .collect();
        for h in hs {
            out.extend(h.join().expect("conefield worker panicked"));
        }
    });
    out
}

/// splitmix64 (fixed-seed RNG, no crates)
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn f(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.f()
    }
}

/// Spatial hash over points (sorted cell list; deterministic).
struct Grid {
    l: f64,
    cells: Vec<([i32; 3], u32)>,
}
impl Grid {
    fn cell(&self, p: V3) -> [i32; 3] {
        [(p[0] / self.l).floor() as i32, (p[1] / self.l).floor() as i32, (p[2] / self.l).floor() as i32]
    }
    /// every item inserted into all cells overlapped by its box
    fn new(l: f64, boxes: impl Iterator<Item = (V3, V3)>) -> Grid {
        let mut g = Grid { l: l.max(1e-300), cells: Vec::new() };
        for (i, (lo, hi)) in boxes.enumerate() {
            let (a, b) = (g.cell(lo), g.cell(hi));
            for x in a[0]..=b[0] {
                for y in a[1]..=b[1] {
                    for z in a[2]..=b[2] {
                        g.cells.push(([x, y, z], i as u32));
                    }
                }
            }
        }
        g.cells.sort_unstable();
        g
    }
    fn items_in(&self, c: [i32; 3]) -> &[([i32; 3], u32)] {
        let a = self.cells.partition_point(|e| e.0 < c);
        let b = self.cells.partition_point(|e| e.0 <= c);
        &self.cells[a..b]
    }
    /// candidates (with repetitions) whose box overlaps a cell of the box `lo..hi`
    fn query(&self, lo: V3, hi: V3, out: &mut Vec<u32>) {
        out.clear();
        let (a, b) = (self.cell(lo), self.cell(hi));
        for x in a[0]..=b[0] {
            for y in a[1]..=b[1] {
                for z in a[2]..=b[2] {
                    out.extend(self.items_in([x, y, z]).iter().map(|e| e.1));
                }
            }
        }
        out.sort_unstable();
        out.dedup();
    }
}

/// minimum distance between segments `p1 q1` and `p2 q2` (Ericson)
fn seg_dist(p1: V3, q1: V3, p2: V3, q2: V3) -> f64 {
    let (d1, d2, r) = (sub(q1, p1), sub(q2, p2), sub(p1, p2));
    let (a, e, f) = (dot(d1, d1), dot(d2, d2), dot(d2, r));
    let (s, t);
    if a <= 1e-300 && e <= 1e-300 {
        return norm(r);
    }
    if a <= 1e-300 {
        s = 0.0;
        t = (f / e).clamp(0.0, 1.0);
    } else {
        let c = dot(d1, r);
        if e <= 1e-300 {
            t = 0.0;
            s = (-c / a).clamp(0.0, 1.0);
        } else {
            let b = dot(d1, d2);
            let den = a * e - b * b;
            let mut s0 = if den > 1e-14 * a * e { ((b * f - c * e) / den).clamp(0.0, 1.0) } else { 0.0 };
            let mut t0 = (b * s0 + f) / e;
            if t0 < 0.0 {
                t0 = 0.0;
                s0 = (-c / a).clamp(0.0, 1.0);
            } else if t0 > 1.0 {
                t0 = 1.0;
                s0 = ((b - c) / a).clamp(0.0, 1.0);
            }
            s = s0;
            t = t0;
        }
    }
    norm(sub(add(p1, mul(d1, s)), add(p2, mul(d2, t))))
}

// ---------------------------------------------------------------------------------------------------------------------------------
// pillow certificate through foldfree
// ---------------------------------------------------------------------------------------------------------------------------------

/// `true` per hex of `hexes` (VTK order: bottom quad then top) if all its tets (corner + fan families) and face pyramids are admissible at
/// `tau` relative to the right-column target of height `heights[i]` over the bottom quad.
pub fn hex_certificates(hexes: &[[V3; 8]], heights: &[f64], tau: f64, threads: usize) -> Vec<bool> {
    let mut out = vec![false; hexes.len()];
    const BATCH: usize = 20000;
    let mut start = 0;
    while start < hexes.len() {
        let end = (start + BATCH).min(hexes.len());
        // cells whose target is valid
        let mut idx: Vec<usize> = Vec::new();
        let mut tg: Vec<V3> = Vec::new();
        for i in start..end {
            let h = &hexes[i];
            let t = right_column_hex([h[0], h[1], h[2], h[3]], heights[i]);
            if !(heights[i] > 0.0) || !t.iter().all(|p| p.iter().all(|x| x.is_finite())) {
                continue;
            }
            let mut m = FoldMesh::new(8, &[CellSpec::Hex([0, 1, 2, 3, 4, 5, 6, 7])]);
            if m.set_targets(t.to_vec()).is_err() {
                continue;
            }
            idx.push(i);
            tg.extend_from_slice(&t);
        }
        if !idx.is_empty() {
            let cells: Vec<CellSpec> = (0..idx.len() as u32).map(|k| CellSpec::Hex(std::array::from_fn(|j| 8 * k + j as u32))).collect();
            let mut m = FoldMesh::new(8 * idx.len(), &cells);
            m.set_targets(tg).expect("targets validated");
            let x: Vec<V3> = idx.iter().flat_map(|&i| hexes[i].iter().copied()).collect();
            let cert = m.certificate(&x, tau, -1e-15, threads);
            for &i in &idx {
                out[i] = true;
            }
            for &b in &cert.bad_cells {
                out[idx[b as usize]] = false;
            }
        }
        start = end;
    }
    out
}

fn fan_sigma_from_c(c: f64) -> f64 {
    (1.0 + c).sqrt() - 1.0
}

/// Numerical fan-tet constant (conjecture C1): over `samples` fixed-seed random configurations on the unit axis quad (common height
/// `T in [0.25, 4]`, base direction uniform in `K_c`, corner fibres rotated by random angles, one or four corners perturbed, all in `K_c`),
/// the largest `s` such that every sample with `T Delta <= s` (Delta = max pairwise fibre difference) has all 32 tets of its hex positive.
/// (= the smallest `T Delta` among the failing samples, or the largest sampled one if none fails.)
pub fn sigma_fan(c: f64, samples: usize, seed: u64) -> f64 {
    let mut rng = Rng(seed);
    let quad = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
    let mut hexes: Vec<[V3; 8]> = Vec::with_capacity(samples);
    let mut heights: Vec<f64> = Vec::with_capacity(samples);
    let mut meas: Vec<f64> = Vec::with_capacity(samples);
    let mut guard = 0;
    while hexes.len() < samples && guard < 50 * samples.max(1) {
        guard += 1;
        let z = rng.range(c, 1.0);
        let az = rng.range(0.0, 2.0 * std::f64::consts::PI);
        let r = (1.0 - z * z).sqrt();
        let w0 = [r * az.cos(), r * az.sin(), z];
        let e1 = unit(cross(w0, if w0[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] }));
        let e2 = cross(w0, e1);
        let t = (rng.range(0.25f64.ln(), 4.0f64.ln())).exp();
        let one = rng.f() < 0.5;
        let which = (rng.next_u64() % 4) as usize;
        let mut w = [w0; 4];
        for (a, wa) in w.iter_mut().enumerate() {
            let phi = rng.range(1e-3f64.ln(), 1.4f64.ln()).exp();
            let psi = rng.range(0.0, 2.0 * std::f64::consts::PI);
            if one && a != which {
                continue;
            }
            *wa = unit(add(w0, mul(add(mul(e1, psi.cos()), mul(e2, psi.sin())), phi.tan())));
        }
        if w.iter().any(|v| v[2] < c) {
            continue;
        }
        let mut dl: f64 = 0.0;
        for a in 0..4 {
            for b in a + 1..4 {
                dl = dl.max(norm(sub(w[a], w[b])));
            }
        }
        let mut h = [[0.0; 3]; 8];
        for a in 0..4 {
            h[a] = quad[a];
            h[a + 4] = add(quad[a], mul(w[a], t));
        }
        hexes.push(h);
        heights.push(t);
        meas.push(t * dl);
    }
    let ok = hex_certificates(&hexes, &heights, 1e-6, 1);
    let mut s = f64::INFINITY;
    for i in 0..hexes.len() {
        if !ok[i] {
            s = s.min(meas[i]);
        }
    }
    if s.is_finite() { s } else { meas.iter().copied().fold(0.0, f64::max) }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// the field
// ---------------------------------------------------------------------------------------------------------------------------------

struct Geo<'a> {
    inp: &'a ConeInput<'a>,
    nv: usize,
    inc: Vec<Vec<u32>>,
    nbr: Vec<Vec<u32>>,
    qn: Vec<V3>,
    ell: Vec<f64>,
    cones: Vec<Cone>,
    d0: Vec<V3>,
    tcp: Vec<f64>,
}

impl Geo<'_> {
    fn quad_pts(&self, q: usize, xs: &[V3]) -> [V3; 4] {
        self.inp.quads[q].map(|v| xs[v as usize])
    }
}

fn jacobi(geo: &Geo, w: &mut [V3], verts: &[u32], iters: usize, soft: bool) {
    let mut nw: Vec<V3> = vec![[0.0; 3]; verts.len()];
    for _ in 0..iters {
        for (k, &v) in verts.iter().enumerate() {
            let v = v as usize;
            let cone = &geo.cones[v];
            if cone.no_cone {
                nw[k] = w[v];
                continue;
            }
            let s = geo.nbr[v].iter().fold(w[v], |a, &u| add(a, w[u as usize]));
            let d = unit(s);
            nw[k] = project_unit_m(if norm(d) > 0.0 { d } else { w[v] }, cone, if soft { cone.cs } else { cone.c }).0;
        }
        for (k, &v) in verts.iter().enumerate() {
            w[v as usize] = nw[k];
        }
    }
}

/// ray targets of the listed vertices: (target, t, miss). Vertices with `w == d0` take the closest-point target without a ray.
fn rays_for(geo: &Geo, shell: &dyn Shell, cfg: &ConeCfg, w: &[V3], verts: &[u32], xs: &[V3]) -> Vec<(V3, bool)> {
    par_idx(verts.len(), cfg.threads, |k| {
        let v = verts[k] as usize;
        if w[v] == geo.d0[v] {
            return (geo.inp.cp[v], false);
        }
        let smax = cfg.max_proj_h * geo.inp.h[v];
        match shell.ray(xs[v], w[v], smax).or_else(|| if cfg.ray_ext > 1.0 { shell.ray(xs[v], w[v], cfg.ray_ext * smax) } else { None }) {
            Some(p) => (p, false),
            None => (geo.inp.cp[v], true),
        }
    })
}

struct Eval {
    bits: Vec<u8>,
}

fn evaluate(geo: &Geo, cfg: &ConeCfg, sig_eff: f64, xs: &[V3], w: &[V3], tg: &[V3], miss: &[bool], active: &[bool], qs: Option<&[u32]>) -> Eval {
    let nq = geo.inp.quads.len();
    let list: Vec<u32> = match qs {
        Some(l) => l.to_vec(),
        None => (0..nq as u32).collect(),
    };
    // E2, E3, E4
    let b1: Vec<u8> = par_idx(list.len(), cfg.threads, |k| {
        let q = list[k] as usize;
        let qd = geo.inp.quads[q];
        let n = geo.qn[q];
        let mut bits = 0u8;
        let (mut tmax, mut cmin) = (0.0f64, f64::INFINITY);
        let mut dl: f64 = 0.0;
        for a in 0..4 {
            let v = qd[a] as usize;
            let cone = &geo.cones[v];
            if cone.no_cone || dot(n, w[v]) < cone.c * (1.0 - 1e-9) {
                bits |= E2;
            }
            cmin = cmin.min(cone.c);
            let t = norm(sub(tg[v], xs[v]));
            let h = geo.inp.h[v];
            if miss[v] || t < cfg.t_min_frac * h || t > cfg.max_proj_h * h * (1.0 + 1e-9) {
                bits |= E3;
            }
            tmax = tmax.max(t);
            for b in a + 1..4 {
                dl = dl.max(norm(sub(w[v], w[qd[b] as usize])));
            }
        }
        let p = geo.quad_pts(q, xs);
        let lq = (0..4).map(|a| norm(sub(p[(a + 1) % 4], p[a]))).fold(f64::INFINITY, f64::min);
        let sg = fan_sigma_from_c(cmin.max(0.0)).min(sig_eff);
        if tmax * dl > sg * lq {
            bits |= E4;
        }
        bits
    });
    // tets
    let hexes: Vec<[V3; 8]> = list
        .iter()
        .map(|&q| {
            let qd = geo.inp.quads[q as usize];
            std::array::from_fn(|i| if i < 4 { xs[qd[i] as usize] } else { tg[qd[i - 4] as usize] })
        })
        .collect();
    let heights: Vec<f64> = list.iter().map(|&q| geo.inp.quads[q as usize].iter().map(|&v| norm(sub(tg[v as usize], xs[v as usize]))).sum::<f64>() / 4.0).collect();
    let ok = hex_certificates(&hexes, &heights, cfg.tau, cfg.threads);
    let mut bits = vec![0u8; nq];
    for (k, &q) in list.iter().enumerate() {
        bits[q as usize] = b1[k] | if ok[k] { 0 } else { CERT };
    }
    // E5 (fibre separation) over the full set only
    if qs.is_none() {
        for v in e5_flags(geo, cfg, xs, tg, active) {
            for &q in &geo.inc[v as usize] {
                bits[q as usize] |= E5;
            }
        }
    }
    Eval { bits }
}

/// vertices whose fibre (`x_v -> target_v`) comes closer than `e5_frac min(h)` to the fibre of a non-adjacent vertex (the active vertices are
/// the queries; both vertices of an offending pair are returned, ascending)
fn e5_flags(geo: &Geo, cfg: &ConeCfg, xs: &[V3], tg: &[V3], active: &[bool]) -> Vec<u32> {
    let nv = geo.nv;
    let lmax = (0..nv).map(|v| norm(sub(tg[v], xs[v]))).fold(0.0, f64::max);
    if nv == 0 || lmax <= 0.0 {
        return Vec::new();
    }
    let bx = |v: usize| -> (V3, V3) { (std::array::from_fn(|d| xs[v][d].min(tg[v][d])), std::array::from_fn(|d| xs[v][d].max(tg[v][d]))) };
    let grid = Grid::new(lmax, (0..nv).map(bx));
    let qv: Vec<u32> = (0..nv as u32).filter(|&v| active[v as usize]).collect();
    let parts: Vec<Vec<(u32, u32)>> = par_idx(qv.len(), cfg.threads, |k| {
        let a = qv[k] as usize;
        let (lo, hi) = bx(a);
        let mut cand = Vec::new();
        grid.query(lo, hi, &mut cand);
        let mut out = Vec::new();
        for b in cand {
            let b = b as usize;
            if b == a || geo.nbr[a].binary_search(&(b as u32)).is_ok() || geo.inc[a].iter().any(|q| geo.inc[b].contains(q)) {
                continue;
            }
            let thr = cfg.e5_frac * geo.inp.h[a].min(geo.inp.h[b]);
            if seg_dist(xs[a], tg[a], xs[b], tg[b]) < thr {
                out.push((a as u32, b as u32));
            }
        }
        out
    });
    let mut f: Vec<u32> = parts.into_iter().flatten().flat_map(|(a, b)| [a, b]).collect();
    f.sort_unstable();
    f.dedup();
    f
}

/// Builds the cone field, ray targets and certificates for the core-boundary quad patch.
pub fn build(inp: &ConeInput, shell: &dyn Shell, cfg: &ConeCfg) -> ConeResult {
    let nv = inp.xs.len();
    let nq = inp.quads.len();
    let mut st = ConeStats { sigma: fan_sigma_from_c(cfg.c), ..Default::default() };
    st.sigma_fan = sigma_fan(cfg.c, cfg.fan_samples, cfg.fan_seed);
    let sig_eff = st.sigma.min(st.sigma_fan);

    // topology
    let mut inc: Vec<Vec<u32>> = vec![Vec::new(); nv];
    let mut nbr: Vec<Vec<u32>> = vec![Vec::new(); nv];
    let mut qn: Vec<V3> = Vec::with_capacity(nq);
    for (qi, q) in inp.quads.iter().enumerate() {
        let p = q.map(|v| inp.xs[v as usize]);
        qn.push(unit(cross(sub(p[2], p[0]), sub(p[3], p[1]))));
        for t in 0..4 {
            inc[q[t] as usize].push(qi as u32);
            nbr[q[t] as usize].push(q[(t + 1) % 4]);
            nbr[q[t] as usize].push(q[(t + 3) % 4]);
        }
    }
    for n in nbr.iter_mut() {
        n.sort_unstable();
        n.dedup();
    }
    let ell: Vec<f64> = (0..nv)
        .map(|v| {
            let l: f64 = nbr[v].iter().map(|&u| norm(sub(inp.xs[u as usize], inp.xs[v]))).sum();
            if nbr[v].is_empty() { inp.h[v] } else { l / nbr[v].len() as f64 }
        })
        .collect();
    let cones: Vec<Cone> = (0..nv).map(|v| make_cone(distinct(inc[v].iter().map(|&q| qn[q as usize])), cfg.c, cfg.c_field)).collect();
    let mut d0: Vec<V3> = Vec::with_capacity(nv);
    let mut tcp: Vec<f64> = Vec::with_capacity(nv);
    for v in 0..nv {
        let d = sub(inp.cp[v], inp.xs[v]);
        tcp.push(norm(d));
        d0.push(if norm(d) > 1e-300 { unit(d) } else { cones[v].wh });
    }
    let geo = Geo { inp, nv, inc, nbr, qn, ell, cones, d0, tcp };
    st.n_no_cone = geo.cones.iter().filter(|c| c.no_cone).count();

    // violators and active region
    let minc = |v: usize, w: V3| geo.cones[v].n.iter().map(|&n| dot(n, w)).fold(f64::INFINITY, f64::min);
    let viol: Vec<bool> = (0..nv).map(|v| !geo.cones[v].no_cone && minc(v, geo.d0[v]) < geo.cones[v].c * (1.0 - 1e-12)).collect();
    st.n_violators = viol.iter().filter(|&&b| b).count();
    let mut rem = vec![-1i32; nv];
    let (mut tsum, mut lsum) = (0.0, 0.0);
    for v in 0..nv {
        if viol[v] {
            rem[v] = ((cfg.region_factor * geo.tcp[v] / geo.ell[v].max(1e-300)).ceil() as i32 + 1).clamp(1, 40);
            tsum += geo.tcp[v];
            lsum += geo.ell[v];
        }
    }
    let kmax = rem.iter().copied().max().unwrap_or(-1);
    for r in (1..=kmax).rev() {
        for v in 0..nv {
            if rem[v] == r {
                for &u in &geo.nbr[v] {
                    rem[u as usize] = rem[u as usize].max(r - 1);
                }
            }
        }
    }
    let active: Vec<bool> = rem.iter().map(|&r| r >= 0).collect();
    let act: Vec<u32> = (0..nv as u32).filter(|&v| active[v as usize]).collect();
    st.n_active = act.len();
    let mut w = geo.d0.clone();
    for &v in &act {
        let v = v as usize;
        let (p, lh) = project_unit_m(w[v], &geo.cones[v], geo.cones[v].cs);
        if p != geo.d0[v] {
            st.n_projected += 1;
        }
        st.n_lemma_h += lh as usize;
        w[v] = p;
    }
    if st.n_violators > 0 {
        let nvl = st.n_violators as f64;
        let (tm, lm) = (tsum / nvl, lsum / nvl);
        let it = ((cfg.region_factor * tm / (st.sigma * lm.max(1e-300))).powi(2).ceil() as usize).clamp(10, cfg.max_iters);
        st.iters = it;
        jacobi(&geo, &mut w, &act, it, true);
    }

    // targets
    let all: Vec<u32> = (0..nv as u32).collect();
    let mut xs = inp.xs.to_vec();
    let mut tg: Vec<V3> = vec![[0.0; 3]; nv];
    let mut miss = vec![false; nv];
    for (v, (p, m)) in rays_for(&geo, shell, cfg, &w, &all, &xs).into_iter().enumerate() {
        tg[v] = p;
        miss[v] = m;
    }
    st.n_ray_miss = miss.iter().filter(|&&m| m).count();
    let mut ev = evaluate(&geo, cfg, sig_eff, &xs, &w, &tg, &miss, &active, None);
    let nfail = |e: &Eval| e.bits.iter().filter(|&&b| b & FAIL_MASK != 0).count();
    st.fail_initial = nfail(&ev);
    // diagnostics of the field as computed
    let count = |e: &Eval, bit: u8| e.bits.iter().filter(|&&b| b & bit != 0).count();
    (st.e2_fail, st.e3_fail, st.e4_fail, st.e5_fail, st.cert_fail) = (count(&ev, E2), count(&ev, E3), count(&ev, E4), count(&ev, E5), count(&ev, CERT));

    let mut moves: Vec<(u32, V3)> = Vec::new();
    if cfg.fix && st.fail_initial > 0 {
        // (a) extra local Jacobi on the vertices of failing quads (everything else frozen)
        let mut fv: Vec<u32> = (0..nq).filter(|&q| ev.bits[q] & FAIL_MASK != 0).flat_map(|q| inp.quads[q]).collect();
        fv.sort_unstable();
        fv.dedup();
        for _ in 0..cfg.fix_rings {
            let mut more: Vec<u32> = fv.iter().flat_map(|&v| geo.nbr[v as usize].iter().copied()).collect();
            more.extend_from_slice(&fv);
            more.sort_unstable();
            more.dedup();
            fv = more;
        }
        let mut w2 = w.clone();
        jacobi(&geo, &mut w2, &fv, cfg.extra_jacobi, false);
        let changed: Vec<u32> = fv.iter().copied().filter(|&v| w2[v as usize] != w[v as usize]).collect();
        if !changed.is_empty() {
            let (mut tg2, mut miss2) = (tg.clone(), miss.clone());
            for (&v, (p, m)) in changed.iter().zip(rays_for(&geo, shell, cfg, &w2, &changed, &xs)) {
                tg2[v as usize] = p;
                miss2[v as usize] = m;
            }
            let mut act2 = active.clone();
            for &v in &fv {
                act2[v as usize] = true;
            }
            let ev2 = evaluate(&geo, cfg, sig_eff, &xs, &w2, &tg2, &miss2, &act2, None);
            if nfail(&ev2) < nfail(&ev) {
                (w, tg, miss, ev) = (w2, tg2, miss2, ev2);
                st.refined = true;
            }
        }
        // (b) inflate: thinner pillows by moving the core-boundary vertices of a failing quad along w
        let mut frac = vec![0.0f64; nv];
        let failing: Vec<u32> = (0..nq as u32).filter(|&q| ev.bits[q as usize] & FAIL_MASK != 0).collect();
        let tl = |v: usize| norm(sub(tg[v], inp.xs[v]));
        let fixable = CERT | E3;
        for &q in &failing {
            let qd = inp.quads[q as usize];
            let mut region: Vec<u32> = qd.iter().flat_map(|&v| geo.inc[v as usize].iter().copied()).collect();
            region.sort_unstable();
            region.dedup();
            let quick = |xs: &[V3]| evaluate(&geo, cfg, sig_eff, xs, &w, &tg, &miss, &active, Some(&region));
            let cur = quick(&xs);
            if cur.bits[q as usize] & fixable == 0 {
                continue;
            }
            let nbad = |e: &Eval, bit: u8| region.iter().filter(|&&r| e.bits[r as usize] & bit != 0).count();
            for &f in &cfg.inflate {
                let mut xt = xs.clone();
                let mut moved = Vec::new();
                for &v in &qd {
                    let v = v as usize;
                    if f > frac[v] && !geo.cones[v].no_cone && !miss[v] {
                        xt[v] = add(inp.xs[v], mul(w[v], f * tl(v)));
                        moved.push(v);
                    }
                }
                if moved.is_empty() {
                    continue;
                }
                let e = quick(&xt);
                if e.bits[q as usize] & fixable == 0 && nbad(&e, CERT) <= nbad(&cur, CERT) && nbad(&e, E3) <= nbad(&cur, E3) {
                    for &v in &moved {
                        frac[v] = f;
                    }
                    xs = xt;
                    break;
                }
            }
        }
        for v in 0..nv {
            if frac[v] > 0.0 {
                moves.push((v as u32, xs[v]));
            }
        }
        st.inflated = moves.len();
        if !moves.is_empty() {
            ev = evaluate(&geo, cfg, sig_eff, &xs, &w, &tg, &miss, &active, None);
        }
    }
    st.fail_final = nfail(&ev);
    (st.e2_fail, st.e3_fail, st.e4_fail, st.e5_fail, st.cert_fail) = (count(&ev, E2), count(&ev, E3), count(&ev, E4), count(&ev, E5), count(&ev, CERT));
    st.n_ray_miss = miss.iter().filter(|&&m| m).count();

    // (c) pockets
    let pockets = find_pockets(&geo, cfg, &xs, &tg, &ev.bits);
    st.pockets = pockets.len();
    let quad_ok: Vec<bool> = ev.bits.iter().map(|&b| b & FAIL_MASK == 0).collect();
    ConeResult { w, targets: tg, miss, quad_ok, quad_bits: ev.bits, moves, pockets, stats: st }
}

/// Connected failing quads (shared vertex) that contain an E3 / E5 failure or whose target is closer than `pocket_factor c T` to an opposing
/// quad (normals within 0.1 of antiparallel).
fn find_pockets(geo: &Geo, cfg: &ConeCfg, xs: &[V3], tg: &[V3], bits: &[u8]) -> Vec<Vec<u32>> {
    let nq = geo.inp.quads.len();
    let failing: Vec<u32> = (0..nq as u32).filter(|&q| bits[q as usize] & FAIL_MASK != 0).collect();
    if failing.is_empty() {
        return Vec::new();
    }
    // components
    let mut comp: Vec<i64> = vec![-1; nq];
    let mut comps: Vec<Vec<u32>> = Vec::new();
    for &s in &failing {
        if comp[s as usize] >= 0 {
            continue;
        }
        let id = comps.len() as i64;
        let mut stack = vec![s];
        comp[s as usize] = id;
        let mut members = Vec::new();
        while let Some(q) = stack.pop() {
            members.push(q);
            for &v in &geo.inp.quads[q as usize] {
                for &r in &geo.inc[v as usize] {
                    if comp[r as usize] < 0 && bits[r as usize] & FAIL_MASK != 0 {
                        comp[r as usize] = id;
                        stack.push(r);
                    }
                }
            }
        }
        members.sort_unstable();
        comps.push(members);
    }
    // target centroids and the proximity grid
    let cen: Vec<V3> = (0..nq)
        .map(|q| {
            let qd = geo.inp.quads[q];
            mul(qd.iter().fold([0.0; 3], |a, &v| add(a, tg[v as usize])), 0.25)
        })
        .collect();
    let tq: Vec<f64> = (0..nq).map(|q| geo.inp.quads[q].iter().map(|&v| norm(sub(tg[v as usize], xs[v as usize]))).fold(0.0, f64::max)).collect();
    let rmax = cfg.pocket_factor * cfg.c * tq.iter().copied().fold(0.0, f64::max);
    let grid = Grid::new(rmax.max(1e-300), cen.iter().map(|&p| (p, p)));
    let mut out = Vec::new();
    let mut cand = Vec::new();
    for members in comps {
        let mut pocket = false;
        for &q in &members {
            let qi = q as usize;
            if bits[qi] & (E3 | E5) != 0 {
                pocket = true;
                break;
            }
            let r = cfg.pocket_factor * cfg.c * tq[qi];
            let (lo, hi) = (sub(cen[qi], [r; 3]), add(cen[qi], [r; 3]));
            grid.query(lo, hi, &mut cand);
            if cand.iter().any(|&o| {
                let o = o as usize;
                o != qi && dot(geo.qn[qi], geo.qn[o]) <= -0.9 && norm(sub(cen[qi], cen[o])) < r
            }) {
                pocket = true;
                break;
            }
        }
        if pocket {
            out.push(members);
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::foldfree::{Params, Retraction, Solver, VKind};
    use crate::hexcore::hex_sj_min;

    struct PlaneShell {
        a: f64,
    }
    impl Shell for PlaneShell {
        fn ray(&self, v: V3, dir: V3, smax: f64) -> Option<V3> {
            if dir[2] <= 1e-12 {
                return None;
            }
            let s = (self.a - v[2]) / dir[2];
            (0.0..=smax).contains(&s).then(|| add(v, mul(dir, s)))
        }
        fn project(&self, x: V3) -> Option<V3> {
            Some([x[0], x[1], self.a])
        }
    }
    impl Retraction for PlaneShell {
        fn retract(&self, _k: VKind, x: V3) -> (V3, V3) {
            ([x[0], x[1], self.a], [0.0, 0.0, 1.0])
        }
    }
    struct CapShell {
        c: V3,
        r: f64,
    }
    impl Shell for CapShell {
        fn ray(&self, v: V3, dir: V3, smax: f64) -> Option<V3> {
            let o = sub(v, self.c);
            let b = dot(o, dir);
            let disc = b * b - (dot(o, o) - self.r * self.r);
            if disc < 0.0 {
                return None;
            }
            let s = -b + disc.sqrt();
            (0.0..=smax).contains(&s).then(|| add(v, mul(dir, s)))
        }
        fn project(&self, x: V3) -> Option<V3> {
            Some(add(self.c, mul(unit(sub(x, self.c)), self.r)))
        }
    }
    impl Retraction for CapShell {
        fn retract(&self, _k: VKind, x: V3) -> (V3, V3) {
            let n = unit(sub(x, self.c));
            (add(self.c, mul(n, self.r)), n)
        }
    }

    /// Conforming axis-aligned quad patch of a stepped 2:1 core boundary: coarse top at z = 0 over x in [0, 2], y in [0, 2] (two unit quads
    /// in x; the column next to the riser split in y so that the surface conforms), riser at x = 2 (normal -x, four 0.5 quads, z 0..0.5),
    /// fine top at z = 0.5 over x in [2, 4] (4 x 4 quads of size 0.5).
    fn stepped() -> (Vec<V3>, Vec<[u32; 4]>) {
        let mut xs: Vec<V3> = Vec::new();
        let mut key: std::collections::BTreeMap<[i64; 3], u32> = std::collections::BTreeMap::new();
        let mut vid = |p: V3, xs: &mut Vec<V3>| -> u32 {
            let k = [(p[0] * 8.0).round() as i64, (p[1] * 8.0).round() as i64, (p[2] * 8.0).round() as i64];
            *key.entry(k).or_insert_with(|| {
                xs.push(p);
                xs.len() as u32 - 1
            })
        };
        let mut quads: Vec<[u32; 4]> = Vec::new();
        // right-hand about the outward normal: `n` = +z for tops, -x for the riser
        let mut top = |x0: f64, x1: f64, y0: f64, y1: f64, z: f64, xs: &mut Vec<V3>, quads: &mut Vec<[u32; 4]>| {
            let q = [[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]];
            quads.push(q.map(|p| vid(p, xs)));
        };
        // coarse: x in [0, 1] unit quads, x in [1, 2] split in y
        for j in 0..2 {
            top(0.0, 1.0, j as f64, j as f64 + 1.0, 0.0, &mut xs, &mut quads);
        }
        for j in 0..4 {
            top(1.0, 2.0, 0.5 * j as f64, 0.5 * j as f64 + 0.5, 0.0, &mut xs, &mut quads);
        }
        for i in 0..4 {
            for j in 0..4 {
                top(2.0 + 0.5 * i as f64, 2.5 + 0.5 * i as f64, 0.5 * j as f64, 0.5 * j as f64 + 0.5, 0.5, &mut xs, &mut quads);
            }
        }
        // riser x = 2, outward -x: ccw about -x: (y, z) -> (z, y)... corners ordered so that (v1-v0) x (v3-v0) = -x
        for j in 0..4 {
            let (y0, y1) = (0.5 * j as f64, 0.5 * j as f64 + 0.5);
            let q = [[2.0, y0, 0.0], [2.0, y0, 0.5], [2.0, y1, 0.5], [2.0, y1, 0.0]];
            // (0,0,.5) x (0,.5,0) = (-.25,0,0): -x
            quads.push(q.map(|p| vid(p, &mut xs)));
        }
        (xs, quads)
    }

    fn cp_of(sh: &dyn Shell, xs: &[V3]) -> Vec<V3> {
        xs.iter().map(|&x| sh.project(x).unwrap()).collect()
    }

    fn pillow_sj_min(xs: &[V3], quads: &[[u32; 4]], p: &[V3]) -> f64 {
        quads.iter().map(|q| hex_sj_min(&std::array::from_fn(|i| if i < 4 { xs[q[i] as usize] } else { p[q[i - 4] as usize] }))).fold(f64::INFINITY, f64::min)
    }

    fn cert_all(xs: &[V3], quads: &[[u32; 4]], p: &[V3]) -> Vec<bool> {
        let hexes: Vec<[V3; 8]> = quads.iter().map(|q| std::array::from_fn(|i| if i < 4 { xs[q[i] as usize] } else { p[q[i - 4] as usize] })).collect();
        let hs: Vec<f64> = quads.iter().map(|q| q.iter().map(|&v| norm(sub(p[v as usize], xs[v as usize]))).sum::<f64>() / 4.0).collect();
        hex_certificates(&hexes, &hs, 1e-6, 1)
    }

    fn polish(xs: &[V3], quads: &[[u32; 4]], p0: &[V3], ret: &dyn Retraction) -> Vec<V3> {
        let nv = xs.len();
        let cells: Vec<CellSpec> = quads.iter().map(|q| CellSpec::Hex([q[0], q[1], q[2], q[3], nv as u32 + q[0], nv as u32 + q[1], nv as u32 + q[2], nv as u32 + q[3]])).collect();
        let mut m = FoldMesh::new(2 * nv, &cells);
        let mut x: Vec<V3> = xs.to_vec();
        x.extend_from_slice(p0);
        let mut tg = Vec::new();
        for q in quads {
            let h = q.iter().map(|&v| norm(sub(p0[v as usize], xs[v as usize]))).sum::<f64>() / 4.0;
            tg.extend_from_slice(&right_column_hex(q.map(|v| xs[v as usize]), h));
        }
        m.set_targets(tg).unwrap();
        let mut kinds = vec![VKind::Fixed; nv];
        kinds.extend(std::iter::repeat_n(VKind::OnSurface(0), nv));
        let s = Solver::new(&m, kinds, ret, Params { threads: 2, ..Params::default() });
        s.solve(&mut x);
        x[nv..].to_vec()
    }

    fn one_shell(which: usize) -> Box<dyn ShellRet> {
        if which == 0 { Box::new(PlaneShell { a: 1.0 }) } else { Box::new(CapShell { c: [1.5, 1.0, -4.0], r: 6.0 }) }
    }
    trait ShellRet: Shell + Retraction {
        fn sh(&self) -> &dyn Shell;
        fn re(&self) -> &dyn Retraction;
    }
    impl<T: Shell + Retraction> ShellRet for T {
        fn sh(&self) -> &dyn Shell {
            self
        }
        fn re(&self) -> &dyn Retraction {
            self
        }
    }

    fn cfg1() -> ConeCfg {
        ConeCfg { threads: 1, fan_samples: 600, ..ConeCfg::default() }
    }

    #[test]
    fn stepped_patch_closest_point_folds_cone_init_certified() {
        for which in 0..2 {
            let shell = one_shell(which);
            let (xs, quads) = stepped();
            let cp = cp_of(shell.sh(), &xs);
            // negative test: closest-point targets give a non-admissible pillow (E0)
            let ok = cert_all(&xs, &quads, &cp);
            assert!(ok.iter().any(|&b| !b), "shell {which}: closest-point init must fold");
            assert!(pillow_sj_min(&xs, &quads, &cp) < 1e-9, "shell {which}: closest-point SJ {}", pillow_sj_min(&xs, &quads, &cp));
            let h = vec![0.5; xs.len()];
            let inp = ConeInput { xs: &xs, quads: &quads, cp: &cp, h: &h };
            let mut cfg = cfg1();
            cfg.max_proj_h = 8.0;
            let r = build(&inp, shell.sh(), &cfg);
            assert!(r.stats.n_violators > 0);
            assert_eq!(r.stats.n_no_cone, 0);
            assert!(r.quad_ok.iter().all(|&b| b), "shell {which}: bits {:?} stats {:?}", r.quad_bits.iter().enumerate().filter(|&(_, &b)| b != 0).collect::<Vec<_>>(), r.stats);
            assert!(cert_all(&xs, &quads, &r.targets).iter().all(|&b| b));
            assert!(pillow_sj_min(&xs, &quads, &r.targets) > 0.0);
            let p = polish(&xs, &quads, &r.targets, shell.re());
            let sj = pillow_sj_min(&xs, &quads, &p);
            assert!(sj >= 0.3, "shell {which}: polished min SJ {sj} (before {})", pillow_sj_min(&xs, &quads, &r.targets));
            assert!(r.stats.sigma > 0.0 && r.stats.sigma_fan > 0.0);
            eprintln!("S4 shell {which}: cp SJ {:.3}, cone-init SJ {:.3}, polished SJ {sj:.3}, e4_fail {}, stats {:?}", pillow_sj_min(&xs, &quads, &cp), pillow_sj_min(&xs, &quads, &r.targets), r.stats.e4_fail, r.stats);
        }
    }

    #[test]
    fn projection_qp_feasible_and_optimal() {
        let mut rng = Rng(7);
        let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]];
        let mut tested = 0;
        for _ in 0..300 {
            // random set of distinct axis normals without opposite pair (1..3), or a random general set
            let mut ns: Vec<V3> = Vec::new();
            if rng.f() < 0.5 {
                for a in 0..3 {
                    if rng.f() < 0.6 {
                        ns.push(axes[a + if rng.f() < 0.5 { 3 } else { 0 }]);
                    }
                }
            } else {
                for _ in 0..(1 + (rng.next_u64() % 4)) {
                    ns.push(unit([rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)]));
                }
            }
            if ns.is_empty() {
                continue;
            }
            let cone = make_cone(ns.clone(), 0.25, 0.25);
            if cone.no_cone {
                continue;
            }
            let d = unit([rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)]);
            let w = project_qp(d, &cone.n, cone.c).expect("feasible");
            assert!(cone.n.iter().all(|&n| dot(n, w) >= cone.c - 1e-10));
            let e = dot(sub(w, d), sub(w, d));
            for _ in 0..4000 {
                let u = [rng.range(-1.5, 1.5), rng.range(-1.5, 1.5), rng.range(-1.5, 1.5)];
                if cone.n.iter().all(|&n| dot(n, u) >= cone.c) {
                    assert!(dot(sub(u, d), sub(u, d)) >= e - 1e-10, "not optimal");
                }
            }
            let (wu, _) = project_unit(d, &cone);
            assert!((norm(wu) - 1.0).abs() < 1e-12);
            assert!(cone.n.iter().all(|&n| dot(n, wu) >= cone.c * (1.0 - 1e-12)));
            tested += 1;
        }
        assert!(tested > 100);
    }

    /// narrow U-channel (width g) in a core: floor at z = 0, walls up to z = 1, shoulders at z = 1; plane shell at z = 2.
    fn channel(g: f64) -> (Vec<V3>, Vec<[u32; 4]>) {
        let mut xs: Vec<V3> = Vec::new();
        let mut key: std::collections::BTreeMap<[i64; 3], u32> = std::collections::BTreeMap::new();
        let mut quads: Vec<[u32; 4]> = Vec::new();
        let mut add_q = |q: [V3; 4], xs: &mut Vec<V3>, quads: &mut Vec<[u32; 4]>| {
            let ids = q.map(|p| {
                let k = [(p[0] * 1000.0).round() as i64, (p[1] * 1000.0).round() as i64, (p[2] * 1000.0).round() as i64];
                *key.entry(k).or_insert_with(|| {
                    xs.push(p);
                    xs.len() as u32 - 1
                })
            });
            quads.push(ids);
        };
        let hs = 0.5;
        let ny = 6;
        // shoulders (+z) for x in [-1, 0] and [g, g + 1]: quads of size ~0.5
        for j in 0..ny {
            let (y0, y1) = (hs * j as f64, hs * (j + 1) as f64);
            for (a, b) in [(-1.0, -0.5), (-0.5, 0.0), (g, g + 0.5), (g + 0.5, g + 1.0)] {
                add_q([[a, y0, 1.0], [b, y0, 1.0], [b, y1, 1.0], [a, y1, 1.0]], &mut xs, &mut quads);
            }
            // floor (+z) with a single quad across, split in z-direction only through the walls
            add_q([[0.0, y0, 0.0], [g, y0, 0.0], [g, y1, 0.0], [0.0, y1, 0.0]], &mut xs, &mut quads);
            for k in 0..2 {
                let (z0, z1) = (0.5 * k as f64, 0.5 * k as f64 + 0.5);
                // left wall x = 0, core at x < 0, outward +x: (v1 - v0) x (v3 - v0) = +x
                add_q([[0.0, y0, z0], [0.0, y1, z0], [0.0, y1, z1], [0.0, y0, z1]], &mut xs, &mut quads);
                // right wall x = g, outward -x
                add_q([[g, y0, z0], [g, y0, z1], [g, y1, z1], [g, y1, z0]], &mut xs, &mut quads);
            }
        }
        (xs, quads)
    }

    #[test]
    fn pocket_rule_triggers_on_narrow_channel() {
        let shell = PlaneShell { a: 2.0 };
        // check the wall orientations first: left wall normal +x, right wall -x
        let run = |g: f64| {
            let (xs, quads) = channel(g);
            for q in &quads {
                let p = q.map(|v| xs[v as usize]);
                let n = unit(cross(sub(p[2], p[0]), sub(p[3], p[1])));
                assert!((n[2] - 1.0).abs() < 1e-9 || n[0].abs() > 0.99, "bad quad normal {n:?}");
            }
            let cp = cp_of(&shell, &xs);
            let h = vec![0.5; xs.len()];
            let inp = ConeInput { xs: &xs, quads: &quads, cp: &cp, h: &h };
            let mut cfg = cfg1();
            cfg.max_proj_h = 8.0;
            build(&inp, &shell, &cfg)
        };
        let narrow = run(0.4);
        assert!(!narrow.pockets.is_empty(), "narrow channel must produce a pocket: {:?}", narrow.stats);
        let wide = run(6.0);
        assert!(wide.pockets.is_empty(), "wide channel must not: {:?}", wide.stats);
        assert!(wide.quad_ok.iter().all(|&b| b), "{:?}", wide.stats);
    }

    #[test]
    fn sigma_fan_positive_and_deterministic() {
        let s1 = sigma_fan(0.25, 800, 99);
        let s2 = sigma_fan(0.25, 800, 99);
        assert!(s1 > 0.0 && s1 == s2);
    }

    #[test]
    fn deterministic_across_runs_and_threads() {
        let shell = CapShell { c: [1.5, 1.0, -4.0], r: 6.0 };
        let (xs, quads) = stepped();
        let cp = cp_of(&shell, &xs);
        let h = vec![0.5; xs.len()];
        let inp = ConeInput { xs: &xs, quads: &quads, cp: &cp, h: &h };
        let mut c1 = cfg1();
        c1.max_proj_h = 8.0;
        let mut c8 = c1.clone();
        c8.threads = 8;
        let (a, b, c) = (build(&inp, &shell, &c1), build(&inp, &shell, &c1), build(&inp, &shell, &c8));
        let bits = |r: &ConeResult| (r.w.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>(), r.targets.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>(), r.quad_bits.clone(), r.moves.iter().map(|m| (m.0, m.1.map(f64::to_bits))).collect::<Vec<_>>());
        assert!(bits(&a) == bits(&b));
        assert!(bits(&a) == bits(&c));
    }
}
