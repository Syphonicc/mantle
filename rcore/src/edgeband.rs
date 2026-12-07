//! Edge-aligned shell, stage E2 of `docs/EDGE_SHELL_DESIGN_v1.md`: the fan band of the shell at a sharp convex feature curve, its developable
//! chart, the structured band grid and its clipping by the band boundary.
//!
//! * **Band.** Spokes are the shell vertices whose nearest wall point lies on the curve; the band is every shell quad with a spoke corner plus
//!   one ring of quads around them. Spokes closer than one shell edge to a curve end (a corner) are left out, so the band stops one station
//!   short of the corner (corners are a later stage). A band whose quads do not form a disc (one boundary loop) is reported and skipped.
//! * **Chart.** Around a straight edge piece the shell is a cylinder of radius `d` (the shell distance) joined tangentially to the offset
//!   planes of the two faces: a developable surface. `u` is the arc length of the point's projection on the curve; in the plane normal to
//!   the edge, `phi` is the angle from the normal of face a towards the normal of face b (opening `theta`). Inside the cone `v = d phi`;
//!   over face a `v` is minus the distance from the tangency line along the offset plane, over face b `v = d theta` plus that distance. The
//!   face normals are interpolated along the polyline (vertex normals are the normalised means of the adjacent segments), so the chart is
//!   continuous along curved edges. `Frame::to_3d` is the inverse map onto the ideal shell.
//! * **Grid.** Stations `u_i` evenly spaced at about the mean shell edge `h` of the band, between the extremes of the band in the chart;
//!   inside the cone `m = ceil(theta_max / sector)` equal sectors (default sector: the angle whose arc is `h`, at most 30 deg), outside the
//!   cone rows at spacing `h` on each face until the band is covered.
//! * **Clipping.** Every grid cell is clipped by the band's boundary polygon in the chart. The covered area of every cell is computed
//!   independently by overlaying the cell with the band quads (`overlay`), which checks the clip (area balance) and detects cells whose
//!   intersection with the band is not connected. The band boundary edges are split where grid lines cross them (the hanging nodes of E3).

use crate::dexel::Tri;
use crate::features::{FeatureOptions, Features, Kind};
use crate::hexcore::ShellQuads;
use crate::overlay::{self, P2};
use std::collections::HashMap;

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
    let l = norm(a).max(1e-300);
    mul(a, 1.0 / l)
}

/// Developable chart of the ideal shell around one convex feature curve.
pub struct Frame {
    pub curve: usize,
    pts: Vec<V3>,
    cum: Vec<f64>,
    /// face normals at the polyline vertices (face a, face b), consistently assigned along the curve
    na: Vec<V3>,
    nb: Vec<V3>,
    /// vertex tangents smoothed over about `2 d` of arc length: the chart planes (normal to the interpolated tangent) then do not cross
    /// within the shell at polyline kinks (e.g. the M6 trailing edge at the wing root), where the plain polyline projection folds
    tv: Vec<V3>,
    /// shell distance
    pub d: f64,
}

/// Local frame at arc length position (segment `s`, parameter `t`): edge point, tangent, in-plane unit normals of the faces, cone opening.
struct Local {
    e: V3,
    tan: V3,
    na: V3,
    nb: V3,
    q: V3,
    mb: V3,
    theta: f64,
}

impl Frame {
    /// Frame of curve `ci` from the triangles adjacent to its segments. `None` when a segment has no two adjacent faces with distinct normals.
    pub fn new(feat: &Features, tris: &[Tri], ci: usize, d: f64) -> Option<Frame> {
        let c = &feat.curves[ci];
        if c.pts.len() < 2 {
            return None;
        }
        let scale = c.pts.iter().fold(0.0f64, |m, p| m.max(p[0].abs()).max(p[1].abs()).max(p[2].abs())).max(1e-300);
        let q = 1e-9 * scale;
        let key = |a: V3, b: V3| -> [i64; 6] {
            let (a, b) = if (a[0], a[1], a[2]) <= (b[0], b[1], b[2]) { (a, b) } else { (b, a) };
            [a[0], a[1], a[2], b[0], b[1], b[2]].map(|x| (x / q).round() as i64)
        };
        // triangle edges of the curve: normals of the adjacent triangles
        let want: HashMap<[i64; 6], usize> = (0..c.pts.len() - 1).map(|s| (key(c.pts[s], c.pts[s + 1]), s)).collect();
        // (unit normal, third vertex of the triangle: gives the face's direction away from the edge)
        let mut segn: Vec<Vec<(V3, V3)>> = vec![Vec::new(); c.pts.len() - 1];
        for t in tris {
            let n = cross(sub(t[1], t[0]), sub(t[2], t[0]));
            if norm(n) < 1e-300 {
                continue;
            }
            for k in 0..3 {
                if let Some(&s) = want.get(&key(t[k], t[(k + 1) % 3])) {
                    segn[s].push((unit(n), t[(k + 2) % 3]));
                }
            }
        }
        // per segment: the pair with the largest deviation, a/b assigned by continuity with the previous segment
        let mut sa: Vec<V3> = Vec::with_capacity(segn.len());
        let mut sb: Vec<V3> = Vec::with_capacity(segn.len());
        for s in 0..segn.len() {
            let ns = &segn[s];
            let mut best: Option<(usize, usize, f64)> = None;
            for i in 0..ns.len() {
                for j in i + 1..ns.len() {
                    let c = dot(ns[i].0, ns[j].0);
                    if best.is_none_or(|b| c < b.2) {
                        best = Some((i, j, c));
                    }
                }
            }
            let (i, j, cs) = best?;
            if cs > 1.0 - 1e-9 {
                return None;
            }
            let (mut a, mut b) = (ns[i].0, ns[j].0);
            // outward normals regardless of the triangle orientation: at a convex edge face a runs away from the edge against face b's
            // outward normal
            let tan = unit(sub(c.pts[s + 1], c.pts[s]));
            let w = sub(ns[i].1, c.pts[s]);
            let ma = sub(w, mul(tan, dot(w, tan)));
            if dot(ma, b) > 0.0 {
                a = mul(a, -1.0);
                b = mul(b, -1.0);
            }
            if s > 0 && dot(a, sa[s - 1]) + dot(b, sb[s - 1]) < dot(b, sa[s - 1]) + dot(a, sb[s - 1]) {
                std::mem::swap(&mut a, &mut b);
            }
            sa.push(a);
            sb.push(b);
        }
        // closed loop: the first segment's assignment must agree with the last one's (a swap at the seam would flip the chart)
        let ns = segn.len();
        let vnorm = |v: &[V3], k: usize| -> V3 {
            if k == 0 {
                if c.ends.is_none() && ns > 1 { unit(add(v[0], v[ns - 1])) } else { v[0] }
            } else if k == ns {
                if c.ends.is_none() && ns > 1 { unit(add(v[0], v[ns - 1])) } else { v[ns - 1] }
            } else {
                unit(add(v[k - 1], v[k]))
            }
        };
        let na: Vec<V3> = (0..=ns).map(|k| vnorm(&sa, k)).collect();
        let nb: Vec<V3> = (0..=ns).map(|k| vnorm(&sb, k)).collect();
        let mut cum = vec![0.0; c.pts.len()];
        for s in 0..ns {
            cum[s + 1] = cum[s] + norm(sub(c.pts[s + 1], c.pts[s]));
        }
        // smoothed tangents: triangular kernel of half-width 2 d over the segment directions (periodic on closed curves)
        let total = cum[ns];
        let closed = c.ends.is_none();
        let w = 2.0 * d;
        let tv: Vec<V3> = (0..=ns)
            .map(|k| {
                let mut acc = [0.0; 3];
                for sg in 0..ns {
                    let mid = 0.5 * (cum[sg] + cum[sg + 1]);
                    let mut dd = (mid - cum[k]).abs();
                    if closed {
                        dd = dd.min(total - dd);
                    }
                    let l = cum[sg + 1] - cum[sg];
                    let wt = (1.0 - dd / w).max(0.0) * l + if sg + 1 == k || sg == k { 1e-12 * l } else { 0.0 };
                    if wt > 0.0 {
                        acc = add(acc, mul(sub(c.pts[sg + 1], c.pts[sg]), wt / l.max(1e-300)));
                    }
                }
                unit(acc)
            })
            .collect();
        Some(Frame { curve: ci, pts: c.pts.clone(), cum, na, nb, tv, d })
    }

    pub fn length(&self) -> f64 {
        *self.cum.last().unwrap()
    }

    fn local(&self, s: usize, t: f64) -> Local {
        let (a, b) = (self.pts[s], self.pts[s + 1]);
        let tan = unit(add(mul(self.tv[s], 1.0 - t), mul(self.tv[s + 1], t)));
        let e = add(a, mul(sub(b, a), t));
        let perp = |n: V3| unit(sub(n, mul(tan, dot(n, tan))));
        let na = perp(add(mul(self.na[s], 1.0 - t), mul(self.na[s + 1], t)));
        let nb = perp(add(mul(self.nb[s], 1.0 - t), mul(self.nb[s + 1], t)));
        let q = unit(sub(nb, mul(na, dot(nb, na))));
        let theta = dot(nb, q).atan2(dot(nb, na));
        // over face b: in-plane direction away from the cone
        let mb = unit(sub(mul(nb, dot(na, nb)), na));
        Local { e, tan, na, nb, q, mb, theta }
    }

    /// Segment and parameter of the arc length position `u` (clamped to the curve).
    fn at_u(&self, u: f64) -> (usize, f64) {
        let ns = self.pts.len() - 1;
        let u = u.clamp(0.0, self.length());
        let s = match self.cum.binary_search_by(|x| x.partial_cmp(&u).unwrap()) {
            Ok(k) => k.min(ns - 1),
            Err(k) => (k.max(1) - 1).min(ns - 1),
        };
        let l = (self.cum[s + 1] - self.cum[s]).max(1e-300);
        (s, ((u - self.cum[s]) / l).clamp(0.0, 1.0))
    }

    /// Cone opening (radians) at arc length `u`.
    pub fn theta(&self, u: f64) -> f64 {
        let (s, t) = self.at_u(u);
        self.local(s, t).theta
    }

    /// Chart coordinates `(u, v)` of a point near the shell, and its distance from the edge line (for diagnostics).
    pub fn chart(&self, p: V3) -> (P2, f64) {
        // projection on the polyline
        let mut best = (f64::INFINITY, 0usize, 0.0f64);
        for s in 0..self.pts.len() - 1 {
            let (a, b) = (self.pts[s], self.pts[s + 1]);
            let ab = sub(b, a);
            let t = (dot(sub(p, a), ab) / dot(ab, ab).max(1e-300)).clamp(0.0, 1.0);
            let dd = norm(sub(p, add(a, mul(ab, t))));
            if dd < best.0 {
                best = (dd, s, t);
            }
        }
        // the chart plane through p: (p - e(t)) . tan(t) = 0 with the interpolated smoothed tangent (a quadratic in t per segment), on the
        // segments around the nearest one; the root closest to p wins (falls back to the nearest point beyond the curve ends)
        let (_, s0, t0) = best;
        let ns = self.pts.len() - 1;
        let mut pick: Option<(f64, usize, f64)> = None;
        for s in s0.saturating_sub(8)..(s0 + 9).min(ns) {
            let (a, b) = (self.pts[s], self.pts[s + 1]);
            let (ab, pa) = (sub(b, a), sub(p, a));
            let (t0v, dt) = (self.tv[s], sub(self.tv[s + 1], self.tv[s]));
            // f(t) = (pa - t ab) . (t0v + t dt) = c0 + c1 t + c2 t^2
            let (c0, c1, c2) = (dot(pa, t0v), dot(pa, dt) - dot(ab, t0v), -dot(ab, dt));
            let mut roots: Vec<f64> = Vec::new();
            if c2.abs() < 1e-14 * (c1.abs() + c0.abs()).max(1e-300) {
                if c1.abs() > 1e-300 {
                    roots.push(-c0 / c1);
                }
            } else {
                let disc = c1 * c1 - 4.0 * c2 * c0;
                if disc >= 0.0 {
                    let sq = disc.sqrt();
                    let qq = -0.5 * (c1 + c1.signum() * sq);
                    roots.push(qq / c2);
                    if qq.abs() > 1e-300 {
                        roots.push(c0 / qq);
                    }
                }
            }
            for t in roots {
                if (-1e-12..=1.0 + 1e-12).contains(&t) {
                    let t = t.clamp(0.0, 1.0);
                    let dd = norm(sub(p, add(a, mul(ab, t))));
                    if pick.is_none_or(|x| dd < x.0) {
                        pick = Some((dd, s, t));
                    }
                }
            }
        }
        let (s, t) = match pick {
            Some((_, s, t)) => (s, t),
            None => (s0, t0),
        };
        let lf = self.local(s, t);
        let mut u = self.cum[s] + t * (self.cum[s + 1] - self.cum[s]);
        let pe = sub(p, lf.e);
        // beyond the curve ends: continue u along the end tangent
        let along = dot(pe, lf.tan);
        if pick.is_none() && ((s == 0 && t <= 0.0) || (s == self.pts.len() - 2 && t >= 1.0)) {
            u += along;
        }
        let r = sub(pe, mul(lf.tan, along));
        let (x, y) = (dot(r, lf.na), dot(r, lf.q));
        let mut phi = y.atan2(x);
        if phi < 0.0 {
            phi += 2.0 * std::f64::consts::PI;
        }
        let v = if phi <= lf.theta {
            self.d * phi
        } else if phi < std::f64::consts::PI + 0.5 * lf.theta {
            self.d * lf.theta + dot(r, lf.mb)
        } else {
            y // over face a: -q points away from the cone
        };
        ([u, v], norm(r))
    }

    /// Edge point at arc length `u` (the foot of every chart point `(u, v)` inside the cone).
    pub fn edge_at(&self, u: f64) -> V3 {
        let (s, t) = self.at_u(u);
        let lf = self.local(s, t);
        let du = u - (self.cum[s] + t * (self.cum[s + 1] - self.cum[s]));
        add(lf.e, mul(lf.tan, du))
    }

    /// Point of the ideal shell at chart coordinates `(u, v)` (inverse of `chart` on the ideal shell).
    pub fn to_3d(&self, uv: P2) -> V3 {
        let (s, t) = self.at_u(uv[0]);
        let lf = self.local(s, t);
        let du = uv[0] - (self.cum[s] + t * (self.cum[s + 1] - self.cum[s]));
        let e = add(lf.e, mul(lf.tan, du));
        let (d, v) = (self.d, uv[1]);
        if v < 0.0 {
            add(e, add(mul(lf.na, d), mul(lf.q, v)))
        } else if v <= d * lf.theta {
            let phi = v / d;
            add(e, mul(add(mul(lf.na, phi.cos()), mul(lf.q, phi.sin())), d))
        } else {
            add(e, add(mul(lf.nb, d), mul(lf.mb, v - d * lf.theta)))
        }
    }
}

/// Grid options.
#[derive(Clone, Debug)]
pub struct GridOptions {
    /// maximum sector angle inside the cone (degrees); `None`: the angle whose arc on the shell is the mean shell edge, at most 30 deg
    pub sector_deg: Option<f64>,
    /// clearance from other convex curves and from the curve's own ends, in shell distances: spokes whose foot is closer than `clear * d` to
    /// another convex curve (corners, thin regions such as a wing tip near its trailing edge, where the fans of two curves overlap) or to an end of
    /// their curve stay out of the band
    pub clear: f64,
    /// clearance (in shell distances) from the ends of the band's own curve. 4 d helped ONERA M6 / NACA 4412 at y+1 and medium sizing (wrong
    /// face pyramids 88 / 276 -> 9 / 91) but made other sizings and the box worse (6 Dec 2026), so it stays at `clear`.
    pub clear_end: f64,
}

impl Default for GridOptions {
    fn default() -> Self {
        GridOptions { sector_deg: None, clear: 2.0, clear_end: 2.0 }
    }
}

/// Distance from `p` to the nearest convex feature curve other than `ci`, or to an end of `ci` itself (an open curve ends where its edge fades
/// or meets other features: the fan is not a regular cone there).
/// Distance from `p` to the other convex curves and (divided by `end_scale`) to the ends of curve `ci`.
fn dist_other_convex(feat: &Features, ci: usize, p: V3, end_scale: f64) -> f64 {
    let mut best = f64::INFINITY;
    let own = &feat.curves[ci];
    if own.ends.is_some() {
        for e in [own.pts[0], own.pts[own.pts.len() - 1]] {
            best = best.min(norm(sub(p, e)) / end_scale);
        }
    }
    for (cj, c) in feat.curves.iter().enumerate() {
        if cj == ci || c.kind != Kind::Convex {
            continue;
        }
        for w in c.pts.windows(2) {
            let (a, b) = (w[0], w[1]);
            let ab = sub(b, a);
            let l2 = dot(ab, ab).max(1e-300);
            let t = (dot(sub(p, a), ab) / l2).clamp(0.0, 1.0);
            best = best.min(norm(sub(p, add(a, mul(ab, t)))));
        }
    }
    best
}

/// One band with its chart, grid and clipped faces.
pub struct Band {
    pub curve: usize,
    /// shell quads of the band / spoke vertices
    pub quads: Vec<usize>,
    pub spokes: Vec<u32>,
    /// chart coordinates of the band's shell vertices
    pub uv: HashMap<u32, P2>,
    /// boundary loop (shell vertex ids, counter-clockwise in the chart)
    pub boundary: Vec<u32>,
    /// mean shell edge of the band
    pub h: f64,
    /// stations along the edge; sectors inside the cone; rows over face a / face b
    pub stations: Vec<f64>,
    pub m: usize,
    pub rows_a: usize,
    pub rows_b: usize,
    /// grid node coordinates `nodes[i][j]` (station i, row j from face a over the cone to face b)
    pub nodes: Vec<Vec<P2>>,
    /// clipped band faces: grid cell (i, j) and polygon (counter-clockwise in the chart)
    pub faces: Vec<((usize, usize), Vec<P2>)>,
    /// boundary edges split by grid lines: (shell vertex a, shell vertex b, parameter on a -> b, chart point)
    pub splits: Vec<(u32, u32, f64, P2)>,
    pub stats: BandStats,
}

#[derive(Clone, Debug, Default)]
pub struct BandStats {
    pub spokes: usize,
    pub quads: usize,
    pub loops: usize,
    pub flipped: usize,
    pub theta_min_deg: f64,
    pub theta_max_deg: f64,
    pub faces_full: usize,
    pub faces_clipped: usize,
    pub faces_small: usize,
    pub disconnected: usize,
    pub area_band: f64,
    pub area_faces: f64,
    pub area_err_max: f64,
    pub splits: usize,
    /// largest distance between a band vertex and the ideal shell point at its chart coordinates, over h
    pub shell_dev_max: f64,
    /// 95th percentile of that deviation over h, and the chart position u (relative to the curve length) of the largest
    pub shell_dev_p95: f64,
    pub shell_dev_at: f64,
}

impl BandStats {
    pub fn json(&self) -> String {
        format!(
            "{{\"spokes\": {}, \"quads\": {}, \"loops\": {}, \"flipped\": {}, \"theta_deg\": [{:.2}, {:.2}], \"faces_full\": {}, \"faces_clipped\": {}, \"faces_small\": {}, \"disconnected\": {}, \"area_band\": {:e}, \"area_faces\": {:e}, \"area_err_max\": {:e}, \"splits\": {}, \"shell_dev_max\": {:.4}, \"shell_dev_p95\": {:.4}, \"shell_dev_at\": {:.4}}}",
            self.spokes, self.quads, self.loops, self.flipped, self.theta_min_deg, self.theta_max_deg, self.faces_full, self.faces_clipped, self.faces_small, self.disconnected, self.area_band, self.area_faces, self.area_err_max, self.splits, self.shell_dev_max, self.shell_dev_p95, self.shell_dev_at
        )
    }
}

/// Result for all convex curves.
pub struct Bands {
    pub frames: Vec<Frame>,
    pub bands: Vec<Band>,
    /// curves not processed and why
    pub skipped: Vec<(usize, &'static str)>,
}

impl Bands {
    pub fn json(&self) -> String {
        let b: Vec<String> = self.bands.iter().map(|b| format!("{{\"curve\": {}, \"h\": {:e}, \"stations\": {}, \"m\": {}, \"rows\": [{}, {}], \"stats\": {}}}", b.curve, b.h, b.stations.len(), b.m, b.rows_a, b.rows_b, b.stats.json())).collect();
        let s: Vec<String> = self.skipped.iter().map(|(c, w)| format!("[{c}, \"{w}\"]")).collect();
        format!("{{\"bands\": [{}], \"skipped\": [{}]}}", b.join(", "), s.join(", "))
    }
}

/// Point-in-polygon (even-odd) in the chart.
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

/// Proper intersection of segments p0-p1 and q0-q1: parameters (s on p, t on q).
fn seg_x(p0: P2, p1: P2, q0: P2, q1: P2) -> Option<(f64, f64)> {
    let r = [p1[0] - p0[0], p1[1] - p0[1]];
    let s = [q1[0] - q0[0], q1[1] - q0[1]];
    let den = r[0] * s[1] - r[1] * s[0];
    if den.abs() < 1e-300 {
        return None;
    }
    let w = [q0[0] - p0[0], q0[1] - p0[1]];
    let a = (w[0] * s[1] - w[1] * s[0]) / den;
    let b = (w[0] * r[1] - w[1] * r[0]) / den;
    (a > 0.0 && a < 1.0 && b >= 0.0 && b <= 1.0).then_some((a, b))
}

/// Bands of all convex curves of the shell. `angle_deg`: feature angle (as for the layer step), `d`: shell distance.
pub fn bands(sh: &ShellQuads, tris: &[Tri], angle_deg: f64, d: f64, go: &GridOptions) -> Bands {
    let feat = Features::detect(tris, &FeatureOptions { angle_deg });
    bands_with(sh, tris, &feat, d, go)
}

/// Graded station spacing at band ends (default on; `MANTLE_E2_UNIFORM=1` for uniform stations, A/B).
fn grade_ends() -> bool {
    std::env::var_os("MANTLE_E2_UNIFORM").is_none()
}

pub fn bands_with(sh: &ShellQuads, tris: &[Tri], feat: &Features, d: f64, go: &GridOptions) -> Bands {
    let nv = sh.pts.len();
    let mut out = Bands { frames: Vec::new(), bands: Vec::new(), skipped: Vec::new() };
    if feat.curves.is_empty() || sh.quads.is_empty() {
        return out;
    }
    // vertex -> quads
    let mut vq: Vec<Vec<usize>> = vec![Vec::new(); nv];
    for (qi, q) in sh.quads.iter().enumerate() {
        for &v in q {
            if !vq[v as usize].contains(&qi) {
                vq[v as usize].push(qi);
            }
        }
    }
    let tol = 1e-6 * d;
    let spoke_curve: Vec<Option<usize>> = crate::tree::par_map(&(0..nv).collect::<Vec<usize>>(), |&i| feat.nearest_curve(sh.wall[i], tol).map(|h| h.curve));
    for ci in 0..feat.curves.len() {
        if feat.curves[ci].kind != Kind::Convex {
            continue;
        }
        let sp: Vec<u32> = (0..nv).filter(|&i| spoke_curve[i] == Some(ci)).map(|i| i as u32).collect();
        let sp: Vec<u32> = if go.clear > 0.0 { crate::tree::par_map(&sp, |&i| (dist_other_convex(feat, ci, sh.wall[i as usize], go.clear_end / go.clear) >= go.clear * d).then_some(i)).into_iter().flatten().collect() } else { sp };
        if sp.is_empty() {
            out.skipped.push((ci, "no spokes"));
            continue;
        }
        let Some(fr) = Frame::new(feat, tris, ci, d) else {
            out.skipped.push((ci, "no face normals"));
            continue;
        };
        match band_of(sh, &vq, &fr, &sp, go) {
            Ok(b) => out.bands.push(b),
            Err(w) => out.skipped.push((ci, w)),
        }
        out.frames.push(fr);
    }
    out
}

fn band_of(sh: &ShellQuads, vq: &[Vec<usize>], fr: &Frame, spokes: &[u32], go: &GridOptions) -> Result<Band, &'static str> {
    // mean shell edge around the spokes
    let mut hs = (0.0, 0usize);
    for &v in spokes {
        for &qi in &vq[v as usize] {
            let q = sh.quads[qi];
            for t in 0..4 {
                let (a, b) = (q[t], q[(t + 1) % 4]);
                if a != b && (a == v || b == v) {
                    hs.0 += norm(sub(sh.pts[a as usize], sh.pts[b as usize]));
                    hs.1 += 1;
                }
            }
        }
    }
    let h = hs.0 / hs.1.max(1) as f64;
    // spokes one shell edge short of the curve ends (corners)
    let len = fr.length();
    let ends = fr.curve_has_ends();
    let sp: Vec<u32> = spokes
        .iter()
        .copied()
        .filter(|&v| {
            if !ends {
                return true;
            }
            let u = fr.chart(sh.pts[v as usize]).0[0];
            u > h && u < len - h
        })
        .collect();
    if sp.is_empty() {
        return Err("no spokes away from the corners");
    }
    // band quads: quads with a spoke corner, plus one ring
    let mut inq = vec![false; sh.quads.len()];
    for &v in &sp {
        for &qi in &vq[v as usize] {
            inq[qi] = true;
        }
    }
    let core: Vec<usize> = (0..sh.quads.len()).filter(|&q| inq[q]).collect();
    for &qi in &core {
        for &v in &sh.quads[qi] {
            for &qj in &vq[v as usize] {
                inq[qj] = true;
            }
        }
    }
    let quads: Vec<usize> = (0..sh.quads.len()).filter(|&q| inq[q]).collect();
    // chart of the band vertices
    let mut uv: HashMap<u32, P2> = HashMap::new();
    let mut devs: Vec<(f64, f64)> = Vec::new();
    for &qi in &quads {
        for &v in &sh.quads[qi] {
            uv.entry(v).or_insert_with(|| {
                let p = sh.pts[v as usize];
                let (c, _) = fr.chart(p);
                devs.push((norm(sub(fr.to_3d(c), p)), c[0]));
                c
            });
        }
    }
    devs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let dev = devs.last().map_or(0.0, |x| x.0);
    let dev_at = devs.last().map_or(0.0, |x| x.1) / len.max(1e-300);
    let dev_p95 = devs.get(devs.len() * 95 / 100).map_or(0.0, |x| x.0);
    // orientation: the chart orientation of a shell quad is the majority sign; flipped quads are counted
    let qpoly = |qi: usize| -> Vec<P2> {
        let q = sh.quads[qi];
        let mut p: Vec<P2> = Vec::with_capacity(4);
        for t in 0..4 {
            if t == 0 || q[t] != q[t - 1] {
                p.push(uv[&q[t]]);
            }
        }
        if p.len() > 1 && p[0] == p[p.len() - 1] {
            p.pop();
        }
        p
    };
    let signs: Vec<f64> = quads.iter().map(|&qi| overlay::area(&qpoly(qi))).collect();
    let pos = signs.iter().filter(|&&a| a > 0.0).count();
    let flip = pos * 2 < signs.len();
    let flipped = signs.iter().filter(|&&a| if flip { a > 0.0 } else { a < 0.0 }).count();
    // boundary edges (used by exactly one band quad, directed as in the quad) and loops
    let mut ecount: HashMap<(u32, u32), (usize, (u32, u32))> = HashMap::new();
    for &qi in &quads {
        let q = sh.quads[qi];
        for t in 0..4 {
            let (a, b) = (q[t], q[(t + 1) % 4]);
            if a == b {
                continue;
            }
            let e = ecount.entry((a.min(b), a.max(b))).or_insert((0, (a, b)));
            e.0 += 1;
        }
    }
    let mut next: HashMap<u32, Vec<u32>> = HashMap::new();
    for (_, &(c, (a, b))) in ecount.iter() {
        if c == 1 {
            let (a, b) = if flip { (b, a) } else { (a, b) };
            next.entry(a).or_default().push(b);
        }
    }
    if next.values().any(|v| v.len() != 1) {
        return Err("band boundary not manifold");
    }
    let mut loops: Vec<Vec<u32>> = Vec::new();
    let mut seen: HashMap<u32, ()> = HashMap::new();
    let mut starts: Vec<u32> = next.keys().copied().collect();
    starts.sort_unstable();
    for s in starts {
        if seen.contains_key(&s) {
            continue;
        }
        let mut lp = vec![s];
        seen.insert(s, ());
        let mut c = next[&s][0];
        while c != s {
            if seen.insert(c, ()).is_some() {
                return Err("band boundary not a simple loop");
            }
            lp.push(c);
            c = next[&c][0];
        }
        loops.push(lp);
    }
    let mut stats = BandStats { spokes: sp.len(), quads: quads.len(), loops: loops.len(), flipped, shell_dev_max: dev / h, shell_dev_p95: dev_p95 / h, shell_dev_at: dev_at, ..Default::default() };
    if loops.len() != 1 {
        return Err("band is not a disc (more than one boundary loop)");
    }
    let boundary = loops.pop().unwrap();
    let poly: Vec<P2> = boundary.iter().map(|v| uv[v]).collect();
    if overlay::area(&poly) <= 0.0 {
        return Err("band boundary not counter-clockwise in the chart");
    }
    // grid
    let (umin, umax) = poly.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |m, p| (m.0.min(p[0]), m.1.max(p[0])));
    let (vmin, vmax) = poly.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |m, p| (m.0.min(p[1]), m.1.max(p[1])));
    // Stations. Uniform at about h in the middle; graded towards both band ends, where the band meets the plain shell: its edge nodes follow
    // the arc spacing of the unaligned shell edges (up to ~1.4 h), so the last stations start at that spacing (`s_out`, 90th percentile of the
    // arc extent of the band's old shell edges that run mostly along the edge) and shrink by 0.8 per station to h. Uniform stations met the
    // plain edge nodes with a jump in spacing, and the layer cells next to the band ends leaned or folded at y+1.
    let s_out = {
        let mut du: Vec<f64> = Vec::new();
        for &qi in &quads {
            let p = qpoly(qi);
            for t in 0..p.len() {
                let (a, b) = (p[t], p[(t + 1) % p.len()]);
                let (x, y) = ((b[0] - a[0]).abs(), (b[1] - a[1]).abs());
                if x > y {
                    du.push(x);
                }
            }
        }
        du.sort_by(|a, b| a.total_cmp(b));
        du.get((du.len() * 9) / 10).copied().unwrap_or(h).max(h)
    };
    let ramp = |len: f64| -> Vec<f64> {
        // steps from the band end inwards, while they are still clearly above h
        let mut st = Vec::new();
        let mut g = s_out;
        let mut tot = 0.0;
        while g > 1.1 * h && tot + g < 0.3 * len {
            st.push(g);
            tot += g;
            g *= 0.8;
        }
        st
    };
    let stations: Vec<f64> = {
        let len = umax - umin;
        let (ra, rb) = if grade_ends() { (ramp(len), ramp(len)) } else { (Vec::new(), Vec::new()) };
        let mid = len - ra.iter().sum::<f64>() - rb.iter().sum::<f64>();
        let nmid = ((mid / h).round() as usize).max(1);
        let mut v = vec![umin];
        for &g in &ra {
            v.push(v[v.len() - 1] + g);
        }
        let u0 = v[v.len() - 1];
        for i in 1..=nmid {
            v.push(u0 + mid * i as f64 / nmid as f64);
        }
        for &g in rb.iter().rev() {
            v.push(v[v.len() - 1] + g);
        }
        let n = v.len();
        v[n - 1] = umax;
        v
    };
    let thetas: Vec<f64> = stations.iter().map(|&u| fr.theta(u)).collect();
    let (tmin, tmax) = thetas.iter().fold((f64::INFINITY, 0.0f64), |m, &t| (m.0.min(t), m.1.max(t)));
    stats.theta_min_deg = tmin.to_degrees();
    stats.theta_max_deg = tmax.to_degrees();
    let sector = go.sector_deg.map(|a| a.to_radians()).unwrap_or_else(|| (h / fr.d).min(30f64.to_radians()));
    let m = ((tmax / sector).ceil() as usize).max(1);
    let rows_a = ((-vmin / h).ceil().max(0.0) as usize).max(1);
    let vb = (0..stations.len()).map(|i| vmax - fr.d * thetas[i]).fold(0.0f64, f64::max);
    let rows_b = ((vb / h).ceil().max(0.0) as usize).max(1);
    let nodes: Vec<Vec<P2>> = (0..stations.len())
        .map(|i| {
            let u = stations[i];
            let dt = fr.d * thetas[i];
            let mut col: Vec<P2> = (0..rows_a).rev().map(|k| [u, -((k + 1) as f64) * h]).collect();
            col.extend((0..=m).map(|j| [u, dt * j as f64 / m as f64]));
            col.extend((0..rows_b).map(|k| [u, dt + (k + 1) as f64 * h]));
            col
        })
        .collect();
    let nrow = nodes[0].len();
    // clipping
    let band_polys: Vec<Vec<P2>> = quads
        .iter()
        .map(|&qi| {
            let mut p = qpoly(qi);
            if flip {
                p.reverse();
            }
            p
        })
        .filter(|p| p.len() >= 3 && overlay::area(p) > 0.0)
        .collect();
    stats.area_band = overlay::area(&poly);
    let cells: Vec<((usize, usize), Vec<P2>)> = (0..stations.len() - 1)
        .flat_map(|i| (0..nrow - 1).map(move |j| (i, j)))
        .map(|(i, j)| ((i, j), vec![nodes[i][j], nodes[i + 1][j], nodes[i + 1][j + 1], nodes[i][j + 1]]))
        .collect();
    let cell_polys: Vec<Vec<P2>> = cells.iter().map(|c| c.1.clone()).collect();
    let pieces = overlay::overlay(&cell_polys, &band_polys, 0.0);
    let mut covered = vec![0.0f64; cells.len()];
    for pc in &pieces {
        covered[pc.a] += overlay::area(&pc.poly);
    }
    let eps = 1e-9 * h * h;
    let mut faces: Vec<((usize, usize), Vec<P2>)> = Vec::new();
    for (k, (ij, cell)) in cells.iter().enumerate() {
        let full = overlay::area(cell);
        if covered[k] <= eps {
            continue;
        }
        let corners_in = cell.iter().all(|&p| inside(p, &poly));
        let crosses = corners_in && (0..poly.len()).any(|e| (0..4).any(|t| seg_x(poly[e], poly[(e + 1) % poly.len()], cell[t], cell[(t + 1) % 4]).is_some()));
        let f = if corners_in && !crosses {
            stats.faces_full += 1;
            cell.clone()
        } else {
            stats.faces_clipped += 1;
            overlay::clip_convex(&poly, cell)
        };
        let a = overlay::area(&f);
        let err = (a - covered[k]).abs() / full.max(1e-300);
        stats.area_err_max = stats.area_err_max.max(err);
        if err > 1e-6 {
            stats.disconnected += 1;
        }
        if a < 0.05 * h * h {
            stats.faces_small += 1;
        }
        stats.area_faces += a;
        faces.push((*ij, f));
    }
    // boundary edges split by grid lines (station lines and row polylines)
    let mut splits: Vec<(u32, u32, f64, P2)> = Vec::new();
    let nb = boundary.len();
    for e in 0..nb {
        let (a, b) = (boundary[e], boundary[(e + 1) % nb]);
        let (pa, pb) = (uv[&a], uv[&b]);
        let mut xs: Vec<(f64, P2)> = Vec::new();
        for i in 0..stations.len() {
            for j in 0..nrow {
                if j + 1 < nrow {
                    if let Some((s, _)) = seg_x(pa, pb, nodes[i][j], nodes[i][j + 1]) {
                        xs.push((s, [pa[0] + s * (pb[0] - pa[0]), pa[1] + s * (pb[1] - pa[1])]));
                    }
                }
                if i + 1 < stations.len() {
                    if let Some((s, _)) = seg_x(pa, pb, nodes[i][j], nodes[i + 1][j]) {
                        xs.push((s, [pa[0] + s * (pb[0] - pa[0]), pa[1] + s * (pb[1] - pa[1])]));
                    }
                }
            }
        }
        xs.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
        xs.dedup_by(|x, y| (x.0 - y.0).abs() < 1e-12);
        splits.extend(xs.into_iter().map(|(s, p)| (a, b, s, p)));
    }
    stats.splits = splits.len();
    Ok(Band { curve: fr.curve, quads, spokes: sp, uv, boundary, h, stations, m, rows_a, rows_b, nodes, faces, splits, stats })
}

impl Frame {
    fn curve_has_ends(&self) -> bool {
        // a closed polyline repeats its first point
        norm(sub(self.pts[0], self.pts[self.pts.len() - 1])) > 1e-12 * self.length().max(1e-300)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::hexcore::{self, Options};
    use crate::octree::{Clip, Octree, SignMode, SizeField};
    use std::f64::consts::PI;

    /// Triangular prism along y: a wedge whose sharp edge (opening `beta`, i.e. the faces turn by 180 - beta) lies on the y axis at x = 0.
    pub(crate) fn wedge(beta_deg: f64, chord: f64, span: f64) -> Vec<Tri> {
        let hb = 0.5 * beta_deg.to_radians();
        let (c, s) = (chord * hb.cos(), chord * hb.sin());
        let (y0, y1) = (-0.5 * span, 0.5 * span);
        let te = |y: f64| [0.0, y, 0.0];
        let up = |y: f64| [-c, y, s];
        let lo = |y: f64| [-c, y, -s];
        let quad = |a: V3, b: V3, cc: V3, dd: V3| [[a, b, cc], [a, cc, dd]];
        let mut t: Vec<Tri> = Vec::new();
        t.extend(quad(te(y0), te(y1), up(y1), up(y0))); // upper face, normal (+z, +x)
        t.extend(quad(te(y1), te(y0), lo(y0), lo(y1))); // lower face
        t.extend(quad(up(y0), up(y1), lo(y1), lo(y0))); // base
        t.push([te(y0), up(y0), lo(y0)]);
        t.push([te(y1), lo(y1), up(y1)]);
        // outward orientation check: fix by the signed volume
        let vol: f64 = t.iter().map(|tr| dot(tr[0], cross(tr[1], tr[2]))).sum();
        if vol < 0.0 {
            for tr in t.iter_mut() {
                tr.swap(1, 2);
            }
        }
        t
    }

    pub(crate) fn cube(lo: f64, hi: f64) -> Vec<Tri> {
        let p = |i: usize, j: usize, k: usize| [if i == 1 { hi } else { lo }, if j == 1 { hi } else { lo }, if k == 1 { hi } else { lo }];
        let quads = [
            [p(0, 0, 0), p(0, 1, 0), p(0, 1, 1), p(0, 0, 1)],
            [p(1, 0, 0), p(1, 0, 1), p(1, 1, 1), p(1, 1, 0)],
            [p(0, 0, 0), p(0, 0, 1), p(1, 0, 1), p(1, 0, 0)],
            [p(0, 1, 0), p(1, 1, 0), p(1, 1, 1), p(0, 1, 1)],
            [p(0, 0, 0), p(1, 0, 0), p(1, 1, 0), p(0, 1, 0)],
            [p(0, 0, 1), p(0, 1, 1), p(1, 1, 1), p(1, 0, 1)],
        ];
        quads.iter().flat_map(|q| [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]).collect()
    }

    pub(crate) fn core(tris: &[Tri], org: [f64; 3], size: f64, l: u8) -> (crate::hexcore::HexCore, f64) {
        let hs = size / (1u64 << l) as f64;
        let delta = 4.0 * hs;
        let oc = Octree::build_clipped(tris, org, size, l, &SizeField::new(hs, 0.3, size / 8.0), 0, SignMode::Dexel, Clip::Shell { delta });
        (hexcore::build(&oc, tris, &Options { delta, ..Options::default() }), delta)
    }

    /// The chart is an isometry of the ideal shell and `to_3d` inverts it, on both faces and inside the cone, for a sharp and a blunt edge.
    #[test]
    fn chart_isometry_on_ideal_shell() {
        for beta in [16.0f64, 90.0] {
            let tris = wedge(beta, 1.0, 1.0);
            let feat = Features::detect(&tris, &FeatureOptions { angle_deg: 30.0 });
            let ci = (0..feat.curves.len())
                .find(|&c| feat.curves[c].kind == Kind::Convex && feat.curves[c].pts.iter().all(|p| p[0].abs() < 1e-12 && p[2].abs() < 1e-12))
                .expect("trailing edge curve");
            let d = 0.1;
            let fr = Frame::new(&feat, &tris, ci, d).expect("frame");
            let theta = fr.theta(0.5);
            assert!((theta - (PI - beta.to_radians())).abs() < 1e-9, "theta {} for beta {beta}", theta.to_degrees());
            let len = fr.length();
            let mut prev: Option<(P2, V3)> = None;
            for k in 0..200 {
                let v = -0.3 + (d * theta + 0.6) * k as f64 / 199.0;
                let uv = [0.5 * len, v];
                let p = fr.to_3d(uv);
                let (c, _) = fr.chart(p);
                assert!((c[0] - uv[0]).abs() < 1e-9 && (c[1] - uv[1]).abs() < 1e-9, "round trip {uv:?} -> {c:?}");
                // isometry: the chord between consecutive points matches the chart step (to second order inside the cone)
                if let Some((q, pq)) = prev {
                    let dc = ((uv[0] - q[0]).powi(2) + (uv[1] - q[1]).powi(2)).sqrt();
                    let d3 = norm(sub(p, pq));
                    assert!((dc - d3).abs() < 1e-3 * dc, "isometry {dc} vs {d3}");
                }
                prev = Some((uv, p));
            }
        }
    }

    /// Band of a sharp wedge edge (164 deg turn, the M6 trailing edge) on a real shell: one disc, consistent chart, exact area balance.
    #[test]
    fn wedge_band() {
        let tris = wedge(16.0, 1.0, 1.2);
        let (hc, delta) = core(&tris, [-1.4, -1.1, -0.85], 2.2, 6);
        let b = bands(&hc.shell, &tris, 60.0, delta, &GridOptions::default());
        println!("{}", b.json());
        let te = b.bands.iter().find(|bd| b.frames.iter().any(|f| f.curve == bd.curve && f.pts.iter().all(|p| p[0].abs() < 1e-9 && p[2].abs() < 1e-9))).expect("trailing edge band");
        let s = &te.stats;
        assert_eq!(s.loops, 1);
        assert_eq!(s.flipped, 0, "chart folds band quads");
        assert!((s.theta_max_deg - 164.0).abs() < 1e-6 && (s.theta_min_deg - 164.0).abs() < 1e-6);
        assert!(s.area_err_max < 1e-6, "area balance {}", s.area_err_max);
        assert_eq!(s.disconnected, 0);
        assert!((s.area_faces - s.area_band).abs() < 1e-6 * s.area_band, "faces {} band {}", s.area_faces, s.area_band);
        assert!(s.shell_dev_max < 0.25, "shell deviates from the ideal shell by {} h", s.shell_dev_max);
        // sectors: arcs of about one shell edge, so m is about d theta / h
        assert!(te.m >= 2 && te.m as f64 <= (delta * 164f64.to_radians() / te.h).ceil() + 1.0);
        assert!(s.splits > 0);
    }

    /// Bands of the twelve box edges: each a disc with a fold-free chart and exact area balance.
    #[test]
    fn box_edge_bands() {
        let tris = cube(-0.5, 0.5);
        let (hc, delta) = core(&tris, [-1.0; 3], 2.0, 5);
        let b = bands(&hc.shell, &tris, 60.0, delta, &GridOptions::default());
        println!("{}", b.json());
        assert_eq!(b.bands.len(), 12, "skipped {:?}", b.skipped);
        for bd in &b.bands {
            let s = &bd.stats;
            assert_eq!(s.loops, 1);
            assert_eq!(s.flipped, 0);
            assert!((s.theta_max_deg - 90.0).abs() < 1e-6);
            assert!(s.area_err_max < 1e-6 && s.disconnected == 0);
            assert!((s.area_faces - s.area_band).abs() < 1e-6 * s.area_band);
            assert!(s.shell_dev_max < 0.25);
        }
    }
}
