//! Local surface sizes near sharp edges and beyond a span station.
use crate::dexel::Tri;
use crate::features::{FeatureOptions, Features};

/// `feature_h` applies within `feature_r` of a sharp edge, `tip_h` to triangles with centroid y above `tip_y`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Zones {
    pub feature_h: Option<f64>,
    pub feature_r: f64,
    pub tip_h: Option<f64>,
    pub tip_y: Option<f64>,
}

/// Refine the per-triangle sizes `th` (base size `h`); returns the finest size asked, `None` when no zone is set.
pub fn apply(z: &Zones, tris: &[Tri], h: f64, angle: f64, th: &mut Option<Vec<f64>>) -> Option<f64> {
    if z.feature_h.is_none() && z.tip_h.is_none() {
        return None;
    }
    let (fh, hh, ty) = (z.feature_h.unwrap_or(h), z.tip_h.unwrap_or(h), z.tip_y.unwrap_or(f64::INFINITY));
    let feat = if z.feature_h.is_some() { Features::detect(tris, &FeatureOptions { angle_deg: angle }) } else { Features::empty() };
    let mut v = th.take().unwrap_or_else(|| vec![h; tris.len()]);
    let mut n = 0usize;
    for (t, x) in tris.iter().zip(v.iter_mut()) {
        let c = [0, 1, 2].map(|d| (t[0][d] + t[1][d] + t[2][d]) / 3.0);
        let old = *x;
        if z.feature_h.is_some() && feat.nearest_curve(c, z.feature_r).is_some() { *x = x.min(fh); }
        if c[1] > ty { *x = x.min(hh); }
        if *x < old { n += 1; }
    }
    let m = v.iter().cloned().fold(f64::INFINITY, f64::min);
    eprintln!("study zones: {n} of {} triangles refined, finest size {m:.4e}", tris.len());
    *th = Some(v);
    Some(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_zones_leave_existing_sizes_unchanged() {
        let tris = [[[0.0; 3]; 3]];
        let mut sizes = Some(vec![0.1]);
        assert_eq!(apply(&Zones::default(), &tris, 0.5, 60.0, &mut sizes), None);
        assert_eq!(sizes, Some(vec![0.1]));
    }

    #[test]
    fn tip_zone_combines_with_existing_sizes() {
        let tris = [
            [[0.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, -1.0, 1.0]],
            [[0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 1.0]],
            [[0.0, 2.0, 0.0], [1.0, 2.0, 0.0], [0.0, 2.0, 1.0]],
        ];
        let z = Zones { tip_h: Some(0.1), tip_y: Some(0.0), ..Zones::default() };
        let mut sizes = Some(vec![0.4, 0.3, 0.05]);
        assert_eq!(apply(&z, &tris, 0.5, 60.0, &mut sizes), Some(0.05));
        assert_eq!(sizes, Some(vec![0.4, 0.1, 0.05]));
    }

    #[test]
    fn feature_zone_refines_box_near_sharp_curves() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples/box.stl");
        let tris = crate::stl::read(&path).unwrap();
        let z = Zones { feature_h: Some(0.025), feature_r: 0.2, ..Zones::default() };
        let mut sizes = None;
        assert_eq!(apply(&z, &tris, 0.1, 60.0, &mut sizes), Some(0.025));
        let sizes = sizes.unwrap();
        assert!(sizes.contains(&0.025));
        assert!(sizes.iter().all(|&h| h <= 0.1));
    }
}
