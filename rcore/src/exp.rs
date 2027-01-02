//! Experimental features: opt-in switches that are not part of the default mesher.
//!
//! The defaults must stand on their own (validated on the regression matrix and the wing suite). Ideas that help some geometries and
//! hurt others, or are not finished, live here: switched on per run with `mantle ... --exp a,b` (listed by `mantle --list-exp`), recorded in
//! `mantle_summary.json` / `mantle_report.md`, and promoted to a default only when the regression runs show no losses.
//! Each switch also answers to its legacy environment variable (scripts of earlier experiments keep working).
//! See `docs/EXPERIMENTAL.md` for the evidence behind each entry.
use std::sync::OnceLock;

/// One experimental feature.
pub struct Exp {
    pub name: &'static str,
    /// legacy environment variable that also switches it on (any value; numeric values are read by the feature where noted)
    pub env: &'static str,
    /// promising | mixed | not working | diagnostic
    pub status: &'static str,
    pub what: &'static str,
    pub evidence: &'static str,
}

pub const LIST: &[Exp] = &[
    Exp {
        name: "ortho-smooth",
        env: "MANTLE_EXP_ORTHO",
        status: "mixed",
        what: "layer smoothing moves a node sideways by at most t_k tan(20 deg) (t_k: its layer thickness; MANTLE_EXP_ORTHO=deg overrides 20), so thin layers keep their orthogonality",
        evidence: "m6like y+1: inverted 30 -> 2, severe faces 40k -> 4.3k; M6 y+1 severe faces 20k -> 3.1k; wing2 y+1 inverted 0 -> 8",
    },
    Exp {
        name: "no-layer-sweeps",
        env: "MANTLE_DBG_NO_LSWEEP",
        status: "mixed",
        what: "skip the Laplacian sweeps of the layer nodes (the untangler still runs)",
        evidence: "as ortho-smooth, with more skewed faces (m6like y+1: 195 vs 143); mirror-symmetric failures on m6like",
    },
    Exp {
        name: "sweep-invalid",
        env: "MANTLE_EXP_SWEEP_INVALID",
        status: "not working",
        what: "the Laplacian sweeps of the layer nodes start only around quads holding an invalid cell (min scaled Jacobian or face-pyramid score below 1e-3; MANTLE_EXP_SWEEP_INVALID=value overrides it) instead of every quad below 0.15",
        evidence: "y+1 inverted cells vs default / no-layer-sweeps: junction 125 vs 162 / 5, wing2 6 vs 0 / 10, m6like 28 vs 30 / 2: the sweeps around the invalid cells themselves do the damage",
    },
    Exp {
        name: "streamline-feet",
        env: "MANTLE_EXP_STREAMLINE_FEET",
        status: "promising",
        what: "retry inverted layers at released edges using Phong normals at the near-wall ends of streamlines",
        evidence: "seed 42 cylinder 30, default sizing: 3 -> 0 negative volumes, 40 -> 0 invalid hex Jacobians",
    },
    Exp {
        name: "layer-fallback",
        env: "MANTLE_EXP_LAYER_FALLBACK",
        status: "default",
        what: "cells still invalid after the first-height relaxation: straighten their columns, move the wall nodes of folded wall faces along the wall, merge their layer range of the stack into one cell, or merge the whole stacks of the region (no layers there); every treated place is listed in the report ('What mantle changed') and the cellSet mantleTreatedCells. Default since 22 Dec 2026 (MANTLE_NO_FALLBACK=1 switches it off); the name is kept so older scripts still work",
        evidence: "y+1 negative-volume cells: cylinder 26 -> 0, junction 162 -> 63, wing2 6 -> 6, Ahmed 5 -> 5, m6like 30 -> 29; wall on target within 0.4 %; no-op without invalid cells. Remaining places are mostly folded wall faces at fans (close edges, tip corners). SU2 RANS on the junction, 400 iterations: density residual flat at 1e-5.3 vs rising to 1e-3.9 untreated",
    },
    Exp {
        name: "frustum-fallback",
        env: "MANTLE_EXP_FALLBACK",
        status: "not working",
        what: "an invalid layer cell's quad collapses onto one foot when the foot lies in the kernel of the cone over the shell quad (certified frustum)",
        evidence: "kernel test passes for > 95 % of invalid cells, but merging through wall-node clusters loses the guarantee: no gain yet",
    },
    Exp {
        name: "predict-invalid",
        env: "MANTLE_EXP_PREDICT",
        status: "diagnostic",
        what: "a-priori validity of the straight-spoke stack of every shell quad (corner Jacobians along the column); prints precision / recall to stderr",
        evidence: "precision 83-98 %, recall 26-69 % (misses curved columns)",
    },
    Exp {
        name: "relax-need",
        env: "MANTLE_EXP_RELAX_NEED",
        status: "not working",
        what: "keep a first-height lift only on columns whose lift fixed one of their cells (+ MANTLE_EXP_RELAX_RING rings, default 1)",
        evidence: "fixes need the broad lift: the OpenFOAM count no longer drops and the relaxation is discarded (wing2 y+1 inverted 10 -> 45)",
    },
    Exp {
        name: "edge-bands",
        env: "MANTLE_E3",
        status: "mixed",
        what: "edge-aligned shell bands at sharp convex edges (docs/EDGE_SHELL_DESIGN_v1.md)",
        evidence: "M6 y+1 medium: severe faces 20.5k -> 883; band ends / sides break other sizes",
    },
];

static ON: OnceLock<Vec<&'static str>> = OnceLock::new();

/// Switch features on for this run (call once, before meshing). Unknown names are an error.
pub fn set(names: &[String]) -> Result<(), String> {
    let mut v = Vec::new();
    for n in names.iter().map(|s| s.trim()).filter(|s| !s.is_empty()) {
        match LIST.iter().find(|e| e.name == n) {
            Some(e) => v.push(e.name),
            None => return Err(format!("--exp: unknown feature '{n}' (see --list-exp)")),
        }
    }
    ON.set(v).map_err(|_| "--exp given twice".to_string())
}

/// Is feature `name` on (by `--exp` or by its legacy environment variable)?
pub fn on(name: &str) -> bool {
    if ON.get().is_some_and(|v| v.contains(&name)) {
        return true;
    }
    LIST.iter().find(|e| e.name == name).is_some_and(|e| std::env::var_os(e.env).is_some())
}

/// Numeric parameter of a feature from its environment variable, else `default` (when the feature is on).
pub fn param(name: &str, default: f64) -> Option<f64> {
    if !on(name) {
        return None;
    }
    let e = LIST.iter().find(|e| e.name == name)?;
    Some(std::env::var(e.env).ok().and_then(|s| s.parse().ok()).unwrap_or(default))
}

/// Features that are on in this run.
pub fn active() -> Vec<&'static str> {
    LIST.iter().filter(|e| on(e.name)).map(|e| e.name).collect()
}

/// `--list-exp` text.
pub fn listing() -> String {
    let mut s = String::from("experimental features (off by default; enable with --exp name[,name...]; details and evidence: docs/EXPERIMENTAL.md)\n\n");
    for e in LIST {
        s += &format!("  {:<18} [{}]\n      {}\n      evidence: {}\n", e.name, e.status, e.what, e.evidence);
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_unique_and_listed() {
        for (i, a) in LIST.iter().enumerate() {
            assert!(LIST[i + 1..].iter().all(|b| b.name != a.name && b.env != a.env), "duplicate {}", a.name);
            assert!(listing().contains(a.name));
        }
    }
}
