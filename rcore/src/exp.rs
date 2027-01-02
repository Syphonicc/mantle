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
    /// Environment variable for this switch or numeric setting.
    pub env: &'static str,
    /// promising | mixed | not working | diagnostic
    pub status: &'static str,
    pub what: &'static str,
    pub evidence: &'static str,
}

const fn sizing(name: &'static str, env: &'static str, what: &'static str) -> Exp {
    Exp { name, env, what, status: "mixed", evidence: "needs --graded-shell on. Sphere passed, box had 10 skew faces at y > 0. See examples/README.md." }
}

pub const LIST: &[Exp] = &[
    sizing("grade-x", "MANTLE_EXP_GRADE_X", "station x for triangle centroids above it (choose one axis)"),
    sizing("grade-y", "MANTLE_EXP_GRADE_Y", "station y for triangle centroids above it (choose one axis)"),
    sizing("grade-z", "MANTLE_EXP_GRADE_Z", "station z for triangle centroids above it (choose one axis)"),
    sizing("grade-fac", "MANTLE_EXP_GRADE_FAC", "station size as a factor of h_surf (default 0.5)"),
    sizing("grade-h", "MANTLE_EXP_GRADE_H", "absolute station size in geometry units, exclusive with grade-fac"),
    sizing("edge-refine", "MANTLE_EXP_EDGE_REFINE", "size factor within one layer thickness of sharp edges"),
    sizing("edge-refine-h", "MANTLE_EXP_EDGE_REFINE_H", "absolute sharp-edge size in geometry units, exclusive with edge-refine"),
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

type Selection = Vec<(&'static str, Option<f64>)>;
static ON: OnceLock<Selection> = OnceLock::new();

fn is_station(name: &str) -> bool {
    matches!(name, "grade-x" | "grade-y" | "grade-z")
}

/// Direct sizing switches are aliases for the corresponding --exp name=value entry.
pub fn is_sizing(name: &str) -> bool {
    is_station(name) || matches!(name, "grade-fac" | "grade-h" | "edge-refine" | "edge-refine-h")
}

fn select(names: &[String], env: impl Fn(&str) -> Option<String>) -> Result<Selection, String> {
    let mut selected = Selection::new();
    let mut overrides = Vec::new();
    for arg in names.iter().map(|s| s.trim()).filter(|s| !s.is_empty()) {
        let (name, value) = arg.split_once('=').map_or((arg, None), |(n, v)| (n, Some(v)));
        let e = LIST.iter().find(|e| e.name == name).ok_or_else(|| format!("--exp: unknown feature '{name}' (see --list-exp)"))?;
        if !is_sizing(e.name) {
            if value.is_some() {
                return Err(format!("--exp: {name} does not take a value"));
            }
            selected.push((e.name, None));
        } else {
            let v = value.ok_or_else(|| format!("--exp: expected {name}=VALUE"))?;
            if overrides.iter().any(|&(n, _)| n == name) {
                return Err(format!("--exp: duplicate setting {name}"));
            }
            overrides.push((e.name, v));
        }
    }
    for e in LIST.iter().filter(|e| is_sizing(e.name)) {
        let raw = overrides.iter().find(|&&(n, _)| n == e.name).map(|&(_, v)| v.to_owned()).or_else(|| env(e.env));
        let Some(raw) = raw else { continue };
        let v = raw.parse::<f64>().ok().filter(|n| n.is_finite()).ok_or_else(|| format!("{} requires a finite value", e.name))?;
        if !is_station(e.name) && v <= 0.0 {
            return Err(format!("{} must be positive", e.name));
        }
        selected.push((e.name, Some(v)));
    }
    Ok(selected)
}

/// Configure one run. Explicit settings take precedence over their environment variables.
pub fn set(names: &[String]) -> Result<(), String> {
    let selected = select(names, |k| std::env::var(k).ok())?;
    ON.set(selected).map_err(|_| "--exp given twice".to_string())
}

pub fn on(name: &str) -> bool {
    ON.get().is_some_and(|v| v.iter().any(|&(n, _)| n == name))
        || LIST.iter().any(|e| e.name == name && !is_sizing(e.name) && std::env::var_os(e.env).is_some())
}

/// Validated numeric setting or the legacy environment parameter of an enabled switch.
pub fn param(name: &str, default: f64) -> Option<f64> {
    if let Some(&(_, Some(v))) = ON.get().and_then(|v| v.iter().find(|&&(n, _)| n == name)) {
        return Some(v);
    }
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
    let mut s = String::from("experimental features (off by default; enable with --exp name[,name...], sizing accepts name=value; details and evidence: docs/EXPERIMENTAL.md)\n\n");
    for e in LIST {
        if is_sizing(e.name) {
            s += &format!("  {}=VALUE [{}]\n      {}\n      --{} VALUE or {}\n      evidence: {}\n", e.name, e.status, e.what, e.name, e.env, e.evidence);
        } else {
            s += &format!("  {:<18} [{}]\n      {}\n      evidence: {}\n", e.name, e.status, e.what, e.evidence);
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizing_settings_are_listed_and_explicit_values_win() {
        let args = ["predict-invalid", "grade-y=-1", "grade-h=0.01"].map(String::from);
        let selected = select(&args, |name| match name {
            "MANTLE_EXP_GRADE_Y" => Some("invalid".into()),
            "MANTLE_EXP_EDGE_REFINE_H" => Some("0.005".into()),
            _ => None,
        }).unwrap();
        assert_eq!(selected, [("predict-invalid", None), ("grade-y", Some(-1.)), ("grade-h", Some(0.01)), ("edge-refine-h", Some(0.005))]);
        let text = listing();
        for e in LIST.iter().filter(|e| is_sizing(e.name)) {
            assert!(text.contains(&format!("{}=VALUE", e.name)) && text.contains(e.env));
        }
    }

    #[test]
    fn sizing_rejects_bad_values_and_duplicates() {
        for arg in ["grade-h", "grade-h=", "grade-x=NaN", "grade-y=inf", "edge-refine=0", "edge-refine-h=-1", "ortho-smooth=1"] {
            assert!(select(&[arg.to_string()], |_| None).is_err(), "{arg}");
        }
        assert!(select(&["grade-z=1".into(), "grade-z=2".into()], |_| None).is_err());
        assert!(select(&[], |k| (k == "MANTLE_EXP_GRADE_H").then(|| "-1".into())).is_err());
    }

    #[test]
    fn names_are_unique_and_listed() {
        for (i, a) in LIST.iter().enumerate() {
            assert!(LIST[i + 1..].iter().all(|b| b.name != a.name && b.env != a.env), "duplicate {}", a.name);
            assert!(listing().contains(a.name));
        }
    }
}
