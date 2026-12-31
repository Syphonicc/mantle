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
    Exp {
        name: "relax-step",
        env: "MANTLE_EXP_RELAX_STEP",
        status: "diagnostic",
        what: "first-height multiplier per round (> 1, default 3)",
        evidence: "Parameter study only. No alternative default validated.",
    },
    Exp {
        name: "relax-max",
        env: "MANTLE_EXP_RELAX_MAX",
        status: "diagnostic",
        what: "maximum first-height factor (>= 1, default 1000)",
        evidence: "Parameter study only. No alternative default validated.",
    },
    Exp {
        name: "relax-rounds",
        env: "MANTLE_EXP_RELAX_ROUNDS",
        status: "diagnostic",
        what: "maximum first-height rounds (nonnegative integer, default 8)",
        evidence: "Parameter study only. No alternative default validated.",
    },
];

/// The same values apply before and during the layer fallback.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Relaxation {
    pub step: f64,
    pub max_factor: f64,
    pub rounds: usize,
}

impl Default for Relaxation {
    fn default() -> Self {
        Self { step: 3.0, max_factor: 1000.0, rounds: 8 }
    }
}

impl Relaxation {
    pub fn description(self) -> String {
        format!("relax-step={}, relax-max={}, relax-rounds={}", self.step, self.max_factor, self.rounds)
    }

    pub fn json(self) -> String {
        format!("{{\"step\": {}, \"max_factor\": {}, \"rounds\": {}}}", self.step, self.max_factor, self.rounds)
    }
}

#[derive(Default)]
struct Selection {
    names: Vec<&'static str>,
    relaxation: Option<Relaxation>,
}

static ON: OnceLock<Selection> = OnceLock::new();

fn is_setting(name: &str) -> bool {
    matches!(name, "relax-step" | "relax-max" | "relax-rounds")
}

fn select(names: &[String], env: impl Fn(&str) -> Option<String>) -> Result<Selection, String> {
    let mut selected = Selection::default();
    let mut overrides = Vec::new();
    for arg in names.iter().map(|s| s.trim()).filter(|s| !s.is_empty()) {
        let (name, value) = arg.split_once('=').map_or((arg, None), |(k, v)| (k, Some(v)));
        let e = LIST.iter().find(|e| e.name == name).ok_or_else(|| format!("--exp: unknown feature '{name}' (see --list-exp)"))?;
        if is_setting(name) {
            let value = value.ok_or_else(|| format!("--exp: expected {name}=VALUE"))?;
            if overrides.iter().any(|&(n, _)| n == name) {
                return Err(format!("--exp: duplicate setting {name}"));
            }
            overrides.push((e.name, value));
        } else if value.is_some() {
            return Err(format!("--exp: {name} does not take a value"));
        } else {
            selected.names.push(e.name);
        }
    }
    for e in LIST.iter().filter(|e| is_setting(e.name)) {
        let value = overrides.iter().find(|&&(n, _)| n == e.name).map(|&(_, v)| v.to_owned()).or_else(|| env(e.env));
        let Some(v) = value else { continue };
        let r = selected.relaxation.get_or_insert_default();
        let finite = || v.parse::<f64>().ok().filter(|x| x.is_finite());
        match e.name {
            "relax-step" => r.step = finite().filter(|&x| x > 1.0).ok_or("relax-step must be finite and > 1")?,
            "relax-max" => r.max_factor = finite().filter(|&x| x >= 1.0).ok_or("relax-max must be finite and >= 1")?,
            "relax-rounds" => r.rounds = v.parse().map_err(|_| "relax-rounds must be a nonnegative integer")?,
            _ => unreachable!(),
        }
        selected.names.push(e.name);
    }
    Ok(selected)
}

/// Configure one run. Explicit CLI values take precedence over the environment.
pub fn set(names: &[String]) -> Result<(), String> {
    let selection = select(names, |k| std::env::var(k).ok())?;
    ON.set(selection).map_err(|_| "--exp given twice".to_string())
}

pub fn relaxation() -> Option<Relaxation> {
    ON.get().and_then(|s| s.relaxation)
}

/// Is feature `name` on (by `--exp` or by its legacy environment variable)?
pub fn on(name: &str) -> bool {
    if ON.get().is_some_and(|v| v.names.contains(&name)) {
        return true;
    }
    LIST.iter().find(|e| e.name == name).is_some_and(|e| std::env::var_os(e.env).is_some())
}

/// Numeric parameter of an enabled feature. Explicit settings override the environment.
pub fn param(name: &str, default: f64) -> Option<f64> {
    if !on(name) {
        return None;
    }
    if let Some(r) = relaxation() {
        match name {
            "relax-step" => return Some(r.step),
            "relax-max" => return Some(r.max_factor),
            "relax-rounds" => return Some(r.rounds as f64),
            _ => {}
        }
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
        let name = if is_setting(e.name) { format!("{}=VALUE", e.name) } else { e.name.to_owned() };
        s += &format!("  {:<18} [{}]\n      {}\n      evidence: {}\n", name, e.status, e.what, e.evidence);
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relaxation_config_is_typed_and_cli_overrides_environment() {
        assert!(select(&[], |_| None).unwrap().relaxation.is_none());
        let names = ["predict-invalid", "relax-step=2", "relax-rounds=4"].map(String::from);
        let config = select(&names, |key| match key {
            "MANTLE_EXP_RELAX_STEP" => Some("1".into()),
            "MANTLE_EXP_RELAX_MAX" => Some("100".into()),
            _ => None,
        }).unwrap();
        assert!(config.names.contains(&"predict-invalid"));
        let r = config.relaxation.unwrap();
        assert_eq!(r, Relaxation { step: 2.0, max_factor: 100.0, rounds: 4 });
        assert_eq!(r.json(), r#"{"step": 2, "max_factor": 100, "rounds": 4}"#);
        assert!(r.description().contains("relax-rounds=4"));
        assert!(listing().contains("relax-step=VALUE"));
    }

    #[test]
    fn reject_invalid_settings_before_meshing() {
        for arg in ["relax-step", "relax-step=1", "relax-step=inf", "relax-max=NaN", "relax-max=0.9",
                    "relax-rounds=1.5", "relax-rounds=-1", "edge-bands=2", "unknown=2"] {
            assert!(select(&[arg.into()], |_| None).is_err(), "{arg}");
        }
        assert!(select(&["relax-step=2".into(), "relax-step=3".into()], |_| None).is_err());
        assert!(select(&[], |_| Some("-1".into())).is_err());
    }

    #[test]
    fn names_are_unique_and_listed() {
        for (i, a) in LIST.iter().enumerate() {
            assert!(LIST[i + 1..].iter().all(|b| b.name != a.name && b.env != a.env), "duplicate {}", a.name);
            assert!(listing().contains(a.name));
        }
    }
}
