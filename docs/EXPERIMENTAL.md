# Experimental features

mantle's defaults are meant to stand on their own: every default is validated on the regression matrix (ONERA M6, NACA 4412 wing, sphere, box; default sizing and y+ = 1) and the generated wing suite. Ideas that help some geometries and hurt others, or are not finished yet, are **experimental features**: off by default, switched on per run.

```bash
mantle --list-exp                                  # names, status, evidence
mantle wing.stl -o case --exp ortho-smooth         # one feature
mantle wing.stl -o case --exp ortho-smooth,edge-bands
```

Every run records the features it used: `"experimental": [...]` in `mantle_summary.json` and a line at the top of `mantle_report.md`. Combinations are not tested unless listed below.

## Status

| feature | status | what it does | evidence (from the 19-20 Dec 2026 audit) |
|---|---|---|---|
| `ortho-smooth` | mixed | Layer smoothing moves a node sideways by at most t_k tan(20°), where t_k is its layer thickness, so thin layers stay orthogonal (a sideways move d tilts the faces by about atan(d / t_k)). | m6like y+1: inverted cells 30 → 2, severe non-orthogonal faces 40k → 4.3k. M6 y+1: severe faces 20k → 3.1k. wing2 y+1: inverted 0 → 8. |
| `no-layer-sweeps` | mixed | Skips the Laplacian sweeps of the layer nodes; the untangler still runs. | As `ortho-smooth`, with more skewed faces. On m6like the remaining failures become mirror-symmetric (they were one-sided). |
| `frustum-fallback` | not working | An invalid layer cell's quad collapses onto one foot when the foot lies in the kernel of the cone over the shell quad (a certified frustum). | The kernel test passes for > 95 % of invalid cells, but merging through wall-node clusters loses the guarantee. Needs explicit per-quad frusta. |
| `predict-invalid` | diagnostic | A-priori validity of the straight-spoke stack of every shell quad; prints precision and recall to stderr. | Precision 83–98 %, recall 26–69 %; it misses curved columns. |
| `relax-need` | not working | Keeps a first-height lift only on columns whose lift fixed one of their own cells. | The fixes need the broad lift, so the relaxation gets discarded (wing2 y+1: inverted 10 → 45). |
| `edge-bands` | mixed | Edge-aligned shell bands at sharp convex edges (`docs/EDGE_SHELL_DESIGN_v1.md`). | M6 y+1 medium: severe faces 20.5k → 883. Band ends and sides break at other sizes. |

The legacy environment variables (`MANTLE_EXP_ORTHO`, `MANTLE_DBG_NO_LSWEEP`, `MANTLE_EXP_FALLBACK`, `MANTLE_EXP_PREDICT`, `MANTLE_EXP_RELAX_NEED`, `MANTLE_E3`) still switch the same features, so older scripts keep working.

## Promoted to default (Dec 2026)

Defaults since 20 Dec 2026, each with an A/B off switch (environment variable):

| default | off switch | evidence |
|---|---|---|
| Bend corners: a convex sharp edge turning > 60° within one layer thickness (κδ > 1, the tube formula) is split into two curves at a corner. | `MANTLE_NO_BEND_CORNERS=1` | m6like y+1: inverted 79 → 30. No effect on round tips (glider) or gentle bends (winglet). |
| Edge release: feature curves (and curves sharing a corner with them) whose edge-node fans still hold invalid cells fall back to proximity clustering, and the layers are rebuilt. | `MANTLE_NO_EDGE_RELEASE=1`, `MANTLE_NO_CORNER_RELEASE=1` | rect0012 y+1: inverted 112 → 0; wing2 y+1: 6 → 0. **Known regression:** glider y+1 25 → 32 and 3× slower (the released variant looks better before the first-height relaxation, which then cannot improve it). |

Regression matrix with both on: identical to the previous defaults on M6, sphere and box. wing2 y+1 is fixed (inverted 6 → 0), with wall on target 99.9 % → 99.0 %.

## Lifecycle

1. **Add.** New ideas go in `rcore/src/exp.rs` (name, status, one-line description, evidence) and are checked with `crate::exp::on("name")`. They are never on by default.
2. **Measure.** Run the regression matrix and the wing suite with the feature on (`proto2d/relax_matrix_v4.sh`, `proto2d/wing_suite_v2.sh`, both with `BIN=`), and record the numbers here.
3. **Promote** when there are no regressions in inverted cells, checkMesh verdicts or wall first-cell coverage, and a clear gain somewhere. The feature then becomes a default with an A/B off switch.
4. **Drop** when it has been "not working" for a while with no new idea; record the negative result here.

## Reporting results

Tried a feature on your geometry? Open an issue with the `mantle_summary.json` and `mantle_report.md` of the run with and without `--exp`. Results on geometries we don't have (junctions, bluff bodies, internal flows) are the most useful.
