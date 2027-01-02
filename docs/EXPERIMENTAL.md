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
| `streamline-feet` | promising | Retry inverted layers at released edges with a near-wall Phong projection. | Cylinder 30 at default sizing went from three non-positive volumes to zero and passed `checkMesh`. See below. |
| `layer-fallback` | default since 22 Dec 2026 | See "Promoted to default" below. | |
| `sweep-invalid` | not working | The Laplacian layer sweeps start only around invalid cells. | y+1 inverted cells vs default / no-layer-sweeps: junction 125 vs 162 / 5, wing2 6 vs 0 / 10, m6like 28 vs 30 / 2. The sweeps around the invalid cells themselves do the damage. |
| `edge-bands` | mixed | Edge-aligned shell bands at sharp convex edges (`docs/EDGE_SHELL_DESIGN_v1.md`). | M6 y+1 medium: severe faces 20.5k → 883. Band ends and sides break at other sizes. |

Related tool (not experimental): `--no-layers-at X,Y,Z,R` removes the layers around a point on request (see `docs/TOOLKIT.md`).

The legacy environment variables (`MANTLE_EXP_ORTHO`, `MANTLE_DBG_NO_LSWEEP`, `MANTLE_EXP_FALLBACK`, `MANTLE_EXP_PREDICT`, `MANTLE_EXP_RELAX_NEED`, `MANTLE_E3`) still switch the same features, so older scripts keep working.

## Retrying inverted layers with `streamline-feet`

At a sharp convex rim, a shell vertex can project onto the edge while its harmonic streamline bends towards a smooth face. Forcing those columns into one fan can fold the first layer. This experiment tries the Phong projection again from the near-wall point of each streamline. The usual inverse projection still has to find a normal through that point.

The retry runs only when a non-positive layer volume survives the normal fallback and the layout has no remaining structured edge columns. It keeps the same core, shell, layer count and first-height target. It builds one alternative without quality-driven column merges. The original mesh wins unless the alternative has clean topology, positive layer Jacobians, no failed internal quality checks and no increase in the number of columns more than 10% off the requested first-node distance. That last comparison uses both layouts before first-height relaxation. Explicit `--no-layers-at` regions and layer untangling skip the retry.

The experimental list records the request. The summary contains `pipeline.streamline_feet_used: true` only if the replacement was accepted. The retry costs another layer build and holds the original mesh until the checks finish.

To reproduce seed 42, cylinder 30, run from the repository root with Gmsh 5.0.0, NumPy 2.2.6 and OpenFOAM v2506. The generator's `--h` sets the STL tessellation. Both Mantle runs use default sizing.

```bash
(cd rcore && cargo build --release)
mkdir -p proto2d/runs/cylinder30
cd proto2d/runs/cylinder30
python3 ../../shape_gen_v4.py cylinder input.stl --h 0.01882
sha256sum input.stl
../../../rcore/target/release/mantle input.stl -o baseline --foam-only
../../../rcore/target/release/mantle input.stl -o retry --foam-only --exp streamline-feet
checkMesh -case baseline
checkMesh -case retry
```

The 3,034-triangle STL has SHA-256 `3fc12076e2f948ed1916814b93eaf2b9bc8e0fb13f890bf602232a9e9c4673c0`. The two meshes have 156,952 cells each.

| Cylinder 30, default sizing | Baseline | `--exp streamline-feet` |
|---|---:|---:|
| OpenFOAM `checkMesh` | 5 failed checks | Mesh OK |
| Non-positive volumes | 3 | 0 |
| Hexes with a non-positive corner Jacobian | 40 | 0 |
| Minimum scaled Jacobian, layers / core | −1 / 0.301 | 0.000036 / 0.301 |
| Faces above 70° non-orthogonality | 1,513 | 67 |
| Wall area within 0.5–2 times the target first height | 94.80% | 100% |

The area fraction comes from `proto2d/wall_layer_stats_v1.py` using each run's `dy0`. The worst angle is still 80.85° and the smallest layer Jacobian is close to zero. These are mesh checks. Solver behaviour, the regression matrix and the wing suite still need validation.

Two other default-size cylinders from the same seed kept their original mesh files byte for byte with the switch enabled. Index 0 (`--h 0.01977`) still fails skewness with zero non-positive volumes. Index 40 (`--h 0.02089`) still has one negative volume and five failed OpenFOAM checks. The retry did not replace either mesh.

## Promoted to default (Dec 2026)

Defaults since 20 Dec 2026, each with an A/B off switch (environment variable):

| default | off switch | evidence |
|---|---|---|
| Bend corners: a convex sharp edge turning > 60° within one layer thickness (κδ > 1, the tube formula) is split into two curves at a corner. | `MANTLE_NO_BEND_CORNERS=1` | m6like y+1: inverted 79 → 30. No effect on round tips (glider) or gentle bends (winglet). |
| Edge release: feature curves (and curves sharing a corner with them) whose edge-node fans still hold invalid cells fall back to proximity clustering, and the layers are rebuilt. | `MANTLE_NO_EDGE_RELEASE=1`, `MANTLE_NO_CORNER_RELEASE=1` | rect0012 y+1: inverted 112 → 0; wing2 y+1: 6 → 0. **Known regression:** glider y+1 25 → 32 and 3× slower (the released variant looks better before the first-height relaxation, which then cannot improve it). |

| Layer fallback: cells still invalid after the relaxation get a ladder of fixes, mildest first (straighten the columns; move the wall nodes of a folded wall face; merge the invalid part of one column into one cell; merge a small region's stacks into one cell), and every treated place is reported ("What mantle changed", cellSet `mantleTreatedCells`, example `constant/fvOptions.mantle`). Does nothing on meshes without invalid cells. | `MANTLE_NO_FALLBACK=1` | y+1 negative-volume cells: cylinder 26 → 0, junction 162 → 62, wing2 6 → 6, Ahmed 5 → 5, m6like 30 → 29; wall on target within 0.4 %. SU2 RANS on the junction (400 iterations): density residual flat at 1e-5.3, vs rising to 1e-3.9 untreated. Merged cells are valid but highly skewed (checkMesh skewness). Left: folded wall faces at fans (close edges, tip corners). |
| Per-part thickness sizing: the surface is split into parts at sharp edges; a part at least twice as thin as the whole-body thickness estimate sets the automatic layer thickness. | `MANTLE_NO_PART_THICKNESS=1` | Only the wing–fuselage junction changes among all test shapes: default 92 → 99.75 % wall on target, y+1 33 → 84 %. |
| Fold fixup (24 Dec 2026): a wall face folded against its shell quad (wall nodes of neighbouring columns almost on a line next to a sharp edge) is removed by moving one wall node onto a neighbouring one, which keeps its position; a merge is used only if every wall face it touches is then unfolded or degenerate. It runs once, after the edge-node layout is decided, and is kept only if the polished layers are better. The report lists the folds found, fixed and left. | `MANTLE_NO_FOLD_FIX=1` | Negative cells off → on: transport (default) 27 → 4 (folded faces 42 → 3), Ahmed y+1 5 → 1, junction y+1 62 → 8, m6like y+1 29 → 12; wing2 and cylinder unchanged (no folds). Costs one extra repair run when folds exist (+15–43 % wall time). |
| Bowtie faces (24 Dec 2026): a layer face that visits one node twice (wall nodes of a quad assigned a b c b, out of order along a feature curve) has zero area and makes an SU2 element with a repeated node (SU2 crashed at start on the junction y+1 mesh). It now counts as a topology defect: the manifold fixup merges its wall nodes, and layouts that hold one rank last. | none (a correctness fix) | Regression matrix identical. Earlier winning layouts held such faces, so the winner changes: transport default 4 → 0 negative cells (pyramid errors 29 → 1), m6like y+1 12 → 0 (184 → 10, wall on target 98.4 → 92.4 %: the variant without repair merges wins and lifts 2,464 first heights), junction y+1 8 → 10, Ahmed unchanged. |
| Node relaxation (25 Dec 2026, fallback step 1c, before any merge): around every quad that still holds an invalid cell (one ring of columns), the layer and shell nodes and the wall nodes are moved one at a time to the position that best opens the worst incident cell, scored as the lower of OpenFOAM's face-pyramid cosine (`CutMesh::foam_cell_score`, same geometry as checkMesh) and SU2's element score (`CutMesh::su2_cell_score`: native element corners, else the apex decomposition). Interior nodes move parallel to the wall and keep their wall distance within 10 %; wall nodes slide on the surface but may not change the first-cell height of a valid adjacent wall cell by more than a factor 1/0.7. Kept only if OpenFOAM's invalid count drops and SU2's does not rise. Fixes cells without merging, so layers stay. | `MANTLE_NO_NODE_RELAX=1` (`MANTLE_NO_RELAX_WALL=1` keeps wall nodes fixed) | Junction y+1: 0 negative cells (was 10) and SU2 RANS runs 400 iterations stably (it diverged at 150-310 on every earlier variant); cylinder y+1: 83.5 % of the wall on target (81.5 % without it), face-pyramid errors 27 -> 13. Without the height guard the cylinder fell to 69 %. Regression matrix unchanged except M6 y+1 (face-pyramid errors 13 -> 5, one skew face 6.55). |
| Grown fallback unions (24 Dec 2026) take other columns' layer cells only within 3 shell-edge rings and at most 2,000 cells, and the report counts every column that lost its layers (the old count left them out: cylinder y+1 4.36 % reported, 5.14 % real). | `MANTLE_GROW_ANY=1` (old unbounded growth) | Same meshes on the test shapes; only the reported wall share changes. |

Regression matrix with both on: identical to the previous defaults on M6, sphere and box. wing2 y+1 is fixed (inverted 6 → 0), with wall on target 99.9 % → 99.0 %.

## Lifecycle

1. **Add.** New ideas go in `rcore/src/exp.rs` (name, status, one-line description, evidence) and are checked with `crate::exp::on("name")`. They are never on by default.
2. **Measure.** Run the regression matrix and the wing suite with the feature on (`proto2d/relax_matrix_v4.sh`, `proto2d/wing_suite_v2.sh`, both with `BIN=`), and record the numbers here.
3. **Promote** when there are no regressions in inverted cells, checkMesh verdicts or wall first-cell coverage, and a clear gain somewhere. The feature then becomes a default with an A/B off switch.
4. **Drop** when it has been "not working" for a while with no new idea; record the negative result here.

## Reporting results

Tried a feature on your geometry? Open an issue with the `mantle_summary.json` and `mantle_report.md` of the run with and without `--exp`. Results on geometries we don't have (junctions, bluff bodies, internal flows) are the most useful.
