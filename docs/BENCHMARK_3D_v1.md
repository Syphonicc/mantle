# 3D head-to-head: mantle vs snappyHexMesh vs cfMesh (v1, November 2026)

Same STL, same target sizing for every mesher, all meshes measured by the same scripts. Everything here is reproducible with the scripts in
`proto2d/` (commands at the end).

## What is measured

- **Wall on target**: fraction of the wall area whose first cell height is within 0.5–2 × the requested first height dy0
  (`proto2d/wall_layer_stats_v1.py`, mesher-independent, reads the OpenFOAM `polyMesh`). This is what a y+ target asks for.
- **Collapsed**: fraction of the wall area whose first cell is more than 5 × too tall (layers missing there).
- **Layers**: average number of layers actually built (snappyHexMesh's own report).
- **Negative cells / checkMesh**: OpenFOAM v2512 `checkMesh` (default checks).

## Cases

| Case | Geometry | Surface size h | Layers | First height dy0 | Growth |
|---|---|---|---|---|---|
| M6 default | ONERA M6 wing, full span (mirrored from the SU2 test case), `examples/oneram6_full.stl` | 0.0179 | 12 | 9.05e-4 | 1.2 |
| M6 y+1 | same, y+ = 1 at Re 11.72e6 | 0.0179 | 29 | 5.83e-6 | 1.2 |
| Wing 2 default | NACA 4412 wing, aspect ratio 4, rounded tips (`proto2d/make_wing2_v1.py`); **not used during mantle development** | 0.032 | 12 | 1.61e-3 | 1.2 |
| Wing 2 y+1 | same, y+ = 1 at Re 6e6 | 0.032 | 27 | 1.84e-5 | 1.2 |

The sizing is mantle's automatic sizing for each STL; the other meshers get the same h (surface refinement level), N, dy0 and growth.

## Results

| Case | Mesher | Wall on target | Collapsed | Layers | Negative cells | checkMesh | Cells |
|---|---|---|---|---|---|---|---|
| M6 default | **mantle** | **99.99 %** | **0 %** | 12 / 12 | 0 | 1 failed check: 2 faces skewness 5.1 (> 4) | 349k |
| | snappyHexMesh, best of 6 configurations (C) | 31 % | 40 % | 5.3 / 12 | 0 | Mesh OK | 114k |
| | snappyHexMesh, tutorial settings (A) | 27 % | 43 % | 5.7 / 12 | 0 | Mesh OK | 118k |
| | cfMesh | 0 % (first cell 0.29 × dy0) | 0 % | – | 0 | 1 failed check: 2012 faces skewness > 4 (max 18) | 191k |
| M6 y+1 | **mantle** | **94.9 %** | 4.2 % (first cell raised at the thin trailing edge to keep cells valid) | 29 / 29 | 11 (wing-tip trailing-edge corners) | failed (negative cells; aspect ratio > 1000 is expected at y+ 1) | 614k |
| | snappyHexMesh, best of 6 | 0 % | 100 % | 3.5 / 29 (best) | 0 | Mesh OK | 96k |
| | cfMesh | 13 % | 61 % | – | 31,350 | failed | 391k |
| Wing 2 default | **mantle** | **99.99 %** | **0 %** | 12 / 12 | 0 | **Mesh OK** | 299k |
| | snappyHexMesh (C) | 65 % | 18 % | 8.6 / 12 | 0 | Mesh OK | 127k |
| | snappyHexMesh (A) | 42 % | 32 % | 7.1 / 12 | 0 | Mesh OK | 115k |
| | cfMesh | 0 % (first cell 0.28 × dy0) | 0 % | – | 0 | 1 failed check (skewness) | 159k |
| Wing 2 y+1 | **mantle** | **99.9 %** | **0 %** | 27 / 27 | 6 (wing-tip trailing-edge corners) | failed (as M6 y+1) | 491k |
| | snappyHexMesh (A, best) | 0 % | 100 % | 2.6 / 27 | 0 | Mesh OK | 78k |
| | cfMesh | 77 % | 13 % | – | 6,927 | failed | 306k |

**Correction (30 Nov 2026).** An earlier version of this table listed 99.998 % on target for mantle at M6 y+1. That number came from a run without the local first-height relaxation, while the 11 negative cells came from a run with it. With the default settings (relaxation on) 95 % of the wall is on target: at the thin trailing edge, where the wing is thinner than the layer stack, mantle raises the first cell to keep the cells valid. With `--relax-first off` 99.998 % is on target but 76 cells are negative. The relaxation is now kept only where it reduces the cells OpenFOAM counts as invalid, which also moved the second wing at default sizing from 99.7 % to 99.99 %. Since then the shell quads are also smoothed by default (`--shell-centroid 10`, fewer skewed layer cells); the table is for that build.

**Reading the table honestly**

- snappyHexMesh always produced a valid mesh: it removes layers wherever they would violate its quality limits. mantle keeps the layers
  everywhere, and at y+ = 1 still leaves ~10 invalid cells (0.002 % of cells) at the wing-tip trailing-edge corners, where the wing is
  thinner than a quarter of the layer stack. That is the main open item (local layer thickness from the body thickness).
- cfMesh's `maxFirstLayerThickness` is an upper bound, not a target, so its first cells at default sizing are thinner than requested by
  design; its skewness and negative-cell counts are the comparable numbers.
- mantle meshes have more cells: its far field is larger (5 × the body length per side, plus the shell and pillow layers) and every layer is
  kept. snappyHexMesh ran serially, mantle used up to 16 threads; wall times are not compared here.

## snappyHexMesh tuning sweep (M6)

`proto2d/h2h_snappy_sweep_v2.sh` / `_v3.sh`, settings per configuration (all with the same castellation: surface level 6, feature-edge level 6,
nCellsBetweenLevels 3; quality controls from the motorBike tutorial plus `relaxed { maxNonOrtho 75; }`):

| Config | Layer settings | M6 default: on target / collapsed / layers | M6 y+1: on target / layers |
|---|---|---|---|
| A | absolute first height + expansion, featureAngle 60 (tutorial style) | 27 % / 43 % / 5.7 | 0 % / 0.46 |
| B | relativeSizes, finalLayerThickness 0.5, featureAngle 130, nRelaxedIter 20 | 7 % / 66 % / 4.0 | 0 % / 3.5 |
| C | relativeSizes, finalLayerThickness 0.3, featureAngle 180, nRelaxedIter 20, maxThicknessToMedialRatio 0.6 | **31 %** / 40 % / 5.3 | 0 % / 0.87 |
| D | absolute + `displacementMotionSolver` shrinker, featureAngle 130, nRelaxedIter 20 | 22 % / 45 % / 5.1 | 0 % / 0.28 |
| E | relativeSizes 0.5 + `displacementMotionSolver`, featureAngle 180, nRelaxedIter 20, medial 0.6, nLayerIter 100 | 1 % / 85 % / 2.7 | 0 % / 2.7 |
| F | absolute, featureAngle 180, nRelaxedIter 20, medial 0.6, nLayerIter 100 | 25 % / 43 % / 5.4 | 0 % / ~0 |

Not compared: **Gmsh** in 3D. Its documented STL route (classify surfaces, `extrudeBoundaryLayer`, tetrahedra) produced no volume elements
here without expert tuning, and we do not publish a comparison we could not run fairly.

## Solver check (SU2, Euler, ONERA M6)

mantle's default M6 mesh with the official `inv_ONERAM6.cfg` settings: CL = 0.2907 (CL settled by iteration 500), against 0.2808 on SU2's
own test-case mesh (+3.5 %; the previous mantle mesh gave 0.2570, −8.5 %). The density residual stalls at 1e-6 (the reference mesh reaches
1e-10).

## Reproduce

```bash
cd rcore && cargo build --release && cd ../proto2d
../rcore/target/release/mantle ../examples/oneram6_full.stl -o runs/h2h/mantle_m6                       # M6 default
../rcore/target/release/mantle ../examples/oneram6_full.stl -o runs/h2h/mantle_y1 --yplus 1 --re 11.72e6 # M6 y+1
python3 h2h_snappy_m6_v3.py ../examples/oneram6_full.stl runs/h2h/snappy_m6 --h 0.01791173481890506 --dy0 0.0009050787031309693 --layers 12
python3 h2h_cfmesh_m6_v1.py ../examples/oneram6_full.stl runs/h2h/cfmesh_m6 --h 0.01791173481890506 --dy0 0.0009050787031309693 --layers 12
python3 wall_layer_stats_v1.py runs/h2h/mantle_m6 --dy0 0.0009050787031309693
./h2h_snappy_sweep_v2.sh      # snappy configurations A-F (v3: D, E with the motion-solver fix)
python3 make_wing2_v1.py runs/h2h/wing2.stl && ./h2h_wing2_v1.sh
```
