# mantle: command-line mesher

Closed STL surface in, hybrid CFD mesh out (boundary layers + hex core, OpenFOAM and SU2).

## Build

    cd rcore && cargo build --release        # std only, binary: rcore/target/release/mantle

## Examples

    python3 examples/make_examples.py        # writes sphere.stl and box.stl (numpy)
    mantle examples/sphere.stl -o runs/sphere
    mantle examples/sphere.stl -o runs/sphere_y1 --yplus 1 --re 1e6
    mantle --help

Defaults come from the STL bounding box (length Lb): `--preset medium` (surface size Lb/48; coarse Lb/32, fine Lb/80),
layer thickness 4 h_surf, 12 layers (growth 1.2), cubic domain of side about 5 Lb centred on the body, filleted shell.
For thin bodies (wings) the sizing is capped from an estimated thickness so the layer stack stays below half the local thickness.
Facet edges turning less than `--feature-angle` (default 60 deg) are treated as a smooth wall: layer columns leave along smoothed
(Phong) wall normals, so a coarsely faceted leading edge still gets evenly spread first cells. Sharper edges get structured fans with one
layer direction per neighbouring cell (prisms / pyramids). Where a layer cell cannot be valid at the requested first height (wing-tip
trailing-edge corners at y+ ~ 1), the first height of those few columns is raised (counts in `mantle_summary.json`, key `relax_first`). Explicit flags override the preset. The input must be a closed,
consistently oriented (outward normals) surface; units are kept.

## Experimental local refinement

Local refinement requires `--graded-shell on`. Pick one station with
`--grade-x X`, `--grade-y Y` or `--grade-z Z`. A triangle qualifies when its
centroid coordinate is strictly greater than the station. Set the target
with `--grade-fac F` (default 0.5 times the final surface size) or
`--grade-h H` in the input geometry's units.

The direct flags are aliases for [registered parameters](../docs/EXPERIMENTAL.md#local-sizing-parameters).
Use `mantle --list-exp` to see the CLI and environment forms. These two
commands request the same size above y = 0.

    mantle examples/sphere.stl -o runs/factor --h-surf 0.0625 --farfield 4 --foam-only --graded-shell on --pillow-init cone --grade-y 0 --grade-fac 0.5
    mantle examples/sphere.stl -o runs/absolute --h-surf 0.0625 --farfield 4 --foam-only --graded-shell on --pillow-init cone --exp grade-y=0,grade-h=0.03125

Use `--edge-refine F` or `--edge-refine-h H` to refine within one layer
thickness of sharp edges. This uses the existing sharp-edge test. The
smallest target wins where station, edge and curvature sizing overlap.
Factors are clamped to 0.001 through 1. Absolute sizes must fall within
that same range times the final `h_surf`. The octree allows at most three
extra levels, so some targets may be finer than the available cells.
The report and the `local_refinement` entry in `mantle_summary.json` record
the supplied settings and the requested targets after conversion.

At a 2:1 change in shell size, layers around sharp edges can distort or
invert. Inspect the layer Jacobians and non-orthogonality even when
`checkMesh` passes. These controls are experimental.

With the commands above, the two size specifications gave byte-identical
OpenFOAM meshes. Replacing `sphere.stl` with `box.stl` exposed the fan
problem with either specification.

| Input | Cells | Non-positive volumes | Minimum scaled Jacobian (layer / core) | OpenFOAM v2512 `checkMesh` |
|---|---:|---:|---|---|
| Sphere | 154,680 | 0 | 0.264 / 0.262 | Mesh OK |
| Box | 105,922 | 0 | 0.006 / 0.300 | Failed skewness check, 10 highly skew faces |

On the same box, `--exp grade-z=0,grade-h=0.03125,edge-refine-h=0.03125`
gave the same five OpenFOAM mesh files as the existing `--grade-z 0
--grade-fac 0.5 --edge-refine 0.5` on develop (`19bdbbd`). Both had
140,860 cells and zero non-positive volumes. OpenFOAM reported Mesh OK,
but Mantle found six hexes with a non-positive corner Jacobian. The minimum
scaled Jacobians were −0.157 in the layers and 0.250 in the core.

## Example geometries

| File | Body | Notes |
|---|---|---|
| `sphere.stl` | sphere, R 0.5, 1,944 triangles | deliberately coarse tessellation |
| `box.stl` | box 1 x 0.6 x 0.4, 12 triangles | sharp edges and corners (layer fans) |
| `oneram6_full.stl` | ONERA M6 wing, 11,280 triangles | mirrored to full span from the SU2 test case (`proto2d/m6_extract_v1.py`) |

## What you get in CASE_DIR

- `constant/polyMesh`, `system/{controlDict,fvSchemes,fvSolution}`: OpenFOAM case, patches `wall` and `farfield`
- `mesh.su2`: SU2 mesh, markers `wall` and `farfield`
- `mantle_summary.json`: all parameters and statistics (cell counts, quality, first cell, timings)

## Check

    source /usr/lib/openfoam/openfoam2512/etc/bashrc
    checkMesh -case CASE_DIR
    SU2_CFD your_config.cfg                  # MESH_FILENAME= CASE_DIR/mesh.su2, MARKER_HEATFLUX/ISOTHERMAL= ( wall ), MARKER_FAR= ( farfield )
