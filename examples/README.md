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


## Explicit domain placement and sizing

```bash
mantle examples/sphere.stl -o runs/placed --domain-origin -2,-2,-2 --domain-size 4 --level 6
```

An explicit `--domain-size` overrides `--farfield` and requires `--level`.
The base octree spacing is `domain-size / 2^level`. Choose it close to
`--h-surf`, particularly on thin trailing edges. The cube is centred on the
body unless you also set `--domain-origin`. Every face of an explicit cube
must clear the body by at least the final layer thickness `delta`.
Use `--report-only` to check the placement before meshing.

`--grade` controls how quickly the target size grows with wall distance.
Try 0.2 to 0.5, starting at the default 0.25. Smaller positive values
keep more fine cells away from the surface. `--h-max` caps the bulk cell
size. `--repair-sj` sets the scaled Jacobian repair threshold from 0 to 1
(default 0.05). The JSON summary records the origin, side, level spacing
and nondefault sizing controls.

## Experimental half-domain meshing

```bash
mantle examples/sphere.stl -o runs/half --domain-origin -2,0,-2 --domain-size 4 --level 6 \
    --h-surf 0.0625 --h-max 0.25 --root-plane 0 --box-max 2,2,2
python3 rcore/tests/half_domain_smoke.py rcore/target/release/mantle
```

The root plane must match the lower y face of the explicit cube and intersect
the body. This face alone is exempt from the shell clearance rule. Both the
OpenFOAM mesh and the SU2 mesh have a separate `root` boundary for assigning
symmetry or wall conditions. Specify the boundary condition in the solver.

`--root-tol` is the maximum correction in units of `h_surf` (default 0.5).
It applies only to the rim of the lower y face. A misplaced plane or an
open shell edge away from the rim causes an error. The optional upper corner
`--box-max X,Y,Z` must leave the shell intact and follow existing cell faces.
The crop removes whole cells and assigns newly exposed faces to `farfield`.
Both features require at least one layer.

Check `half_domain` in `mantle_summary.json` or the identical statistics in
`root-hold.json` for the displacement, cropped cells and final validity
checks. The report includes final cell counts. Scaled Jacobians refer to
the construction stages before the final hold and crop.
