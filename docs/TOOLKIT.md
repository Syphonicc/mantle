# Working with the places mantle flags

mantle aims for a mesh that runs on every input, not a perfect one. Where the boundary layers cannot be built cleanly, the layer fallback changes the cells so the solver can run, and the report says where, what was done and whether it is likely to matter. This page lists what you can do about those places, on the mesh side and on the solver side.

## 1. Read the report

`mantle_report.md` in the case directory:

- **Summary.** One line counts the places the fallback changed and the wall area that lost its resolved layers. An `ERROR` line counts places that are still invalid. A "folded wall faces" line says how many wall faces were folded against their layer columns, how many the layer build unfolded, and how many are left.
- **What mantle changed.** One entry per place (nearby places of one kind are grouped), with:
  - **what mantle did**, mildest first:
    - *straightened*: the layer columns became straight spokes; layer count and first height are kept;
    - *stack merged*: some layers of one column became one cell;
    - *region merged*: the whole layer stack of a few columns became one polyhedral cell, so there are no layers there;
    - *no layers (user)*: evenly spaced layers on request with `--no-layers-at`;
    - *unresolved*: still invalid;
  - **nearby geometry and why** (sharp edge, concave crease, thin trailing edge, close edges…);
  - **does it matter**: the effective first-cell height (y+ is about that many times the target), the wall area, and its share of the whole wall;
  - **fix**: the change that addresses the cause.
- **Issues.** Cells that still fail a checkMesh test, in clusters with location, cause and suggestion.

The same data is in `mantle_summary.json` (`pipeline.fallback`, `pipeline.fallback_sites`).

## 2. Look at the cells

Two OpenFOAM cellSets are written to `constant/polyMesh/sets/`:

| cellSet | contents |
|---|---|
| `mantleTreatedCells` | every cell the fallback changed |
| `mantleBadCells` | every cell that still fails a check |

```bash
foamToVTK -cellSet mantleTreatedCells
```

Then load `VTK/*/mantleTreatedCells.vtk` in ParaView next to the surface.

## 3. Mesh-side options

| situation in the report | option |
|---|---|
| A place is flow-critical and the merged cells there are not acceptable | Fix the cause the report names, then re-mesh. For a sharp edge: round it in CAD (radius ≥ the layer thickness `delta`). For two close edges, such as a blunt trailing edge: make the gap at least two surface cells wide (`--h-surf` ≤ half the gap) or widen it in CAD. |
| A spot will never be resolved well (junction corner, base edge) and you prefer clean cells to thin layers there | `--no-layers-at X,Y,Z,R` (repeatable): the layer columns within R of the point get evenly spaced cells instead of the graded first height, blended into the neighbours over two rings. The cells stay hexes and the wall patch is unchanged. |
| Layers collide in a narrow gap or thin region | a smaller `--delta` |
| A concave crease pinches the layers | a larger `--fillet` (in units of `delta`) |
| You want to try an unfinished method on your geometry | `--exp NAME`. Run `mantle --list-exp` for the list; status and evidence are in `docs/EXPERIMENTAL.md`. |

## 4. Solver-side options

A handful of distorted cells usually stalls convergence through local spikes rather than through the whole solution. The usual remedies are to keep the spikes local and to use robust discretisation.

### OpenFOAM

- **Local limits on the flagged cells.** mantle writes `constant/fvOptions.mantle`, an inactive example with `limitVelocity` and `limitTurbulenceViscosity` restricted to `mantleTreatedCells` and `mantleBadCells`. Copy the entries into `constant/fvOptions` and set `max` to 2–3× the largest expected velocity.
- **Robust schemes** for meshes with some severe non-orthogonality:

  ```
  gradSchemes      { default cellLimited Gauss linear 1; }
  laplacianSchemes { default Gauss linear limited corrected 0.5; }
  snGradSchemes    { default limited corrected 0.5; }
  ```

  In `fvSolution`, set `nNonOrthogonalCorrectors 2;` and use under-relaxation (for example U 0.5, p 0.3) for the first iterations.

### SU2

- `MUSCL_FLOW= YES` with `SLOPE_LIMITER_FLOW= VENKATAKRISHNAN`.
- `NUM_METHOD_GRAD= WEIGHTED_LEAST_SQUARES`, which is less sensitive to skewed cells than Green-Gauss.
- Start with a low CFL and let `CFL_ADAPT= YES` raise it.
- SU2 has no per-cell limiting. If one place keeps diverging, remove the layers there with `--no-layers-at`.

## 5. When it does not matter

A place with fewer layers changes the integrated forces by at most its share of the wall times its local contribution. The report gives the share. At corners, junction fillets, bases and tips (not leading edges, suction peaks or separation lines), a few hundredths of a percent of the wall without resolved layers rarely changes lift or drag measurably. If you need to know for your case, run once with the place resolved differently, for example with `--no-layers-at` versus a finer `--h-surf`, and compare.
