# Edge-aligned shell at sharp convex edges (design v1, 30 Nov 2026)

## Problem

The boundary-layer fan at a sharp convex edge (wing trailing edges, box edges) is defined by the shell: every shell vertex whose nearest wall
point lies on the edge becomes a spoke, running straight from an edge node to that vertex. The shell quads are projections of the octree core
boundary, so near an edge that is oblique to the octree axes they are not aligned with it:

* the spokes of one edge node cover a 2D patch of shell quads, many with three or four corners on that node, instead of one row across the
  edge (M6: 678 quads with two or more fan edges at a shared corner);
* the spokes of a node reach shell vertices at different positions along the edge (twisted fan faces) and at uneven angles (sectors of
  10 to 60 deg, polygonal layer surfaces).

Measured on the ONERA M6 at default sizing: 1227 faces within delta of the sharp edges have non-orthogonality above 70 deg, 80 % of them
inside the fans. Five fixes that keep the octree-derived shell topology (fan alignment along the edge, equal angles, both, shell-edge
splitting, bent spokes, wall-defined sub-spokes with templates or hanging nodes) all made this worse: the distortion is in the shell's
topology, not in the vertex positions or the spokes.

## Prior art

* Advancing-layer meshers (Pointwise T-Rex; Aubry & Loehner 2008, *Generation of viscous grids at ridges and corners*, IJNME 77; Garimella &
  Shephard 2000) define the fan from the wall: one marching direction per small sector angle, normals blended layer by layer, and the
  mismatch with the outer mesh is absorbed by isotropic tetrahedra or blend prisms.
* Octree meshers (snappyHexMesh, cfMesh) snap octree surface vertices onto feature edges so that a chain of surface edges follows the edge.
  They resolve the edge line, not the fan.

mantle has no tetrahedral filler, but its core is a face-based polyhedral mesh: any conforming polyhedral interface is acceptable
(OpenFOAM directly, SU2 through the existing polyhedron decomposition).

## Design: remesh the fan band of the shell, imprint it on the pillow

For each convex sharp feature curve:

1. **Band.** The shell quads with a corner whose nearest wall point lies on the curve (the spokes), plus one ring of quads around them. The
   band's outer boundary lies on the flat (offset-face) part of the shell.
2. **Chart.** The shell around a straight edge piece is a cylinder of radius d (the shell distance) joined tangentially to two planes, a
   developable surface. The chart `(u, v)`: `u` = arc length of the foot along the edge, `v` = signed distance on the shell from the tangency
   line of face a (`v = d phi` inside the cone, distance along the offset plane outside). It is an isometry of the band; curved edges use it
   piecewise along the polyline.
3. **New band mesh.** A structured grid in the chart: stations `u_i` along the edge (spacing about the local shell size, ends at the curve's
   corners), and inside the cone `v_j = d Theta j / m` with `m = ceil(Theta / max_sector)`, continued onto the faces with the local shell
   size. The grid is clipped by the band boundary polygon; the boundary edges are split where grid lines cross them.
4. **Pillow imprint.** The core and the pillow bottoms stay. In the chart, the old band quads (pillow tops) and the new band faces are
   overlaid (convex polygon clipping); each overlay piece becomes one face between a pillow cell and the new top layer cell above it. Pillow
   cells in the band become polyhedra with a multi-face top.
5. **Outside the band.** Shell quads outside the band that touch a split boundary edge get the new boundary points as hanging nodes (shell
   face and pillow side face become polygons). These lie on the flat part of the shell, so the faces stay planar.
6. **Layers.** Columns of the new band vertices: inside the cone straight spokes from the edge node at station `u_i` in direction `phi_j`
   (exact, regular fans: one row per node by construction); on the faces the existing traces. Clipped boundary faces are polygons; the
   layer cells above them are prisms over polygons (polyhedra), and the layer cells outside the band along split edges get the hanging
   columns on their side faces.

Fans are regular by construction (planar sectors of equal angle, one row of quads per edge node) and the non-alignment of the octree is
moved to the pillow tops in the band, where cells are thick (height of the pillow) instead of in the first layers.

## Stages

* **E1** Chart of a band and planar overlay of two polygon meshes (convex clipping with a grid index), with exact area balance tests.
* **E2** Band extraction, chart mapping, structured grid, clipping by the band boundary; synthetic wedge and box-edge tests.
* **E3** Apply to `HexCore`: new shell vertices / faces (ShellQuads gains polygon faces, `mesh_face` / `mesh_pid` updated), pillow imprint,
  hanging nodes outside; checks: closed cells, conforming faces, no inverted pillow cell.
* **E4** Layers on the band: explicit station nodes for the cone columns, polygon shell faces in the layer step.
* **E5** Validation: M6 default and y+1, wing2, box: edge-region non-orthogonality and skewness, inverted cells, wall coverage,
  trailing-edge render; SU2 load.

Success bar: M6 default edge-region faces with non-orthogonality above 70 deg at least halved (1227 -> < 600), no new inverted cells, and a
trailing-edge cut where the fan's layer surfaces are arcs.

## Risks

* Polygon shell faces reach the layer step (today quads only): E4 is the largest change to `layers.rs`.
* Edge ends (wing-tip / trailing-edge corners): the band of two curves meeting at a corner overlaps; E2 starts with curves whose ends are
  left untouched (bands stop one station short of a corner) and treats corners later.
* Overlay robustness in the chart (near-coincident edges): snap tolerances relative to the shell size, area-balance checks per old quad.

## Status

* **E1** done: `rcore/src/overlay.rs` (planar overlay, convex clipping, ear clipping, area balance).
* **E2** done (1 Dec 2026): `rcore/src/edgeband.rs`. `bands(shell, tris, feature_angle, delta, GridOptions)` returns per convex curve the band
  (quads, spokes, chart coordinates, boundary loop), the structured grid (stations, `m` sectors, rows over each face) and the band faces
  clipped by the boundary, plus the boundary-edge splits. Face normals are taken outward from the geometry (not the STL orientation).
  Diagnostics without changing the mesh: `MANTLE_E2_REPORT=1 mantle ...` prints one `edgeband` JSON line after the hex core.
  Tests: ideal-shell isometry and inverse (16 and 90 deg wedges), wedge band (164 deg turn), the twelve box edges.
  Measured: box 12 bands, wing2 1 band (1107 spokes), M6 3 bands (trailing edge 1581 spokes / 196 stations, two tip ridges); all discs, no
  folded band quad in the chart, area balance <= 6e-11, 0.06-0.18 s.
* **E3** done (1 Dec 2026): `rcore/src/edgeshell.rs`, `MANTLE_E3=1 mantle ... --layers 0` (core and pillow only until E4). Changes from the
  plan above:
  * the band keeps its boundary loop exactly: grid nodes closer than 0.35 h to it are dropped and grid edges leaving the kept set are
    snapped to the nearer end of the boundary edge they cross. No splits, no hanging nodes and no change outside the band. Faces below
    0.25 h^2 are merged;
  * old band vertices that leave the shell are free: merged with a new vertex within 0.25 h or moved onto a new edge within 0.1 h (moves kept
    only while the vertex stays in the kernel of its star), which removes most sliver pieces;
  * `Frame` tangents are smoothed over 2 d of arc length and the chart projects along them: the plain polyline projection folded at the M6
    root kink (17 inverted face pyramids);
  * shell: `ShellQuads::polys` (band faces), `poly_faces` (their pieces), `hang` (crossing / old points on their edges); old interior band
    vertices leave the shell and stay as pillow points.
  Measured (core only): box 4 of 12 bands (the rest share quads at corners), wing2 1, M6 3 (trailing edge plus both tip ridges). All cells
  closed, 0 inverted, area balance <= 8e-8 h^2. checkMesh fails only on skewness of shell boundary pieces (box 113, wing2 84, M6 125 faces,
  max 8.4): a small piece near the side of a large pillow top. In E4 these become internal faces, so skewness has to be measured again.
  Tests: wedge (3 bands; 27 trailing-edge stations with exactly equal fan sectors) and box. Each checks closed cells, a manifold shell, and
  every polygon tiled by its pieces.
* **E4** done (1 Dec 2026), `MANTLE_E3=1 mantle ...` with layers:
  * `layers.rs`: prisms over the band polygons (`prism_faces`). The top layer cell is closed by the polygon's pieces, and its side faces carry
    the `hang` points. Cells are checked with OpenFOAM's face-pyramid test (`foam_score_faces`) and feed the wall-node repair, which never
    merges two stations. Smoothing, untangling and `relax_first_height` leave band columns alone; `layerfix::untangle` and `fanrefine`
    are skipped when the shell has polygons;
  * explicit station wall nodes: `ShellQuads::foot` (E3) for every cone vertex, an exact edge point per station. Band-boundary vertices inside
    the cone (band ends) take the nearest used station; their own edge point gave zero-area or folded wall faces;
  * E2 clearance: spokes closer than 2 d to another convex curve or to an end of their own curve stay out of the band (corners, the thin
    wing tip near the trailing edge, fading edge ends). The box now gets all 12 bands;
  * measured (default sizing, `proto2d/edge_region_quality_v2.py`, edge-region faces above 70 deg; checkMesh total in brackets):

    | Case | Base | E4 | checkMesh |
    |---|---|---|---|
    | M6 | 1654 (1763) | 171 (274) | 2 skew faces as base, 0 invalid |
    | wing2 | 177 (210) | 346 (379) | Mesh OK |
    | box | 60 (60) | 74 (74) | Mesh OK |

    Run time unchanged.
  * wing2 regression: 184 pillow-top pieces along the whole trailing edge, at the cone bisector. The pillow cells there are 3 mm thick, while
    their centres are 27-34 mm sideways from the band layer cells above them, giving 72-76 deg. The plan's assumption that the pillow cells are
    thick is false: they are about 3 mm on M6 too, where the smaller shell faces keep this to 10 pieces.
* **E4b** pillow rebuild (2 Dec 2026, default with `MANTLE_E3=1`; `MANTLE_E3_PIECES=1` keeps the E4 imprint): the band's pillow cells are
  rebuilt under the new faces. Pieces of one new face whose old pillow bottoms are coplanar (15 deg) form one pillow cell; its bottom pieces are
  mapped through the old pillow cells onto the core boundary (split points inserted into the core faces). Every cell is checked (OpenFOAM
  face pyramids, aspect ratio < 100); a failing group splits into single pieces, and a failing piece sends its old pillow cell back to the
  piece imprint. Side faces: one per run of segments shared with the same neighbour (per-segment faces were highly skewed).

  | Case | Base | E4 | E4b | checkMesh E4b |
  |---|---|---|---|---|
  | M6 | 1654 | 171 | 169 | 7 skew faces (base 2), 0 invalid |
  | wing2 | 177 | 346 | 162 | Mesh OK |
  | box | 60 | 74 | 74 | Mesh OK |

  Edge-region mean non-orthogonality: M6 16.6 (base) -> 6.2, wing2 6.5 (E4) -> 4.8, box 4.3 (E4) -> 3.5. All pillow-top pieces above 70 deg
  are gone (wing2 184 -> 0).
* **E5** validation (2 Dec 2026, in progress):
  * trailing-edge cut (`proto2d/te_cut_v1.py`, `runs/tip/te_cut_m6_def.png`, M6 default, y = 0.6): with bands the fan's layer surfaces are
    concentric arcs around the edge (success bar met); the base fan is twisted;
  * M6 y+1 (29 layers, dy0 5.83e-6): checkMesh severely non-orthogonal faces 20571 (base) -> 2261, negative cells 0 (base 0), wrong face
    pyramids 28 -> 88, all at the band ends (root kink y = +-0.10, tip TE y = -1.18). Cause: end columns snap to the nearest used station, up
    to 1 h along the edge, so their columns lean; at y+1 heights the neighbouring quad layer cells invert. `relax_first_height` now also
    lifts band columns shared with quads (negative cells 20 -> 0, pyramids 160 -> 88);
  * y+ continuity (`wall_layer_stats_v2.py`): on target 99.98 %, wall area with a >= 2x jump 0.034 % (base 0.07 %);
  * SU2 reads the mesh (polyhedra decomposed): distorted pyramids 69 (fixed base 165).
  * SU2 RANS (SA, settings of `runs/rans/mantle_y1_fix`) on the M6 y+1 band mesh diverges (nu_tilde from iteration ~60, abort at 297); the
    reference converges. `rans_blowup_locate_v1.py` on `runs/rans/mantle_y1_band_onset`: onset at the -y tip band end (eta 0.94-1.0, TE),
    3e-5 from the wrong-oriented faces there;
  * wing2 y+1 (27 layers, dy0 1.836e-5): negative cells 7 (base, rounded tip) -> 47, wrong pyramids 53 -> 276; severe non-ortho 3439 -> 3030.
  Bands stay opt-in until the band ends are fixed; at default sizing they are clean.
* **Band ends** (6 Dec 2026, open). Causes found:
  * the band stations (about 0.7 h apart along the edge) and the plain shell's edge nodes (its shell edges are up to about 1.4 h long along the
    edge) are two discretisations that meet at the band end. Whatever wall node the end columns get, the plain layer cells next to the band
    end lean or fold at y+1. The band cells themselves are valid in every run;
  * one band face can wrap around the edge at a band end (`split_fans` now splits faces spanning more than 1.5 sectors; 1-10 per mesh).
  Done: `edge_nodes` takes the stations as fixed nodes, station columns are pinned, band polygon edges join the consecutive-node rule and the
  band-end columns get no station foot (they are assigned like plain columns). Results (wrong face pyramids / negative cells, checkMesh):

  | Case | Base | E5 | Now |
  |---|---|---|---|
  | M6 y+1 medium | 28 / 0 | 88 / 0 | 45 / 0 |
  | M6 default, severely non-orth. faces | 1763 | 276 | 221 |
  | box default, severely non-orth. faces | 60 | 74 | 271 (worse) |

  Tried and dropped: end clearance 4 d (medium y+1 good, other sizings and box worse: M6 h 0.0125 y+1 86 negative cells vs 4 base); end
  columns at their own edge point or the nearest station; filling node gaps next to the stations. The sizing sweep (M6 h 0.0125 / 0.025,
  wing2 h 0.024 / 0.045, y+1) shows the band ends still worse than the base at every non-medium sizing.
* **Graded band ends** (6 Dec 2026, E2, default; `MANTLE_E2_UNIFORM=1` for uniform stations): the station spacing starts at the plain
  shell's arc spacing at each band end (90th percentile of the arc extent of the band's old shell edges) and shrinks by 0.8 per station to h.
  Literature had nothing specific on ending a fan at a ridge end (commercial tools stop or taper layers in a buffer zone).
  Wrong face pyramids / negative cells (checkMesh; `proto2d/band_check_v1.sh`):

  | Case | Base | Uniform stations | Graded |
  |---|---|---|---|
  | M6 y+1 medium | 28 / 0 | 45 / 0 | **0 / 0** (severe non-orth. 20571 -> 883) |
  | M6 y+1 h 0.0125 | 57 / 4 | 691 / 86 | 287 / 56 |
  | M6 y+1 h 0.025 | 14 / 0 | 269 / 0 | 212 / 0 |
  | wing2 y+1 medium | 53 / 7 | 260 / 45 | 124 / 15 |
  | wing2 y+1 h 0.024 / 0.045 | 2 / 0, 6 / 0 | 58 / 0, 18 / 2 | 31 / 0, 20 / 0 |
  | M6 / wing2 default, severe non-orth. | 1763 / 210 | 221 / 207 | 284 / 211 |
  | box default, severe non-orth. | 60 | 271 | 276 |

  The band cells are valid in every run; the failures are plain layer cells at band ends that land next to the special corner handling of
  the plain mesh (wing-tip corners, the root kink of the full-span M6, wing2's rounded tip).
* **Corner zones** (6 Dec 2026, tried). Measured positions on M6: the trailing edge is one curve from tip to tip (the root kink is inside the
  band), and the band ends about 1 d from the tip corners at every sizing. Ending the band 4 d from the corners, with graded ends: M6 y+1
  h 0.0125 287 / 56 -> 159 / 13 (base 57 / 4), medium 0 / 0 -> 51 / 0, wing2 124 / 15 -> 91 / 15. Better in some cases, worse in others, never
  better than the base on the fine M6. The coarse M6 fails mostly elsewhere: along the band's side boundary on the upper surface at the root
  kink, where frozen band columns meet smoothed plain columns. Freezing only the fan columns gave 212 -> 309 wrong pyramids there, so it was
  reverted.
* Conclusion so far: bands give a large non-orthogonality gain (M6 y+1 medium 20571 -> 883 severe faces, fully valid), but at y+1 they have
  several separate failure modes (band ends near corners, side boundary at kinks), each sensitive to the sizing. Bands stay opt-in. A next
  attempt should treat the band boundary as a whole (ends and sides): layer columns on the band boundary smoothed together with both sides,
  and the band trimmed at kinks of the curve as well as at corners.
* Still open: E3 builds its own `ShellField` (about 7 s on M6); band-boundary pieces down to 1e-8 h^2.
