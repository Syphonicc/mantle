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
