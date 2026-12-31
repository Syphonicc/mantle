# proto2d: shell-first hybrid mesher, 2D prototype

```bash
source /usr/lib/openfoam/openfoam2512/etc/bashrc
python3 sfhm2d_v1.py --geom airfoil --out runs/sfhm_airfoil --plot            # geometries: airfoil square twoelement dirty
python3 sfhm2d_v1.py --geom twoelement --out runs/sfhm_twoelement --variable  # variable-thickness shell (gap clipping)
python3 snappy_compare_v1.py --geom airfoil --out runs/snappy_airfoil         # snappyHexMesh baseline, same spec
python3 foam2d_v1.py metrics runs/sfhm_airfoil 0.00101                        # first-cell height stats vs target
python3 foam2d_v1.py plot runs/snappy_airfoil 1.0 0.0 0.06 out.png            # window plot of any 2D polyMesh
python3 flow_case_v1.py runs/sfhm_airfoil 4.0 1e6 && (cd runs/sfhm_airfoil && simpleFoam)
```
v2 (eikonal shell + safety net), v3 (y+-aware layers), v4 (ingest defeaturing, current); runs in `runs/v2..v4/`, each version reproduces the previous via `--shell warped` / `--layers fixedN` / `--no-clean`:
```bash
python3 sfhm2d_v4.py --geom dirty --out runs/v4/sfhm_dirty --plot   # repairs are printed and stored in sfhm_info.json
```
Outputs: `runs/<case>/constant/polyMesh`, `sfhm_info.json`, `mesh_*.png`, `log.checkMesh`.


v8 adds optional rectangular domains. The extents must both be whole multiples
of the square root size `--domain`, and each side must clear every body by at
least `delta + 2 * domain / 2**lmax`. This leaves room for the boundary layer
and two cells at the finest quadtree level.

```bash
python3 sfhm2d_v8.py --geom airfoil --bounds -4 8 -4 4 --domain 4 --lmin 3 --lmax 9 --out runs/v8/rect
python3 test_sfhm2d_v8_domain.py
```


v8 also supports file-based bodies and OpenFOAM patch names:
```bash
python3 sfhm2d_v8.py --geom main=main.dat,flap=flap.dat --bounds -8 12 -6 6 --domain 4 --lmin 4 --lmax 10 \
    --body-patches --farfield-patch inout --sides symmetry --out runs/v8/two_element
python3 test_sfhm2d_v8.py
```
Use a Selig-style title line followed by one loop of finite x y coordinates.
Each body needs at least three distinct points. Repeating the first point at
the end is optional. Convert Lednicer files to a single loop first.

With `--body-patches` each body gets its own wall. A merged `--farfield-patch`
combines inflow and outflow, so use a mixed condition such as `freestream` or
`inletOutlet`. The default `--sides empty` keeps the case 2D. Selecting
`--sides symmetry` creates a one-cell-thick 3D case.

The SU2 writer retains its original wall/farfield markers and rejects
`--body-patches` and `--farfield-patch`.
