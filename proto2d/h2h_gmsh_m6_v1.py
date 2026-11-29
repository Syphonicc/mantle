#!/usr/bin/env python3
"""Head-to-head: Gmsh 4.15 (C API through ctypes; the Python wheel is not installed here) on an STL with the same sizing as a mantle run.

Documented Gmsh route for STL input (tutorial t13 + extrudeBoundaryLayer): merge STL -> classifySurfaces (40 deg) -> createGeometry ->
extrudeBoundaryLayer of the body surfaces (N layers, first height dy0, growth r, recombined to prisms) -> far-field box (side F * body length)
-> tetrahedra between the layer top and the box (size h at the layer top, growing outwards) -> mesh.msh (v2.2, for gmshToFoam).
Prints one JSON line (status, seconds).
usage: h2h_gmsh_m6_v1.py STL OUTDIR --h H --dy0 D --layers N [--growth R] [--farfield F]
"""
import argparse, ctypes as C, json, os, time

LIB = os.path.expanduser('~/.local/lib/libgmsh.so.4.15')


class Gmsh:
    def __init__(self):
        self.l = C.CDLL(LIB)

    def call(self, name, *args, ret=None):
        f = getattr(self.l, name)
        if ret is not None:
            f.restype = ret
        ierr = C.c_int(0)
        r = f(*args, C.byref(ierr))
        if ierr.value != 0:
            raise RuntimeError(f'{name} ierr {ierr.value}')
        return r


def ints(v):
    return (C.c_int * len(v))(*v), C.c_size_t(len(v))


def dbls(v):
    return (C.c_double * len(v))(*v), C.c_size_t(len(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stl')
    ap.add_argument('out')
    ap.add_argument('--h', type=float, required=True)
    ap.add_argument('--dy0', type=float, required=True)
    ap.add_argument('--layers', type=int, required=True)
    ap.add_argument('--growth', type=float, default=1.2)
    ap.add_argument('--farfield', type=float, default=5.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    g = Gmsh()
    t0 = time.time()
    status = 'ok'
    D = C.c_double
    try:
        g.call('gmshInitialize', C.c_int(0), None, C.c_int(0), C.c_int(0))
        g.call('gmshOptionSetNumber', b'General.Terminal', D(1))
        g.call('gmshOptionSetNumber', b'General.NumThreads', D(8))
        g.call('gmshMerge', os.path.abspath(a.stl).encode())
        g.call('gmshModelMeshClassifySurfaces', D(40 * 3.141592653589793 / 180), C.c_int(1), C.c_int(1), D(3.141592653589793), C.c_int(0))
        g.call('gmshModelMeshCreateGeometry', None, C.c_size_t(0))
        g.call('gmshModelGeoSynchronize')
        pp, n = C.POINTER(C.c_int)(), C.c_size_t()
        g.call('gmshModelGetEntities', C.byref(pp), C.byref(n), C.c_int(2))
        body = [pp[i] for i in range(n.value)]
        bb = [D() for _ in range(6)]
        g.call('gmshModelGetBoundingBox', C.c_int(-1), C.c_int(-1), *[C.byref(x) for x in bb])
        lo, hi = [bb[0].value, bb[1].value, bb[2].value], [bb[3].value, bb[4].value, bb[5].value]
        L = max(hi[i] - lo[i] for i in range(3))
        hs, s = [], 0.0
        for k in range(a.layers):
            s += a.dy0 * a.growth ** k
            hs.append(s)
        g.call('gmshOptionSetNumber', b'Geometry.ExtrudeReturnLateralEntities', D(0))
        od, on = C.POINTER(C.c_int)(), C.c_size_t()
        dt, dtn = ints(body)
        ne, nen = ints([1] * a.layers)
        hh, hhn = dbls(hs)
        g.call('gmshModelGeoExtrudeBoundaryLayer', dt, dtn, C.byref(od), C.byref(on), ne, nen, hh, hhn, C.c_int(1), C.c_int(0), C.c_int(-1))
        ext = [(od[2 * i], od[2 * i + 1]) for i in range(on.value // 2)]
        g.call('gmshModelGeoSynchronize')
        top = [ext[i - 1][1] for i in range(1, len(ext)) if ext[i][0] == 3 and ext[i - 1][0] == 2]
        blv = [e[1] for e in ext if e[0] == 3]
        c = [(lo[i] + hi[i]) / 2 for i in range(3)]
        sz = a.farfield * L / 2
        bh = sz / 4
        P = []
        for zz in (-1, 1):
            for yy in (-1, 1):
                for xx in (-1, 1):
                    P.append(g.call('gmshModelGeoAddPoint', D(c[0] + xx * sz), D(c[1] + yy * sz), D(c[2] + zz * sz), D(bh), C.c_int(-1), ret=C.c_int))
        Ln = {}
        for (p, q) in [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]:
            Ln[(p, q)] = g.call('gmshModelGeoAddLine', C.c_int(P[p]), C.c_int(P[q]), C.c_int(-1), ret=C.c_int)
        def loop(es):
            v, vn = ints([sg * Ln[e] for sg, e in es])
            return g.call('gmshModelGeoAddCurveLoop', v, vn, C.c_int(-1), C.c_int(1), ret=C.c_int)
        quads = [[(1, (0, 1)), (1, (1, 3)), (-1, (2, 3)), (-1, (0, 2))], [(1, (4, 5)), (1, (5, 7)), (-1, (6, 7)), (-1, (4, 6))],
                 [(1, (0, 1)), (1, (1, 5)), (-1, (4, 5)), (-1, (0, 4))], [(1, (2, 3)), (1, (3, 7)), (-1, (6, 7)), (-1, (2, 6))],
                 [(1, (0, 2)), (1, (2, 6)), (-1, (4, 6)), (-1, (0, 4))], [(1, (1, 3)), (1, (3, 7)), (-1, (5, 7)), (-1, (1, 5))]]
        bs = []
        for q in quads:
            w, wn = ints([loop(q)])
            bs.append(g.call('gmshModelGeoAddPlaneSurface', w, wn, C.c_int(-1), ret=C.c_int))
        v1, v1n = ints(bs)
        outer = g.call('gmshModelGeoAddSurfaceLoop', v1, v1n, C.c_int(-1), ret=C.c_int)
        v2, v2n = ints(top)
        inner = g.call('gmshModelGeoAddSurfaceLoop', v2, v2n, C.c_int(-1), ret=C.c_int)
        v3, v3n = ints([outer, inner])
        vol = g.call('gmshModelGeoAddVolume', v3, v3n, C.c_int(-1), ret=C.c_int)
        g.call('gmshModelGeoSynchronize')
        for dim, tags, name in [(2, body, b'wall'), (2, bs, b'farfield'), (3, blv + [vol], b'fluid')]:
            t, tn = ints(tags)
            g.call('gmshModelAddPhysicalGroup', C.c_int(dim), t, tn, C.c_int(-1), name, ret=C.c_int)
        fd = g.call('gmshModelMeshFieldAdd', b'Distance', C.c_int(-1), ret=C.c_int)
        tl, tln = dbls([float(t) for t in top])
        g.call('gmshModelMeshFieldSetNumbers', C.c_int(fd), b'SurfacesList', tl, tln)
        ft = g.call('gmshModelMeshFieldAdd', b'Threshold', C.c_int(-1), ret=C.c_int)
        for k, v in [(b'InField', fd), (b'SizeMin', a.h), (b'SizeMax', bh), (b'DistMin', 0.0), (b'DistMax', sz)]:
            g.call('gmshModelMeshFieldSetNumber', C.c_int(ft), k, D(v))
        g.call('gmshModelMeshFieldSetAsBackgroundMesh', C.c_int(ft))
        for k, v in [(b'Mesh.MeshSizeExtendFromBoundary', 0), (b'Mesh.MeshSizeFromPoints', 0), (b'Mesh.MeshSizeFromCurvature', 0), (b'Mesh.Algorithm3D', 1)]:
            g.call('gmshOptionSetNumber', k, D(v))
        g.call('gmshModelMeshGenerate', C.c_int(3))
        g.call('gmshOptionSetNumber', b'Mesh.MshFileVersion', D(2.2))
        g.call('gmshWrite', os.path.abspath(os.path.join(a.out, 'mesh.msh')).encode())
    except Exception as e:
        status = f'failed: {e}'
    print(json.dumps({'mesher': 'gmsh', 'status': status, 'seconds': round(time.time() - t0, 1)}))


if __name__ == '__main__':
    main()
