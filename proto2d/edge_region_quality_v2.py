#!/usr/bin/env python3
"""v2 of edge_region_quality_v1.py: OpenFOAM's face centres (triangle fan about the point average, area weighted) and cell centres (pyramid
decomposition about the mean of the face centres) instead of plain averages. v1's mean of face centres is biased for polyhedra with many small
faces (the pillow cells of the edge-aligned band, MANTLE_E3), which made their non-orthogonality look much worse than checkMesh reports.

Mesh quality near the sharp convex edges of the body (trailing edges, tips): the region a reviewer looks at first.

Sharp edges = STL edges with dihedral turn above --angle (default 60 deg). Region = internal faces whose centre lies within --radius of a sharp
edge (default: the layer thickness given by --delta). For those faces, OpenFOAM definitions: non-orthogonality (angle between the face normal
and the owner->neighbour centre vector) and skewness (distance of the face-centre from the centre-line intersection over the centre distance).
Prints one JSON line of summary numbers.
usage: edge_region_quality_v1.py CASE STL --delta D [--radius R] [--angle A] [--tag T]
"""
import argparse, json, os, re, struct
import numpy as np
from scipy.spatial import cKDTree
import importlib.util

here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('wls', os.path.join(here, 'wall_layer_stats_v1.py'))
wls = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wls)


def stl_tris(path):
    data = open(path, 'rb').read()
    if data[:5] == b'solid' and b'facet' in data[:400]:
        v = np.array(re.findall(rb'vertex\s+(\S+)\s+(\S+)\s+(\S+)', data), dtype=float)
    else:
        n = struct.unpack('<I', data[80:84])[0]
        rec = np.frombuffer(data[84:84 + 50 * n], dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]))
        v = rec['v'].reshape(-1, 3).astype(float)
    return v.reshape(-1, 3, 3)


def sharp_edge_samples(tris, angle, step):
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-300
    edges = {}
    for i, t in enumerate(tris):
        for k in range(3):
            a, b = tuple(np.round(t[k], 12)), tuple(np.round(t[(k + 1) % 3], 12))
            edges.setdefault((min(a, b), max(a, b)), []).append(i)
    cosl = np.cos(np.radians(angle))
    pts = []
    for (a, b), ts in edges.items():
        if len(ts) == 2 and np.dot(nrm[ts[0]], nrm[ts[1]]) < cosl:
            a, b = np.array(a), np.array(b)
            m = max(2, int(np.linalg.norm(b - a) / step) + 1)
            pts.extend(a + (b - a) * f for f in np.linspace(0, 1, m))
    return np.array(pts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('case')
    ap.add_argument('stl')
    ap.add_argument('--delta', type=float, required=True)
    ap.add_argument('--radius', type=float, default=0.0)
    ap.add_argument('--angle', type=float, default=60.0)
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    R = a.radius if a.radius > 0 else a.delta
    edge = sharp_edge_samples(stl_tris(a.stl), a.angle, R / 10)
    pm = os.path.join(a.case, 'constant', 'polyMesh')
    pts = wls.read_points(os.path.join(pm, 'points'))
    faces = wls.read_faces(os.path.join(pm, 'faces'))
    own = wls.read_labels(os.path.join(pm, 'owner'))
    nei = wls.read_labels(os.path.join(pm, 'neighbour'))
    nint = len(nei)
    ncell = int(max(own.max(), nei.max())) + 1
    nf = len(faces)
    fc = np.zeros((nf, 3)); sf = np.zeros((nf, 3))
    for i, f in enumerate(faces):
        p = pts[f]
        c0 = p.mean(axis=0)
        q = np.roll(p, -1, axis=0)
        tn = 0.5 * np.cross(q - p, c0 - p)
        tc = (p + q + c0) / 3.0
        sn = tn.sum(axis=0)
        w = np.abs(tn @ sn) / (np.linalg.norm(sn) + 1e-300)
        fc[i] = (w[:, None] * tc).sum(axis=0) / w.sum() if w.sum() > 1e-300 else c0
        sf[i] = sn
    csum = np.zeros((ncell, 3)); ccnt = np.zeros(ncell)
    np.add.at(csum, own, fc); np.add.at(ccnt, own, 1)
    np.add.at(csum, nei, fc[:nint]); np.add.at(ccnt, nei, 1)
    est = csum / ccnt[:, None]
    # pyramid decomposition: volume-weighted pyramid centroids (owner sees sf, neighbour -sf)
    vsum = np.zeros(ncell); vc = np.zeros((ncell, 3))
    pv = np.abs(np.einsum('ij,ij->i', sf, fc - est[own]))
    np.add.at(vsum, own, pv); np.add.at(vc, own, pv[:, None] * (0.75 * fc + 0.25 * est[own]))
    pvn = np.abs(np.einsum('ij,ij->i', sf[:nint], fc[:nint] - est[nei]))
    np.add.at(vsum, nei, pvn); np.add.at(vc, nei, pvn[:, None] * (0.75 * fc[:nint] + 0.25 * est[nei]))
    cc = np.where(vsum[:, None] > 1e-300, vc / np.maximum(vsum, 1e-300)[:, None], est)
    d, _ = cKDTree(edge).query(fc[:nint], distance_upper_bound=R)
    sel = np.where(np.isfinite(d))[0]
    if len(sel) == 0:
        print(json.dumps({'tag': a.tag, 'faces': 0}))
        return
    o, n = cc[own[sel]], cc[nei[sel]]
    dv = n - o
    S = sf[sel]
    cosang = np.einsum('ij,ij->i', S, dv) / (np.linalg.norm(S, axis=1) * np.linalg.norm(dv, axis=1) + 1e-300)
    nonortho = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    # skewness (OpenFOAM): face centre vs intersection of the owner-neighbour line with the face plane, over |dv|
    t = np.einsum('ij,ij->i', S, fc[sel] - o) / (np.einsum('ij,ij->i', S, dv) + 1e-300)
    xi = o + t[:, None] * dv
    skew = np.linalg.norm(fc[sel] - xi, axis=1) / (np.linalg.norm(dv, axis=1) + 1e-300)
    print(json.dumps({'tag': a.tag, 'faces': int(len(sel)), 'radius': R,
                      'nonortho_max': float(nonortho.max()), 'nonortho_p99': float(np.percentile(nonortho, 99)), 'nonortho_mean': float(nonortho.mean()),
                      'n_nonortho_gt70': int((nonortho > 70).sum()), 'skew_max': float(skew.max()), 'skew_p99': float(np.percentile(skew, 99)),
                      'n_skew_gt4': int((skew > 4).sum())}))


if __name__ == '__main__':
    main()
