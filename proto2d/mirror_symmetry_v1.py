#!/usr/bin/env python3
"""Mirror-symmetry of an OpenFOAM mesh about y = 0: for every point, distance to the nearest point of the y-mirrored cloud, binned by distance
to the wall (in units of delta). Prints a summary only. usage: mirror_symmetry_v1.py CASE"""
import json, os, re, sys
import numpy as np
from scipy.spatial import cKDTree
case = sys.argv[1]; pm = os.path.join(case, 'constant', 'polyMesh')
s = json.load(open(os.path.join(case, 'mantle_summary.json'))); delta = s['delta']; h = s['h_surf']
t = open(os.path.join(pm, 'points')).read(); t = re.sub(r'FoamFile\s*\{.*?\}', '', t, flags=re.S)
P = np.array(re.findall(r'\(([-\d.eE+]+) ([-\d.eE+]+) ([-\d.eE+]+)\)', t), dtype=float)
M = P * [1, -1, 1]; d, _ = cKDTree(M).query(P)
lo, hi = np.array(s['bbox'][0]), np.array(s['bbox'][1])
# distance to the wall bbox as a cheap proxy for wall distance
out = np.maximum(np.maximum(lo - P, P - hi), 0); dw = np.linalg.norm(out, axis=1) / delta
for name, m in [('inside bbox (layers near wall)', dw == 0), ('0-1 delta', (dw > 0) & (dw < 1)), ('1-3 delta', (dw >= 1) & (dw < 3)), ('3-20 delta', (dw >= 3) & (dw < 20)), ('far core', dw >= 20)]:
    if m.sum() == 0: continue
    dd = d[m] / h
    print(f'{name:32s} n={m.sum():7d}  mismatch/h_surf: median {np.median(dd):.1e}  p99 {np.percentile(dd, 99):.1e}  frac>1e-3 {np.mean(dd > 1e-3):.3f}')
# where the mismatched points of the 1-3 delta band and of the near-wall points are (y bins over the span, x bins over the chord)
for name, m in [('near-wall', dw == 0), ('1-3 delta', (dw >= 1) & (dw < 3))]:
    q = P[m & (d / h > 1e-3)]
    if len(q) == 0: continue
    yb = np.histogram(q[:, 1], bins=np.linspace(lo[1] - 3 * delta, hi[1] + 3 * delta, 9))[0]
    xb = np.histogram(q[:, 0], bins=np.linspace(lo[0] - 3 * delta, hi[0] + 3 * delta, 6))[0]
    print(f'{name}: mismatched by y (8 bins -y..+y) {yb.tolist()}  by x (5 bins LE..TE) {xb.tolist()}')
