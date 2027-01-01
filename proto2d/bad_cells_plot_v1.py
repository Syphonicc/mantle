#!/usr/bin/env python3
"""Plot a cellSet's cell centres (default mantleBadCells) in a box around a point, over the STL triangles cut by the same box: three
orthogonal projections, colour = distance to the wall / delta. Writes a PNG.
usage: bad_cells_plot_v1.py CASE STL x,y,z --r 0.05 --out pic.png [--set mantleBadCells]"""
import argparse, json, os, re, struct, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
ap = argparse.ArgumentParser(); ap.add_argument('case'); ap.add_argument('stl'); ap.add_argument('p'); ap.add_argument('--r', type=float, default=0.05)
ap.add_argument('--out', required=True); ap.add_argument('--set', default='mantleBadCells'); a = ap.parse_args()
q = np.array(list(map(float, a.p.split(',')))); pm = os.path.join(a.case, 'constant', 'polyMesh')
delta = json.load(open(os.path.join(a.case, 'mantle_summary.json')))['delta']
def body(p):
    t = open(p).read(); t = re.sub(r'/\*.*?\*/', '', t, flags=re.S); t = re.sub(r'FoamFile\s*\{.*?\}', '', t, flags=re.S)
    return t[t.index('(') + 1:t.rindex(')')]
pts = np.array(re.findall(r'\(([^()]+)\)', body(os.path.join(pm, 'points'))), dtype=object)
pts = np.array([list(map(float, s.split())) for s in pts])
fb = body(os.path.join(pm, 'faces')); faces = [list(map(int, m.split())) for m in re.findall(r'\d+\(([^()]*)\)', fb)]
own = np.array(body(os.path.join(pm, 'owner')).split(), dtype=np.int64); nb = np.array(body(os.path.join(pm, 'neighbour')).split(), dtype=np.int64)
ids = set(np.array(body(os.path.join(pm, 'sets', a.set)).split(), dtype=np.int64).tolist())
fc = np.array([pts[f].mean(0) for f in faces]); acc = {}
for i, c in enumerate(own):
    if c in ids: acc.setdefault(c, []).append(fc[i])
for i, c in enumerate(nb):
    if c in ids: acc.setdefault(c, []).append(fc[i])
cc = np.array([np.mean(v, 0) for v in acc.values()]); cc = cc[np.all(np.abs(cc - q) < a.r, 1)]
raw = open(a.stl, 'rb').read(); n = struct.unpack('<I', raw[80:84])[0]
tri = np.frombuffer(raw[84:84 + 50 * n], dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]))['v'].astype(float)
tri = tri[np.all(np.abs(tri.mean(1) - q) < a.r, 1)]
kd = cKDTree(np.concatenate([tri.reshape(-1, 3), tri.mean(1)])); d, _ = kd.query(cc) if len(cc) else (np.zeros(0), None)
fig, ax = plt.subplots(1, 3, figsize=(18, 6))
for k, (i, j) in enumerate([(0, 1), (0, 2), (1, 2)]):
    for t in tri: ax[k].plot(*np.append(t, t[:1], 0)[:, [i, j]].T, color='0.75', lw=0.4)
    s = ax[k].scatter(cc[:, i], cc[:, j], c=d / delta, s=6, cmap='viridis', vmin=0, vmax=1)
    ax[k].set_xlabel('xyz'[i]); ax[k].set_ylabel('xyz'[j]); ax[k].set_aspect('equal'); ax[k].set_xlim(q[i] - a.r, q[i] + a.r); ax[k].set_ylim(q[j] - a.r, q[j] + a.r)
fig.colorbar(s, ax=ax, shrink=0.7, label='wall distance / delta'); fig.suptitle(f'{a.set}: {len(cc)} cells within {a.r} of {a.p}')
fig.savefig(a.out, dpi=90); print(len(cc), 'cells ->', a.out)
