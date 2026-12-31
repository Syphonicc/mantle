#!/usr/bin/env python3
"""Where are the severely non-orthogonal faces (> 70 deg, OpenFOAM definition) of a mantle wing mesh?
Prints histograms of those faces by height above the wall (in layer thicknesses delta), by distance to the nearest sharp STL edge
(in delta), by face orientation (lateral = face normal roughly parallel to the wall, i.e. column side faces; cap = layer-parallel faces),
and by span station. Cell centres are approximated by the mean of their face centres (enough to locate faces, not to reproduce checkMesh).

usage: nonortho_where_v1.py CASE STL [--angle 60] [--thr 70] [--out file.jsonl --tag name]
"""
import argparse, collections, json, os, re, struct
import numpy as np
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument('case'); ap.add_argument('stl')
ap.add_argument('--angle', type=float, default=60.0); ap.add_argument('--thr', type=float, default=70.0)
ap.add_argument('--out'); ap.add_argument('--tag')
a = ap.parse_args()
pm = os.path.join(a.case, 'constant', 'polyMesh')
delta = float(json.load(open(os.path.join(a.case, 'mantle_summary.json')))['delta'])


def body(p):
    t = open(p).read(); t = re.sub(r'/\*.*?\*/', '', t, flags=re.S); t = re.sub(r'FoamFile\s*\{.*?\}', '', t, flags=re.S)
    return t[t.index('(') + 1:t.rindex(')')]


pts = np.array(re.findall(r'\(([^()]*)\)', body(os.path.join(pm, 'points'))), dtype=object)
pts = np.array([list(map(float, s.split())) for s in pts])
fl = re.findall(r'\d+\(([^()]*)\)', body(os.path.join(pm, 'faces')))
ow = np.array(body(os.path.join(pm, 'owner')).split(), dtype=np.int64)
ne = np.array(body(os.path.join(pm, 'neighbour')).split(), dtype=np.int64)
# the list bodies start with their length when the header count precedes '('; strip a leading count if present
nf = len(fl)
if len(ow) == nf + 1: ow = ow[1:]
if len(ow) != nf: ow = ow[-nf:]
nin = len(ne)
fc = np.zeros((nf, 3)); fa = np.zeros((nf, 3))
for i, s in enumerate(fl):
    v = pts[np.array(s.split(), dtype=np.int64)]
    c = v.mean(0); fc[i] = c
    fa[i] = 0.5 * np.cross(v - c, np.roll(v, -1, 0) - c).sum(0)
ncell = int(max(ow.max(), ne.max())) + 1
cc = np.zeros((ncell, 3)); cn = np.zeros(ncell)
np.add.at(cc, ow, fc); np.add.at(cn, ow, 1); np.add.at(cc, ne, fc[:nin]); np.add.at(cn, ne, 1)
cc /= cn[:, None]
d = cc[ne] - cc[ow[:nin]]
S = fa[:nin]
cosn = (d * S).sum(1) / (np.linalg.norm(d, axis=1) * np.linalg.norm(S, axis=1) + 1e-300)
ang = np.degrees(np.arccos(np.clip(cosn, -1, 1)))
bad = np.where(ang > a.thr)[0]

# STL: wall distance / wall normal by nearest triangle centroid (dense sampling), sharp edges
raw = open(a.stl, 'rb').read(); n = struct.unpack('<I', raw[80:84])[0]
tri = np.frombuffer(raw[84:84 + 50 * n], dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]))['v'].astype(float)
tn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); tn /= np.linalg.norm(tn, axis=1)[:, None] + 1e-300
bw = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [.5, .5, 0], [.5, 0, .5], [0, .5, .5], [1/3, 1/3, 1/3], [2/3, 1/6, 1/6], [1/6, 2/3, 1/6], [1/6, 1/6, 2/3]])
samp = np.einsum('kj,tjx->tkx', bw, tri).reshape(-1, 3); sn = np.repeat(tn, len(bw), 0)
key = np.round(tri.reshape(-1, 3), 9); uv, vid = np.unique(key, axis=0, return_inverse=True); vid = vid.reshape(-1, 3)
emap = collections.defaultdict(list)
for t in range(n):
    for c in range(3):
        i, j = vid[t, c], vid[t, (c + 1) % 3]; emap[(min(i, j), max(i, j))].append(t)
cosA = np.cos(np.radians(a.angle)); es = []
for (i, j), ts in emap.items():
    if len(ts) == 2 and np.dot(tn[ts[0]], tn[ts[1]]) < cosA:
        for s in np.linspace(0, 1, 6): es.append(uv[i] * (1 - s) + uv[j] * s)
es = np.array(es) if es else np.zeros((1, 3)) + 1e30
tw = cKDTree(samp); te = cKDTree(es)
dw, iw = tw.query(fc[bad]); de, _ = te.query(fc[bad])
h = dw / delta; e = de / delta
wn = sn[iw]; Sn = S[bad] / np.linalg.norm(S[bad], axis=1)[:, None]
lat = np.abs((Sn * wn).sum(1)) < 0.5
span = np.abs(fc[bad, 1]); smax = np.abs(tri[:, :, 1]).max()
sp = span / smax


def hist(x, edges, lab):
    c, _ = np.histogram(x, bins=edges)
    return lab + ' ' + ' '.join(f'[{edges[k]:g},{edges[k+1]:g}):{c[k]}' for k in range(len(c)))


print(f'{a.case}: internal faces {nin}, > {a.thr:g} deg: {len(bad)}, >= 90: {(ang >= 90).sum()}  (approx. cell centres)')
print(hist(h, [0, 0.01, 0.05, 0.2, 0.5, 1, 2, 5, 1e9], 'height/delta'))
print(hist(e, [0, 0.25, 0.5, 1, 2, 5, 1e9], 'sharp-edge dist/delta'))
print(f'orientation lateral {lat.sum()} cap {(~lat).sum()}')
print(hist(sp, [0, 0.1, 0.3, 0.5, 0.7, 0.9, 0.97, 1.01], '|y|/semispan'))
print(hist(fc[bad, 0], np.linspace(tri[:, :, 0].min(), tri[:, :, 0].max(), 6).tolist() + [1e9], 'x'))
smooth_lat = ((e > 2) & lat).sum()
print(f'away from sharp edges (> 2 delta): {(e > 2).sum()}, of those lateral {smooth_lat}')
if a.out:
    with open(a.out, 'a') as f:
        f.write(json.dumps({'tag': a.tag or a.case, 'n': int(len(bad)), 'h': np.histogram(h, [0, 0.01, 0.05, 0.2, 0.5, 1, 2, 5, 1e9])[0].tolist(),
                            'e': np.histogram(e, [0, 0.25, 0.5, 1, 2, 5, 1e9])[0].tolist(), 'lat': int(lat.sum())}) + '\n')
