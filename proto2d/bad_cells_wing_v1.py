#!/usr/bin/env python3
"""Classify checkMesh's bad cells / faces of a wing mesh by the local surface feature they sit on, without assuming a planform.
Geometry-agnostic so results can be pooled over many wings.

For every bad cell (cell centre) or bad face (face centre) it finds the nearest wall point and reports:
  region  corner-junction : within R of a vertex where >= 3 sharp edges meet
          corner-end      : within R of a sharp-curve end (curve fades out, degree 1)
          corner-kink     : within R of a sharp curve turning by more than --kink degrees
          edge            : within R of a sharp edge (dihedral > --angle), not near a corner
          smooth          : elsewhere
  edge kind (for edge/corner): 'span' if the edge runs mostly along the span axis (TE-like), 'chord' if along the chord (tip-cap rim),
          'other' otherwise; plus the dihedral of the nearest sharp edge.
  height  : distance to the wall in units of the layer thickness delta (mantle_summary.json).
R defaults to delta (the layer thickness). Prints one summary per set and appends a JSON line to --out (if given).

usage: bad_cells_wing_v1.py CASE STL [--sets ...] [--angle 60] [--kink 30] [--r-fac 1.0] [--out pooled.jsonl] [--tag name]
"""
import argparse, collections, json, os, re, struct
import numpy as np
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument('case'); ap.add_argument('stl')
ap.add_argument('--sets', default='zeroVolumeCells,wrongOrientedFaces,skewFaces,nonOrthoFaces')
ap.add_argument('--angle', type=float, default=60.0); ap.add_argument('--kink', type=float, default=30.0)
ap.add_argument('--r-fac', type=float, default=1.0); ap.add_argument('--out'); ap.add_argument('--tag')
a = ap.parse_args()
pm = os.path.join(a.case, 'constant', 'polyMesh')
summ = json.load(open(os.path.join(a.case, 'mantle_summary.json')))
delta = float(summ['delta']); R = a.r_fac * delta


def body(p):
    t = open(p).read(); t = re.sub(r'/\*.*?\*/', '', t, flags=re.S); t = re.sub(r'FoamFile\s*\{.*?\}', '', t, flags=re.S)
    return t[t.index('(') + 1:t.rindex(')')]


def ints(p):
    v = np.array(body(p).split(), dtype=np.int64)
    return v


# --- STL and its sharp-edge graph
raw = open(a.stl, 'rb').read(); n = struct.unpack('<I', raw[80:84])[0]
tri = np.frombuffer(raw[84:84 + 50 * n], dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]))['v'].astype(float)
key = np.round(tri.reshape(-1, 3), 9); uv, vid = np.unique(key, axis=0, return_inverse=True); vid = vid.reshape(-1, 3)
tn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); tn /= np.linalg.norm(tn, axis=1)[:, None] + 1e-300
emap = collections.defaultdict(list)
for t in range(n):
    for c in range(3):
        i, j = vid[t, c], vid[t, (c + 1) % 3]; emap[(min(i, j), max(i, j))].append(t)
cosA = np.cos(np.radians(a.angle)); sharp = []
for e, ts in emap.items():
    if len(ts) == 2 and np.dot(tn[ts[0]], tn[ts[1]]) < cosA:
        sharp.append((e, np.degrees(np.arccos(np.clip(np.dot(tn[ts[0]], tn[ts[1]]), -1, 1)))))
adj = collections.defaultdict(list)
for (i, j), d in sharp:
    adj[i].append(j); adj[j].append(i)
corners = {}
for v, nb in adj.items():
    if len(nb) >= 3: corners[v] = 'corner-junction'
    elif len(nb) == 1: corners[v] = 'corner-end'
    else:
        d1 = uv[nb[0]] - uv[v]; d2 = uv[v] - uv[nb[1]]
        c = np.dot(d1, d2) / (np.linalg.norm(d1) * np.linalg.norm(d2) + 1e-300)
        if c < np.cos(np.radians(a.kink)): corners[v] = 'corner-kink'
ext = uv.max(0) - uv.min(0); span_ax = int(np.argmax(ext))
others = [i for i in range(3) if i != span_ax]; chord_ax = max(others, key=lambda i: ext[i])
# sample points along sharp edges
sp, sinfo = [], []
for (i, j), d in sharp:
    p, q = uv[i], uv[j]; L = np.linalg.norm(q - p); k = max(2, int(np.ceil(L / (0.1 * R))) + 1); dirv = np.abs(q - p) / (L + 1e-300)
    kind = 'span' if dirv[span_ax] > 0.8 else ('chord' if dirv[chord_ax] > 0.8 else 'other')
    for s in np.linspace(0, 1, k):
        sp.append(p + s * (q - p)); sinfo.append((kind, d))
sp = np.array(sp); etree = cKDTree(sp) if len(sp) else None
cv = np.array(list(corners.keys()), dtype=int); ctree = cKDTree(uv[cv]) if len(cv) else None
ctype = [corners[v] for v in cv]
# dense wall samples for the nearest wall point
bary = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1 / 3, 1 / 3, 1 / 3], [.5, .5, 0], [0, .5, .5], [.5, 0, .5]])
wtree = cKDTree(np.einsum('kb,tbd->tkd', bary, tri).reshape(-1, 3))

# --- mesh centres
pts = np.array([list(map(float, s.split())) for s in re.findall(r'\(([^()]*)\)', body(os.path.join(pm, 'points')))])
faces = [np.array(s.split(), dtype=np.int64) for s in re.findall(r'\d+\(([^()]*)\)', body(os.path.join(pm, 'faces')))]
owner = ints(os.path.join(pm, 'owner')); neigh = ints(os.path.join(pm, 'neighbour'))
fc = np.array([pts[f].mean(axis=0) for f in faces])
nc = int(max(owner.max(), neigh.max())) + 1; cc = np.zeros((nc, 3)); cn = np.zeros(nc)
np.add.at(cc, owner, fc); np.add.at(cn, owner, 1); np.add.at(cc, neigh, fc[:len(neigh)]); np.add.at(cn, neigh, 1); cc /= cn[:, None]


def classify(p):
    dw, iw = wtree.query(p)
    foot = wtree.data[iw]
    reg = np.array(['smooth'] * len(p), dtype=object); kind = np.array(['-'] * len(p), dtype=object); dih = np.full(len(p), np.nan)
    if etree is not None:
        de, ie = etree.query(foot)
        m = de < R; reg[m] = 'edge'
        kind[m] = [sinfo[i][0] for i in ie[m]]; dih[m] = [sinfo[i][1] for i in ie[m]]
    if ctree is not None:
        dc, ic = ctree.query(foot)
        m = dc < R; reg[m] = [ctype[i] for i in ic[m]]
    return reg, kind, dih, dw / delta


rec = {'tag': a.tag or os.path.basename(a.case.rstrip('/')), 'delta': delta, 'dy0': summ.get('dy0'), 'n_sharp': len(sharp),
       'corners': dict(collections.Counter(corners.values())), 'sets': {}}
print(f"{rec['tag']}: {len(sharp)} sharp edges, corners {rec['corners']}, R = {R:.3e}")
for s in a.sets.split(','):
    f = os.path.join(pm, 'sets', s)
    if not os.path.exists(f): continue
    ids = ints(f)
    if len(ids) and ids[0] == len(ids) - 1: ids = ids[1:]
    if not len(ids): continue
    p = fc[ids] if 'Face' in s else cc[ids]
    reg, kind, dih, hgt = classify(p)
    lab = [r if r == 'smooth' else f'{r}/{k}' for r, k in zip(reg, kind)]
    cnt = dict(collections.Counter(lab).most_common())
    hb = np.histogram(hgt, bins=[0, 0.05, 0.25, 1, 3, np.inf])[0].tolist()
    rec['sets'][s] = {'n': len(ids), 'regions': cnt, 'height_bins_delta': hb,
                      'dihedral_med': None if np.all(np.isnan(dih)) else float(np.nanmedian(dih)),
                      'span_frac': [float(x) for x in np.percentile((p[:, span_ax] - uv[:, span_ax].min()) / ext[span_ax], [5, 50, 95])]}
    print(f"  {s:20s} n={len(ids):6d} {cnt}\n  {'':20s} height/delta [<.05,<.25,<1,<3,>3]={hb} span-frac p5/50/95={np.round(rec['sets'][s]['span_frac'], 2).tolist()}")
if a.out:
    open(a.out, 'a').write(json.dumps(rec) + '\n')
