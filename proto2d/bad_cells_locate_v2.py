#!/usr/bin/env python3
"""Locate checkMesh's bad cells / faces on an ASCII OpenFOAM mesh of the ONERA M6 and summarise where they are (span station eta,
chord fraction xi, height above the wing). Reads constant/polyMesh (points, faces, owner, neighbour, boundary, sets/*); prints a summary
per set and writes CASE/bad_cells.json (set -> list of [x, y, z]) for matching against flow-field data.

usage: bad_cells_locate_v1.py CASE [--sets zeroVolumeCells,skewFaces,wrongOrientedFaces,highAspectRatioCells,nonOrthoFaces]
M6 planform (root chord 0.8059, semispan 1.1963, LE sweep 30 deg, TE sweep 15.8 deg) with the span along the axis of largest wall extent.
"""
import argparse, json, math, os, re
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('case')
ap.add_argument('--sets', default='zeroVolumeCells,wrongOrientedFaces,skewFaces,highAspectRatioCells,nonOrthoFaces')
a = ap.parse_args()
pm = os.path.join(a.case, 'constant', 'polyMesh')


def body(path):
    t = open(path).read()
    t = re.sub(r'/\*.*?\*/', '', t, flags=re.S)
    t = re.sub(r'FoamFile\s*\{.*?\}', '', t, flags=re.S)
    i = t.index('(')
    return t[i + 1:t.rindex(')')]


def ints(path):
    return np.array(body(path).split(), dtype=np.int64)


pts = np.array(re.findall(r'\(([^()]*)\)', body(os.path.join(pm, 'points'))), dtype=object)
pts = np.array([list(map(float, s.split())) for s in pts])
faces = [list(map(int, s.split())) for s in re.findall(r'\d+\(([^()]*)\)', body(os.path.join(pm, 'faces')))]
owner = ints(os.path.join(pm, 'owner'))
neigh = ints(os.path.join(pm, 'neighbour'))
fc = np.array([pts[f].mean(axis=0) for f in faces])
ncell = int(max(owner.max(), neigh.max())) + 1
cc = np.zeros((ncell, 3)); cn = np.zeros(ncell)
np.add.at(cc, owner, fc); np.add.at(cn, owner, 1)
np.add.at(cc, neigh, fc[:len(neigh)]); np.add.at(cn, neigh, 1)
cc /= cn[:, None]

# wall patch -> planform frame
bt = open(os.path.join(pm, 'boundary')).read()
wall = None
for m in re.finditer(r'(\w+)\s*\{([^}]*)\}', bt):
    if re.search(r'type\s+wall', m.group(2)):
        n = int(re.search(r'nFaces\s+(\d+)', m.group(2)).group(1)); s = int(re.search(r'startFace\s+(\d+)', m.group(2)).group(1))
        wall = (s, n)
wp = np.unique(np.concatenate([faces[i] for i in range(wall[0], wall[0] + wall[1])]))
lo, hi = pts[wp].min(0), pts[wp].max(0)
ext = hi - lo
span_ax = int(np.argmax(ext))
others = [i for i in range(3) if i != span_ax]
chord_ax = max(others, key=lambda i: ext[i])
thick_ax = [i for i in others if i != chord_ax][0]
b = ext[span_ax]
wf = fc[wall[0]:wall[0] + wall[1]]
from scipy.spatial import cKDTree
tree = cKDTree(wf)


def where(p):
    eta = np.abs(p[:, span_ax]) / hi[span_ax] if lo[span_ax] < -0.5 * hi[span_ax] else (p[:, span_ax] - lo[span_ax]) / b  # v2: full wing (span symmetric about 0)
    xle = lo[chord_ax] + eta * hi[span_ax] * math.tan(math.radians(30.0))
    xte = lo[chord_ax] + 0.8059 + eta * hi[span_ax] * math.tan(math.radians(15.8))
    xi = (p[:, chord_ax] - xle) / (xte - xle)
    d, _ = tree.query(p)
    return eta, xi, d


out = {}
print(f'wall bbox {lo.round(4)} .. {hi.round(4)}; span axis {span_ax}, chord axis {chord_ax}; cells {ncell}')
for s in a.sets.split(','):
    f = os.path.join(pm, 'sets', s)
    if not os.path.exists(f):
        continue
    ids = ints(f)
    if len(ids) and ids[0] == len(ids) - 1:
        ids = ids[1:]
    isface = 'Face' in s
    p = fc[ids] if isface else cc[ids]
    out[s] = p.tolist()
    eta, xi, d = where(p)
    reg = np.where(eta > 0.98, 'tip', np.where(xi > 0.97, 'TE', np.where(xi < 0.03, 'LE', 'mid')))
    cnt = {r: int((reg == r).sum()) for r in ('TE', 'LE', 'tip', 'mid')}
    print(f'{s:22s} n={len(ids):6d}  {cnt}  wall-dist median {np.median(d):.2e} max {d.max():.2e}  eta range {eta.min():.2f}-{eta.max():.2f}')
json.dump(out, open(os.path.join(a.case, 'bad_cells.json'), 'w'))
