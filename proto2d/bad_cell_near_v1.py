#!/usr/bin/env python3
"""Points of the bad cells (cellSet, default zeroVolumeCells) whose centroid lies within R of a point, relative to that point, sorted by
distance from it. Prints a compact summary (up to --max cells). usage: bad_cell_near_v1.py CASE x,y,z [--r 0.02] [--max 3] [--set zeroVolumeCells]"""
import argparse, os, re
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('case'); ap.add_argument('p'); ap.add_argument('--r', type=float, default=0.02)
ap.add_argument('--max', type=int, default=3); ap.add_argument('--set', default='zeroVolumeCells'); a = ap.parse_args()
pm = os.path.join(a.case, 'constant', 'polyMesh'); q = np.array(list(map(float, a.p.split(','))))
def body(p):
    t = open(p).read(); t = re.sub(r'/\*.*?\*/', '', t, flags=re.S); t = re.sub(r'FoamFile\s*\{.*?\}', '', t, flags=re.S)
    return t[t.index('(') + 1:t.rindex(')')]
ids = np.array(body(os.path.join(pm, 'sets', a.set)).split(), dtype=np.int64)
if len(ids) and ids[0] == len(ids) - 1: ids = ids[1:]
want = set(ids.tolist())
owner = np.array(body(os.path.join(pm, 'owner')).split(), dtype=np.int64); neigh = np.array(body(os.path.join(pm, 'neighbour')).split(), dtype=np.int64)
ftxt = re.findall(r'\d+\(([^()]*)\)', body(os.path.join(pm, 'faces')))
pts = np.array([list(map(float, s.split())) for s in re.findall(r'\(([^()]*)\)', body(os.path.join(pm, 'points')))])
cf = {}
for i, o in enumerate(owner):
    if o in want: cf.setdefault(int(o), []).append(i)
for i, nb in enumerate(neigh):
    if nb in want: cf.setdefault(int(nb), []).append(i)
cells = []
for c, fs in cf.items():
    vs = sorted(set(int(x) for i in fs for x in ftxt[i].split())); cen = pts[vs].mean(0)
    if np.linalg.norm(cen - q) < a.r: cells.append((np.linalg.norm(cen - q), c, fs, vs))
cells.sort()
print(f'{len(cells)} bad cells within {a.r} of {q.tolist()}')
for d, c, fs, vs in cells[:a.max]:
    print(f'cell {c}: {len(fs)} faces, {len(vs)} points, centroid offset {np.round(pts[vs].mean(0) - q, 5).tolist()}')
    for i in fs:
        f = [int(x) for x in ftxt[i].split()]
        print('   face', [np.round(pts[v] - q, 5).tolist() for v in f])
