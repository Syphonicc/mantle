#!/usr/bin/env python3
"""Geometry of selected bad cells of an ASCII OpenFOAM mesh: per cell, its points with the distance to the wall STL and the nearest
wall point, and whether that point lies on a sharp edge (dihedral > --angle). Prints a summary only.
usage: bad_cell_geometry_v1.py CASE STL [--set zeroVolumeCells] [--max 4] [--angle 60]
"""
import argparse, os, re, struct
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('case'); ap.add_argument('stl'); ap.add_argument('--set', default='zeroVolumeCells')
ap.add_argument('--max', type=int, default=4); ap.add_argument('--angle', type=float, default=60.0); a = ap.parse_args()
pm = os.path.join(a.case, 'constant', 'polyMesh')
def body(p):
    t = open(p).read(); t = re.sub(r'/\*.*?\*/', '', t, flags=re.S); t = re.sub(r'FoamFile\s*\{.*?\}', '', t, flags=re.S)
    return t[t.index('(') + 1:t.rindex(')')]
ids = np.array(body(os.path.join(pm, 'sets', a.set)).split(), dtype=np.int64)
if len(ids) and ids[0] == len(ids) - 1: ids = ids[1:]
ids = ids[:a.max]
owner = np.array(body(os.path.join(pm, 'owner')).split(), dtype=np.int64)
neigh = np.array(body(os.path.join(pm, 'neighbour')).split(), dtype=np.int64)
want = set(ids.tolist())
fidx = [i for i in range(len(owner)) if owner[i] in want or (i < len(neigh) and neigh[i] in want)]
ftxt = re.findall(r'\d+\(([^()]*)\)', body(os.path.join(pm, 'faces')))
pts = np.array([list(map(float, s.split())) for s in re.findall(r'\(([^()]*)\)', body(os.path.join(pm, 'points')))])
# STL
f = open(a.stl, 'rb').read()
if f[:5] == b'solid' and b'facet' in f[:300]:
    v = np.array(re.findall(rb'vertex\s+(\S+)\s+(\S+)\s+(\S+)', f), float).reshape(-1, 3, 3)
else:
    n = struct.unpack('<I', f[80:84])[0]; r = np.frombuffer(f[84:84 + 50 * n], dtype=np.dtype([('n', '<3f4'), ('v', '<9f4'), ('a', '<u2')])); v = r['v'].reshape(-1, 3, 3).astype(float)
P, inv = np.unique(np.round(v.reshape(-1, 3), 9), axis=0, return_inverse=True); T = inv.reshape(-1, 3)
N = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); N /= np.linalg.norm(N, axis=1)[:, None]
from collections import defaultdict
E = defaultdict(list)
for t, (x, y, z) in enumerate(T):
    for e in ((x, y), (y, z), (z, x)): E[tuple(sorted(e))].append(t)
sharp = [(P[e[0]], P[e[1]], np.degrees(np.arccos(np.clip(N[ts[0]] @ N[ts[1]], -1, 1)))) for e, ts in E.items() if len(ts) == 2 and np.degrees(np.arccos(np.clip(N[ts[0]] @ N[ts[1]], -1, 1))) > a.angle]
def closest_tri(p, a_, b, c):
    ab, ac, ap_ = b - a_, c - a_, p - a_
    d1, d2 = ab @ ap_, ac @ ap_
    if d1 <= 0 and d2 <= 0: return a_
    bp = p - b; d3, d4 = ab @ bp, ac @ bp
    if d3 >= 0 and d4 <= d3: return b
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0: return a_ + d1 / (d1 - d3) * ab
    cp = p - c; d5, d6 = ab @ cp, ac @ cp
    if d6 >= 0 and d5 <= d6: return c
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0: return a_ + d2 / (d2 - d6) * ac
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0: return b + (d4 - d3) / ((d4 - d3) + (d5 - d6)) * (c - b)
    den = 1 / (va + vb + vc); return a_ + ab * vb * den + ac * vc * den
cen = P[T].mean(1)
def foot(p):
    cand = np.argsort(np.linalg.norm(cen - p, axis=1))[:40]
    best = min(((np.linalg.norm(q - p), q, t) for t in cand for q in [closest_tri(p, *P[T[t]])]), key=lambda r: r[0])
    q = best[1]
    de = min((np.linalg.norm(np.cross(q - s0, s1 - s0)) / np.linalg.norm(s1 - s0) if 0 <= (q - s0) @ (s1 - s0) <= (s1 - s0) @ (s1 - s0) else 1e9, ang) for s0, s1, ang in sharp) if sharp else (1e9, 0)
    return best[0], q, best[2], de
for c in ids:
    fs = [i for i in fidx if owner[i] == c or (i < len(neigh) and neigh[i] == c)]
    vs = sorted(set(int(x) for i in fs for x in ftxt[i].split()))
    print(f'\ncell {c}: {len(fs)} faces, {len(vs)} points')
    for p_ in vs:
        d, q, t, (de, ang) = foot(pts[p_])
        print(f'  pt {pts[p_].round(5).tolist()}  wall-d {d:.2e}  foot {q.round(5).tolist()} tri-n {N[t].round(2).tolist()}  sharp-edge-dist {de:.1e} ({ang:.0f} deg)')
