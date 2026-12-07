#!/usr/bin/env python3
"""v2 of crease_profile_v1.py: lists all edges with dihedral in [--lo, --hi] (any position), as a count per region plus samples. usage: crease_profile_v2.py STL [--lo 55] [--hi 75]
--tol of the plane, to see how a crease (e.g. the root of a mirrored wing) fades. usage: crease_profile_v1.py STL [--axis 1] [--tol 1e-4] [--bins 20]"""
import argparse, struct, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('stl'); ap.add_argument('--axis', type=int, default=1); ap.add_argument('--tol', type=float, default=1e-4); ap.add_argument('--bins', type=int, default=20); ap.add_argument('--lo', type=float, default=55); ap.add_argument('--hi', type=float, default=75)
a = ap.parse_args()
b = open(a.stl, 'rb').read()
if b[:5] == b'solid' and b'facet' in b[:300]:
    v = np.array([list(map(float, l.split()[1:4])) for l in b.decode().splitlines() if l.strip().startswith('vertex')]).reshape(-1, 3, 3)
else:
    n = struct.unpack('<I', b[80:84])[0]; v = np.frombuffer(b[84:84 + 50 * n], dtype=np.dtype([('n', '<3f4'), ('v', '<9f4'), ('a', '<u2')]))['v'].reshape(-1, 3, 3).astype(float)
key = lambda p: tuple(np.round(p, 7))
N = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]); N /= np.linalg.norm(N, axis=1)[:, None] + 1e-300
E = {}
for t in range(len(v)):
    for c in range(3):
        k = tuple(sorted([key(v[t, c]), key(v[t, (c + 1) % 3])])); E.setdefault(k, []).append(t)
rows = []
for (p, q), ts in E.items():
    if len(ts) != 2: continue
    m = (np.array(p) + np.array(q)) / 2
    ang = np.degrees(np.arccos(np.clip(N[ts[0]] @ N[ts[1]], -1, 1))); 
    if a.lo <= ang <= a.hi: rows.append((m[0], m[1], m[2], ang))
rows = np.array(rows); print(len(rows), 'edges in range')
for r in rows[np.argsort(rows[:,1])][::max(1,len(rows)//40)]: print('x %.4f y %+.4f z %+.6f dihedral %.1f' % tuple(r))
