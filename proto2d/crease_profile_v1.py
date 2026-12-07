#!/usr/bin/env python3
"""Dihedral angle profile of STL edges near a plane (default y=0): prints per edge x-bin the max dihedral of edges whose midpoint lies within
--tol of the plane, to see how a crease (e.g. the root of a mirrored wing) fades. usage: crease_profile_v1.py STL [--axis 1] [--tol 1e-4] [--bins 20]"""
import argparse, struct, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('stl'); ap.add_argument('--axis', type=int, default=1); ap.add_argument('--tol', type=float, default=1e-4); ap.add_argument('--bins', type=int, default=20)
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
    if abs(m[a.axis]) > a.tol: continue
    ang = np.degrees(np.arccos(np.clip(N[ts[0]] @ N[ts[1]], -1, 1))); rows.append((m[0], m[2], ang))
rows = np.array(rows); print(len(rows), 'edges on plane')
for x, z, g in sorted(rows.tolist())[:60:2]: print('x %.4f z %+.4f dihedral %.1f' % (x, z, g))
