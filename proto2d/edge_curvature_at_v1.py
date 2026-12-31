#!/usr/bin/env python3
"""Radius of curvature (in the edge's own direction) of the sharp STL edge curves near given points, compared with the layer thickness.
usage: edge_curvature_at_v1.py STL CASE x,y,z [x,y,z ...]  (CASE for delta / h_surf / dy0 from mantle_summary.json)"""
import collections, json, struct, sys
import numpy as np
stl, case, qs = sys.argv[1], sys.argv[2], [np.array(list(map(float, a.split(',')))) for a in sys.argv[3:]]
s = json.load(open(case + '/mantle_summary.json'))
raw = open(stl, 'rb').read(); n = struct.unpack('<I', raw[80:84])[0]
tri = np.frombuffer(raw[84:84 + 50 * n], dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]))['v'].astype(float)
uv, vid = np.unique(np.round(tri.reshape(-1, 3), 9), axis=0, return_inverse=True); vid = vid.reshape(-1, 3)
tn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); tn /= np.linalg.norm(tn, axis=1)[:, None]
em = collections.defaultdict(list)
for t in range(n):
    for c in range(3):
        i, j = vid[t, c], vid[t, (c + 1) % 3]; em[(min(i, j), max(i, j))].append(t)
adj = collections.defaultdict(list); dih = {}
for e, ts in em.items():
    if len(ts) == 2 and np.dot(tn[ts[0]], tn[ts[1]]) < np.cos(np.radians(60)):
        adj[e[0]].append(e[1]); adj[e[1]].append(e[0]); dih[e] = np.degrees(np.arccos(np.clip(np.dot(tn[ts[0]], tn[ts[1]]), -1, 1)))
sv = np.array(list(adj.keys()))
print(f"delta {s['delta']:.3e}  h_surf {s['h_surf']:.3e}  dy0 {s['dy0']:.3e}")
for q in qs:
    v = sv[np.argmin(np.linalg.norm(uv[sv] - q, axis=1))]
    # radius of curvature from circumcircles of (prev, v, next) over a few vertices along the curve
    rs = []
    for w in [v] + adj[v]:
        if len(adj[w]) != 2: continue
        a, b, c = uv[adj[w][0]], uv[w], uv[adj[w][1]]
        A, B, C = np.linalg.norm(b - c), np.linalg.norm(a - c), np.linalg.norm(a - b)
        ar = 0.5 * np.linalg.norm(np.cross(b - a, c - a))
        rs.append(A * B * C / (4 * ar) if ar > 1e-18 else np.inf)
    d = [dih[(min(v, u), max(v, u))] for u in adj[v]]
    r = min(rs) if rs else float('nan')
    print(f"q {q.round(4).tolist()} -> edge vertex {uv[v].round(4).tolist()} dist {np.linalg.norm(uv[v]-q):.2e}  degree {len(adj[v])}  turn {np.round(d,1).tolist()} deg  R_curve {r:.3e} = {r/s['delta']:.2f} delta")
