#!/usr/bin/env python3
"""Per-part thickness: split the surface into parts at sharp edges (dihedral > --angle, default 60), ray thickness (-n from centroids, first
hit, as mantle's thickness()) for up to 200 triangles per part; part scale = 2 x median. Prints parts with area share >= 5 %.
usage: thickness_parts_v1.py A.stl [...]"""
import sys, struct, json, numpy as np
from collections import defaultdict
ANG = 60.0
def read(p):
    raw = open(p, 'rb').read(); n = struct.unpack('<I', raw[80:84])[0]
    if raw[:5] == b'solid' and 84 + 50 * n != len(raw):
        import re; return np.array(re.findall(rb'vertex\s+(\S+)\s+(\S+)\s+(\S+)', raw), dtype=float).reshape(-1, 3, 3)
    return np.frombuffer(raw[84:84 + 50 * n], dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]))['v'].astype(float)
for p in sys.argv[1:]:
    T = read(p); e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]; nn = np.cross(e1, e2); A = 0.5 * np.linalg.norm(nn, axis=1)
    un = nn / np.maximum(2 * A, 1e-300)[:, None]; bb = T.reshape(-1, 3).max(0) - T.reshape(-1, 3).min(0)
    _, vid = np.unique(T.reshape(-1, 3), axis=0, return_inverse=True); vid = vid.reshape(-1, 3)
    em = defaultdict(list)
    for t, v in enumerate(vid):
        for i in range(3): em[(min(v[i], v[(i + 1) % 3]), max(v[i], v[(i + 1) % 3]))].append(t)
    par = list(range(len(T)))
    def f(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    c = np.cos(np.radians(ANG))
    for ts in em.values():
        if len(ts) == 2 and un[ts[0]] @ un[ts[1]] > c: par[f(ts[0])] = f(ts[1])
    root = np.array([f(i) for i in range(len(T))]); parts = defaultdict(list)
    for i, r in enumerate(root): parts[r].append(i)
    out = []
    for r, ids in parts.items():
        share = A[ids].sum() / A.sum()
        if share < 0.05: continue
        th = []
        for i in ids[::max(1, len(ids) // 200)]:
            o = T[i].mean(0); d = -un[i]; pv = np.cross(d, e2); det = (e1 * pv).sum(1); ok = np.abs(det) > 1e-300; s = np.where(ok, det, 1)
            tv = o - T[:, 0]; a = (tv * pv).sum(1) / s; q = np.cross(tv, e1); b = (q @ d) / s; t = (e2 * q).sum(1) / s
            m = ok & (a >= 0) & (b >= 0) & (a + b <= 1) & (t > 1e-9 * bb.min())
            if m.any(): th.append(t[m].min())
        if th: out.append((round(share, 3), round(2 * float(np.median(th)), 4)))
    out.sort(key=lambda x: x[1])
    print(json.dumps({'stl': p.split('/')[-1], 'nparts': len(parts), 'big_parts(share,2xmed)': out}))
