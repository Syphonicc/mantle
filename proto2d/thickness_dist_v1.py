#!/usr/bin/env python3
"""Inward-ray thickness distribution of an STL (same rays as mantle's thickness(): -n from triangle centroids, first hit).
Prints count- and area-weighted quantiles and mantle's current scale (2 x count median, capped by the shortest bbox side).
usage: thickness_dist_v1.py A.stl [B.stl ...] [--n 600]"""
import sys, struct, json, numpy as np
args = [a for a in sys.argv[1:] if not a.startswith('--')]; N = int(sys.argv[sys.argv.index('--n') + 1]) if '--n' in sys.argv else 600
def read(p):
    raw = open(p, 'rb').read(); n = struct.unpack('<I', raw[80:84])[0]
    if raw[:5] == b'solid' and 84 + 50 * n != len(raw):
        import re; return np.array(re.findall(rb'vertex\s+(\S+)\s+(\S+)\s+(\S+)', raw), dtype=float).reshape(-1, 3, 3)
    return np.frombuffer(raw[84:84 + 50 * n], dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]))['v'].astype(float)
def wq(x, w, q):
    o = np.argsort(x); c = np.cumsum(w[o]) / w.sum(); return x[o][np.searchsorted(c, q)]
for p in [a for a in args if a != str(N)]:
    T = read(p); e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]; nn = np.cross(e1, e2); A = 0.5 * np.linalg.norm(nn, axis=1)
    bb = T.reshape(-1, 3).max(0) - T.reshape(-1, 3).min(0)
    idx = np.arange(0, len(T), max(1, len(T) // N)); th, ar = [], []
    for i in idx:
        if A[i] < 1e-300: continue
        o = T[i].mean(0); d = -nn[i] / (2 * A[i]); pv = np.cross(d, e2); det = (e1 * pv).sum(1)
        ok = np.abs(det) > 1e-300; tv = o - T[:, 0]; a = np.where(ok, (tv * pv).sum(1) / np.where(ok, det, 1), -1)
        q = np.cross(tv, e1); b = (q @ d) / np.where(ok, det, 1); t = (e2 * q).sum(1) / np.where(ok, det, 1)
        m = ok & (a >= 0) & (b >= 0) & (a + b <= 1) & (t > 1e-9 * bb.min())
        if m.any(): th.append(t[m].min()); ar.append(A[i])
    th, ar = np.array(th), np.array(ar); cnt = len(T) // max(1, len(T) // 300)
    print(json.dumps({'stl': p.split('/')[-1], 'bbmin': round(bb.min(), 4), 'mantle_scale': round(min(bb.min(), 2 * np.sort(th[::max(1, len(th) // cnt)])[len(th[::max(1, len(th) // cnt)]) // 2]), 4),
        'cnt_q': [round(np.quantile(th, q), 4) for q in (.1, .25, .5, .75)], 'area_q': [round(wq(th, ar, q), 4) for q in (.1, .25, .5, .75)]}))
