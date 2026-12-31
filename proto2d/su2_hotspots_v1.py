#!/usr/bin/env python3
"""Where an SU2 run goes wrong: from a volume CSV (WRT_RESTART_COMPACT= NO, VOLUME_OUTPUT with SOLUTION and RESIDUAL), the points with the
largest |residual| of a variable and the largest values of it, clustered by distance, with the nearest mantle fallback sites
(mantle_summary.json). usage: su2_hotspots_v1.py flow.csv mantle_summary.json [--var Nu_Tilde] [--top 200] [--r 0.02]"""
import sys, json, csv, numpy as np
a = sys.argv; var = a[a.index('--var') + 1] if '--var' in a else 'Nu_Tilde'
top = int(a[a.index('--top') + 1]) if '--top' in a else 200; R = float(a[a.index('--r') + 1]) if '--r' in a else 0.02
rd = csv.reader(open(a[1])); h = [x.strip().strip('"') for x in next(rd)]
cols = {k: i for i, k in enumerate(h)}
need = ['x', 'y', 'z', var, 'Residual_' + var]
miss = [k for k in need if k not in cols]
if miss: sys.exit(f'missing columns {miss}; have {h}')
D = np.array([[float(r[cols[k]]) for k in need] for r in rd])
P, v, res = D[:, :3], D[:, 3], D[:, 4]
print(f'{len(D)} points; {var}: median {np.median(v):.3e} max {v.max():.3e} min {v.min():.3e}; |Res|: median {np.median(abs(res)):.3e} max {abs(res).max():.3e}')
s = json.load(open(a[2])); sites = s['pipeline'].get('fallback_sites', [])
def clusters(idx):
    out = []
    for i in idx:
        for c in out:
            if np.linalg.norm(P[i] - P[c[0]]) < R: c.append(i); break
        else: out.append([i])
    return out
for name, key in (('largest |Residual_' + var + '|', -abs(res)), ('largest ' + var, -v)):
    idx = np.argsort(key)[:top]; cl = clusters(idx)
    print(f'\n{name}: {len(cl)} clusters of the top {top} points')
    for c in cl[:8]:
        c0 = P[c].mean(0)
        near = sorted(((np.linalg.norm(np.array(x['at']) - c0), x['action'], x['quads']) for x in sites))[:2]
        print(f'  {len(c):4d} pts at {np.round(c0, 4).tolist()}  max {v[c].max():.3e}  |res| {abs(res[c]).max():.3e}  nearest sites: ' + '; '.join(f'{d:.3f} {act} ({q} quads)' for d, act, q in near))
