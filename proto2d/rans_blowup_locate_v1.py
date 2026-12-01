#!/usr/bin/env python3
"""Where does a diverging SU2 run blow up? Reads the volume CSV snapshots of a run (snap*.csv restart snapshots, written with WRT_RESTART_COMPACT= NO and with VOLUME_OUTPUT including
RESIDUAL), and for each snapshot reports the points with the largest turbulence and density residuals and the largest nu_tilde, their
position on the M6 (span station eta, chord fraction xi, wall distance) and the distance to the nearest checkMesh bad cell/face
(bad_cells.json from bad_cells_locate_v2.py). Prints a summary only.

usage: rans_blowup_locate_v1.py RUN_DIR BAD_CELLS_JSON [--top 20]
"""
import argparse, glob, json, math, os
import numpy as np
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument('run')
ap.add_argument('bad')
ap.add_argument('--top', type=int, default=20)
a = ap.parse_args()

bad = json.load(open(a.bad))
btrees = {k: cKDTree(np.array(v)) for k, v in bad.items() if len(v)}
HALF, C0 = 1.2176, 0.8059


def where(p):
    eta = np.abs(p[:, 1]) / HALF
    xle = eta * HALF * math.tan(math.radians(30.0))
    xte = C0 + eta * HALF * math.tan(math.radians(15.8))
    return eta, (p[:, 0] - xle) / (xte - xle)


files = sorted(glob.glob(os.path.join(a.run, 'snap*.csv')))
wall = None
for f in files:
    with open(f) as fh:
        head = [h.strip().strip('"') for h in fh.readline().split(',')]
    d = np.loadtxt(f, delimiter=',', skiprows=1, dtype=np.float64)
    col = {h: i for i, h in enumerate(head)}
    xyz = d[:, [col['x'], col['y'], col['z']]]
    if wall is None and 'Y_Plus' in col:
        pass
    print(f'\n== {os.path.basename(f)}  points {len(d)}')
    keys = [k for k in head if k.startswith('Residual_') or k in ('Nu_Tilde', 'Eddy_Viscosity', 'Mach', 'Pressure', 'Density')]
    for k in [k for k in ('Residual_Nu_Tilde', 'Residual_Density', 'Nu_Tilde', 'Eddy_Viscosity', 'Mach') if k in col]:
        v = np.abs(d[:, col[k]])
        top = np.argsort(v)[::-1][:a.top]
        p = xyz[top]
        eta, xi = where(p)
        near = {s: float(np.min(t.query(p)[0])) for s, t in btrees.items()}
        med = np.median(v)
        print(f'{k:16s} max {v[top[0]]:.3e} (median {med:.2e})  top{a.top}: eta {eta.min():.2f}-{eta.max():.2f}  xi {xi.min():.2f}-{xi.max():.2f}'
              f'  at {p[0].round(4).tolist()}')
        print(' ' * 18 + 'nearest bad: ' + ', '.join(f'{s} {np.median(t.query(p)[0]):.1e}' for s, t in btrees.items()))
    if f == files[0]:
        print('columns:', ','.join(keys))
