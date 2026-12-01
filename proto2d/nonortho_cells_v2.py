#!/usr/bin/env python3
"""v2: also flags wall vertices. Print the vertices of a few owner/neighbour cell pairs of checkMesh's nonOrthoFaces near the M6 trailing edge, relative to the face
centre in micrometres (x chord, y span, z thickness), with each vertex's distance to the TE line. Diagnostic summary for a handful of cells.

usage: nonortho_cells_v1.py CASE [--n 3] [--rmin 1e-4] [--rmax 1e-3] [--seed 0]
"""
import argparse, math, os, re
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('case'); ap.add_argument('--n', type=int, default=3)
ap.add_argument('--rmin', type=float, default=1e-4); ap.add_argument('--rmax', type=float, default=1e-3); ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()
pm = os.path.join(a.case, 'constant', 'polyMesh')
def body(path):
    t = open(path).read(); t = re.sub(r'/\*.*?\*/', '', t, flags=re.S); t = re.sub(r'FoamFile\s*\{.*?\}', '', t, flags=re.S)
    return t[t.index('(') + 1:t.rindex(')')]
pts = np.array(' '.join(re.findall(r'\(([^()]*)\)', body(os.path.join(pm, 'points')))).split(), dtype=float).reshape(-1, 3)
faces = [list(map(int, s.split())) for s in re.findall(r'\d+\(([^()]*)\)', body(os.path.join(pm, 'faces')))]
owner = np.array(body(os.path.join(pm, 'owner')).split(), dtype=np.int64)
neigh = np.array(body(os.path.join(pm, 'neighbour')).split(), dtype=np.int64)
bt = open(os.path.join(pm, 'boundary')).read()
wallp = set()
for m_ in re.finditer(r'(\w+)\s*\{([^}]*)\}', bt):
    if re.search(r'type\s+wall', m_.group(2)):
        n_ = int(re.search(r'nFaces\s+(\d+)', m_.group(2)).group(1)); s_ = int(re.search(r'startFace\s+(\d+)', m_.group(2)).group(1))
        for fi in range(s_, s_ + n_): wallp.update(faces[fi])
sel = np.array(body(os.path.join(pm, 'sets', 'nonOrthoFaces')).split(), dtype=np.int64); sel = sel[sel < len(neigh)]
HALF = 1.1963
def ter(x):
    eta = min(abs(x[1]) / HALF, 1); xte = 0.8059 + eta * HALF * math.tan(math.radians(15.8))
    return math.hypot(x[0] - xte, x[2]), math.degrees(math.atan2(x[2], x[0] - xte))
fcs = {f: pts[faces[f]].mean(0) for f in sel}
cand = [f for f in sel if a.rmin <= ter(fcs[f])[0] < a.rmax]
rng = np.random.default_rng(a.seed)
cellf = {}
need = set()
pick = rng.choice(cand, size=min(a.n, len(cand)), replace=False)
for f in pick: need |= {owner[f], neigh[f]}
for i in range(len(faces)):
    for c in (owner[i], neigh[i] if i < len(neigh) else -1):
        if c in need: cellf.setdefault(c, []).append(i)
for f in pick:
    c0 = fcs[f]
    r, th = ter(c0)
    print(f'\nface {f} at {c0.round(5).tolist()}  r_TE {r:.2e} theta {th:.0f}; face verts (um):', ((pts[faces[f]] - c0) * 1e6).round(1).tolist())
    for lab, c in (('owner', owner[f]), ('neigh', neigh[f])):
        vs = sorted(set(v for fi in cellf[c] for v in faces[fi]))
        print(f'  {lab} cell {c}: {len(cellf[c])} faces, {len(vs)} verts')
        for v in vs:
            rr, tt = ter(pts[v])
            print('    ', ((pts[v] - c0) * 1e6).round(1).tolist(), f' rTE {rr*1e6:.0f}um th {tt:.0f}', 'WALL' if v in wallp else '')
