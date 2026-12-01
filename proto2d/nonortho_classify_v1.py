#!/usr/bin/env python3
"""Classify checkMesh's nonOrthoFaces on an ASCII OpenFOAM mesh of the ONERA M6 trailing-edge region. For each face: non-orthogonality,
polar position around the local trailing edge (r, theta in the chord-thickness plane; theta 0 = straight downstream, +90 = above),
face type (cap = normal along the local wall normal, side = across it, spanwise = normal along the span), owner/neighbour face counts.
Prints histograms only.

usage: nonortho_classify_v1.py CASE [--set nonOrthoFaces] [--min 70]
"""
import argparse, math, os, re
import numpy as np
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser(); ap.add_argument('case'); ap.add_argument('--set', default='nonOrthoFaces'); ap.add_argument('--min', type=float, default=70.0)
a = ap.parse_args()
pm = os.path.join(a.case, 'constant', 'polyMesh')


def body(path):
    t = open(path).read(); t = re.sub(r'/\*.*?\*/', '', t, flags=re.S); t = re.sub(r'FoamFile\s*\{.*?\}', '', t, flags=re.S)
    return t[t.index('(') + 1:t.rindex(')')]


pts = np.array([list(map(float, s.split())) for s in re.findall(r'\(([^()]*)\)', body(os.path.join(pm, 'points')))])
faces = [list(map(int, s.split())) for s in re.findall(r'\d+\(([^()]*)\)', body(os.path.join(pm, 'faces')))]
owner = np.array(body(os.path.join(pm, 'owner')).split(), dtype=np.int64)
neigh = np.array(body(os.path.join(pm, 'neighbour')).split(), dtype=np.int64)
nf = len(faces)
fc = np.array([pts[f].mean(0) for f in faces])
fn = np.zeros((nf, 3))
for i, f in enumerate(faces):
    p = pts[f]; c = fc[i]
    fn[i] = sum(np.cross(p[k] - c, p[(k + 1) % len(f)] - c) for k in range(len(f)))
fa = np.linalg.norm(fn, axis=1); fn /= fa[:, None]
ncell = int(max(owner.max(), neigh.max())) + 1
cc = np.zeros((ncell, 3)); cw = np.zeros(ncell); nfc = np.zeros(ncell, int)
for arr, sl in ((owner, slice(None)), (neigh, slice(0, len(neigh)))):
    np.add.at(cc, arr, fc[sl] * fa[sl, None]); np.add.at(cw, arr, fa[sl]); np.add.at(nfc, arr, 1)
cc /= cw[:, None]
bt = open(os.path.join(pm, 'boundary')).read()
for m in re.finditer(r'(\w+)\s*\{([^}]*)\}', bt):
    if re.search(r'type\s+wall', m.group(2)):
        n = int(re.search(r'nFaces\s+(\d+)', m.group(2)).group(1)); s = int(re.search(r'startFace\s+(\d+)', m.group(2)).group(1))
        wall = np.arange(s, s + n)
tree = cKDTree(fc[wall])
HALF = 1.1963
sel = np.array(body(os.path.join(pm, 'sets', a.set)).split(), dtype=np.int64)
sel = sel[sel < len(neigh)]
d = cc[neigh[sel]] - cc[owner[sel]]
ang = np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i', d / np.linalg.norm(d, axis=1)[:, None], fn[sel]), -1, 1)))
sel, ang = sel[ang > a.min], ang[ang > a.min]
p = fc[sel]
eta = np.abs(p[:, 1]) / HALF
xte = 0.8059 + np.minimum(eta, 1) * HALF * math.tan(math.radians(15.8))
dx, dz = p[:, 0] - xte, p[:, 2]
r = np.hypot(dx, dz); th = np.degrees(np.arctan2(dz, dx))
dw, iw = tree.query(p); nw = fn[wall[iw]]
cosw = np.abs(np.einsum('ij,ij->i', fn[sel], nw)); span = np.abs(fn[sel, 1])
typ = np.where(span > 0.7, 'spanwise', np.where(cosw > 0.7, 'cap', 'side'))
print(f'faces > {a.min}: {len(sel)}; angle median {np.median(ang):.1f} max {ang.max():.1f}')
te = r < 0.05
print(f'within r<0.05 of TE line: {te.sum()}')
h = lambda name, v, bins: print(f'{name:10s}', ' '.join(f'[{bins[i]:g},{bins[i+1]:g}):{c}' for i, c in enumerate(np.histogram(v, bins)[0]) if c))
h('r (TE)', r[te], [0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 2e-2, 3e-2, 5e-2])
h('theta', th[te], list(range(-180, 181, 30)))
h('wall dist', dw[te], [0, 1e-5, 1e-4, 1e-3, 3e-3, 1e-2, 2e-2, 4e-2])
for t in ('cap', 'side', 'spanwise'):
    m = te & (typ == t)
    print(f'type {t:8s} {m.sum():6d}  angle median {np.median(ang[m]) if m.any() else 0:.1f}')
pair = np.char.add(np.char.add(nfc[owner[sel]].astype(str), '/'), nfc[neigh[sel]].astype(str))
u, c = np.unique(pair[te], return_counts=True); o = np.argsort(-c)[:6]
print('owner/neigh nfaces:', ', '.join(f'{u[i]}:{c[i]}' for i in o))
# radial alignment: is the face normal along the TE-polar radius (cap of a fan cell) or along theta (spoke face)?
er = np.stack([dx, np.zeros_like(dx), dz], 1) / np.maximum(r, 1e-12)[:, None]
cr = np.abs(np.einsum('ij,ij->i', fn[sel], er))
dd = d[np.isin(sel, sel)][:0]
h('|n.e_r|', cr[te], [0, 0.2, 0.4, 0.6, 0.8, 0.95, 1.01])
dn = d / np.linalg.norm(d, axis=1)[:, None]
dsel = dn[np.argsort(np.argsort(sel))] if False else None
