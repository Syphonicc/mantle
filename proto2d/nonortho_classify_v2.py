#!/usr/bin/env python3
"""v2 of nonortho_classify_v1.py: OpenFOAM's geometry (face centre/area from the triangle fan about the point average, cell centre from the
pyramid decomposition), vectorised. For checkMesh's nonOrthoFaces near the M6 trailing edge reports: polar position about the TE line,
face type (cap / side), the lateral offset of the two cell centres relative to the cell thickness, and the TE-polar direction of the
owner->neighbour vector. Prints histograms only.

usage: nonortho_classify_v2.py CASE [--set nonOrthoFaces] [--min 70]
"""
import argparse, math, os, re
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument('case'); ap.add_argument('--set', default='nonOrthoFaces'); ap.add_argument('--min', type=float, default=70.0)
a = ap.parse_args()
pm = os.path.join(a.case, 'constant', 'polyMesh')


def body(path):
    t = open(path).read(); t = re.sub(r'/\*.*?\*/', '', t, flags=re.S); t = re.sub(r'FoamFile\s*\{.*?\}', '', t, flags=re.S)
    return t[t.index('(') + 1:t.rindex(')')]


pts = np.array(re.findall(r'\(([^()]*)\)', body(os.path.join(pm, 'points'))))
pts = np.array(' '.join(pts).split(), dtype=float).reshape(-1, 3)
fl = re.findall(r'(\d+)\(([^()]*)\)', body(os.path.join(pm, 'faces')))
nv = np.array([int(n) for n, _ in fl]); fidx = np.array(' '.join(s for _, s in fl).split(), dtype=np.int64)
off = np.concatenate([[0], np.cumsum(nv)])
owner = np.array(body(os.path.join(pm, 'owner')).split(), dtype=np.int64)
neigh = np.array(body(os.path.join(pm, 'neighbour')).split(), dtype=np.int64)
nf = len(nv)
# face geometry (OpenFOAM primitiveMeshFaceCentresAndAreas)
fid = np.repeat(np.arange(nf), nv)
p = pts[fidx]
pavg = np.zeros((nf, 3)); np.add.at(pavg, fid, p); pavg /= nv[:, None]
nxt = fidx.copy(); loc = np.arange(len(fidx)) - off[fid]; nxt = fidx[off[fid] + (loc + 1) % nv[fid]]
q = pts[nxt]
c = p + q + pavg[fid]
n = np.cross(q - p, pavg[fid] - p)
sumN = np.zeros((nf, 3)); np.add.at(sumN, fid, n)
sumA = np.zeros(nf); sumAc = np.zeros((nf, 3))
nhat = sumN / np.linalg.norm(sumN, axis=1)[:, None]
an = np.einsum('ij,ij->i', n, nhat[fid])
np.add.at(sumA, fid, an); np.add.at(sumAc, fid, an[:, None] * c)
fc = sumAc / (3 * sumA[:, None]); Sf = 0.5 * sumN
# cell centres (primitiveMeshCellCentresAndVols)
ncell = int(max(owner.max(), neigh.max())) + 1
nin = len(neigh)
cEst = np.zeros((ncell, 3)); cnt = np.zeros(ncell)
np.add.at(cEst, owner, fc); np.add.at(cnt, owner, 1); np.add.at(cEst, neigh, fc[:nin]); np.add.at(cnt, neigh, 1)
cEst /= cnt[:, None]
vol = np.zeros(ncell); cc = np.zeros((ncell, 3))
pyr3 = np.einsum('ij,ij->i', Sf, fc - cEst[owner]); pc = 0.75 * fc + 0.25 * cEst[owner]
np.add.at(vol, owner, pyr3); np.add.at(cc, owner, pyr3[:, None] * pc)
pyr3n = np.einsum('ij,ij->i', Sf[:nin], cEst[neigh] - fc[:nin]); pcn = 0.75 * fc[:nin] + 0.25 * cEst[neigh]
np.add.at(vol, neigh, pyr3n); np.add.at(cc, neigh, pyr3n[:, None] * pcn)
cc /= vol[:, None]; vol /= 3
sel = np.array(body(os.path.join(pm, 'sets', a.set)).split(), dtype=np.int64); sel = sel[sel < nin]
d = cc[neigh[sel]] - cc[owner[sel]]; dl = np.linalg.norm(d, axis=1)
fa = np.linalg.norm(Sf[sel], axis=1); fn = Sf[sel] / fa[:, None]
cosang = np.einsum('ij,ij->i', d, fn) / dl
ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
m = ang > a.min
sel, ang, d, dl, fn, fa = sel[m], ang[m], d[m], dl[m], fn[m], fa[m]
print(f'faces > {a.min}: {len(sel)} (set {m.size}); angle median {np.median(ang):.1f} max {ang.max():.1f}')
x = fc[sel]
HALF = 1.1963
eta = np.minimum(np.abs(x[:, 1]) / HALF, 1)
xte = 0.8059 + eta * HALF * math.tan(math.radians(15.8))
dx, dz = x[:, 0] - xte, x[:, 2]
r = np.hypot(dx, dz); th = np.degrees(np.arctan2(dz, dx))
H = lambda name, v, bins: print(f'{name:12s}', ' '.join(f'[{bins[i]:g},{bins[i+1]:g}):{c}' for i, c in enumerate(np.histogram(v, bins)[0]) if c))
H('r from TE', r, [0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 2])
H('theta', th, list(range(-180, 181, 30)))
H('eta', np.abs(x[:, 1]) / HALF, [0, .2, .4, .6, .8, .9, .95, 1.0, 1.1])
# thickness across the face: the two cells' volumes / face area; lateral offset of the centres in the face plane
t = (vol[owner[sel]] + vol[neigh[sel]]) / fa
lat = np.linalg.norm(d - np.einsum('ij,ij->i', d, fn)[:, None] * fn, axis=1)
H('lat/thick', lat / t, [0, .5, 1, 2, 5, 10, 100, 1e9])
H('cell thick', t / 2, [0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1])
# face normal direction in the TE polar frame: e_r (radial from TE line), e_t (around), span
er = np.stack([dx, 0 * dx, dz], 1) / np.maximum(r, 1e-15)[:, None]; et = np.stack([-dz, 0 * dx, dx], 1) / np.maximum(r, 1e-15)[:, None]
H('|n.e_r|', np.abs(np.einsum('ij,ij->i', fn, er)), [0, .3, .6, .9, 1.01])
H('|n.span|', np.abs(fn[:, 1]), [0, .3, .6, .9, 1.01])
H('|d.span|/|d|', np.abs(d[:, 1]) / dl, [0, .3, .6, .9, 1.01])
near = r < 3e-3
print(f'near TE (r<3e-3): {near.sum()}; their |d.span|/|d| median {np.median(np.abs(d[near, 1]) / dl[near]):.2f}, |n.span| median {np.median(np.abs(fn[near, 1])):.2f}')
print(f'away (r>=3e-3): {(~near).sum()}; theta median {np.median(th[~near]) if (~near).any() else 0:.0f}, eta median {np.median(eta[~near]) if (~near).any() else 0:.2f}')
