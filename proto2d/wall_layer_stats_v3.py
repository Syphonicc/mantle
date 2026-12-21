#!/usr/bin/env python3
"""v3 of wall_layer_stats_v2.py: adds --where (location bins of the collapsed wall area, h1 > 5 dy0). v2: adds y+ continuity, and uses OpenFOAM's face and cell centres (as edge_region_quality_v2.py) instead of plain
averages. Prints one JSON line of summary numbers only.

For every wall face: first-cell height h1 = 2 * (distance from the face plane to the owner cell centre). With a fixed target y+ the local y+ is
proportional to h1 (up to the local friction velocity), so the jump of h1 between two wall faces sharing an edge is the jump of y+ there.
  * on_spec, collapsed, p5/p50/p95 of h1/dy0: as v1;
  * jump per shared wall edge = max(h_a, h_b) / min(h_a, h_b): percentiles p50/p99/max over edges (edge-length weighted);
  * cont_1p5 / cont_2 / cont_5: fraction of wall area on faces with a neighbour jump above 1.5 / 2 / 5 (y+ steps of 50 %, 2x, 5x);
  * wall_cv: area-weighted coefficient of variation of h1 / dy0 over the wall.
usage: wall_layer_stats_v2.py CASE_DIR --dy0 D [--patch REGEX] [--tag T]
"""
import argparse, json, os, re
import numpy as np
import wall_layer_stats_v1 as wls


def centres(pts, faces, own, nei, ncell):
    nint = len(nei)
    nf = len(faces)
    fc = np.zeros((nf, 3)); sf = np.zeros((nf, 3))
    for i, f in enumerate(faces):
        p = pts[f]
        c0 = p.mean(axis=0)
        q = np.roll(p, -1, axis=0)
        tn = 0.5 * np.cross(q - p, c0 - p)
        tc = (p + q + c0) / 3.0
        sn = tn.sum(axis=0)
        w = np.abs(tn @ sn) / (np.linalg.norm(sn) + 1e-300)
        fc[i] = (w[:, None] * tc).sum(axis=0) / w.sum() if w.sum() > 1e-300 else c0
        sf[i] = sn
    csum = np.zeros((ncell, 3)); ccnt = np.zeros(ncell)
    np.add.at(csum, own, fc); np.add.at(ccnt, own, 1)
    np.add.at(csum, nei, fc[:nint]); np.add.at(ccnt, nei, 1)
    est = csum / ccnt[:, None]
    vsum = np.zeros(ncell); vc = np.zeros((ncell, 3))
    pv = np.abs(np.einsum('ij,ij->i', sf, fc - est[own]))
    np.add.at(vsum, own, pv); np.add.at(vc, own, pv[:, None] * (0.75 * fc + 0.25 * est[own]))
    pvn = np.abs(np.einsum('ij,ij->i', sf[:nint], fc[:nint] - est[nei]))
    np.add.at(vsum, nei, pvn); np.add.at(vc, nei, pvn[:, None] * (0.75 * fc[:nint] + 0.25 * est[nei]))
    cc = np.where(vsum[:, None] > 1e-300, vc / np.maximum(vsum, 1e-300)[:, None], est)
    return fc, sf, cc


def wpct(x, w, q):
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / w.sum()
    return float(x[o][min(np.searchsorted(cw, q / 100), len(x) - 1)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('case')
    ap.add_argument('--dy0', type=float, required=True)
    ap.add_argument('--patch', default=r'wall|wing|m6|body|oneram|solid|surface')
    ap.add_argument('--tag', default='')
    ap.add_argument('--where', action='store_true')
    a = ap.parse_args()
    pm = os.path.join(a.case, 'constant', 'polyMesh')
    pts = wls.read_points(os.path.join(pm, 'points'))
    faces = wls.read_faces(os.path.join(pm, 'faces'))
    own = wls.read_labels(os.path.join(pm, 'owner'))
    nei = wls.read_labels(os.path.join(pm, 'neighbour'))
    bnd = wls.read_boundary(os.path.join(pm, 'boundary'))
    ncell = int(max(own.max(), nei.max() if len(nei) else 0)) + 1
    wall = [(n, c, s) for (n, c, s) in bnd if re.search(a.patch, n, re.I)]
    if not wall:
        print(json.dumps({'tag': a.tag, 'error': 'no wall patch', 'patches': [b[0] for b in bnd]}))
        return
    fc, sf, cc = centres(pts, faces, own, nei, ncell)
    wf = np.concatenate([np.arange(s, s + c) for (_, c, s) in wall])
    A = np.linalg.norm(sf[wf], axis=1)
    ok = A > 0
    wf, A = wf[ok], A[ok]
    nh = sf[wf] / A[:, None]
    h = 2 * np.abs(np.einsum('ij,ij->i', cc[own[wf]] - fc[wf], nh))
    r = h / a.dy0
    W = A.sum()
    # shared wall edges
    emap = {}
    for k, fi in enumerate(wf):
        f = faces[fi]
        for i in range(len(f)):
            e = (f[i], f[(i + 1) % len(f)])
            emap.setdefault(e if e[0] < e[1] else (e[1], e[0]), []).append(k)
    ej, el = [], []
    fj = np.ones(len(wf))
    for (p, q), ks in emap.items():
        if len(ks) != 2:
            continue
        i, j = ks
        hi, hj = max(h[i], 1e-300), max(h[j], 1e-300)
        jmp = max(hi, hj) / min(hi, hj)
        ej.append(jmp); el.append(np.linalg.norm(pts[p] - pts[q]))
        fj[i] = max(fj[i], jmp); fj[j] = max(fj[j], jmp)
    ej, el = np.array(ej), np.array(el)
    mu = (A * r).sum() / W
    cv = float(np.sqrt((A * (r - mu) ** 2).sum() / W) / mu)
    out = {'tag': a.tag, 'wall_faces': int(len(wf)), 'wall_area': float(W), 'cells': ncell,
           'on_spec': float(A[(r >= 0.5) & (r <= 2)].sum() / W), 'collapsed': float(A[r > 5].sum() / W),
           **{f'p{q}': wpct(r, A, q) for q in (5, 50, 95)},
           'wall_cv': cv,
           'jump_p50': wpct(ej, el, 50), 'jump_p99': wpct(ej, el, 99), 'jump_max': float(ej.max()),
           **{f'cont_{str(t).replace(".", "p")}': float(A[fj > t].sum() / W) for t in (1.5, 2, 5)}}
    if a.where:
        bad = r > 5
        x = fc[wf]; ax = A[bad]
        out['where'] = {'n_faces': int(bad.sum()),
                        'x_bins': np.histogram(x[bad, 0], bins=6, weights=ax / W)[0].round(4).tolist(),
                        'x_edges': np.histogram_bin_edges(x[:, 0], bins=6).round(3).tolist(),
                        'y_pos_frac': float(ax[x[bad, 1] > 0].sum() / max(ax.sum(), 1e-300)),
                        'absy_bins': np.histogram(np.abs(x[bad, 1]), bins=6, range=(0, np.abs(x[:, 1]).max()), weights=ax / W)[0].round(4).tolist(),
                        'normal_z_abs_mean': float(np.abs(nh[bad, 2]).mean()) if bad.any() else 0.0,
                        'r_median': float(np.median(r[bad])) if bad.any() else 0.0}
    print(json.dumps(out))


if __name__ == '__main__':
    main()
