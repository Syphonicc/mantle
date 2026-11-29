#!/usr/bin/env python3
"""Mesher-independent wall-layer metric for an OpenFOAM polyMesh (ASCII). Prints one JSON line of summary numbers only.

For every face of the wall patch(es): first-cell height h1 = 2 * (distance from the face plane to the owner cell centre), the cell centre being the
mean of its face centres. Reported against the target first height dy0:
  * on_spec: fraction of wall area with 0.5 dy0 <= h1 <= 2 dy0 (the first cell is where the y+ target puts it),
  * collapsed: fraction of wall area with h1 > 5 dy0 (layers missing there: the wall cell is a core / octree cell),
  * percentiles of h1 / dy0 (area weighted) and the wall area.
usage: wall_layer_stats_v1.py CASE_DIR --dy0 D [--patch REGEX] [--tag T]
"""
import argparse, json, os, re, sys
import numpy as np


def strip_header(txt):
    i = txt.find('FoamFile')
    if i >= 0:
        j = txt.find('}', i)
        txt = txt[j + 1:]
    return re.sub(r'//[^\n]*', '', txt)


def read_list(path):
    txt = strip_header(open(path).read())
    m = re.search(r'(\d+)\s*\(', txt)
    n = int(m.group(1))
    return txt[m.end():], n


def read_points(path):
    body, n = read_list(path)
    v = np.array(re.findall(r'\(([^()]*)\)', body)[:n], dtype=object)
    return np.array([list(map(float, s.split())) for s in v])


def read_faces(path):
    body, n = read_list(path)
    faces = [list(map(int, s.split())) for s in re.findall(r'\d+\(([^()]*)\)', body)[:n]]
    return faces


def read_labels(path):
    body, n = read_list(path)
    return np.array(body.split(')')[0].split()[:n], dtype=np.int64)


def read_boundary(path):
    txt = strip_header(open(path).read())
    out = []
    for m in re.finditer(r'(\w+)\s*\{([^}]*)\}', txt):
        d = m.group(2)
        nf = re.search(r'nFaces\s+(\d+)', d)
        sf = re.search(r'startFace\s+(\d+)', d)
        if nf and sf:
            out.append((m.group(1), int(nf.group(1)), int(sf.group(1))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('case')
    ap.add_argument('--dy0', type=float, required=True)
    ap.add_argument('--patch', default=r'wall|wing|m6|body|oneram|solid|surface')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    pm = os.path.join(a.case, 'constant', 'polyMesh')
    pts = read_points(os.path.join(pm, 'points'))
    faces = read_faces(os.path.join(pm, 'faces'))
    own = read_labels(os.path.join(pm, 'owner'))
    nei = read_labels(os.path.join(pm, 'neighbour'))
    bnd = read_boundary(os.path.join(pm, 'boundary'))
    nf = len(faces)
    ncell = int(max(own.max(), nei.max() if len(nei) else 0)) + 1
    fc = np.array([pts[f].mean(axis=0) for f in faces])
    csum = np.zeros((ncell, 3))
    ccnt = np.zeros(ncell)
    np.add.at(csum, own, fc)
    np.add.at(ccnt, own, 1)
    np.add.at(csum, nei, fc[:len(nei)])
    np.add.at(ccnt, nei, 1)
    cc = csum / ccnt[:, None]
    wall = [(n, c, s) for (n, c, s) in bnd if re.search(a.patch, n, re.I)]
    if not wall:
        print(json.dumps({'tag': a.tag, 'error': 'no wall patch', 'patches': [b[0] for b in bnd]}))
        return
    h, area = [], []
    for (_, cnt, start) in wall:
        for fi in range(start, start + cnt):
            p = pts[faces[fi]]
            nrm = np.zeros(3)
            for k in range(1, len(p) - 1):
                nrm += np.cross(p[k] - p[0], p[k + 1] - p[0])
            A = 0.5 * np.linalg.norm(nrm)
            if A <= 0:
                continue
            nh = nrm / (2 * A)
            h.append(2 * abs(np.dot(cc[own[fi]] - fc[fi], nh)))
            area.append(A)
    h, area = np.array(h), np.array(area)
    r = h / a.dy0
    W = area.sum()
    o = np.argsort(r)
    cw = np.cumsum(area[o]) / W
    pct = {f'p{q}': float(r[o][np.searchsorted(cw, q / 100)]) for q in (5, 50, 95)}
    print(json.dumps({'tag': a.tag, 'wall_faces': int(len(h)), 'wall_area': float(W), 'cells': ncell,
                      'on_spec': float(area[(r >= 0.5) & (r <= 2)].sum() / W), 'collapsed': float(area[r > 5].sum() / W), **pct}))


if __name__ == '__main__':
    main()
