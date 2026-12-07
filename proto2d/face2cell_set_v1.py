#!/usr/bin/env python3
"""Write a cellSet with the owner (and neighbour) cells of a faceSet of an ASCII OpenFOAM mesh, so cell tools (bad_cell_geometry_v1.py) can read it.
usage: face2cell_set_v1.py CASE FACESET OUTSET [--filter "x0,x1,y0,y1"]"""
import os, re, sys, argparse
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('case'); ap.add_argument('fset'); ap.add_argument('out'); ap.add_argument('--filter', default='')
a = ap.parse_args(); pm = os.path.join(a.case, 'constant', 'polyMesh')
def body(p):
    t = open(p).read(); t = re.sub(r'/\*.*?\*/', '', t, flags=re.S); t = re.sub(r'FoamFile\s*\{.*?\}', '', t, flags=re.S)
    return t[t.index('(') + 1:t.rindex(')')]
fs = np.array(body(os.path.join(pm, 'sets', a.fset)).split(), dtype=np.int64)
own = np.array(body(os.path.join(pm, 'owner')).split(), dtype=np.int64)
cells = sorted(set(own[fs].tolist()))
if a.filter:
    x0, x1, y0, y1 = map(float, a.filter.split(','))
    pts = np.array(re.findall(r'\(([^()]+)\)', body(os.path.join(pm, 'points'))), dtype=object)
    P = np.array([list(map(float, s.split())) for s in pts])
    ftxt = re.findall(r'\(([^()]*)\)', body(os.path.join(pm, 'faces')))
    keep = []
    for f, c in zip(fs, own[fs]):
        cc = P[list(map(int, ftxt[f].split()))].mean(0)
        if x0 <= cc[0] <= x1 and y0 <= cc[1] <= y1: keep.append(int(c))
    cells = sorted(set(keep))
with open(os.path.join(pm, 'sets', a.out), 'w') as o:
    o.write('FoamFile { version 2.0; format ascii; class cellSet; object %s; }\n%d\n(\n%s\n)\n' % (a.out, len(cells), '\n'.join(map(str, cells))))
print(len(cells), 'cells')
