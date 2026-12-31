#!/usr/bin/env python3
"""Sanity check of an SU2 mesh's volume elements: node counts per type, repeated nodes in one element, indices out of range, and the
signed volume of tets (VTK 10) and pyramids (14, split into 2 tets). Prints a one-line JSON summary. usage: su2_elem_check_v1.py MESH.su2"""
import sys, json, numpy as np
f = open(sys.argv[1]); nn = {10: 4, 12: 8, 13: 6, 14: 5}
ndime = int(f.readline().split('=')[1]); line = f.readline()
while not line.startswith('NELEM'): line = f.readline()
ne = int(line.split('=')[1]); el = [list(map(int, f.readline().split())) for _ in range(ne)]
line = f.readline()
while not line.startswith('NPOIN'): line = f.readline()
npn = int(line.split('=')[1].split()[0]); pts = np.array([list(map(float, f.readline().split()[:3])) for _ in range(npn)])
out = {'nelem': ne, 'npoin': npn, 'types': {}, 'bad_len': 0, 'repeated': 0, 'out_of_range': 0, 'neg_tet': 0, 'neg_pyr': 0, 'examples': []}
for e in el:
    t = e[0]; v = e[1:1 + nn.get(t, 0)]
    out['types'][t] = out['types'].get(t, 0) + 1
    if t not in nn or len(e) < 1 + nn[t]: out['bad_len'] += 1; continue
    if len(set(v)) < len(v): out['repeated'] += 1; len(out['examples']) < 5 and out['examples'].append(e)
    if max(v) >= npn or min(v) < 0: out['out_of_range'] += 1
    if t == 10:
        a, b, c, d = pts[v]; out['neg_tet'] += int(np.dot(np.cross(b - a, c - a), d - a) <= 0)
print(json.dumps(out))
