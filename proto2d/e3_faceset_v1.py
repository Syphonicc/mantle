#!/usr/bin/env python3
"""Summary of an OpenFOAM faceSet written by `checkMesh -writeSets` (ASCII polyMesh): per face its patch, vertex count, area,
centre, owner cell face count; prints one line per face (up to --max) and patch totals. Usage: e3_faceset_v1.py CASE SETNAME"""
import re, sys, argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("case")
ap.add_argument("set")
ap.add_argument("--max", type=int, default=40)
a = ap.parse_args()
pm = a.case + "/constant/polyMesh/"


def body(path):
    t = open(path).read()
    t = t[t.index("}") + 1:] if "FoamFile" in t else t
    i = t.index("(")
    return t[i + 1:t.rindex(")")]


ids = [int(x) for x in body(pm + "sets/" + a.set).split()]
pts = np.array([[float(v) for v in m] for m in re.findall(r"\(([-\d.eE+]+) ([-\d.eE+]+) ([-\d.eE+]+)\)", body(pm + "points"))])
faces = [[int(v) for v in m.split()] for m in re.findall(r"\d+\(([\d ]+)\)", body(pm + "faces"))]
owner = [int(x) for x in body(pm + "owner").split()]
b = open(pm + "boundary").read()
patches = [(n, int(nf), int(sf)) for n, nf, sf in re.findall(r"(\w+)\s*\{[^}]*?nFaces\s+(\d+);\s*startFace\s+(\d+);", b)]
nint = min(p[2] for p in patches)
ncf = {}
for f, o in enumerate(owner):
    ncf[o] = ncf.get(o, 0) + 1


def patch(f):
    if f < nint:
        return "internal"
    for n, nf, sf in patches:
        if sf <= f < sf + nf:
            return n
    return "?"


tot = {}
for k, f in enumerate(ids):
    p = pts[faces[f]]
    c = p.mean(0)
    an = np.zeros(3)
    for i in range(len(p)):
        an += np.cross(p[i] - c, p[(i + 1) % len(p)] - c) / 2
    pn = patch(f)
    tot[pn] = tot.get(pn, 0) + 1
    if k < a.max:
        print(f"face {f} {pn} nv={len(p)} area={np.linalg.norm(an):.3e} centre=({c[0]:.5f},{c[1]:.5f},{c[2]:.5f}) owner_faces={ncf.get(owner[f])}")
print("totals", tot, "n", len(ids))
