#!/usr/bin/env python3
"""v4 of shape_gen_v3.py: junction nose is a hemisphere (the v3 cone apex gave a non-manifold point).
v3 of shape_gen_v2.py: Ahmed rear slant cut by an extruded prism through the slant line (v2 left a 0.12 m step at the slant start).
v2 of shape_gen_v1.py: coarser curvature sizing (12 points per 2 pi, min size h/4) and 30-point airfoil splines (v1 gave 300k triangles on the slat and timed out on the junction boolean).
Non-wing test shapes for mantle (closed STL via gmsh / OpenCASCADE booleans).

Shapes (lengths in metres, body length ~1):
  ahmed     Ahmed-type bluff body: box 1.044 x 0.389 x 0.288, front edges rounded r = 0.1, 25 deg rear slant over 0.222 (no stilts)
  junction  wing-body junction: cylindrical fuselage (r 0.08, ogive-like nose and tail cones) fused with a NACA 0012 wing (chord 0.3,
            span 1.0, flat tips): concave corners along the junction
  slat      two-element high-lift section: NACA 0012 main wing (chord 0.5, span 0.6, flat tips) and a slat (chord 0.08) ahead of it
            with a gap of --gap (fraction of the main chord): two bodies closer than the layer thickness
  cylinder  circular cylinder (d 0.2, length 0.6) with flat ends: bluff body with circular sharp edges

usage: shape_gen_v1.py SHAPE OUT.stl [--h 0.01] [--gap 0.02]
Prints a one-line JSON summary (triangles, closed-edge check).
"""
import argparse, json, math, struct, sys
import numpy as np
import gmsh

ap = argparse.ArgumentParser()
ap.add_argument('shape', choices=['ahmed', 'junction', 'slat', 'cylinder'])
ap.add_argument('out')
ap.add_argument('--h', type=float, default=0.01, help='surface triangle size')
ap.add_argument('--gap', type=float, default=0.02, help='slat gap / main chord')
a = ap.parse_args()

gmsh.initialize()
gmsh.option.setNumber('General.Terminal', 0)
gmsh.model.add(a.shape)
occ = gmsh.model.occ


def naca00(t, c, n=30):
    """closed NACA 00xx points (x along chord, y thickness), cosine spacing, blunt TE closed to a point"""
    b = np.linspace(0, math.pi, n)
    x = 0.5 * (1 - np.cos(b))
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    yt = yt - yt[-1] * x  # sharp TE
    up = np.stack([x, yt], 1)[::-1]
    lo = np.stack([x, -yt], 1)[1:-1]
    return np.concatenate([up, lo]) * c


def airfoil_wire(pts2, z, x0=0.0, y0=0.0, rot=0.0):
    """spline wire of a 2D airfoil (x, thickness) placed in the plane z (span) at offset, rotated by rot (deg, nose down positive)"""
    cr, sr = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    tags = []
    for x, y in pts2:
        xr, yr = x * cr + y * sr, -x * sr + y * cr
        tags.append(occ.addPoint(x0 + xr, y0 + yr, z))
    te = tags[0]
    sp = occ.addSpline(tags + [te])
    return occ.addWire([sp])


def wing(t, c, z0, z1, x0=0.0, y0=0.0, rot=0.0):
    w0 = airfoil_wire(naca00(t, c), z0, x0, y0, rot)
    w1 = airfoil_wire(naca00(t, c), z1, x0, y0, rot)
    return occ.addThruSections([w0, w1], makeSolid=True, makeRuled=True)[0][1]


if a.shape == 'ahmed':
    L, W, H, r, sl, ang = 1.044, 0.389, 0.288, 0.1, 0.222, 25.0
    box = occ.addBox(0, -W / 2, 0, L, W, H)
    occ.synchronize()
    # round the front edges: the four edges of the face x = 0 and the two longitudinal top/bottom front edges are left sharp except those
    front = [e[1] for e in gmsh.model.getEntitiesInBoundingBox(-1e-6, -W, -1e-6, 1e-6, W, H + 1e-6, 1)]
    occ.fillet([box], front, [r])
    # rear slant: a prism (side profile extruded across the width) removing everything above the plane through (L - sl, H) at ang
    dz = (sl + 0.05) * math.tan(math.radians(ang))
    q = [occ.addPoint(L - sl, -W, H), occ.addPoint(L + 0.05, -W, H - dz), occ.addPoint(L + 0.05, -W, H + 0.1), occ.addPoint(L - sl, -W, H + 0.1)]
    ln = [occ.addLine(q[i], q[(i + 1) % 4]) for i in range(4)]
    sf = occ.addPlaneSurface([occ.addCurveLoop(ln)])
    ext = occ.extrude([(2, sf)], 0, 2 * W, 0)
    cut = [e for e in ext if e[0] == 3]
    occ.cut([(3, box)], cut)
elif a.shape == 'junction':
    R, Lf = 0.08, 1.2
    body = occ.addCylinder(R, 0, 0, Lf - 0.25 - R, 0, 0, R)
    nose = occ.addSphere(R, 0, 0, R)
    tail = occ.addCone(Lf - 0.25, 0, 0, 0.25, 0, 0, R, 0.02)
    # wing: span along y (z of the section builder), chord along x, thickness along z: build in (x, y=thickness, z=span) then rotate
    w = wing(0.12, 0.3, -0.5, 0.5, x0=0.0, y0=0.0)
    occ.rotate([(3, w)], 0, 0, 0, 1, 0, 0, math.radians(-90))
    occ.translate([(3, w)], 0.4, 0, 0)
    occ.fuse([(3, body)], [(3, nose), (3, tail), (3, w)])
elif a.shape == 'slat':
    c, cs = 0.5, 0.08
    main = wing(0.12, c, -0.3, 0.3)
    # slat: ahead of the main LE, gap measured between the slat TE and the main LE, slat nose-down 20 deg, slightly below the chord line
    g = a.gap * c
    slat = wing(0.10, cs, -0.3, 0.3, x0=-(cs + g), y0=-0.01, rot=20.0)
    occ.rotate([(3, main), (3, slat)], 0, 0, 0, 1, 0, 0, math.radians(-90))
elif a.shape == 'cylinder':
    occ.addCylinder(0, 0, 0, 0.6, 0, 0, 0.1)
occ.synchronize()
gmsh.option.setNumber('Mesh.MeshSizeMax', a.h)
gmsh.option.setNumber('Mesh.MeshSizeMin', a.h / 4)
gmsh.option.setNumber('Mesh.MeshSizeFromCurvature', 12)
gmsh.model.mesh.generate(2)
gmsh.write(a.out if a.out.endswith('.stl') else a.out + '.stl')
gmsh.finalize()

# binary check: closed edges (every edge shared by exactly two triangles)
raw = open(a.out, 'rb').read()
if raw[:5] == b'solid':
    import re
    v = np.array(re.findall(rb'vertex\s+(\S+)\s+(\S+)\s+(\S+)', raw), dtype=float).reshape(-1, 3, 3)
    with open(a.out, 'wb') as f:  # rewrite as binary STL
        f.write(b'shape_gen_v4'.ljust(80, b' ') + struct.pack('<I', len(v)))
        for t in v:
            n = np.cross(t[1] - t[0], t[2] - t[0]); n = n / (np.linalg.norm(n) + 1e-300)
            f.write(struct.pack('<12fH', *n, *t.ravel(), 0))
    tri = v
else:
    n = struct.unpack('<I', raw[80:84])[0]
    tri = np.frombuffer(raw[84:84 + 50 * n], dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]))['v'].astype(float)
key = np.round(tri.reshape(-1, 3), 9); _, vid = np.unique(key, axis=0, return_inverse=True); vid = vid.reshape(-1, 3)
from collections import Counter
ec = Counter()
for t in vid:
    for i in range(3):
        e = (t[i], t[(i + 1) % 3]); ec[(min(e), max(e))] += 1
open_e = sum(1 for k, c in ec.items() if c != 2)
vol = float(np.einsum('ij,ij->i', tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6)
print(json.dumps({'shape': a.shape, 'stl': a.out, 'tris': int(len(tri)), 'bad_edges': open_e, 'volume': vol,
                  'bbox': [tri.reshape(-1, 3).min(0).round(4).tolist(), tri.reshape(-1, 3).max(0).round(4).tolist()]}))
