#!/usr/bin/env python3
"""Parametric wing generator: closed, watertight full-span wing (both halves in one surface, no root seam) as a binary STL.

Sections: NACA 4-digit (cosine spacing) or NACA 5-digit 230xx. Planform: span, root chord, taper, LE sweep, dihedral, twist (linear,
about the quarter chord). Trailing edge sharp (closed NACA thickness) or blunt (finite base, --te-thick as a fraction of the chord).
Tip: flat cap, rounded (half-round about the camber line) or a blended winglet (cant / height / taper) followed by a flat cap.

usage: wing_gen_v1.py OUT.stl [--naca 0012] [--span 2.4] [--chord 0.8] [--taper 0.56] [--sweep 30] [--dihedral 0] [--twist 0]
                       [--te sharp|blunt] [--te-thick 0.005] [--tip flat|round|winglet] [--wl-cant 75] [--wl-height 0.1] [--wl-taper 0.4]
                       [--nc 70] [--ns 30] [--json]
Prints a one-line JSON summary (triangles, area, volume, closed edges check).
"""
import argparse, json, math, struct, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('out')
ap.add_argument('--naca', default='0012')
ap.add_argument('--span', type=float, default=2.4, help='full span (tip to tip)')
ap.add_argument('--chord', type=float, default=0.8, help='root chord')
ap.add_argument('--taper', type=float, default=0.56)
ap.add_argument('--sweep', type=float, default=30.0, help='leading-edge sweep (deg)')
ap.add_argument('--dihedral', type=float, default=0.0)
ap.add_argument('--twist', type=float, default=0.0, help='tip twist relative to the root (deg, negative = washout)')
ap.add_argument('--te', choices=['sharp', 'blunt'], default='sharp')
ap.add_argument('--te-thick', type=float, default=0.005, help='blunt TE base height / local chord')
ap.add_argument('--tip', choices=['flat', 'round', 'winglet'], default='flat')
ap.add_argument('--wl-cant', type=float, default=75.0, help='winglet cant from the horizontal (deg)')
ap.add_argument('--wl-height', type=float, default=0.1, help='winglet height / full span')
ap.add_argument('--wl-taper', type=float, default=0.4, help='winglet tip chord / wing tip chord')
ap.add_argument('--nc', type=int, default=70, help='points per airfoil side')
ap.add_argument('--ns', type=int, default=30, help='sections per half span')
a = ap.parse_args()


def airfoil(code, n, te, te_thick):
    """Upper and lower surfaces (x/c, z/c) from LE (x=0) to TE (x=1), n points each, same x stations."""
    b = np.linspace(0.0, math.pi, n)
    x = 0.5 * (1.0 - np.cos(b))
    t = int(code[-2:]) / 100.0
    a4 = -0.1036 if te == 'sharp' else -0.1015
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 + a4 * x**4)
    if te == 'blunt':
        yt = yt - yt[-1] * x + 0.5 * te_thick * x  # base height te_thick at x=1
    yc = np.zeros_like(x); dy = np.zeros_like(x)
    if len(code) == 4:
        m, p = int(code[0]) / 100.0, int(code[1]) / 10.0
        if m > 0:
            f = x < p
            yc[f] = m / p**2 * (2 * p * x[f] - x[f]**2); dy[f] = 2 * m / p**2 * (p - x[f])
            yc[~f] = m / (1 - p)**2 * (1 - 2 * p + 2 * p * x[~f] - x[~f]**2); dy[~f] = 2 * m / (1 - p)**2 * (p - x[~f])
    elif len(code) == 5 and code[:3] == '230':
        r, k1 = 0.2025, 15.957
        f = x < r
        yc[f] = k1 / 6 * (x[f]**3 - 3 * r * x[f]**2 + r**2 * (3 - r) * x[f]); dy[f] = k1 / 6 * (3 * x[f]**2 - 6 * r * x[f] + r**2 * (3 - r))
        yc[~f] = k1 * r**3 / 6 * (1 - x[~f]); dy[~f] = -k1 * r**3 / 6
    else:
        sys.exit(f'unsupported NACA code {code}')
    th = np.arctan(dy)
    up = np.c_[x - yt * np.sin(th), yc + yt * np.cos(th)]
    lo = np.c_[x + yt * np.sin(th), yc - yt * np.cos(th)]
    if te == 'sharp':
        up[-1] = lo[-1] = [1.0, yc[-1]]
    up[0] = lo[0] = [0.0, 0.0]
    return up, lo


up, lo = airfoil(a.naca, a.nc, a.te, a.te_thick)
semi = 0.5 * a.span
ct = a.chord * a.taper
tsw, tdi = math.tan(math.radians(a.sweep)), math.radians(a.dihedral)

# span stations along the half wing: (le_x, y, z, chord, twist_deg, roll_deg) ; cosine clustering towards the tip
eta = np.sin(np.linspace(0, 0.5 * math.pi, a.ns + 1))
st = [(semi * e * tsw, semi * e * math.cos(tdi), semi * e * math.sin(tdi), a.chord + (ct - a.chord) * e, a.twist * e, a.dihedral) for e in eta]
if a.tip == 'winglet':
    # blend: circular arc in the y-z plane from the wing dihedral to the cant angle, then a straight canted part
    h = a.wl_height * a.span
    rb = 0.35 * h
    phi0, phi1 = tdi, math.radians(a.wl_cant)
    x0, y0, z0, c0, tw0, _ = st[-1]
    nb, nl = 8, 8
    arc = rb * (phi1 - phi0)
    straight = max(h - rb * (math.sin(phi1) - math.sin(phi0)), 0.2 * h) / math.sin(phi1)
    tot = arc + straight
    cy, cz = y0 - rb * math.sin(phi0), z0 + rb * math.cos(phi0)
    for k in range(1, nb + nl + 1):
        if k <= nb:
            ph = phi0 + (phi1 - phi0) * k / nb
            y, z, s = cy + rb * math.sin(ph), cz - rb * math.cos(ph), rb * (ph - phi0)
        else:
            s2 = straight * (k - nb) / nl
            y, z, ph, s = cy + rb * math.sin(phi1) + s2 * math.cos(phi1), cz - rb * math.cos(phi1) + s2 * math.sin(phi1), phi1, arc + s2
        f = s / tot
        c = c0 * (1 + (a.wl_taper - 1) * f)
        st.append((x0 + (c0 - c) + s * tsw * 0.5, y, z, c, tw0, math.degrees(ph)))


def section(le_x, y, z, c, tw, roll, side):
    """3D loop of one section: TE(upper) -> upper -> LE -> lower -> TE(lower). side = +1 / -1 (mirror)."""
    loop2 = np.r_[up[::-1], lo[1:]]  # from TE upper to LE to TE lower
    if a.te == 'sharp':
        loop2 = loop2[:-1]  # TE once
    xs = loop2[:, 0] * c
    zs = loop2[:, 1] * c
    # twist about the quarter chord (nose up positive)
    t = math.radians(tw)
    xq = 0.25 * c
    xr = xq + (xs - xq) * math.cos(t) + zs * math.sin(t)
    zr = -(xs - xq) * math.sin(t) + zs * math.cos(t)
    r = math.radians(roll)
    P = np.c_[le_x + xr, side * (y - zr * math.sin(r)), z + zr * math.cos(r)]
    return P


verts, vid = [], {}


def vi(p):
    k = tuple(np.round(p, 10) + 0.0)
    if k not in vid:
        vid[k] = len(verts); verts.append(k)
    return vid[k]


secs = [section(*s, side=-1) for s in st[::-1]] + [section(*s, side=+1) for s in st[1:]]
idx = [[vi(p) for p in S] for S in secs]
tris = []
M = len(idx[0])
for s in range(len(idx) - 1):
    A, B = idx[s], idx[s + 1]
    for i in range(M):
        j = (i + 1) % M
        tris += [(A[i], A[j], B[j]), (A[i], B[j], B[i])]


n_ = a.nc


def u_at(i):
    """loop index of the upper point at chord station i (0 = LE ... n-1 = TE)"""
    return n_ - 1 - i


def l_at(i):
    return 0 if (a.te == 'sharp' and i == n_ - 1) else n_ - 1 + i


body_de = set()
for t in tris:
    for k in range(3):
        body_de.add((t[k], t[(k + 1) % 3]))


def orient(cap_tris):
    """flip the cap if it runs along a body edge in the same direction (consistent winding with the sides)"""
    for t in cap_tris:
        for k in range(3):
            if (t[k], t[(k + 1) % 3]) in body_de:
                return [x[::-1] for x in cap_tris]
    return cap_tris


def flat_cap(S):
    out = []
    for i in range(n_ - 1):
        q = (S[u_at(i)], S[u_at(i + 1)], S[l_at(i + 1)], S[l_at(i)])
        out += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
    return orient([t for t in out if len(set(t)) == 3])


def round_cap(S, P, outward):
    """half-round tip about the camber line: an arc from each upper point over the tip to the lower point of the same station"""
    K = 10
    rows = []
    for i in range(n_):
        U, L = P[u_at(i)], P[l_at(i)]
        C = 0.5 * (U + L); r = 0.5 * np.linalg.norm(U - L)
        e = (U - C) / r if r > 1e-12 else np.zeros(3)
        row = [vi(C + r * (math.cos(th) * e + math.sin(th) * outward)) for th in np.linspace(0, math.pi, K + 1)]
        row[0], row[-1] = S[u_at(i)], S[l_at(i)]
        rows.append(row)
    out = []
    for i in range(n_ - 1):
        R0, R1 = rows[i], rows[i + 1]
        for k in range(K):
            out += [(R0[k], R0[k + 1], R1[k + 1]), (R0[k], R1[k + 1], R1[k])]
    out = orient([t for t in out if len(set(t)) == 3])
    if a.te == 'blunt':
        # the TE arc and the straight base edge enclose a half disc: fan from the upper TE point, wound against the arc strip
        R = rows[-1]
        fan = [(R[0], R[k + 1], R[k]) for k in range(1, K)]
        de = {(t[k], t[(k + 1) % 3]) for t in out for k in range(3)} | body_de
        if any((t[k], t[(k + 1) % 3]) in de for t in fan for k in range(3)):
            fan = [t[::-1] for t in fan]
        out += fan
    return out


if a.tip == 'round':
    r_ = math.radians(st[-1][5])
    tris += round_cap(idx[0], secs[0], np.array([0.0, -math.cos(r_), math.sin(r_)]))
    tris += round_cap(idx[-1], secs[-1], np.array([0.0, math.cos(r_), math.sin(r_)]))
else:
    tris += flat_cap(idx[0])
    tris += flat_cap(idx[-1])

V = np.array(verts)
T = np.array([t for t in tris if len(set(t)) == 3])
# orientation: consistent winding by construction up to a global sign; fix with the signed volume
p0, p1, p2 = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
vol = np.einsum('ij,ij->i', p0, np.cross(p1, p2)).sum() / 6.0
if vol < 0:
    T = T[:, ::-1]; vol = -vol
# closed check: every undirected edge used exactly twice, every directed edge once
from collections import Counter
de = Counter()
for t in T:
    for k in range(3):
        de[(t[k], t[(k + 1) % 3])] += 1
und = Counter()
for (i, j), c in de.items():
    und[(min(i, j), max(i, j))] += c
open_e = sum(1 for c in und.values() if c != 2)
flip_e = sum(1 for c in de.values() if c != 1)
p0, p1, p2 = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
area = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1).sum()
with open(a.out, 'wb') as f:
    f.write(b'wing_gen_v1'.ljust(80, b' ')); f.write(struct.pack('<I', len(T)))
    N = np.cross(p1 - p0, p2 - p0); N /= np.linalg.norm(N, axis=1)[:, None] + 1e-300
    for k in range(len(T)):
        f.write(struct.pack('<12fH', *N[k], *p0[k], *p1[k], *p2[k], 0))
print(json.dumps({'stl': a.out, 'tris': int(len(T)), 'area': round(float(area), 6), 'volume': round(float(vol), 8), 'open_edges': open_e, 'bad_winding_edges': flip_e,
                  'bbox': [V.min(0).round(4).tolist(), V.max(0).round(4).tolist()]}))
