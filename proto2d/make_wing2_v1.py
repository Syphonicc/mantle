#!/usr/bin/env python3
"""Second head-to-head geometry (not used during mantle development): NACA 4412 wing, chord 1, unswept, span 4 (both tips closed by
rounded caps: each tip section is revolved by 180 deg about its camber line, so the cap is smooth and the trailing edge stays sharp).
Closed-TE NACA 4-digit thickness (a4 = -0.1036). Writes a binary STL.
usage: make_wing2_v1.py OUT.stl [--n 120] [--ns 80] [--ncap 16]
"""
import argparse, struct
import numpy as np


def naca4(m, p, t, n):
    b = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))  # cosine spacing, LE and TE clustered
    yt = 5 * t * (0.2969 * np.sqrt(b) - 0.1260 * b - 0.3516 * b**2 + 0.2843 * b**3 - 0.1036 * b**4)
    yc = np.where(b < p, m / p**2 * (2 * p * b - b**2), m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * b - b**2))
    dy = np.where(b < p, 2 * m / p**2 * (p - b), 2 * m / (1 - p) ** 2 * (p - b))
    th = np.arctan(dy)
    return b, yc, yt, th


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--n', type=int, default=120)
    ap.add_argument('--ns', type=int, default=80)
    ap.add_argument('--ncap', type=int, default=16)
    a = ap.parse_args()
    x, yc, yt, th = naca4(0.04, 0.4, 0.12, a.n)
    half = 2.0
    tris = []
    # section point for camber station i and angle phi in [0, pi] (0 = upper surface, pi = lower) at spanwise position y, with
    # thickness scaled by s (s = 1 on the main span, cos-shaped on the caps)
    def pt(i, phi, y, s):
        r = yt[i] * s
        xu = x[i] - r * np.sin(th[i]) * np.cos(phi)
        zu = yc[i] + r * np.cos(th[i]) * np.cos(phi)
        return np.array([xu, y, zu])
    # main span: upper (phi=0) and lower (phi=pi) surfaces between y = -half .. half
    ys = np.linspace(-half, half, a.ns + 1)
    for phi, flip in [(0.0, False), (np.pi, True)]:
        for j in range(a.ns):
            for i in range(a.n - 1):
                p00, p10 = pt(i, phi, ys[j], 1), pt(i + 1, phi, ys[j], 1)
                p01, p11 = pt(i, phi, ys[j + 1], 1), pt(i + 1, phi, ys[j + 1], 1)
                t1, t2 = (p00, p10, p11), (p00, p11, p01)
                if flip:
                    t1, t2 = (p00, p11, p10), (p00, p01, p11)
                tris += [t1, t2]
    # caps: revolve the half-thickness about the camber line, y offset grows with the thickness (rounded tip of radius yt)
    for side in (1, -1):
        ph = np.linspace(0, np.pi, a.ncap + 1)
        def cp(i, k):
            r = yt[i]
            phi = ph[k]
            return np.array([x[i] - r * np.sin(th[i]) * np.cos(phi), side * (half + r * np.sin(phi)), yc[i] + r * np.cos(th[i]) * np.cos(phi)])
        for k in range(a.ncap):
            for i in range(a.n - 1):
                p00, p10, p01, p11 = cp(i, k), cp(i + 1, k), cp(i, k + 1), cp(i + 1, k + 1)
                t1, t2 = (p00, p11, p10), (p00, p01, p11)
                if side < 0:
                    t1, t2 = (p00, p10, p11), (p00, p11, p01)
                for t in (t1, t2):
                    if np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0])) > 1e-14:
                        tris.append(t)
    # orient every triangle outward: away from the camber line point at its chord station (clamped to the span)
    def camber(xq):
        return np.interp(xq, x, yc)
    out = []
    for t in tris:
        t = [np.asarray(v, float) for v in t]
        c = (t[0] + t[1] + t[2]) / 3
        ref = np.array([c[0], np.clip(c[1], -half, half), camber(np.clip(c[0], 0, 1))])
        n = np.cross(t[1] - t[0], t[2] - t[0])
        out.append((t[0], t[2], t[1]) if np.dot(n, c - ref) < 0 else tuple(t))
    tris = out
    # consistent winding by propagation over shared edges (positions welded), then outward by the sign of the enclosed volume
    key = lambda v: tuple(np.round(v, 12))
    T = [[key(v) for v in t] for t in tris]
    edges = {}
    for i, t in enumerate(T):
        for k in range(3):
            edges.setdefault(frozenset((t[k], t[(k + 1) % 3])), []).append(i)
    flip = [None] * len(T)
    for s0 in range(len(T)):
        if flip[s0] is not None:
            continue
        flip[s0] = False
        stack = [s0]
        while stack:
            i = stack.pop()
            t = T[i][::-1] if flip[i] else T[i]
            for k in range(3):
                a_, b_ = t[k], t[(k + 1) % 3]
                for j in edges[frozenset((a_, b_))]:
                    if j == i or flip[j] is not None:
                        continue
                    u = T[j]
                    same = any(u[m] == a_ and u[(m + 1) % 3] == b_ for m in range(3))
                    flip[j] = same  # a neighbour must traverse the shared edge in the opposite direction
                    stack.append(j)
    tris = [(t[0], t[2], t[1]) if f else t for t, f in zip(tris, flip)]
    vol = sum(np.dot(t[0], np.cross(t[1], t[2])) for t in tris) / 6
    if vol < 0:
        tris = [(t[0], t[2], t[1]) for t in tris]
    with open(a.out, 'wb') as f:
        f.write(b'NACA 4412 wing AR4 rounded tips (mantle head-to-head)'.ljust(80, b' '))
        f.write(struct.pack('<I', len(tris)))
        for t in tris:
            n = np.cross(t[1] - t[0], t[2] - t[0])
            n = n / (np.linalg.norm(n) or 1)
            f.write(struct.pack('<12fH', *n, *t[0], *t[1], *t[2], 0))
    print(len(tris), 'triangles')


if __name__ == '__main__':
    main()
