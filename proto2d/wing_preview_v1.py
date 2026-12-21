#!/usr/bin/env python3
"""Shaded preview grid of binary STL wings (matplotlib). usage: wing_preview_v1.py OUT.png A.stl B.stl ..."""
import sys, struct, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
fs = sys.argv[2:]; n = len(fs); cols = 3; rows = (n + cols - 1) // cols
fig = plt.figure(figsize=(5 * cols, 3.6 * rows))
for k, f in enumerate(fs):
    b = open(f, 'rb').read(); m = struct.unpack('<I', b[80:84])[0]
    T = np.frombuffer(b[84:84 + 50 * m], dtype=np.dtype([('n', '<3f4'), ('v', '<9f4'), ('a', '<u2')]))
    V = T['v'].reshape(-1, 3, 3).astype(float); N = T['n'].astype(float)
    sh = 0.35 + 0.65 * np.clip(N @ np.array([0.3, -0.4, 0.86]), 0, 1)
    ax = fig.add_subplot(rows, cols, k + 1, projection='3d')
    ax.add_collection3d(Poly3DCollection(V, facecolors=plt.cm.Greys(0.25 + 0.6 * sh), linewidths=0))
    lo, hi = V.reshape(-1, 3).min(0), V.reshape(-1, 3).max(0); c = (lo + hi) / 2; r = (hi - lo).max() / 2
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
    ax.view_init(28, -60); ax.set_axis_off(); ax.set_title(f.split('/')[-1][:-4])
plt.tight_layout(); plt.savefig(sys.argv[1], dpi=70)
