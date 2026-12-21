#!/usr/bin/env python3
"""Rotate a binary STL by +90 deg about z: (x, y, z) -> (-y, x, z) (proper rotation, winding kept). usage: rotz90_stl_v1.py IN.stl OUT.stl"""
import sys, numpy as np
raw = open(sys.argv[1], 'rb').read(); n = int(np.frombuffer(raw[80:84], '<u4')[0])
dt = np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')])
t = np.frombuffer(raw[84:84 + 50 * n], dt).copy()
for f in ('v', 'n'):
    x, y = t[f][..., 0].copy(), t[f][..., 1].copy(); t[f][..., 0] = -y; t[f][..., 1] = x
open(sys.argv[2], 'wb').write(raw[:84] + t.tobytes())
