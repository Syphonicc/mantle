#!/usr/bin/env python3
"""Mirror a binary STL through the plane y = 0 (reverses the winding so normals stay outward). usage: mirror_stl_v1.py IN.stl OUT.stl"""
import sys, numpy as np
raw = open(sys.argv[1], 'rb').read(); n = int(np.frombuffer(raw[80:84], '<u4')[0])
dt = np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')])
t = np.frombuffer(raw[84:84 + 50 * n], dt).copy()
t['v'][:, :, 1] *= -1; t['n'][:, 1] *= -1; t['v'] = t['v'][:, ::-1, :]
open(sys.argv[2], 'wb').write(raw[:84] + t.tobytes())
