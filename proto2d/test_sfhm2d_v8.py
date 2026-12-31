#!/usr/bin/env python3
"""Tests for the v8 options. Run: python3 test_sfhm2d_v8.py  (a few minutes, no OpenFOAM needed)."""
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sfhm2d_v8 import load_bodies

HERE = Path(__file__).resolve().parent
FILES = ['constant/polyMesh/' + n for n in ('points', 'faces', 'owner', 'neighbour', 'boundary')] + \
        ['system/' + n for n in ('controlDict', 'fvSchemes', 'fvSolution')]


def run(version, out, *args):
    return subprocess.run([sys.executable, str(HERE / f'sfhm2d_{version}.py'), '--out', str(out), *args],
                          capture_output=True, text=True)


def boundary(case):
    text = (case / 'constant/polyMesh/boundary').read_text()
    return {m[0]: (m[1], int(m[2])) for m in re.findall(r'(\w+)\s*\{\s*type (\w+);\s*nFaces (\d+);', text)}


class V8(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def body_file(self, name, cx, radius):
        t = np.linspace(0, 2 * np.pi, 120, endpoint=False)
        path = self.tmp / f'{name}.dat'
        np.savetxt(path, np.c_[cx + radius * np.cos(t), radius * np.sin(t)], header=name, comments='')
        return path

    def test_rectangle_body_patches_and_merged_farfield(self):
        spec = f"left={self.body_file('left', 0.0, 0.2)},right={self.body_file('right', 0.8, 0.1)}"
        case = self.tmp / 'rect'
        result = run('v8', case, '--geom', spec, '--bounds', '-4', '8', '-4', '4', '--domain', '4', '--lmin', '3',
                     '--lmax', '9', '--body-patches', '--farfield-patch', 'inout', '--sides', 'symmetry')
        self.assertEqual(result.returncode, 0, result.stderr)
        points = (case / 'constant/polyMesh/points').read_text()
        xyz = np.array(re.findall(r'^\((\S+) (\S+) (\S+)\)$', points, re.M), float)
        np.testing.assert_allclose(xyz.min(0)[:2], [-4, -4])
        np.testing.assert_allclose(xyz.max(0)[:2], [8, 4])
        patches = boundary(case)
        self.assertEqual(list(patches), ['left', 'right', 'sym', 'inout'])
        self.assertEqual([patches[n][0] for n in patches], ['wall', 'wall', 'symmetry', 'patch'])
        self.assertGreaterEqual(patches['inout'][1], 2 * (24 + 16))   # cells of at most 0.5 m on 12 x 8 m
        self.assertGreater(min(patches['left'][1], patches['right'][1]), 0)
        self.assertEqual(patches['sym'][1], 2 * json.loads((case / 'sfhm_info.json').read_text())['n_cells'])
        self.assertIn('patches (left right)', (case / 'system/controlDict').read_text())

    def test_valid_closed_loop(self):
        path = self.tmp / 'loop.dat'
        path.write_text('triangle\n3 3\n4 3\n4 4\n3 3\n')
        np.testing.assert_array_equal(load_bodies(f'foil={path}')['foil'], [[3, 3], [4, 3], [4, 4]])

    def test_rejects_invalid_bodies(self):
        path = self.tmp / 'bad.dat'
        for data, message in [
            ('3. 3.\n\n0 0\n0.5 0.1\n1 0\n\n0 0\n0.5 -0.1\n1 0', 'Lednicer'),
            ('0 0\n1 0\n0 0', 'three distinct'),
            ('0 0', 'three distinct'),
            ('0 0\nnan 1\n1 0', 'finite x y'),
            ('1\n2\n3', 'finite x y'),
        ]:
            with self.subTest(data=data):
                path.write_text('title\n' + data + '\n')
                with self.assertRaisesRegex(ValueError, message):
                    load_bodies(f'foil={path}')

    def test_rejects_patch_collision(self):
        spec = f"inlet={self.body_file('inlet', 0.0, 0.2)}"
        result = run('v8', self.tmp / 'bad', '--geom', spec, '--body-patches')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('body patch names', result.stderr)


if __name__ == '__main__':
    unittest.main()
