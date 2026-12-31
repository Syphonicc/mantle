#!/usr/bin/env python3
"""Regression checks for optional rectangular domains (no OpenFOAM needed)."""
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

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

    def test_defaults_reproduce_v7(self):
        for geom in ('airfoil', 'twoelement'):
            for version in ('v7', 'v8'):
                result = run(version, self.tmp / version / geom, '--geom', geom)
                self.assertEqual(result.returncode, 0, result.stderr)
            for name in FILES:
                self.assertEqual((self.tmp / 'v7' / geom / name).read_bytes(),
                                 (self.tmp / 'v8' / geom / name).read_bytes(), f'{geom}: {name}')

    def test_rectangle(self):
        case = self.tmp / 'rect'
        result = run('v8', case, '--geom', 'airfoil', '--bounds', '-4', '8', '-4', '4',
                     '--domain', '4', '--lmin', '3', '--lmax', '9')
        self.assertEqual(result.returncode, 0, result.stderr)
        info = json.loads((case / 'sfhm_info.json').read_text())
        self.assertEqual(info['bad_bl_cells'], 0)
        self.assertEqual(info['shell_retries'], [])
        points = (case / 'constant/polyMesh/points').read_text()
        xyz = np.array(re.findall(r'^\((\S+) (\S+) (\S+)\)$', points, re.M), float)
        np.testing.assert_allclose(xyz.min(0)[:2], [-4, -4])
        np.testing.assert_allclose(xyz.max(0)[:2], [8, 4])
        patches = boundary(case)
        self.assertEqual(list(patches), ['wall', 'inlet', 'outlet', 'top', 'bottom', 'frontAndBack'])
        self.assertTrue(all(count > 0 for _, count in patches.values()))

    def test_rejects_insufficient_shell_clearance(self):
        for xmin in (-0.01, -0.02):
            with self.subTest(xmin=xmin):
                result = run('v8', self.tmp / 'bad', '--geom', 'airfoil', '--domain', '4', '--lmax', '9',
                             '--bounds', str(xmin), str(xmin + 12), '-4', '4')
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('xmin clearance', result.stderr)
                self.assertIn('0.035625', result.stderr)

    def test_rejects_unusable_bounds(self):
        for bounds, message in ((('-4', '7', '-4', '4'), 'whole multiple'), (('0', '8', '-4', '4'), 'enclose')):
            result = run('v8', self.tmp / 'bad', '--geom', 'airfoil', '--domain', '4', '--bounds', *bounds)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(message, result.stderr)


if __name__ == '__main__':
    unittest.main()
