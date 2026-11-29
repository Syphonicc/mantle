#!/usr/bin/env python3
"""Head-to-head: cfMesh (cartesianMesh, in OpenFOAM ESI) on an STL with the same sizing as a mantle run.

The body STL is rewritten as ASCII with solid name `body`; `surfaceGenerateBoundingBox` adds a farfield box (cube of side F * body length) so
cfMesh meshes the exterior. meshDict: maxCellSize = h 2^L (far field), localRefinement body cellSize h, boundaryLayers on `body` with nLayers N,
thicknessRatio r, maxFirstLayerThickness dy0 (cfMesh's documented layer controls). Serial. Then checkMesh.
Prints one JSON line: cells, time, checkMesh result.
usage: h2h_cfmesh_m6_v1.py STL OUTDIR --h H --dy0 D --layers N [--growth R] [--farfield F] [--level L]
"""
import argparse, json, os, re, shutil, subprocess, time
import numpy as np

BASHRC = '/usr/lib/openfoam/openfoam2512/etc/bashrc'
HDR = 'FoamFile\n{{\n    version 2.0;\n    format ascii;\n    class dictionary;\n    object {};\n}}\n\n'


def read_stl(path):
    with open(path, 'rb') as f:
        data = f.read()
    if data[:5] == b'solid' and b'facet' in data[:400]:
        v = np.array(re.findall(rb'vertex\s+(\S+)\s+(\S+)\s+(\S+)', data), dtype=float)
    else:
        n = int(np.frombuffer(data[80:84], dtype='<u4')[0])
        rec = np.frombuffer(data[84:84 + 50 * n], dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]))
        v = rec['v'].reshape(-1, 3).astype(float)
    return v.reshape(-1, 3, 3)


def sh(cmd, cwd, log):
    t = time.time()
    with open(os.path.join(cwd, log), 'w') as f:
        rc = subprocess.call(['bash', '-c', f'source {BASHRC} >/dev/null 2>&1; {cmd}'], cwd=cwd, stdout=f, stderr=subprocess.STDOUT)
    return rc, time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stl')
    ap.add_argument('out')
    ap.add_argument('--h', type=float, required=True)
    ap.add_argument('--dy0', type=float, required=True)
    ap.add_argument('--layers', type=int, required=True)
    ap.add_argument('--growth', type=float, default=1.2)
    ap.add_argument('--farfield', type=float, default=5.0)
    ap.add_argument('--level', type=int, default=6)
    a = ap.parse_args()
    t = read_stl(a.stl)
    lo, hi = t.reshape(-1, 3).min(axis=0), t.reshape(-1, 3).max(axis=0)
    L = float((hi - lo).max())
    pad = 0.5 * (a.farfield * L - (hi - lo))
    case = os.path.abspath(a.out)
    if os.path.exists(case):
        shutil.rmtree(case)
    os.makedirs(os.path.join(case, 'system'))
    os.makedirs(os.path.join(case, 'constant'))
    with open(os.path.join(case, 'body.stl'), 'w') as f:
        f.write('solid body\n')
        for tri in t:
            n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            n = n / (np.linalg.norm(n) or 1.0)
            f.write(f' facet normal {n[0]:e} {n[1]:e} {n[2]:e}\n  outer loop\n')
            for p in tri:
                f.write(f'   vertex {p[0]:.9e} {p[1]:.9e} {p[2]:.9e}\n')
            f.write('  endloop\n endfacet\n')
        f.write('endsolid body\n')
    w = lambda p, name, body: open(os.path.join(case, p), 'w').write(HDR.format(name) + body)
    w('system/controlDict', 'controlDict', 'application cartesianMesh;\nstartFrom startTime;\nstartTime 0;\nstopAt endTime;\nendTime 1;\ndeltaT 1;\nwriteControl timeStep;\nwriteInterval 1;\nwritePrecision 15;\nwriteFormat ascii;\n')
    w('system/fvSchemes', 'fvSchemes', 'ddtSchemes { default steadyState; }\ngradSchemes { default Gauss linear; }\ndivSchemes { default none; }\nlaplacianSchemes { default Gauss linear corrected; }\ninterpolationSchemes { default linear; }\nsnGradSchemes { default corrected; }\n')
    w('system/fvSolution', 'fvSolution', 'solvers {}\n')
    times = {}
    rc, times['bbox'] = sh(f'surfaceGenerateBoundingBox body.stl domain.stl {pad[0]} {pad[0]} {pad[1]} {pad[1]} {pad[2]} {pad[2]}', case, 'log.bbox')
    if rc != 0:
        print(json.dumps({'mesher': 'cfMesh', 'error': 'bbox'}))
        return
    b = a.h * 2 ** a.level
    w('system/meshDict', 'meshDict', f'''surfaceFile "domain.stl";
maxCellSize {b};
localRefinement {{ body {{ cellSize {a.h}; }} }}
boundaryLayers
{{
    patchBoundaryLayers {{ body {{ nLayers {a.layers}; thicknessRatio {a.growth}; maxFirstLayerThickness {a.dy0}; allowDiscontinuity 0; }} }}
    optimiseLayer 1;
}}
''')
    rc, times['cartesianMesh'] = sh('cartesianMesh', case, 'log.cartesianMesh')
    if rc != 0:
        print(json.dumps({'mesher': 'cfMesh', 'error': 'cartesianMesh', 'times': times, 'tail': open(os.path.join(case, 'log.cartesianMesh')).read()[-400:]}))
        return
    rc, times['checkMesh'] = sh('checkMesh', case, 'log.checkMesh')
    cm = open(os.path.join(case, 'log.checkMesh')).read()
    cells = int(re.search(r'cells:\s+(\d+)', cm).group(1))
    nonortho = re.search(r'non-orthogonality Max:\s*([\d.]+)', cm)
    skew = re.search(r'Max skewness = ([\d.]+)', cm)
    patches = re.findall(r'^\s{4}(\S+)\s+\d+\s+\d+\s+ok', cm, re.M)
    print(json.dumps({'mesher': 'cfMesh', 'cells': cells, 'mesh_ok': 'Mesh OK' in cm, 'failed': re.findall(r'\*\*\*([^\n]*)', cm),
                      'nonortho_max': float(nonortho.group(1)) if nonortho else None, 'skew_max': float(skew.group(1)) if skew else None, 'times': times}))


if __name__ == '__main__':
    main()
