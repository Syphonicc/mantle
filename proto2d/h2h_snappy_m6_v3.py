#!/usr/bin/env python3
"""Head-to-head v3 (v2 + fvSolution cellDisplacement solver for the displacementMotionSolver shrinker): snappyHexMesh with tunable layer settings (for a tuning sweep), same sizing as a mantle run (surface size h, layers N,
first height dy0, growth r). v2 options: --relative F (relativeSizes true, finalLayerThickness F, expansionRatio r: the common practice),
--feature-angle A, --shrinker displacementMotionSolver (ESI mesh shrinker), --relaxed N (nRelaxedIter with relaxed quality),
--medial R (maxThicknessToMedialRatio), --layer-iter N, --tag T.

Settings follow the OpenFOAM motorBike tutorial (the usual starting point users take), with the layer block in absolute sizes:
blockMesh background of cell b = h 2^L around the body (cube of side F * body length), surface refinement level L (cell size h at the wall),
feature-edge refinement at level L, nCellsBetweenLevels 3; addLayers with firstLayerThickness dy0, expansionRatio r, nSurfaceLayers N,
relativeSizes false. Serial run. Then checkMesh and the snappy layer report.
Prints one JSON line: cells, times, checkMesh failures, snappy layer coverage (from its own report).
usage: h2h_snappy_m6_v1.py STL OUTDIR --h H --dy0 D --layers N [--growth R] [--farfield F] [--level L] [--np P]
"""
import argparse, json, os, re, shutil, subprocess, time
import numpy as np

BASHRC = '/usr/lib/openfoam/openfoam2512/etc/bashrc'
HDR = 'FoamFile\n{{\n    version 2.0;\n    format ascii;\n    class dictionary;\n    object {};\n}}\n\n'


def stl_bbox(path):
    with open(path, 'rb') as f:
        data = f.read()
    if data[:5] == b'solid' and b'facet' in data[:400]:
        v = np.array(re.findall(rb'vertex\s+(\S+)\s+(\S+)\s+(\S+)', data), dtype=float)
    else:
        n = int(np.frombuffer(data[80:84], dtype='<u4')[0])
        rec = np.frombuffer(data[84:84 + 50 * n], dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]))
        v = rec['v'].reshape(-1, 3).astype(float)
    return v.min(axis=0), v.max(axis=0)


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
    ap.add_argument('--np', type=int, default=1)
    ap.add_argument('--relative', type=float, default=0.0)
    ap.add_argument('--feature-angle', type=float, default=60.0)
    ap.add_argument('--shrinker', default='')
    ap.add_argument('--relaxed', type=int, default=0)
    ap.add_argument('--medial', type=float, default=0.3)
    ap.add_argument('--layer-iter', type=int, default=50)
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    lo, hi = stl_bbox(a.stl)
    L = float((hi - lo).max())
    c = 0.5 * (lo + hi)
    b = a.h * 2 ** a.level
    n = max(2, int(np.ceil(a.farfield * L / b)))
    side = n * b
    o = c - 0.5 * side
    case = os.path.abspath(a.out)
    if os.path.exists(case):
        shutil.rmtree(case)
    os.makedirs(os.path.join(case, 'constant', 'triSurface'))
    os.makedirs(os.path.join(case, 'system'))
    shutil.copy(a.stl, os.path.join(case, 'constant', 'triSurface', 'body.stl'))
    w = lambda p, name, body: open(os.path.join(case, p), 'w').write(HDR.format(name) + body)
    w('system/controlDict', 'controlDict', 'application snappyHexMesh;\nstartFrom startTime;\nstartTime 0;\nstopAt endTime;\nendTime 1;\ndeltaT 1;\nwriteControl timeStep;\nwriteInterval 1;\nwritePrecision 15;\nwriteFormat ascii;\n')
    w('system/fvSchemes', 'fvSchemes', 'ddtSchemes { default steadyState; }\ngradSchemes { default Gauss linear; }\ndivSchemes { default none; }\nlaplacianSchemes { default Gauss linear corrected; }\ninterpolationSchemes { default linear; }\nsnGradSchemes { default corrected; }\n')
    w('system/fvSolution', 'fvSolution', 'solvers\n{\n    "cellDisplacement.*" { solver PCG; preconditioner DIC; tolerance 1e-7; relTol 0.01; }\n}\n')
    x0, x1 = o, o + side
    w('system/blockMeshDict', 'blockMeshDict', f'''scale 1;
vertices ( ({x0[0]} {x0[1]} {x0[2]}) ({x1[0]} {x0[1]} {x0[2]}) ({x1[0]} {x1[1]} {x0[2]}) ({x0[0]} {x1[1]} {x0[2]})
           ({x0[0]} {x0[1]} {x1[2]}) ({x1[0]} {x0[1]} {x1[2]}) ({x1[0]} {x1[1]} {x1[2]}) ({x0[0]} {x1[1]} {x1[2]}) );
blocks ( hex (0 1 2 3 4 5 6 7) ({n} {n} {n}) simpleGrading (1 1 1) );
boundary ( farfield {{ type patch; faces ( (3 7 6 2) (0 4 7 3) (2 6 5 1) (1 5 4 0) (0 3 2 1) (4 5 6 7) ); }} );
''')
    w('system/surfaceFeatureExtractDict', 'surfaceFeatureExtractDict', 'body.stl\n{\n    extractionMethod extractFromSurface;\n    includedAngle 150;\n    writeObj no;\n}\n')
    loc = c + np.array([0.37, 0.41, 0.43]) * side * 0.4
    if a.relative > 0:
        layer_block = f'''    relativeSizes true;
    layers {{ body {{ nSurfaceLayers {a.layers}; }} }}
    expansionRatio {a.growth};
    finalLayerThickness {a.relative};
    minThickness 0.01;'''
    else:
        layer_block = f'''    relativeSizes false;
    layers {{ body {{ nSurfaceLayers {a.layers}; }} }}
    expansionRatio {a.growth};
    firstLayerThickness {a.dy0};
    minThickness {0.1 * a.dy0};'''
    relaxed = f'nRelaxedIter {a.relaxed};' if a.relaxed > 0 else ''
    shrinker = ''
    if a.shrinker == 'displacementMotionSolver':
        shrinker = 'meshShrinker displacementMotionSolver; solver displacementLaplacian; displacementLaplacianCoeffs { diffusivity quadratic inverseDistance (body); }'
    w('system/snappyHexMeshDict', 'snappyHexMeshDict', f'''castellatedMesh true;
snap true;
addLayers true;
geometry {{ body.stl {{ type triSurfaceMesh; name body; }} }}
castellatedMeshControls
{{
    maxLocalCells 10000000; maxGlobalCells 50000000; minRefinementCells 10; maxLoadUnbalance 0.10; nCellsBetweenLevels 3;
    features ( {{ file "body.eMesh"; level {a.level}; }} );
    refinementSurfaces {{ body {{ level ({a.level} {a.level}); patchInfo {{ type wall; }} }} }}
    resolveFeatureAngle 30;
    refinementRegions {{ }}
    locationInMesh ({loc[0]} {loc[1]} {loc[2]});
    allowFreeStandingZoneFaces true;
}}
snapControls {{ nSmoothPatch 3; tolerance 2.0; nSolveIter 30; nRelaxIter 5; nFeatureSnapIter 10; implicitFeatureSnap false; explicitFeatureSnap true; multiRegionFeatureSnap false; }}
addLayersControls
{{
{layer_block}
    nGrow 0; featureAngle {a.feature_angle}; slipFeatureAngle 30; nRelaxIter 5; nSmoothSurfaceNormals 1; nSmoothNormals 3; nSmoothThickness 10;
    maxFaceThicknessRatio 0.5; maxThicknessToMedialRatio {a.medial}; minMedialAxisAngle 90; nBufferCellsNoExtrude 0; nLayerIter {a.layer_iter};
    {relaxed}
    {shrinker}
}}
meshQualityControls
{{
    maxNonOrtho 65; maxBoundarySkewness 20; maxInternalSkewness 4; maxConcave 80; minVol 1e-13; minTetQuality 1e-15; minArea -1;
    minTwist 0.02; minDeterminant 0.001; minFaceWeight 0.05; minVolRatio 0.01; minTriangleTwist -1; nSmoothScale 4; errorReduction 0.75;
    relaxed {{ maxNonOrtho 75; }}
}}
mergeTolerance 1e-6;
''')
    times = {}
    for name, cmd in [('blockMesh', 'blockMesh'), ('feature', 'surfaceFeatureExtract'), ('snappy', 'snappyHexMesh -overwrite'), ('checkMesh', 'checkMesh')]:
        rc, t = sh(cmd, case, f'log.{name}')
        times[name] = round(t, 1)
        if rc != 0:
            print(json.dumps({'mesher': 'snappyHexMesh', 'error': name, 'times': times}))
            return
    cm = open(os.path.join(case, 'log.checkMesh')).read()
    snap = open(os.path.join(case, 'log.snappy')).read()
    cells = int(re.search(r'cells:\s+(\d+)', cm).group(1))
    fails = re.findall(r'\*\*\*([^\n]*)', cm)
    # snappy layer summary: "body  <faces>  <layers>  <thickness [m]>  <thickness [%]>"
    # table: patch faces target mesh thickness[m] thickness[%]
    m = re.findall(r'^\s*body\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\deE.+-]+)\s+([\d.]+)\s*$', snap, re.M)
    ext = re.findall(r'Extruding (\d+) out of (\d+) faces', snap)
    lay = {'faces': int(m[-1][0]), 'target_layers': int(m[-1][1]), 'avg_layers': float(m[-1][2]), 'thickness_m': float(m[-1][3]), 'thickness_pct': float(m[-1][4]),
           'extruded_frac': int(ext[-1][0]) / int(ext[-1][1]) if ext else None} if m else None
    nonortho = re.search(r'non-orthogonality Max:\s*([\d.]+)', cm)
    skew = re.search(r'Max skewness = ([\d.]+)', cm)
    print(json.dumps({'mesher': 'snappyHexMesh', 'tag': a.tag, 'cells': cells, 'mesh_ok': 'Mesh OK' in cm, 'failed': fails, 'nonortho_max': float(nonortho.group(1)) if nonortho else None,
                      'skew_max': float(skew.group(1)) if skew else None, 'layers': lay, 'times': times, 'blocks': n, 'side': side}))


if __name__ == '__main__':
    main()
