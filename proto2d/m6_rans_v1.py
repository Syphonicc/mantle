#!/usr/bin/env python3
"""ONERA M6 RANS validation: run SU2 with the official turbulent tutorial settings (SA, M 0.8395, AoA 3.06 deg, Re 11.72e6 on the mean
aerodynamic chord 0.64607) on a mesh, changing only the mesh file, the marker names and the iteration cap.

usage: m6_rans_v1.py NAME MESH.su2 [--wall WING] [--far FARFIELD] [--sym SYMMETRY|none] [--iter 6000] [--threads 4]
Config: $SU2_TUTORIALS/compressible_flow/Turbulent_ONERAM6/turb_ONERAM6.cfg (default ~/Tutorials). Case dir: proto2d/runs/rans/NAME/
(config.cfg, history.csv, surface_flow.csv, log.su2). The solver is run in a capped scope (4-core quota, nice 19, 7 GB) by the caller's
wrapper or directly with --run. Prints one JSON line (final CL, CD, iterations, last RMS density) when the run finishes.
"""
import argparse, json, os, re, shutil, subprocess

ap = argparse.ArgumentParser()
ap.add_argument('name')
ap.add_argument('mesh')
ap.add_argument('--wall', default='WING')
ap.add_argument('--far', default='FARFIELD')
ap.add_argument('--sym', default='SYMMETRY')
ap.add_argument('--iter', type=int, default=6000)
ap.add_argument('--threads', type=int, default=4)
ap.add_argument('--run', action='store_true')
a = ap.parse_args()

tut = os.path.expanduser(os.environ.get('SU2_TUTORIALS', '~/Tutorials'))
cfg = open(os.path.join(tut, 'compressible_flow/Turbulent_ONERAM6/turb_ONERAM6.cfg')).read()
here = os.path.dirname(os.path.abspath(__file__))
case = os.path.join(here, 'runs', 'rans', a.name)
os.makedirs(case, exist_ok=True)
shutil.copy(a.mesh, os.path.join(case, 'mesh.su2'))


def setk(k, v):
    global cfg
    if re.search(rf'(?m)^{k}\s*=', cfg):
        cfg = re.sub(rf'(?m)^{k}\s*=.*$', f'{k}= {v}', cfg)
    else:
        cfg += f'\n{k}= {v}\n'


setk('MESH_FILENAME', 'mesh.su2')
setk('MARKER_HEATFLUX', f'( {a.wall}, 0.0 )')
setk('MARKER_FAR', f'( {a.far} )')
setk('MARKER_PLOTTING', f'( {a.wall} )')
setk('MARKER_MONITORING', f'( {a.wall} )')
if a.sym == 'none':
    cfg = re.sub(r'(?m)^MARKER_SYM\s*=.*$', '', cfg)
else:
    setk('MARKER_SYM', f'( {a.sym} )')
setk('ITER', str(a.iter))
setk('OUTPUT_FILES', '(RESTART, SURFACE_CSV)')
setk('OUTPUT_WRT_FREQ', '500')
open(os.path.join(case, 'config.cfg'), 'w').write(cfg)

if a.run:
    su2 = os.path.expanduser(os.environ.get('SU2_CFD', '~/SU2_install/bin/SU2_CFD'))
    with open(os.path.join(case, 'log.su2'), 'w') as log:
        subprocess.run([su2, '-t', str(a.threads), 'config.cfg'], cwd=case, stdout=log, stderr=subprocess.STDOUT)
    h = os.path.join(case, 'history.csv')
    out = {'name': a.name}
    if os.path.exists(h):
        rows = [r for r in open(h).read().splitlines() if r.strip()]
        head = [c.strip().strip('"') for c in rows[0].split(',')]
        last = [c.strip() for c in rows[-1].split(',')]
        for k in ('Inner_Iter', 'rms[Rho]', 'rms[nu]', 'CL', 'CD'):
            if k in head:
                out[k] = float(last[head.index(k)])
    print(json.dumps(out))
