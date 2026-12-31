#!/usr/bin/env python3
"""Re-parse the cases of h2h_others_v1.sh without re-meshing (the driver's inline parser crashed when the second alternative of its
negative-volume pattern matched). Per case directory runs/h2h_others/NAME_MODE_MESHER_TAG: cells, checkMesh failures, negative cells,
face-pyramid errors, severe non-orthogonal faces, max skewness, and the wall first-cell metric (wall_layer_stats_v2.py: on_spec,
collapsed, p50 of h1/dy0) with dy0 from the mantle reference run. One JSON line per case.
usage: h2h_others_parse_v1.py TAG [REF=night]"""
import json, os, re, subprocess, sys, glob

tag = sys.argv[1]; ref = sys.argv[2] if len(sys.argv) > 2 else 'night'
for d in sorted(glob.glob(f'runs/h2h_others/*_{tag}')):
    if not os.path.isdir(d):
        continue
    base = os.path.basename(d)[:-len(tag) - 1]
    name, mode, mesher = base.split('_')
    r = {'case': f'{name}:{mode}', 'mesher': mesher}
    try:
        r['status'] = json.loads(open(d + '.json').read().strip().splitlines()[-1]).get('status', 'ok')
    except Exception:
        r['status'] = 'no output'
    cm = next(iter(glob.glob(d + '/log.checkMesh') + glob.glob(d + '/*/log.checkMesh')), None)
    if cm:
        t = open(cm).read()
        def num(p, cast=int):
            m = re.search(p, t)
            return cast(next(g for g in m.groups() if g)) if m else 0
        r.update({'cells': num(r'cells:\s+(\d+)'), 'mesh_ok': 'Mesh OK' in t, 'failed': num(r'Failed (\d+) mesh checks'),
                  'neg': num(r'(\d+) cells? with negative volume|Zero or negative cell volume detected.*?(\d+)'),
                  'pyr': num(r'Error in face pyramids: (\d+)'), 'sev70': num(r'\(> 70 degrees\) faces: (\d+)'),
                  'skew_max': round(num(r'Max skewness = ([0-9.eE+-]+)', float), 2)})
        try:
            dy = json.load(open(f'runs/shapes/{name}_{mode}_{ref}/mantle_summary.json'))['dy0']
            w = subprocess.run(['python3', 'wall_layer_stats_v2.py', os.path.dirname(cm), '--dy0', str(dy), '--patch', 'body|wall'],
                               capture_output=True, text=True, timeout=1800).stdout.strip().splitlines()[-1]
            w = json.loads(w)
            r.update({'on_spec': round(100 * w.get('on_spec', 0), 2), 'collapsed': round(100 * w.get('collapsed', 0), 2), 'h1_p50': round(w.get('p50', 0), 3)})
        except Exception as e:
            r['wall'] = f'n/a ({type(e).__name__})'
    print(json.dumps(r), flush=True)
