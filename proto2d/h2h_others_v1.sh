#!/bin/bash
# Benchmark beyond snappy: cfMesh (h2h_cfmesh_m6_v1.py) and Gmsh (h2h_gmsh_m6_v1.py + gmshToFoam) on test shapes, each with the sizing of
# the mantle run runs/shapes/NAME_MODE_$REF (h_surf, dy0, layers, growth, level, farfield = domain side / body length). Per mesher and
# case: one JSON line in runs/h2h_others/others_$T.jsonl with status, cells, checkMesh failures, negative cells (from checkMesh), wall
# first-cell metric (wall_layer_stats_v2.py on the body patch), seconds. One heavy job at a time, each in a 5 GB scope, 1 h timeout.
# usage: T=tag REF=night bash h2h_others_v1.sh NAME:MODE ...
cd "$(dirname "$(readlink -f "$0")")"
source /usr/lib/openfoam/openfoam2512/etc/bashrc >/dev/null 2>&1
T=${T:-o1}; REF=${REF:-night}; D=runs/h2h_others; mkdir -p $D; OUT=$D/others_$T.jsonl
cap() { systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=1G -p CPUQuota=400% nice -n 19 timeout 3600 "$@"; }
for nm in "$@"; do
  name=${nm%%:*}; mode=${nm##*:}; ref=runs/shapes/${name}_${mode}_$REF
  [ -f $ref/mantle_summary.json ] || { echo "{\"case\":\"$nm\",\"error\":\"no mantle reference $ref\"}" >> $OUT; continue; }
  read H DY N G L F <<< $(python3 -c "import json;s=json.load(open('$ref/mantle_summary.json'));print(s['h_surf'],s['dy0'],s['layers'],s['growth'],s['level'],s['domain_side']/s['length'])")
  stl=runs/shapes/$name.stl
  for mesher in cfmesh gmsh; do
    case=$D/${name}_${mode}_${mesher}_$T; rm -rf $case; t0=$(date +%s)
    if [ $mesher = cfmesh ]; then
      cap python3 h2h_cfmesh_m6_v1.py $stl $case --h $H --dy0 $DY --layers $N --growth $G --farfield $F --level $L > $case.json 2> $case.err
    else
      cap python3 h2h_gmsh_m6_v1.py $stl $case --h $H --dy0 $DY --layers $N --growth $G --farfield $F > $case.json 2> $case.err
      if [ -f $case/mesh.msh ]; then
        (cd $case && mkdir -p system constant && cp -n $OLDPWD/$ref/system/* system/ 2>/dev/null; cap gmshToFoam mesh.msh > log.gmshToFoam 2>&1; cap checkMesh > log.checkMesh 2>&1)
      fi
    fi
    secs=$(( $(date +%s) - t0 ))
    cm=$(find $case -maxdepth 2 -name log.checkMesh | head -1)
    python3 - $case "$cm" $mesher $nm $secs $DY >> $OUT <<'P'
import json, re, sys, subprocess, os
case, cm, mesher, nm, secs, dy = sys.argv[1:7]
r = {'case': nm, 'mesher': mesher, 'secs': int(secs)}
try: r.update(json.loads(open(case + '.json').read().strip().splitlines()[-1]))
except Exception: r['status'] = 'no output'
if cm and os.path.exists(cm):
    t = open(cm).read()
    num = lambda p: int(m.group(1)) if (m := re.search(p, t)) else 0
    r.update({'mesh_ok': 'Mesh OK' in t, 'neg': num(r'(\d+) cells? with negative volume|Zero or negative cell volume detected.*?(\d+)'),
              'pyr': num(r'Error in face pyramids: (\d+)'), 'sev70': num(r'\(> 70 degrees\) faces: (\d+)'), 'cells_cm': num(r'cells:\s+(\d+)'),
              'failed': num(r'Failed (\d+) mesh checks')})
    root = os.path.dirname(cm)
    try:
        w = subprocess.run(['python3', 'wall_layer_stats_v2.py', root, '--dy0', dy, '--patch', 'body|wall'], capture_output=True, text=True, timeout=1800).stdout.strip().splitlines()[-1]
        w = json.loads(w); r.update({'on_spec': round(100 * w.get('on_spec', 0), 3), 'collapsed': round(100 * w.get('collapsed', 0), 3)})
    except Exception as e: r['wall'] = 'n/a'
print(json.dumps(r))
P
  done
done
echo "{\"done\":\"$T\"}" >> $OUT
