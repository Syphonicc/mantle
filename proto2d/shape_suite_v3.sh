#!/bin/bash
# Non-wing shape suite: mesh each runs/shapes/NAME.stl at default sizing and y+1 (--yplus 1 --re 11.72e6) with the main binary (BIN=
# overrides), run checkMesh and the wall first-cell metric; one JSON line per mesh in runs/shapes/suite_$T.jsonl. One heavy job at a time.
# v3: CPUQ env sets the CPU quota (default 400%, "none" = all cores; meshes do not depend on it). v2: EXTRA="--fillet 2 ..." appended to the mantle arguments; environment variables pass through.
# usage: T=tag [BIN=path] [EXTRA=args] [MODES="def y1"] bash shape_suite_v1.sh NAME...
cd "$(dirname "$(readlink -f "$0")")"
source /usr/lib/openfoam/openfoam2512/etc/bashrc >/dev/null 2>&1
T=${T:-s1}; MODES=${MODES:-"def y1"}; M=${BIN:-../rcore/target/release/mantle}; D=runs/shapes; OUT=$D/suite_$T.jsonl
cap() { local q=(); [ "${CPUQ:-400%}" != none ] && q=(-p CPUQuota=${CPUQ:-400%}); systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=1G "${q[@]}" nice -n 19 "$@"; }
for name in "$@"; do for mode in $MODES; do
  tag=${name}_${mode}_$T; out=$D/$tag
  case $mode in def) margs="";; y1) margs="--yplus 1 --re 11.72e6";; esac
  t0=$(date +%s)
  cap /usr/bin/time -f "%M" -o $out.mem $M $D/$name.stl -o $out --force --quiet --foam-only $margs $EXTRA > $out.log 2>&1; rc=$?
  if [ ! -f $out/mantle_summary.json ]; then echo "{\"shape\":\"$name\",\"mode\":\"$mode\",\"error\":\"mantle rc=$rc\",\"log\":\"$(tail -c 200 $out.log | tr -d '\"\n')\"}" >> $OUT; continue; fi
  (cd $out && cap checkMesh > log.checkMesh 2>&1)
  dy=$(python3 -c "import json;print(json.load(open('$out/mantle_summary.json'))['dy0'])")
  cap python3 wall_layer_stats_v2.py $out --dy0 $dy --tag $tag > $out.wall.json 2>&1
  python3 - $out $name $mode $(( $(date +%s) - t0 )) $(cat $out.mem 2>/dev/null || echo 0) >> $OUT <<'P'
import json, re, sys
from checkmesh_skew_v1 import skew_faces
out, name, mode, secs, mem = sys.argv[1:6]
s = json.load(open(out + '/mantle_summary.json')); cm = open(out + '/log.checkMesh').read()
num = lambda p: int(m.group(1)) if (m := re.search(p, cm)) else 0
w = {}
try: w = json.loads(open(out + '.wall.json').read().strip().splitlines()[-1])
except Exception: pass
r = s['pipeline'].get('relax_first') or {}
print(json.dumps({'shape': name, 'mode': mode, 'cells': s['cells'], 'secs': int(secs), 'mem_mb': int(mem) // 1024, 'neg': s['nonpositive_cells'],
  'pyr': num(r'Error in face pyramids: (\d+)'), 'sev70': num(r'\(> 70 degrees\) faces: (\d+)'), 'skew': skew_faces(cm),
  'mesh_ok': 'Mesh OK' in cm, 'lifted': r.get('lifted_columns', 0), 'on_spec': round(100 * w.get('on_spec', 0), 3),
  'collapsed': round(100 * w.get('collapsed', 0), 3), 'verdict': s.get('verdict', '')[:60]}))
P
done; done
echo "{\"done\":\"$T\"}" >> $OUT
