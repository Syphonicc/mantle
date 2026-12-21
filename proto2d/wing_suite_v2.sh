#!/bin/bash
# Wing test suite v1: for each line "NAME gen-args" of a spec file, generate the STL (wing_gen_v1.py), mesh it at default sizing and at y+1
# (--yplus 1 --re 11.72e6, the M6 benchmark), run checkMesh and the wall first-cell metric, and append one JSON line per mesh to
# runs/wings/suite_TAG.jsonl. Heavy steps run in memory/CPU-capped scopes.
# v2: BIN overrides the mantle binary.
# usage: T=tag [BIN=path] bash wing_suite_v2.sh SPECFILE [MODES="def y1"]
cd "$(dirname "$(readlink -f "$0")")"
source /usr/lib/openfoam/openfoam2512/etc/bashrc >/dev/null 2>&1
spec=$1; T=${T:-v1}; MODES=${MODES:-"def y1"}; M=${BIN:-../rcore/target/release/mantle}; D=runs/wings; OUT=$D/suite_$T.jsonl
mkdir -p $D
cap() { systemd-run --user --scope -q -p MemoryMax=7G -p MemorySwapMax=2G -p CPUQuota=400% nice -n 19 "$@"; }
grep -vE '^\s*(#|$)' "$spec" | while read -r name args; do
  python3 wing_gen_v1.py $D/$name.stl $args > $D/$name.gen.json || { echo "{\"wing\":\"$name\",\"error\":\"gen\"}" >> $OUT; continue; }
  for mode in $MODES; do
    tag=${name}_${mode}_$T; out=$D/$tag
    case $mode in def) margs="";; y1) margs="--yplus 1 --re 11.72e6";; esac
    t0=$(date +%s.%N)
    cap /usr/bin/time -f "%M" -o $out.mem $M $D/$name.stl -o $out --force --quiet --foam-only $margs > $out.log 2>&1; rc=$?
    secs=$(echo "$(date +%s.%N) - $t0" | bc)
    if [ ! -f $out/mantle_summary.json ]; then echo "{\"wing\":\"$name\",\"mode\":\"$mode\",\"error\":\"mantle rc=$rc\"}" >> $OUT; continue; fi
    (cd $out && cap checkMesh > log.checkMesh 2>&1)
    dy=$(python3 -c "import json;print(json.load(open('$out/mantle_summary.json'))['dy0'])")
    cap python3 wall_layer_stats_v2.py $out --dy0 $dy --tag $tag > $out.wall.json 2>/dev/null
    python3 - "$name" "$mode" "$out" "$secs" "$(tail -1 $out.mem)" >> $OUT <<'PY'
import json, re, sys
name, mode, out, secs, mem = sys.argv[1:6]
s = json.load(open(out + '/mantle_summary.json')); p = s.get('pipeline', {})
ck = open(out + '/log.checkMesh').read()
num = lambda pat: int(m.group(1)) if (m := re.search(pat, ck)) else 0
try:
    w = json.loads(open(out + '.wall.json').read().strip().splitlines()[-1])
except Exception:
    w = {}
print(json.dumps({'wing': name, 'mode': mode, 'cells': s.get('cells'), 'dy0': s.get('dy0'), 'secs': round(float(secs), 1), 'mem_mb': round(int(mem or 0) / 1024),
    'neg': num(r'negative volume cells: (\d+)'), 'pyr': num(r'Error in face pyramids: (\d+)'), 'sev70': num(r'\(> 70 degrees\) faces: (\d+)'),
    'skew': num(r'(\d+) highly skew'), 'mesh_ok': 'Mesh OK' in ck, 'lifted': (p.get('relax_first') or {}).get('lifted_columns'),
    'on_spec': w.get('on_spec'), 'collapsed': w.get('collapsed'), 'cont_2': w.get('cont_2'), 'jump_p99': w.get('jump_p99')}))
PY
  done
done
echo "{\"done\":\"$T\"}" >> $OUT
