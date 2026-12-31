#!/bin/bash
# Fallback hard set (docs/NIGHT_PLAN_v4.md): reproducible negative-cell cases, run one at a time, OpenFOAM output only.
# usage: T=tag [BIN=path] [CASES="H1 H2 H3 H4"] bash hard_set_v1.sh   -> runs/fb/hard_$T.jsonl (one line per case)
# Extra environment variables (A/B switches) pass through to mantle.
cd "$(dirname "$(readlink -f "$0")")"
source /usr/lib/openfoam/openfoam2512/etc/bashrc >/dev/null 2>&1
T=${T:?set T}; M=${BIN:-../rcore/target/release/mantle}; D=runs/fb; OUT=$D/hard_$T.jsonl
CASES=${CASES:-"H1 H2 H3 H4"}
cap() { systemd-run --user --scope -q -p MemoryMax=7G -p MemorySwapMax=2G --unit=fb-$$-$RANDOM nice -n 19 "$@"; }
FAST1=(MANTLE_UNT_TOL=1e-2 MANTLE_UNT_MINSTEP=32)
for c in $CASES; do
  case $c in
    H1) E=("${FAST1[@]}"); A=(runs/shapes/ahmed.stl --yplus 1 --re 11.72e6);;
    H2) E=(MANTLE_UNT_MINSTEP=32); A=(runs/h2h/wing2.stl --dy0 1.8362395851772214e-05 --layers 27);;
    H3) E=(); A=(runs/shapes/winglet.stl);;
    H4) E=("${FAST1[@]}"); A=(runs/shapes/m6like.stl --yplus 1 --re 11.72e6);;
    S0) E=(); A=(../examples/box.stl);;
    *) echo "unknown case $c"; continue;;
  esac
  o=$D/${c}_$T; t0=$(date +%s)
  cap /usr/bin/time -f "%M" -o $o.mem env "${E[@]}" $M "${A[@]}" -o $o --force --quiet --foam-only > $o.log 2>&1; rc=$?
  secs=$(( $(date +%s) - t0 ))
  if [ ! -f $o/mantle_summary.json ]; then echo "{\"case\":\"$c\",\"tag\":\"$T\",\"error\":\"rc=$rc\"}" >> $OUT; continue; fi
  (cd $o && checkMesh -noTopology > log.checkMesh 2>&1)
  dy=$(python3 -c "import json;print(json.load(open('$o/mantle_summary.json'))['dy0'])")
  ws=$(cap python3 wall_layer_stats_v1.py $o --dy0 $dy --tag x 2>/dev/null | tail -1)
  python3 - "$o" "$c" "$T" "$secs" "$(cat $o.mem)" "$ws" >> $OUT <<'PY'
import json, re, sys
o, c, t, secs, mem, ws = sys.argv[1:7]
s = json.load(open(o + '/mantle_summary.json')); p = s['pipeline']
txt = open(o + '/log.checkMesh', errors='replace').read()
g = lambda pat: int(m.group(1)) if (m := re.search(pat, txt)) else 0
try: on = json.loads(ws).get('on_spec')
except Exception: on = None
fb = p.get('fallback') or {}
print(json.dumps({'case': c, 'tag': t, 'secs': int(secs), 'mem_mb': int(mem) // 1024, 'neg': s.get('nonpositive_cells'),
  'pyr': g(r'Error in face pyramids: (\d+) faces'), 'nonorth': g(r'severely non-orthogonal .*?faces: (\d+)'), 'on_spec': on,
  'fb_before': fb.get('bad_before'), 'fb_after_relax': fb.get('bad_after_relax'), 'fb_after': fb.get('bad_after'), 'sites': fb.get('sites'),
  'relaxed': fb.get('relaxed_nodes'), 'merged': fb.get('merged_cells')}))
PY
done
