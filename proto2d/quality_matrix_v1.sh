#!/bin/bash
# Full quality matrix for a mantle option set ($ARGS, tag suffix $T): M6 default, M6 y+1 (benchmark command, + SU2 load check), wing2 default and
# y+1, sphere, box. Per case: inverted cells, checkMesh verdict, wall first-cell metric, skewness histogram (skewness_hist_v1.py). With
# BASE=TAG the skewness histogram of runs/sk/<case>_TAG is computed too (baseline). Output: runs/sk/quality_$T.jsonl.
cd "$(dirname "$(readlink -f "$0")")"
source /usr/lib/openfoam/openfoam2512/etc/bashrc >/dev/null 2>&1
M=../rcore/target/release/mantle; T=${T:?}; OUT=runs/sk/quality_$T.jsonl
cap() { systemd-run --user --scope -q -p MemoryMax=7G -p MemorySwapMax=2G -p CPUQuota=400% --unit=heavy-$$-$RANDOM nice -n 19 "$@"; }
run() {
  local c=$1 stl=$2; shift 2; local tag=${c}_$T
  cap $M $stl -o runs/sk/$tag --force --quiet $ARGS "$@" > runs/sk/$tag.log 2>&1
  python3 -c "import json;s=json.load(open('runs/sk/$tag/mantle_summary.json'));print(json.dumps({'tag':'$tag','np':s.get('nonpositive_cells')}))" >> $OUT
  (cd runs/sk/$tag && checkMesh > log.checkMesh 2>&1; echo "{\"tag\":\"$tag\",\"checkMesh\":\"$(grep -E 'Mesh OK|Failed [0-9]+ mesh checks' log.checkMesh | head -1)\"}") >> $OUT
  local dy=$(python3 -c "import json;print(json.load(open('runs/sk/$tag/mantle_summary.json'))['dy0'])")
  cap python3 wall_layer_stats_v1.py runs/sk/$tag --dy0 $dy --tag $tag >> $OUT 2>&1
  cap python3 skewness_hist_v1.py runs/sk/$tag:$tag >> $OUT 2>&1
  [ -n "$BASE" ] && [ -d runs/sk/${c}_$BASE ] && cap python3 skewness_hist_v1.py runs/sk/${c}_$BASE:${c}_$BASE >> $OUT 2>&1
}
run m6 ../examples/oneram6_full.stl
run m6y1 ../examples/oneram6_full.stl --yplus 1 --re 11.72e6
(cd runs/sk/m6y1_$T && cp ../../cli/v_y1/it.cfg . && cap timeout 900 ~/SU2_install/bin/SU2_CFD -t 4 it.cfg > su2.log 2>&1; echo "{\"tag\":\"m6y1_$T\",\"su2\":\"$(grep -E distorted su2.log | tr -d '"\n')\"}") >> $OUT
run w2def runs/h2h/wing2.stl
run w2y1 runs/h2h/wing2.stl --dy0 1.8362395851772214e-05 --layers 27
run sphere ../examples/sphere.stl
run box ../examples/box.stl
echo done >> $OUT
