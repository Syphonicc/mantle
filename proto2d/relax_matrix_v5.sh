#!/bin/bash
# v5: CPUQ env sets the CPU quota (default 400%, "none" = all cores; meshes no longer depend on it). v4: BIN env overrides the binary. v3 of relax_matrix_v2.sh: CASES env (space-separated: m6 m6y1 w2def w2y1 sphere box) selects cases; v2: also M6 y+1 (benchmark command) with an SU2 load check. Regression for relax-first changes at default settings: M6 default, wing2 default and y+1 (benchmark sizes), sphere, box. Per case: inverted
# cells, relax / merge stats, checkMesh verdict, wall first-cell metric (wall_layer_stats_v1.py). Output: runs/sk/relax_$T.jsonl.
cd "$(dirname "$(readlink -f "$0")")"
source /usr/lib/openfoam/openfoam2512/etc/bashrc >/dev/null 2>&1
M=${BIN:-../rcore/target/release/mantle}; T=${T:-dl2}; OUT=runs/sk/relax_$T.jsonl
cap() { local q=(); [ "${CPUQ:-400%}" != none ] && q=(-p CPUQuota=${CPUQ:-400%}); systemd-run --user --scope -q -p MemoryMax=7G -p MemorySwapMax=2G "${q[@]}" --unit=heavy-$$-$RANDOM nice -n 19 "$@"; }
run() {
  local tag=$1 stl=$2; shift 2
  cap $M $stl -o runs/sk/$tag --force --quiet "$@" > runs/sk/$tag.log 2>&1
  python3 -c "import json;s=json.load(open('runs/sk/$tag/mantle_summary.json'));p=s.get('pipeline',{});print(json.dumps({'tag':'$tag','np':s.get('nonpositive_cells'),'dy0':s.get('dy0'),'relax':p.get('relax_first'),'merge':p.get('layer_merge')}))" >> $OUT
  (cd runs/sk/$tag && checkMesh > log.checkMesh 2>&1; echo "{\"tag\":\"$tag\",\"checkMesh\":\"$(grep -E 'Mesh OK|Failed [0-9]+ mesh checks' log.checkMesh | head -1)\"}") >> $OUT
  local dy=$(python3 -c "import json;print(json.load(open('runs/sk/$tag/mantle_summary.json'))['dy0'])")
  cap python3 wall_layer_stats_v1.py runs/sk/$tag --dy0 $dy --tag $tag >> $OUT 2>&1
}
want() { [ -z "$CASES" ] || [[ " $CASES " == *" $1 "* ]]; }
want m6 && run m6_$T ../examples/oneram6_full.stl
if want m6y1; then
  run m6y1_$T ../examples/oneram6_full.stl --yplus 1 --re 11.72e6
  (cd runs/sk/m6y1_$T && cp ../../cli/v_y1/it.cfg . && cap timeout 900 ~/SU2_install/bin/SU2_CFD -t 4 it.cfg > su2.log 2>&1; echo "{\"tag\":\"m6y1_$T\",\"su2\":\"$(grep -E "distorted" su2.log | tr -d \"\n\")\"}") >> $OUT
fi
want w2def && run w2def_$T runs/h2h/wing2.stl
want w2y1 && run w2y1_$T runs/h2h/wing2.stl --dy0 1.8362395851772214e-05 --layers 27
want sphere && run sphere_$T ../examples/sphere.stl
want box && run box_$T ../examples/box.stl
echo done >> $OUT
