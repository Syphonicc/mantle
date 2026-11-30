#!/bin/bash
# Regression + skewness matrix for --shell-centroid (centroidal shell smoothing): sphere, box (baseline and new), ONERA M6 y+1, NACA 4412
# wing2 default and y+1 (new; baselines are the runs/h2h meshes). Summary lines -> runs/sk/matrix.jsonl. 4-core quota, nice 19, 7 GB cap.
cd "$(dirname "$(readlink -f "$0")")"
source /usr/lib/openfoam/openfoam2512/etc/bashrc >/dev/null 2>&1
M=../rcore/target/release/mantle
OUT=runs/sk/matrix.jsonl
N=${N:-10}
cap() { systemd-run --user --scope -q -p MemoryMax=7G -p MemorySwapMax=2G -p CPUQuota=400% --unit=heavy-$$-$RANDOM nice -n 19 "$@"; }
run() { # tag stl args...
  local tag=$1 stl=$2; shift 2
  cap $M $stl -o runs/sk/$tag --force --quiet "$@" > runs/sk/$tag.log 2>&1
  python3 -c "import json;s=json.load(open('runs/sk/$tag/mantle_summary.json'));print(json.dumps({'tag':'$tag','nonpositive_cells':s.get('nonpositive_cells'),'cells':s.get('cells')}))" >> $OUT
  (cd runs/sk/$tag && checkMesh > log.checkMesh 2>&1; echo "{\"tag\":\"$tag\",\"checkMesh\":\"$(grep -E 'Mesh OK|Failed [0-9]+ mesh checks' log.checkMesh | head -1)\"}") >> $OUT
}
hist() { cap python3 skewness_hist_v1.py "$@" >> $OUT 2>&1; }
for g in sphere box; do
  run ${g}_base ../examples/$g.stl
  run ${g}_c$N ../examples/$g.stl --shell-centroid $N
  hist runs/sk/${g}_base:${g}_base runs/sk/${g}_c$N:${g}_c$N
done
run m6y1_c$N ../examples/oneram6_full.stl --dy0 5.828407382607771e-06 --layers 29 --shell-centroid $N
hist runs/h2h/mantle_y1:m6y1_base runs/sk/m6y1_c$N:m6y1_c$N
run w2def_c$N runs/h2h/wing2.stl --shell-centroid $N
hist runs/h2h/mantle_w2_def:w2def_base runs/sk/w2def_c$N:w2def_c$N
run w2y1_c$N runs/h2h/wing2.stl --dy0 1.8362395851772214e-05 --layers 27 --shell-centroid $N
hist runs/h2h/mantle_w2_y1:w2y1_base runs/sk/w2y1_c$N:w2y1_c$N
echo done >> $OUT
