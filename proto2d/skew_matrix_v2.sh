#!/bin/bash
# Like skew_matrix_v1.sh for the current --shell-centroid build, without the M6 runs (done separately): sphere, box, wing2 default and y+1,
# tag suffix $T (default f10). Output: runs/sk/matrix_$T.jsonl. 4-core quota, nice 19, 7 GB cap.
cd "$(dirname "$(readlink -f "$0")")"
source /usr/lib/openfoam/openfoam2512/etc/bashrc >/dev/null 2>&1
M=../rcore/target/release/mantle
N=${N:-10}; T=${T:-f10}
OUT=runs/sk/matrix_$T.jsonl
cap() { systemd-run --user --scope -q -p MemoryMax=7G -p MemorySwapMax=2G -p CPUQuota=400% --unit=heavy-$$-$RANDOM nice -n 19 "$@"; }
run() {
  local tag=$1 stl=$2; shift 2
  cap $M $stl -o runs/sk/$tag --force --quiet "$@" > runs/sk/$tag.log 2>&1
  python3 -c "import json;s=json.load(open('runs/sk/$tag/mantle_summary.json'));print(json.dumps({'tag':'$tag','nonpositive_cells':s.get('nonpositive_cells')}))" >> $OUT
  (cd runs/sk/$tag && checkMesh > log.checkMesh 2>&1; echo "{\"tag\":\"$tag\",\"checkMesh\":\"$(grep -E 'Mesh OK|Failed [0-9]+ mesh checks' log.checkMesh | head -1)\"}") >> $OUT
  cap python3 skewness_hist_v1.py runs/sk/$tag:$tag >> $OUT 2>&1
}
run sphere_$T ../examples/sphere.stl --shell-centroid $N
run box_$T ../examples/box.stl --shell-centroid $N
run w2def_$T runs/h2h/wing2.stl --shell-centroid $N
run w2y1_$T runs/h2h/wing2.stl --dy0 1.8362395851772214e-05 --layers 27 --shell-centroid $N
echo done >> $OUT
