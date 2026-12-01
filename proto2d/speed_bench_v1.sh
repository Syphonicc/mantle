#!/bin/bash
# Wall-clock speed comparison on the head-to-head cases: every mesher pinned to the same 4 cores (taskset -c 0-3), nice 19, 7 GB cap,
# one run at a time, nothing else heavy running. mantle: the whole `mantle` command (input checks, meshing, report, OpenFOAM + SU2
# output), threads = the 4 pinned cores. snappyHexMesh: blockMesh + surfaceFeatureExtract + snappyHexMesh (serial, as in the head-to-head
# sweep; h2h_snappy_m6_v3.py configuration C). cfMesh: cartesianMesh with OMP_NUM_THREADS=4. Wall time and peak memory from
# /usr/bin/time -v; cells from the outputs. Output: runs/speed/speed.jsonl.
cd "$(dirname "$(readlink -f "$0")")"
OUT=runs/speed/speed.jsonl; mkdir -p runs/speed
M=../rcore/target/release/mantle
pin() { systemd-run --user --scope -q -p MemoryMax=7G -p MemorySwapMax=2G --unit=heavy-$$-$RANDOM nice -n 19 taskset -c 0-3 "$@"; }
rec() { # tag timefile casedir
  local wall=$(grep "Elapsed (wall clock)" $2 | awk '{print $NF}'); local rss=$(grep "Maximum resident" $2 | awk '{print $NF}')
  local cells=$(grep -m1 -E "^\s*cells:" $3/log.checkMesh 2>/dev/null | awk '{print $2}')
  [ -z "$cells" ] && cells=$(python3 -c "import json;print(json.load(open('$3/mantle_summary.json'))['cells'])" 2>/dev/null)
  echo "{\"tag\":\"$1\",\"wall\":\"$wall\",\"max_rss_kb\":$rss,\"cells\":\"$cells\"}" >> $OUT
}
H=0.01791173481890506
for c in "def 0.0009050787031309693 12" "y1 5.828407382607771e-06 29"; do
  set -- $c; S=$1; DY=$2; N=$3
  d=runs/speed/mantle_m6_$S
  pin /usr/bin/time -v -o $d.time $M ../examples/oneram6_full.stl -o $d --force --quiet --dy0 $DY --layers $N > $d.log 2>&1
  rec mantle_m6_$S $d.time $d
  d=runs/speed/snappy_m6_$S
  pin /usr/bin/time -v -o $d.time python3 h2h_snappy_m6_v3.py ../examples/oneram6_full.stl $d --h $H --dy0 $DY --layers $N --growth 1.2 --level 6 --tag snappy_$S --relative 0.3 --feature-angle 180 --relaxed 20 --medial 0.6 > $d.log 2>&1
  rec snappy_m6_$S $d.time $d
  d=runs/speed/cfmesh_m6_$S
  OMP_NUM_THREADS=4 pin /usr/bin/time -v -o $d.time python3 h2h_cfmesh_m6_v1.py ../examples/oneram6_full.stl $d --h $H --dy0 $DY --layers $N --growth 1.2 --level 6 > $d.log 2>&1
  rec cfmesh_m6_$S $d.time $d
done
echo done >> $OUT
