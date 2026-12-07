#!/bin/bash
# Quick validity check of one mantle run (edge-aligned bands on/off): mesh with --foam-only into runs/tip/TAG, run checkMesh, print one line
# (negative cells, wrong face pyramids, severely non-orthogonal faces, highly skew faces). Memory/CPU capped.
# usage: band_check_v2.sh TAG E3(0/1) CASE [VAR=value ...]; v2: extra mantle CLI args via EXTRA="--flag val"
#   CASE: m6 / w2 (y+1, medium), d6 / dw (default sizing), bx (box), m6s / m6l / w2s / w2l (y+1 with a smaller / larger surface cell size)
cd "$(dirname "$0")"
tag=$1; e3=$2; cs=$3; shift 3
M6=../examples/oneram6_full.stl; W2=runs/h2h/wing2.stl; Y6="--dy0 5.828407382607771e-06 --layers 29"; Y2="--dy0 1.836e-5 --layers 27"
case $cs in
  m6) stl=$M6; args="$Y6";; w2) stl=$W2; args="$Y2";;
  d6) stl=$M6; args="";; dw) stl=$W2; args="";; bx) stl=../examples/box.stl; args="";;
  m6s) stl=$M6; args="--h-surf 0.0125 $Y6";; m6l) stl=$M6; args="--h-surf 0.025 $Y6";;
  w2s) stl=$W2; args="--h-surf 0.024 $Y2";; w2l) stl=$W2; args="--h-surf 0.045 $Y2";;
  *) echo "unknown case $cs"; exit 1;;
esac
if [ "$e3" = 1 ]; then export MANTLE_E3=1; else unset MANTLE_E3; fi
for kv in "$@"; do export "$kv"; done
d=runs/tip/$tag
systemd-run --user --scope -q -p MemoryMax=7G -p MemorySwapMax=2G -p CPUQuota=400% nice -n 19 ../rcore/target/release/mantle $stl -o $d --force --quiet --foam-only $args $EXTRA > $d.log 2>&1
source /usr/lib/openfoam/openfoam2512/etc/bashrc 2>/dev/null
(cd $d && systemd-run --user --scope -q -p MemoryMax=7G nice -n 19 checkMesh -writeSets vtk > log.checkMesh 2>&1)
num() { grep -oE "$1" $d/log.checkMesh | grep -oE "[0-9]+" | tail -1; }
neg=$(num "negative volume cells: [0-9]+"); pyr=$(num "Error in face pyramids: [0-9]+"); sev=$(num "\(> 70 degrees\) faces: [0-9]+"); sk=$(grep -oE "[0-9]+ highly skew" $d/log.checkMesh | grep -oE "^[0-9]+")
echo "$tag neg=${neg:-0} pyr=${pyr:-0} sev70=${sev:-0} skew=${sk:-0} $(grep -q 'Mesh OK' $d/log.checkMesh && echo MeshOK)"
