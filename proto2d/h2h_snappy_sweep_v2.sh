#!/bin/bash
# v2: 4-core quota, nice 19, 7 GB cap (laptop overheated with full-core runs). snappyHexMesh tuning sweep on the ONERA M6 STL at the two mantle sizings (default: 12 layers, dy0 9.05e-4; y+1: 29 layers, dy0 5.83e-6;
# h = 0.0179, growth 1.2). Configurations (common expert advice for snappy layers):
#   A abs:       absolute first height + expansion (what a y+ target asks for), featureAngle 60
#   B rel05:     relativeSizes, finalLayerThickness 0.5, featureAngle 130, nRelaxedIter 20
#   C rel03:     relativeSizes, finalLayerThickness 0.3, featureAngle 180, nRelaxedIter 20, maxThicknessToMedialRatio 0.6
#   D abs_dms:   absolute first height, displacementMotionSolver shrinker, featureAngle 130, nRelaxedIter 20
#   E rel05_dms: relativeSizes 0.5, displacementMotionSolver, featureAngle 180, nRelaxedIter 20, medial 0.6, nLayerIter 100
#   F abs_relax: absolute first height, featureAngle 180, nRelaxedIter 20, medial 0.6, nLayerIter 100
# One JSON line per run (snappy report) + one per run (wall metric) appended to runs/h2h/snappy_sweep.jsonl. Meshes deleted after measuring.
cd "$(dirname "$(readlink -f "$0")")"
STL=../examples/oneram6_full.stl
H=0.01791173481890506
OUT=runs/h2h/snappy_sweep.jsonl
cap() { systemd-run --user --scope -q -p MemoryMax=7G -p MemorySwapMax=2G -p CPUQuota=400% --unit=heavy-$$-$RANDOM nice -n 19 "$@"; }
for size in "def 0.0009050787031309693 12" "y1 5.828407382607771e-06 29"; do
  set -- $size; S=$1; DY=$2; N=$3
  while read -r tag opts; do
    [ -z "$tag" ] && continue
    case=runs/h2h/sw_${S}_${tag}
    cap python3 h2h_snappy_m6_v2.py $STL $case --h $H --dy0 $DY --layers $N --growth 1.2 --level 6 --tag ${S}_${tag} $opts >> $OUT 2>&1
    cap python3 wall_layer_stats_v1.py $case --dy0 $DY --patch '^body$' --tag ${S}_${tag} >> $OUT 2>&1
    rm -rf $case/constant/polyMesh $case/[0-9]* $case/processor*
  done <<'EOF'
A --feature-angle 60
B --relative 0.5 --feature-angle 130 --relaxed 20
C --relative 0.3 --feature-angle 180 --relaxed 20 --medial 0.6
D --shrinker displacementMotionSolver --feature-angle 130 --relaxed 20
E --relative 0.5 --shrinker displacementMotionSolver --feature-angle 180 --relaxed 20 --medial 0.6 --layer-iter 100
F --feature-angle 180 --relaxed 20 --medial 0.6 --layer-iter 100
EOF
done
