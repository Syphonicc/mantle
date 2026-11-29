#!/bin/bash
# Head-to-head on the second geometry (NACA 4412 wing, make_wing2_v1.py; not used during mantle development), mantle sizing for it:
# h = 0.032, default 12 layers dy0 1.615e-3; y+1 (Re 6e6) 27 layers dy0 1.836e-5; growth 1.2. snappyHexMesh configurations A (absolute
# first height) and C (best of the M6 sweep), cfMesh, and the wall metric on all meshes incl. mantle (runs/h2h/mantle_w2_*).
# Output: runs/h2h/wing2.jsonl. 4-core quota, nice 19, 7 GB cap.
cd "$(dirname "$(readlink -f "$0")")"
STL=runs/h2h/wing2.stl
H=0.03195613529533148
OUT=runs/h2h/wing2.jsonl
cap() { systemd-run --user --scope -q -p MemoryMax=7G -p MemorySwapMax=2G -p CPUQuota=400% --unit=heavy-$$-$RANDOM nice -n 19 "$@"; }
for size in "def 0.0016147412733941119 12" "y1 1.8362395851772214e-05 27"; do
  set -- $size; S=$1; DY=$2; N=$3
  cap python3 wall_layer_stats_v1.py runs/h2h/mantle_w2_$S --dy0 $DY --tag mantle_w2_$S >> $OUT 2>&1
  for cfg in "A --feature-angle 60" "C --relative 0.3 --feature-angle 180 --relaxed 20 --medial 0.6"; do
    set -- $cfg; tag=$1; shift
    case=runs/h2h/w2_snappy_${S}_$tag
    cap python3 h2h_snappy_m6_v3.py $STL $case --h $H --dy0 $DY --layers $N --growth 1.2 --level 6 --tag w2_snappy_${S}_$tag "$@" >> $OUT 2>&1
    cap python3 wall_layer_stats_v1.py $case --dy0 $DY --patch '^body$' --tag w2_snappy_${S}_$tag >> $OUT 2>&1
  done
  case=runs/h2h/w2_cfmesh_$S
  cap python3 h2h_cfmesh_m6_v1.py $STL $case --h $H --dy0 $DY --layers $N --growth 1.2 --level 6 >> $OUT 2>&1
  cap python3 wall_layer_stats_v1.py $case --dy0 $DY --patch '^body$' --tag w2_cfmesh_$S >> $OUT 2>&1
done
