#!/bin/bash
# Head-to-head on the non-wing shapes: snappyHexMesh configurations A (tutorial, absolute first height) and C (best of the M6 sweep) with the
# sizing mantle chose for each shape (h_surf, first height, layer count read from the mantle run's mantle_summary.json), then the same wall
# metric (wall_layer_stats_v1.py). One JSON line per mesh in runs/h2h/shapes.jsonl. 4-core quota, nice 19, 5 GB cap, one job at a time.
# usage: bash h2h_shapes_v1.sh SHAPE:MODE:MANTLE_CASE ...   e.g. junction:y1:runs/shapes/junction_y1_fb2
cd "$(dirname "$(readlink -f "$0")")"
OUT=runs/h2h/shapes.jsonl
cap() { systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=1G -p CPUQuota=400% nice -n 19 "$@"; }
for spec in "$@"; do
  IFS=: read -r shape mode mcase <<< "$spec"
  read -r H DY N <<< "$(python3 -c "
import json; s=json.load(open('$mcase/mantle_summary.json')); p=s['pipeline']; l=p['layers']
print(p.get('h_surf', s.get('h_surf', 0)), l['dy0'], l['layers'])")"
  if [ "$H" = "0" ] || [ -z "$H" ]; then H=$(grep -o -E "h_surf [0-9.e+-]+" $mcase/mantle_report.md | head -1 | cut -d' ' -f2); fi
  for cfg in "A --feature-angle 60" "C --relative 0.3 --feature-angle 180 --relaxed 20 --medial 0.6"; do
    set -- $cfg; tag=$1; shift
    case=runs/h2h/${shape}_snappy_${mode}_$tag
    cap python3 h2h_snappy_m6_v3.py runs/shapes/$shape.stl $case --h $H --dy0 $DY --layers $N --growth 1.2 --level 6 --tag ${shape}_snappy_${mode}_$tag "$@" >> $OUT 2>&1
    cap python3 wall_layer_stats_v1.py $case --dy0 $DY --patch '^body$' --tag ${shape}_snappy_${mode}_$tag >> $OUT 2>&1
  done
  cap python3 wall_layer_stats_v1.py $mcase --dy0 $DY --tag ${shape}_mantle_${mode} >> $OUT 2>&1
done
echo '{"done": "h2h_shapes"}' >> $OUT
