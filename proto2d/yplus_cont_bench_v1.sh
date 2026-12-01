#!/bin/bash
# y+ continuity of the head-to-head M6 meshes in runs/speed (wall_layer_stats_v2.py), one JSON line per mesh -> runs/speed/yplus_cont_v1.jsonl
cd "$(dirname "$0")"
out=runs/speed/yplus_cont_v1.jsonl; : > $out
for d in runs/speed/*_m6_*/; do
  d=${d%/}; t=$(basename $d)
  case $t in *_def*) dy=0.0009050787031309693;; *_y1*) dy=5.828407382607771e-06;; *) continue;; esac
  systemd-run --user --scope -q -p MemoryMax=7G nice -n 19 python3 wall_layer_stats_v2.py $d --dy0 $dy --patch 'body|wall|wing|m6' --tag $t | tail -1 >> $out
done
cat $out
