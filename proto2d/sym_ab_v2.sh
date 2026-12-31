#!/bin/bash
# Mirror-symmetry A/B: mesh STL and its y-mirror with extra flags, report +y / -y split of non-positive layer cells (mantle_summary bad_cells).
# usage: TAG=x [BIN=path/to/mantle] [SIDES="o m"] bash sym_ab_v2.sh WING "extra flags"  (v2: BIN override, SIDES selects orig o and/or mirror m)
cd "$(dirname "$(readlink -f "$0")")"; D=runs/wings; w=$1; ex=$2; T=${TAG:-ab}
[ -n "$ENVX" ] && export $ENVX
cap() { systemd-run --user --scope -q -p MemoryMax=4G -p CPUQuota=300% nice -n 19 "$@"; }
for s0 in ${SIDES:-o m}; do s=${s0#o}
  cap ${BIN:-../rcore/target/release/mantle} $D/$w$s.stl -o $D/sym_${w}${s}_$T --force --quiet --foam-only --yplus 1 --re 11.72e6 $ex > $D/sym_${w}${s}_$T.log 2>&1 &
done; wait
for s0 in ${SIDES:-o m}; do s=${s0#o}; python3 - $D/sym_${w}${s}_$T <<'P'
import json,sys
s=json.load(open(sys.argv[1]+'/mantle_summary.json')); b=s['pipeline']['layers']['bad_cells']; p=sum(x[1]>0 for x in b)
print(sys.argv[1].split('/')[-1], 'nonpos', s['nonpositive_cells'], 'bad layer cells +y', p, '-y', len(b)-p)
P
done
