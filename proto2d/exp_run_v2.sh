#!/bin/bash
# v2: BIN overrides the binary. One experiment mesh with the experiment binary (rcore/target_exp): exp_run_v1.sh TAG WING MODE [ENV=VAL ...]
# MODE def | y1. Prints one quality line (sym_report_v1.sh) plus layer stats. Capped scope, 3 GB.
cd "$(dirname "$(readlink -f "$0")")"; D=runs/wings; tag=$1; w=$2; mode=$3; shift 3
case $mode in def) margs="";; y1) margs="--yplus 1 --re 11.72e6";; esac
out=$D/exp_${tag}_${w}_$mode
env "$@" systemd-run --user --scope -q -p MemoryMax=3G -p MemorySwapMax=1G -p CPUQuota=400% nice -n 19 ${BIN:-../rcore/target_exp/release/mantle} $D/$w.stl -o $out --force --quiet --foam-only $margs > $out.log 2>&1 || { echo "$out FAILED rc=$?"; exit; }
bash sym_report_v1.sh $out
python3 - $out <<'P'
import json,sys
s=json.load(open(sys.argv[1]+'/mantle_summary.json')); l=s['pipeline']['layers']
r=open(sys.argv[1]+'/mantle_report.md').read()
import re
g=lambda k: re.search(r'\| '+re.escape(k)+r' \| ([^|]*)\|',r).group(1).strip()
print('   repair_sj',l['repair_sj'],'merges',l['repair_merges'],'moves',l['smooth_moves'],'ge90',g('faces >= 90 deg (error)'),'maxno',g('max non-orthogonality').split()[0])
P
