#!/bin/bash
# one line per case dir: quality counts and layer repair stats from mantle_summary.json. usage: bash sym_report_v1.sh DIR...
for d in "$@"; do python3 -c "
import json,sys;d=sys.argv[1];s=json.load(open(d+'/mantle_summary.json'));q=s['quality'];l=s['pipeline']['layers']
print(d.split('/')[-1],'neg',q['n_nonpositive_volume'],'pyr',q['n_face_pyramid_errors'],'sev70',q['n_non_orthogonal_gt70'],'skew',q['n_skew_gt4'],'rounds',l['repair_rounds'],'pass0',l['pass0_nonpositive'],'prepol',l['prepolish_nonpositive'],'t',round(s['t']['total']))" $d; done
