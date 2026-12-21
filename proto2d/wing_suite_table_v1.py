#!/usr/bin/env python3
"""Table of a wing suite run (runs/wings/suite_TAG.jsonl): one row per wing and mode. usage: wing_suite_table_v1.py TAG [--md]"""
import json, sys
rows = [json.loads(l) for l in open(f'runs/wings/suite_{sys.argv[1]}.jsonl') if l.strip()]
md = '--md' in sys.argv
hdr = ['wing', 'mode', 'cells', 'secs', 'mem_mb', 'neg', 'pyr', 'sev70', 'skew', 'mesh_ok', 'lifted', 'on_spec%', 'cont2%']
f = lambda r: [r.get('wing'), r.get('mode'), r.get('cells'), r.get('secs'), r.get('mem_mb'), r.get('neg'), r.get('pyr'), r.get('sev70'), r.get('skew'),
               r.get('mesh_ok'), r.get('lifted'), None if r.get('on_spec') is None else round(100 * r['on_spec'], 3),
               None if r.get('cont_2') is None else round(100 * r['cont_2'], 3)] if 'error' not in r else [r.get('wing'), r.get('mode'), 'ERROR ' + r['error']]
out = [hdr] + [list(map(str, f(r))) for r in rows if 'done' not in r]
if md:
    print('| ' + ' | '.join(out[0]) + ' |'); print('|' + '---|' * len(out[0]))
    for r in out[1:]: print('| ' + ' | '.join(r) + ' |')
else:
    w = [max(len(r[i]) if i < len(r) else 0 for r in out) for i in range(len(hdr))]
    for r in out: print('  '.join(c.ljust(w[i]) for i, c in enumerate(r)))
