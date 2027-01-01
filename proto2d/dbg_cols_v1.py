#!/usr/bin/env python3
"""Summarise a MANTLE_DBG_COLS dump (layers.rs): for the bad quads, the kinds of their four columns (straight fan spoke / curved field
column / edge node / forced), the largest angle between two of their column directions (shell vertex - wall node), and their foot spread.
usage: dbg_cols_v1.py DUMP [--max 15]"""
import sys, json, numpy as np, collections
L = [json.loads(l) for l in open(sys.argv[1])]; mx = int(sys.argv[sys.argv.index('--max') + 1]) if '--max' in sys.argv else 15
cols = {d['col']: d for d in L if 'col' in d}; quads = [d for d in L if 'quad' in d]
kind = lambda c: ('E' if c['edge'] else '') + ('F' if c['forced'] else '') + ('C' if c['curved'] else ('S%d' % c['csize']))
bad = [q for q in quads if q['bad'] and all(i in cols for i in q['v'])]
print(f"{len(cols)} columns, {len(quads)} quads, {len(bad)} bad")
cnt = collections.Counter(); rows = []
for q in bad:
    cs = [cols[i] for i in q['v']]; ks = ''.join(sorted(set(kind(c) for c in cs)))
    d = [np.subtract(c['v'], c['w']) for c in cs]; d = [x / np.linalg.norm(x) for x in d]
    ang = max(np.degrees(np.arccos(np.clip(d[i] @ d[j], -1, 1))) for i in range(4) for j in range(i + 1, 4))
    ws = np.array([c['w'] for c in cs]); spread = max(np.linalg.norm(ws[i] - ws[j]) for i in range(4) for j in range(4))
    h = np.mean([np.linalg.norm(np.subtract(c['v'], c['w'])) for c in cs])
    cnt[ks] += 1; rows.append((ang, ks, round(spread / h, 3), [round(x, 4) for x in np.mean(ws, 0)], len(set(c['wid'] for c in cs))))
print('column kinds of bad quads:', dict(cnt.most_common()))
print('angle between column directions: p50 %.0f  p90 %.0f deg' % tuple(np.percentile([r[0] for r in rows], [50, 90])) if rows else '')
for r in sorted(rows, reverse=True)[:mx]: print(' ang %5.1f kinds %-8s foot-spread/h %6.3f  foot %s  wall nodes %d' % r)
allk = collections.Counter(kind(c) for c in cols.values()); print('all columns:', dict(allk.most_common(8)))
