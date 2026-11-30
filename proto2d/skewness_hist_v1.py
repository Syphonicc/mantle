#!/usr/bin/env python3
"""Cell skewness distributions of OpenFOAM meshes, side by side.

Two measures per cell:
  * equiangle skewness (0 = ideal, 1 = degenerate), the Fluent / Pointwise / Gambit definition: for every face (hanging points with a corner
    angle above 179 deg dropped, they are not corners of its shape), with corner angles theta and
    the ideal angle theta_e = 180 (n-2) / n of an n-gon (60 triangle, 90 quad), max((theta_max - theta_e) / (180 - theta_e),
    (theta_e - theta_min) / theta_e); the cell value is the maximum over its faces. Insensitive to aspect ratio (a thin layer hex scores 0).
  * OpenFOAM skewness (checkMesh definition, unbounded, > 4 counts as a failed check): `checkMesh -writeFields '(skewness)'` is run on the case
    when the field is missing (`--no-foam` skips it); needs the OpenFOAM environment.
Bins of 0.1 (equiangle) and 0.1 up to 1, then 1-2, 2-4, > 4 (OpenFOAM). Prints one JSON line per case; `--png` draws grouped bar charts.
usage: skewness_hist_v1.py CASE[:LABEL] ... [--png out.png] [--title T] [--no-foam]
"""
import argparse, json, os, re, subprocess
import numpy as np
import importlib.util

here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('wls', os.path.join(here, 'wall_layer_stats_v1.py'))
wls = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wls)

EQ_BINS = np.linspace(0, 1, 11)
FO_BINS = np.array([0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1, 2, 4, np.inf])


def equiangle(pts, faces, own, nei, ncell):
    cell = np.zeros(ncell)
    byn = {}
    for i, f in enumerate(faces):
        byn.setdefault(len(f), []).append(i)
    for n, idx in byn.items():
        idx = np.array(idx)
        F = np.array([faces[i] for i in idx])
        P = pts[F]  # (m, n, 3)
        a = np.roll(P, 1, axis=1) - P
        b = np.roll(P, -1, axis=1) - P
        c = np.einsum('ijk,ijk->ij', a, b) / (np.linalg.norm(a, axis=2) * np.linalg.norm(b, axis=2) + 1e-300)
        th = np.degrees(np.arccos(np.clip(c, -1, 1)))
        # hanging points (corner angle ~180 deg, octree 2:1 faces) are not corners of the face's shape: drop them
        keep = th < 179.0
        ne = np.maximum(keep.sum(axis=1), 3)
        te = 180.0 * (ne - 2) / ne
        tmax = np.where(keep, th, -np.inf).max(axis=1)
        tmin = np.where(keep, th, np.inf).min(axis=1)
        s = np.maximum((tmax - te) / (180 - te), (te - tmin) / te)
        s[keep.sum(axis=1) < 3] = 1.0
        np.maximum.at(cell, own[idx], s)
        m = idx < len(nei)
        np.maximum.at(cell, nei[idx[m]], s[m])
    return np.clip(cell, 0, 1)


def foam_skew(case, run):
    for t in ['0', 'constant']:
        p = os.path.join(case, t, 'skewness')
        if os.path.exists(p):
            break
    else:
        if not run:
            return None
        subprocess.run(['checkMesh', '-case', case, '-writeFields', '(skewness)', '-constant'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        cands = [os.path.join(case, t, 'skewness') for t in ['0', 'constant']]
        p = next((c for c in cands if os.path.exists(c)), None)
        if p is None:
            return None
    txt = open(p).read()
    m = re.search(r'internalField\s+nonuniform\s+List<scalar>\s*(\d+)\s*\(', txt)
    if not m:
        m2 = re.search(r'internalField\s+uniform\s+(\S+);', txt)
        return None if not m2 else np.array([float(m2.group(1))])
    n = int(m.group(1))
    return np.array(txt[m.end():].split(None, n)[:n], dtype=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cases', nargs='+')
    ap.add_argument('--png', default='')
    ap.add_argument('--title', default='')
    ap.add_argument('--no-foam', action='store_true')
    a = ap.parse_args()
    res = []
    for cs in a.cases:
        case, label = (cs.split(':', 1) + [os.path.basename(cs.rstrip('/'))])[:2] if ':' in cs else (cs, os.path.basename(cs.rstrip('/')))
        pm = os.path.join(case, 'constant', 'polyMesh')
        pts = wls.read_points(os.path.join(pm, 'points'))
        faces = wls.read_faces(os.path.join(pm, 'faces'))
        own = wls.read_labels(os.path.join(pm, 'owner'))
        nei = wls.read_labels(os.path.join(pm, 'neighbour'))
        ncell = int(max(own.max(), nei.max())) + 1
        eq = equiangle(pts, faces, own, nei, ncell)
        fo = foam_skew(case, not a.no_foam)
        r = {'label': label, 'cells': ncell, 'equiangle_bins': EQ_BINS.tolist(), 'equiangle_counts': np.histogram(eq, EQ_BINS)[0].tolist(),
             'equiangle_mean': float(eq.mean()), 'equiangle_max': float(eq.max()), 'equiangle_frac_below_0p5': float((eq < 0.5).mean()),
             'equiangle_n_above_0p9': int((eq > 0.9).sum())}
        if fo is not None and len(fo) == ncell:
            r.update({'foam_bins': [float(x) for x in FO_BINS[:-1]] + ['inf'], 'foam_counts': np.histogram(fo, FO_BINS)[0].tolist(),
                      'foam_max': float(fo.max()), 'foam_n_above_4': int((fo > 4).sum())})
        print(json.dumps(r), flush=True)
        res.append(r)
    if a.png:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        cols = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300']
        panels = [('equiangle', 'equiangle skewness (0 ideal, 1 degenerate)', [f'{EQ_BINS[i]:.1f}-{EQ_BINS[i+1]:.1f}' for i in range(10)])]
        if all('foam_counts' in r for r in res):
            panels.append(('foam', 'OpenFOAM skewness (checkMesh; > 4 fails)', [f'{FO_BINS[i]:g}-{FO_BINS[i+1]:g}' for i in range(10)] + ['1-2', '2-4', '> 4']))
        fig, axs = plt.subplots(len(panels), 1, figsize=(11, 3.8 * len(panels)), facecolor='#fcfcfb')
        axs = np.atleast_1d(axs)
        for ax, (key, name, lab) in zip(axs, panels):
            nb = len(lab)
            w = 0.8 / len(res)
            for k, r in enumerate(res):
                c = np.array(r[key + '_counts'], float)
                frac = 100 * c / max(r['cells'], 1)
                x = np.arange(nb) + (k - (len(res) - 1) / 2) * w
                ax.bar(x, np.maximum(frac, 1e-4), w * 0.92, color=cols[k % len(cols)], label=f"{r['label']} ({r['cells']:,} cells)")
            ax.set_yscale('log')
            ax.set_ylim(1e-4, 150)
            ax.set_xticks(np.arange(nb))
            ax.set_xticklabels(lab, fontsize=8)
            ax.set_ylabel('% of cells (log)', color='#52514e')
            ax.set_title(name, loc='left', fontsize=10, color='#0b0b0b')
            ax.set_facecolor('#fcfcfb')
            ax.grid(axis='y', color='#e4e3df', lw=0.6)
            ax.set_axisbelow(True)
            for s in ['top', 'right']:
                ax.spines[s].set_visible(False)
            ax.legend(frameon=False, fontsize=8)
        if a.title:
            fig.suptitle(a.title, x=0.01, ha='left', fontsize=11)
        fig.tight_layout()
        fig.savefig(a.png, dpi=150)


if __name__ == '__main__':
    main()
