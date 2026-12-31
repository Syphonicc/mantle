#!/usr/bin/env python3
"""Compare two regression-matrix tags (relax_matrix_v4.sh) on quality and time.

Usage: matrix_quality_cmp_v1.py A B   (tags, e.g. det unt1)
Per case: nonpositive cells, checkMesh failed checks, face-pyramid / wrong-oriented / severe non-ortho / skew face counts, max skewness,
wall on target, SU2 distorted elements, total time, peak layer prof. A '!' marks a quality metric that got worse in B.
"""
import json, re, sys, os

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "sk")
CASES = ["m6", "m6y1", "w2def", "w2y1", "sphere", "box"]


def cm(path):
    out = {}
    try:
        txt = open(path, errors="replace").read()
    except OSError:
        return out
    pats = {
        "pyr": r"Error in face pyramids: (\d+) faces",
        "wrongor": r"Wrong oriented .*?(\d+) faces",
        "nonorth": r"Number of severely non-orthogonal .*?faces: (\d+)",
        "skewf": r"Max skewness = [\d.e+-]+, (\d+) highly skew faces",
        "concave": r"(\d+) concave cells",
        "negvol": r"Zero or negative cell volume detected.*?(\d+)",
    }
    for k, p in pats.items():
        m = re.search(p, txt)
        out[k] = int(m.group(1)) if m else 0
    m = re.search(r"Max skewness = ([\d.e+-]+)", txt)
    out["maxskew"] = float(m.group(1)) if m else 0.0
    m = re.search(r"Failed (\d+) mesh checks", txt)
    out["failed"] = int(m.group(1)) if m else 0
    return out


def load(tag):
    res = {}
    try:
        lines = open(os.path.join(D, f"relax_{tag}.jsonl")).read().splitlines()
    except OSError:
        return res
    for ln in lines:
        try:
            j = json.loads(ln)
        except ValueError:
            continue
        c = j.get("tag", "").rsplit("_", 1)[0]
        r = res.setdefault(c, {})
        if "np" in j:
            r["np"] = j["np"] or 0
        if "on_spec" in j:
            r["on_spec"] = j["on_spec"]
        if "su2" in j:
            m = re.search(r"(\d+) \w+, volume elem", j["su2"])
            r["su2"] = int(m.group(1)) if m else 0
    for c in CASES:
        if c not in res:
            continue
        r = res[c]
        r.update(cm(os.path.join(D, f"{c}_{tag}", "log.checkMesh")))
        try:
            s = json.load(open(os.path.join(D, f"{c}_{tag}", "mantle_summary.json")))
            r["t"] = s["pipeline"]["t_total"]
            r["tl"] = s["pipeline"].get("t_layers_total", 0)
        except (OSError, KeyError, ValueError):
            pass
    return res


def main():
    a, b = sys.argv[1], sys.argv[2]
    A, B = load(a), load(b)
    keys = ["np", "failed", "pyr", "wrongor", "nonorth", "skewf", "maxskew", "on_spec", "su2"]
    worse_if_up = {"np", "failed", "pyr", "wrongor", "nonorth", "skewf", "maxskew", "su2"}
    nworse = 0
    for c in CASES:
        if c not in A or c not in B:
            continue
        ra, rb = A[c], B[c]
        cols = []
        for k in keys:
            if k not in ra and k not in rb:
                continue
            va, vb = ra.get(k, 0), rb.get(k, 0)
            bad = (vb > va + 1e-9) if k in worse_if_up else (vb < va - 1e-6)
            if k == "maxskew":
                bad = vb > va + 0.05
            nworse += bad
            fa = f"{va:.4g}" if isinstance(va, float) else str(va)
            fb = f"{vb:.4g}" if isinstance(vb, float) else str(vb)
            cols.append(f"{k} {fa}" + ("" if va == vb else f"->{fb}") + ("!" if bad else ""))
        t = f"t {ra.get('t', 0):.0f}->{rb.get('t', 0):.0f}s layers {ra.get('tl', 0):.0f}->{rb.get('tl', 0):.0f}s"
        print(f"{c:7s} {t} | " + " ".join(cols))
    print(f"worse metrics: {nworse}")


if __name__ == "__main__":
    main()
