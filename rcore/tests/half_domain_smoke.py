#!/usr/bin/env python3
"""Exercise the half-domain CLI on the repository's sphere.

Usage: python3 rcore/tests/half_domain_smoke.py /path/to/mantle
"""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    binary = Path(sys.argv[1]).resolve()
    sphere = Path(__file__).resolve().parents[2] / "examples/sphere.stl"
    with tempfile.TemporaryDirectory() as work:
        case = Path(work) / "half"
        result = subprocess.run(
            [str(binary), str(sphere), "-o", str(case),
             "--domain-origin", "-2,0,-2", "--domain-size", "4", "--level", "6",
             "--h-surf", "0.0625", "--h-max", "0.25",
             "--root-plane", "0", "--box-max", "2,2,2", "--foam-only"],
            capture_output=True, text=True,
        )
        assert (case / "root-hold.json").exists(), result.stderr
        stats = json.loads((case / "root-hold.json").read_text())
        assert stats["core_nodes"] > 0 and stats["nodes"] > 0, stats
        assert stats["cells_beyond_box_dropped_uncut"] > 0, stats
        points = (case / "constant/polyMesh/points").read_text()
        xyz = [tuple(map(float, p)) for p in re.findall(r"^\((\S+) (\S+) (\S+)\)$", points, re.M)]
        assert xyz
        assert abs(min(p[1] for p in xyz)) < 1e-8
        assert abs(max(p[1] for p in xyz) - 2) < 1e-8
        assert all(p[0] <= 2 + 1e-8 and p[2] <= 2 + 1e-8 for p in xyz)
        print(stats)
        print("Mesh exit code:", result.returncode)


if __name__ == "__main__":
    main()
