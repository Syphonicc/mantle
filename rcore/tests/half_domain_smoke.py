#!/usr/bin/env python3
"""Check the half-sphere and both root patches without installing either solver.

Usage: python3 rcore/tests/half_domain_smoke.py /path/to/mantle
"""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def check_foam(mesh, stats):
    points = (mesh / "points").read_text()
    xyz = [tuple(map(float, p)) for p in re.findall(r"^\((\S+) (\S+) (\S+)\)$", points, re.M)]
    assert xyz
    assert min(p[1] for p in xyz) == 0
    assert abs(max(p[1] for p in xyz) - 2) < 1e-8
    assert all(p[0] <= 2 + 1e-8 and p[2] <= 2 + 1e-8 for p in xyz)
    boundary = (mesh / "boundary").read_text()
    root = re.search(r"\broot\s*\{\s*type\s+patch;\s*nFaces\s+(\d+);\s*startFace\s+(\d+);", boundary)
    assert root and "farfield" in boundary and "orphan" not in boundary
    count, start = map(int, root.groups())
    assert count == stats["root_faces"] > 0
    faces = re.findall(r"^\d+\(([^)]+)\)$", (mesh / "faces").read_text(), re.M)
    on_plane = {i for i, face in enumerate(faces) if all(xyz[int(v)][1] == 0 for v in face.split())}
    assert on_plane == set(range(start, start + count))


def check_su2(path):
    lines = path.read_text().splitlines()
    markers = {s.split("=")[1].strip(): i for i, s in enumerate(lines) if s.startswith("MARKER_TAG=")}
    assert set(markers) == {"wall", "farfield", "root"}
    start = next(i for i, s in enumerate(lines) if s.startswith("NPOIN=")) + 1
    i = markers["root"]
    count = int(lines[i + 1].split("=")[1])
    faces = lines[i + 2:i + 2 + count]
    assert len(faces) == count > 0
    for face in faces:
        for vertex in face.split()[1:]:
            assert abs(float(lines[start + int(vertex)].split()[1])) < 1e-12


def main():
    binary = Path(sys.argv[1]).resolve()
    sphere = Path(__file__).resolve().parents[2] / "examples/sphere.stl"
    with tempfile.TemporaryDirectory() as work:
        case = Path(work) / "half"
        args = [str(binary), str(sphere), "-o", str(case),
                "--domain-origin", "-2,0,-2", "--domain-size", "4", "--level", "6",
                "--h-surf", "0.0625", "--h-max", "0.25", "--box-max", "2,2,2"]
        for y in ("0.02", "0.1"):
            bad = subprocess.run(args + ["--root-plane", y], capture_output=True, text=True)
            assert bad.returncode != 0 and "lower y face" in bad.stderr, bad.stderr
            assert not case.exists()

        result = subprocess.run(args + ["--root-plane", "0"], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        stats = json.loads((case / "root-hold.json").read_text())
        summary = json.loads((case / "mantle_summary.json").read_text())
        assert summary["half_domain"] == stats
        assert summary["orphan_faces"] == summary["nonpositive_cells"] == 0
        assert summary["pipeline"]["su2"]["nonpositive"] == 0
        assert stats["core_nodes"] > 0 and stats["nodes"] > 0, stats
        assert stats["largest_move"] <= stats["capture_distance"] == 0.5 * summary["h_surf"]
        assert stats["cells_beyond_box_dropped_uncut"] > 0
        assert stats["checked_cells"] > 0 and stats["invalid_cells"] == 0
        report = (case / "mantle_report.md").read_text()
        counts = re.search(r"core (\d+) \+ pillow (\d+) \+ layers (\d+)", report)
        assert counts and sum(map(int, counts.groups())) == summary["cells"]
        assert int(counts[1]) == summary["pipeline"]["core_cells"]
        check_foam(case / "constant/polyMesh", stats)
        check_su2(case / "mesh.su2")
        print(stats)


if __name__ == "__main__":
    main()
