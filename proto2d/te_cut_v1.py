#!/usr/bin/env pvpython
"""Trailing-edge cut of OpenFOAM meshes: plane y = Y (span station), polygon cells of the cut drawn with edges, zoomed on the trailing edge.

usage: pvpython te_cut_v1.py OUT.png --y 0.6 --xte 0.976 --zte 0.0 --half 0.05 CASE:LABEL [CASE:LABEL ...]
One panel per case, side by side. The cut keeps the polygon cross-sections of the cells (no triangulation).
"""
import argparse, os
from paraview.simple import *

ap = argparse.ArgumentParser()
ap.add_argument('out')
ap.add_argument('cases', nargs='+')
ap.add_argument('--y', type=float, default=0.6)
ap.add_argument('--xte', type=float, required=True)
ap.add_argument('--zte', type=float, default=0.0)
ap.add_argument('--half', type=float, default=0.05)
ap.add_argument('--px', type=int, default=900)
a = ap.parse_args()

layout = CreateLayout('cut')
views = []
for k, cl in enumerate(a.cases):
    case, label = cl.split(':', 1)
    foam = os.path.join(case, 'case.foam')
    open(foam, 'a').close()
    r = OpenFOAMReader(FileName=foam)
    r.MeshRegions = ['internalMesh']
    r.CellArrays = []
    s = Slice(Input=r)
    s.SliceType = 'Plane'
    s.SliceType.Origin = [a.xte, a.y, a.zte]
    s.SliceType.Normal = [0.0, 1.0, 0.0]
    s.Triangulatetheslice = 0
    v = CreateView('RenderView')
    v.ViewSize = [a.px, a.px]
    v.OrientationAxesVisibility = 0
    v.Background = [1, 1, 1]
    try:
        v.UseColorPaletteForBackground = 0
    except Exception:
        pass
    d = Show(s, v)
    d.Representation = 'Surface With Edges'
    d.DiffuseColor = [0.93, 0.93, 0.95]
    d.AmbientColor = [0.93, 0.93, 0.95]
    d.EdgeColor = [0.1, 0.1, 0.25]
    d.LineWidth = 1.0
    t = Text(Text=label)
    td = Show(t, v)
    td.FontSize = 14
    td.Color = [0, 0, 0]
    td.WindowLocation = 'Upper Left Corner'
    v.CameraPosition = [a.xte, a.y - 10.0, a.zte]
    v.CameraFocalPoint = [a.xte, a.y, a.zte]
    v.CameraViewUp = [0, 0, 1]
    v.CameraParallelProjection = 1
    v.CameraParallelScale = a.half
    if k == 0:
        layout.AssignView(0, v)
    else:
        layout.SplitHorizontal(0 if k == 1 else 2 * k - 2, 1.0 - 1.0 / (k + 1))
        layout.AssignView(2 * k, v)
    views.append(v)
SaveScreenshot(a.out, layout, ImageResolution=[a.px * len(views), a.px])
print('wrote', a.out)
