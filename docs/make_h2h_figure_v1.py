#!/usr/bin/env python3
"""Compose the head-to-head README figure (2 x 2: leading / trailing edge, mantle / snappyHexMesh) from four renders of render_figures_v2.py.
usage: make_h2h_figure_v1.py IMG_DIR OUT.png "TITLE" "LEFT LABEL" "RIGHT LABEL"
IMG_DIR holds mantle_y1_le.png, mantle_y1_te.png, snappy_y1_le.png, snappy_y1_te.png.
"""
import sys
from PIL import Image, ImageDraw, ImageFont

src, out_path, title, left, right = sys.argv[1:6]
ims = [[Image.open(f'{src}/{m}_{r}.png').convert('RGB') for m in ('mantle_y1', 'snappy_y1')] for r in ('le', 'te')]
w, h = ims[0][0].size
pad, top, lab = 12, 70, 40
W, H = 2 * w + 3 * pad, top + 2 * (h + lab) + pad
out = Image.new('RGB', (W, H), 'white')
d = ImageDraw.Draw(out)


def font(sz):
    for p in ['/usr/share/fonts/google-noto/NotoSans-Bold.ttf', '/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf']:
        try:
            return ImageFont.truetype(p, sz)
        except OSError:
            pass
    return ImageFont.load_default()


f = font(24)
d.text((pad, 18), title, fill='black', font=f)
for r in range(2):
    for c in range(2):
        x, y = pad + c * (w + pad), top + r * (h + lab)
        d.text((x, y + 4), ['leading edge', 'trailing edge'][r] + ': ' + [left, right][c], fill='black', font=f)
        out.paste(ims[r][c], (x, y + lab))
out.save(out_path)
print(out.size)
