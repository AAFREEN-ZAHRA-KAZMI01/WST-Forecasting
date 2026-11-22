"""Flatten the alpha channel and limit figures to 2000 px width: pdfLaTeX compiles ~7x faster (Overleaf free-plan time limit)."""
import glob, sys
from PIL import Image
for f in glob.glob((sys.argv[1] if len(sys.argv) > 1 else "/home/claude/phase4/paper/figs") + "/*.png"):
    im = Image.open(f); ch = False
    if im.mode != "RGB":
        im = im.convert("RGBA"); bg = Image.new("RGB", im.size, "white"); bg.paste(im, mask=im.split()[3]); im = bg; ch = True
    if im.width > 2000: im = im.resize((2000, round(im.height * 2000 / im.width)), Image.LANCZOS); ch = True
    if ch: im.save(f, optimize=True)
print("figures ready")
