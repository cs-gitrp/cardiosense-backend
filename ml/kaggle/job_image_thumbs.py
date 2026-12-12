"""Kaggle CPU job: one thumbnail per image variant (D0, D1, D2 examples) so the variants can be labelled by eye."""
import glob
import os

from PIL import Image

base = os.path.dirname(glob.glob("/kaggle/input/**/D0", recursive=True)[0])
out = "/kaggle/working/thumbs"
os.makedirs(out, exist_ok=True)
for rec in ("D0/D0_000022", "D1/D1_000001", "D2/D2_000001"):
    for p in sorted(glob.glob(f"{base}/{rec}/*")):
        if p.endswith((".dat", ".hea", ".pdf")):
            continue
        try:
            with Image.open(p) as im:
                im = im.convert("RGB")
                im.thumbnail((900, 900))
                im.save(f"{out}/{os.path.basename(p).rsplit('.', 1)[0]}.jpg", quality=80)
        except Exception as e:
            print("skip", p, e)
print(sorted(os.listdir(out)))
