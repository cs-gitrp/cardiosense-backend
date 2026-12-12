"""Kaggle CPU job: describe ECG-Image-Database (variant counts per source, image sizes, metadata files)."""
import collections
import glob
import json
import os
import re

roots = glob.glob("/kaggle/input/**/D0", recursive=True)
base = os.path.dirname(roots[0]) if roots else "/kaggle/input"
counts, exts, sizes, other = collections.Counter(), collections.Counter(), {}, []
for dirpath, _, files in os.walk(base):
    for f in files:
        p = os.path.join(dirpath, f)
        m = re.match(r"(D\d)_(\d+)_(\d+)\.(\w+)$", f)
        if m:
            key = f"{m.group(1)}_v{m.group(3)}"
            counts[key] += 1
            exts[m.group(4).lower()] += 1
            if key not in sizes:
                try:
                    from PIL import Image
                    with Image.open(p) as im:
                        sizes[key] = [im.size[0], im.size[1], f]
                except Exception as e:
                    sizes[key] = str(e)[:60]
        elif not f.endswith((".dat", ".hea")):
            other.append(p.replace(base, ""))
out = {"base": base, "variants": dict(sorted(counts.items())), "extensions": dict(exts), "example_size": sizes,
       "other_files": other[:200], "records_per_source": {d: len(glob.glob(f"{base}/{d}/*")) for d in ("D0", "D1", "D2")}}
os.makedirs("/kaggle/working", exist_ok=True)
json.dump(out, open("/kaggle/working/image_db_summary.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "example_size"}, indent=1)[:6000])
