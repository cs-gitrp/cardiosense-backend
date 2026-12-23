"""Opening one of the map's neighbours beside your own beat (feature 19).

The map (evidence/mapping.py) already tells a reading which 15 recordings lie nearest to it in what the model sees. This
module carries the other half: the average beat of any one of those recordings, so it can be drawn next to yours.

What it is, and is not:
  * a neighbour is NOT matched to you. The normal twin (cardiosense_ml/twin) picks a recording at a similar heart rate
    and axis and compares it segment by segment; a neighbour is only "near you in the model's own view", which is not a
    statement about either heart. Nothing here is compared, scored or marked.
  * the useful part is what cardiologists wrote on that recording. That is a label from PTB-XL, not our model's reading.
  * only recordings the map holds can be opened, so a neighbour is always one the reading itself named.

The beats are the same ones the normal twin's library is cut from (twin/build.py extract(), one median beat per record,
2 uV steps, stored as first differences over time), so a neighbour and a twin are drawn from identical measurements.
Records whose beat could not be measured are not in the bundle and answer 404.

Source: PTB-XL 1.0.3 (Wagner et al., Scientific Data 2020), CC BY 4.0, https://physionet.org/content/ptb-xl/1.0.3/
"""
from __future__ import annotations

import datetime
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from ..measure import LEADS
from ..twin.beat import N_PRE, OUT_FS
from ..twin.library import AMPS, BOUNDS, IVS, unpack

VERSION = 1
BUNDLE_FILE, CARD_FILE = "neighbours.npz", "card.json"
NAME = "map-neighbours"
WHAT = ("The average beat of one recording the model's map puts near yours, with what cardiologists wrote on it. It is "
        "a different person, not matched to you and not compared with you: being near in the map means the model sees "
        "the two recordings alike, which is not a statement about either heart.")
SOURCE = ("PTB-XL 1.0.3 (Wagner et al., Scientific Data 2020), CC BY 4.0, "
          "https://physionet.org/content/ptb-xl/1.0.3/")
ARRAYS = ("ecg_id", "wave", "amps", "intervals", "bounds", "n_beats", "age", "sex", "unusable_bits")


def _bits(names) -> int:
    """Lead names that could not be read -> one bit per lead of LEADS."""
    return int(sum(1 << i for i, lead in enumerate(LEADS) if lead in set(names)))


# ------------------------------------------------------------------------------------------------ build
def build(beats_npz, records_json, map_dir, out) -> dict:
    """twin extract()'s beats.npz + records.json, cut to the ECGs the map holds -> out/neighbours.npz and card.json."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    beats = dict(np.load(Path(beats_npz)))
    meta = json.loads((Path(map_dir) / "meta.json").read_text(encoding="utf-8"))
    map_ids = np.fromfile(Path(map_dir) / "ecg_id_i32.bin", np.int32)
    keep = np.flatnonzero(np.isin(beats["ecg_id"], map_ids))  # only what a reading can actually name
    unusable = {int(r["ecg_id"]): _bits(r.get("unusable") or ()) for r in json.loads(Path(records_json).read_text())}
    arrays = {k: v[keep] for k, v in beats.items()}
    arrays["unusable_bits"] = np.array([unusable.get(int(e), 0) for e in arrays["ecg_id"]], np.uint16)
    missing = [k for k in ARRAYS if k not in arrays]
    if missing:
        raise RuntimeError(f"{beats_npz} is missing {missing}")
    np.savez_compressed(out / BUNDLE_FILE, **{k: arrays[k] for k in ARRAYS})
    data = (out / BUNDLE_FILE).read_bytes()
    card = {
        "name": NAME, "version": str(VERSION), "created": datetime.date.today().isoformat(), "what": WHAT, "source": SOURCE, "licence": "CC BY 4.0",
        "bundle": {"file": BUNDLE_FILE, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
                   "n": int(len(arrays["ecg_id"])), "map_version": meta.get("version"), "map_n": int(meta["n"]),
                   "beat": {"samples": int(beats["wave"].shape[1]), "leads": list(LEADS), "step_uv": 2,
                            "fs": OUT_FS, "t0_index": N_PRE,
                            "frame": "time 0 is QRS onset, 400 ms before to 720 ms after (cardiosense_ml/twin/beat.py)",
                            "from": "cardiosense_ml/twin/build.py extract(), one median beat per recording"}},
        "not_in_bundle": {"n": int(len(map_ids) - len(keep)),
                          "why": "no average beat could be measured from the recording; these answer 404"},
        "compared": False,
        "note": ("Nothing on this page is compared, scored or marked. A difference between two people is not a finding, "
                 "and the labels shown are what cardiologists wrote on that recording, not our model's reading."),
    }
    (out / CARD_FILE).write_text(json.dumps(card, indent=1), encoding="utf-8")
    return card


# ------------------------------------------------------------------------------------------------ serve
class Neighbours:
    """neighbours.npz, checked against its card. Read-only after load."""

    def __init__(self, folder: str | Path):
        folder = Path(folder)
        self.card = json.loads((folder / CARD_FILE).read_text(encoding="utf-8"))
        data = (folder / self.card["bundle"]["file"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != self.card["bundle"]["sha256"]:
            raise RuntimeError(f"{BUNDLE_FILE} does not match {CARD_FILE} (wrong or corrupted file, or a git LFS pointer)")
        self.a = dict(np.load(io.BytesIO(data)))
        self.row = {int(e): i for i, e in enumerate(self.a["ecg_id"])}

    def __len__(self) -> int:
        return len(self.a["ecg_id"])

    def __contains__(self, ecg_id) -> bool:
        return int(ecg_id) in self.row

    def record(self, ecg_id) -> dict:
        """One recording's beat and measurements, in the shape the API serves (KeyError if it has none)."""
        i = self.row[int(ecg_id)]
        a = self.a
        num = lambda v, n=1: None if not np.isfinite(v) else round(float(v), n)
        wave = unpack(a["wave"][i])
        bits = int(a["unusable_bits"][i])
        unusable = [lead for j, lead in enumerate(LEADS) if bits >> j & 1]
        return {
            "ecg_id": int(a["ecg_id"][i]),
            "age": None if not np.isfinite(a["age"][i]) else int(a["age"][i]),
            "sex": {0: "m", 1: "f"}.get(int(a["sex"][i])),
            "beats_averaged": int(a["n_beats"][i]),
            "intervals": {k: num(v) for k, v in zip(IVS, a["intervals"][i])},
            "amplitudes_mv": {k: [num(v, 3) for v in a["amps"][i, j]] for j, k in enumerate(AMPS)},
            "bounds_ms": {k: num(v) for k, v in zip(BOUNDS, a["bounds"][i])},
            "leads": list(LEADS),
            "fs": OUT_FS, "t0_index": N_PRE,  # time 0 is QRS onset, at this sample (twin/beat.py's frame)
            "unusable": unusable,
            "wave_mv": [None if lead in unusable else [round(float(v), 3) for v in wave[:, j]]
                        for j, lead in enumerate(LEADS)],
        }


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--beats", required=True, help="twin extract() beats.npz")
    p.add_argument("--records", required=True, help="twin extract() records.json")
    p.add_argument("--map", required=True, help="the map's folder (meta.json, ecg_id_i32.bin)")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    print(json.dumps(build(a.beats, a.records, a.map, a.out), indent=1)[:900])


if __name__ == "__main__":
    main()
