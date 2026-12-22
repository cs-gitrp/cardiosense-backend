"""Page layouts the coach knows: which lead sits in which cell, and which seconds of the recording each lead shows.

A layout here is the 12-lead block only (`block`: rows x columns of lead names). Rhythm strips under it are drawn and
scored (lead II's strip, as in the benchmark) but are not part of the block the overlay shows.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...io.ecg import LEADS

# class order of the model's layout output; "none" = no ECG page in the frame
CLASSES = ("3x4", "6x2", "12x1", "6x1_limb", "6x1_chest", "none")
LIMB = ("I", "II", "III", "aVR", "aVL", "aVF")
CHEST = ("V1", "V2", "V3", "V4", "V5", "V6")
CABRERA = ("aVL", "I", "-aVR", "II", "aVF", "III")


@dataclass(frozen=True)
class Layout:
    cls: str                          # one of CLASSES
    family: str                       # the digitiser's layout hint: 3x4 | 6x2 | 12x1 | 6x1
    block: tuple[tuple[str, ...], ...]
    rhythm: tuple[str, ...] = ()
    seconds: float = 10.0             # recording time the page's width shows
    mm_per_s: float = 25.0

    @property
    def rows(self) -> int:
        return len(self.block)

    @property
    def cols(self) -> int:
        return len(self.block[0])

    @property
    def leads(self) -> tuple[str, ...]:
        """Leads printed in the block, in LEADS order ('-aVR' counts as aVR)."""
        have = {c.lstrip("-") for r in self.block for c in r}
        return tuple(l for l in LEADS if l in have)

    def cell(self, lead: str) -> tuple[int, int]:
        for r, row in enumerate(self.block):
            for c, name in enumerate(row):
                if name.lstrip("-") == lead:
                    return r, c
        raise KeyError(lead)


def _cols(*cols) -> tuple[tuple[str, ...], ...]:
    return tuple(zip(*cols))


_34 = _cols(("I", "II", "III"), ("aVR", "aVL", "aVF"), ("V1", "V2", "V3"), ("V4", "V5", "V6"))
LAYOUTS: dict[str, Layout] = {
    "3x4": Layout("3x4", "3x4", _34),
    "3x4+1R": Layout("3x4", "3x4", _34, ("II",)),
    "3x4+3R": Layout("3x4", "3x4", _34, ("V1", "II", "V5")),
    "6x2": Layout("6x2", "6x2", _cols(LIMB, CHEST)),
    "6x2+1R": Layout("6x2", "6x2", _cols(LIMB, CHEST), ("II",)),
    "12x1": Layout("12x1", "12x1", _cols(LIMB + CHEST)),
    "6x1_limb": Layout("6x1_limb", "6x1", _cols(LIMB), seconds=5.0, mm_per_s=50.0),
    "6x1_cabrera": Layout("6x1_limb", "6x1", _cols(CABRERA), seconds=5.0, mm_per_s=50.0),
    "6x1_chest": Layout("6x1_chest", "6x1", _cols(CHEST), seconds=5.0, mm_per_s=50.0),
}


def printed_window(layout: Layout, n: int, fs: float) -> np.ndarray:
    """[n, 12] bool: the samples of the recording the page shows, rhythm strips included (the scoring mask)."""
    m = np.zeros((n, 12), bool)
    w = layout.seconds / layout.cols
    for lead in layout.leads:
        c = layout.cell(lead)[1]
        a, b = int(round(c * w * fs)), int(round((c + 1) * w * fs))
        m[a:min(b, n), LEADS.index(lead)] = True
    for lead in layout.rhythm:
        m[:min(n, int(round(layout.seconds * fs))), LEADS.index(lead)] = True
    return m
