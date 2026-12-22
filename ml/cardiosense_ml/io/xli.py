"""XLI, the compression Philips uses for the waveforms in its ECG XML files.

Philips does not publish it. This is written from the public description of the format by Christopher A. Watford
("Philips Healthcare's Sierra ECG Format", sixlettervariable.blogspot.com, 26 Dec 2011) and his MIT-licensed
sierra-ecg-tools (github.com/sixlettervariables/sierra-ecg-tools), and checked against real files (tests/test_hospital_formats.py).

The data is one chunk per lead: int32 size, int16 kind (1 = compressed), int16 first delta, then `size` bytes of
LZW with fixed 10-bit codes, most significant bit first (1023 ends the chunk; the table stops growing when full).
Unpacked, a chunk holds the high bytes of n 16-bit numbers, then their n low bytes. Those numbers are the first two
samples and then the second differences, each stored one place late and with 64 added.
"""
from __future__ import annotations

import struct

import numpy as np

from .ecg import ECGInputError

BITS = 10
END = (1 << BITS) - 1
_DAMAGED = "The compressed waveform in the Philips file is damaged."
_ROOTS = [bytes([i]) for i in range(256)]


def _codes(chunk: bytes) -> list[int]:
    bits = np.unpackbits(np.frombuffer(chunk, np.uint8))
    n = len(bits) // BITS
    return (bits[: n * BITS].reshape(n, BITS) @ (1 << np.arange(BITS - 1, -1, -1))).tolist()


def lzw_decode(chunk: bytes, size: int) -> bytes:
    """Unpack to exactly `size` bytes; anything longer, shorter or inconsistent is an error."""
    table, out, total, previous = list(_ROOTS), [], 0, b""
    for code in _codes(chunk):
        if code == END:
            break
        if code < len(table):
            entry = table[code]
        elif code == len(table) and previous:  # the one code that may be used before it is defined
            entry = previous + previous[:1]
        else:
            raise ECGInputError(_DAMAGED)
        if previous and len(table) < END:
            table.append(previous + entry[:1])
        previous = entry
        out.append(entry)
        total += len(entry)
        if total > size:
            raise ECGInputError(_DAMAGED)
    if total != size:
        raise ECGInputError("The compressed waveform in the Philips file is cut short.")
    return b"".join(out)


def _samples(raw: bytes, first: int) -> np.ndarray:
    n = len(raw) // 2
    d = ((np.frombuffer(raw[:n], np.uint8).astype(np.int64) << 8) | np.frombuffer(raw[n:], np.uint8))
    d = d.astype(np.uint16).astype(np.int16).astype(np.int64)
    if n < 3:
        return d.astype(np.int16)
    second = -np.concatenate([[first], d[2:-1] - 64])            # x[i] - 2 x[i-1] + x[i-2], for i >= 2
    slope = np.concatenate([[d[1] - d[0]], second]).cumsum()      # x[i] - x[i-1], for i >= 1
    return np.concatenate([[d[0]], d[0] + slope.cumsum()]).astype(np.int16)  # 16-bit arithmetic wraps, as theirs does


def decode(data: bytes, leads: int, samples: int) -> list[np.ndarray]:
    """The first `leads` chunks, each exactly `samples` long (int16). Files carry 16 chunks; the rest are empty."""
    out, at = [], 0
    for _ in range(leads):
        if at + 8 > len(data):
            raise ECGInputError("The compressed waveform in the Philips file is cut short.")
        size, kind, first = struct.unpack_from("<ihh", data, at)
        at += 8
        if kind != 1:
            raise ECGInputError("The Philips file uses a waveform compression this reader does not know.")
        if size <= 0 or at + size > len(data):
            raise ECGInputError("The compressed waveform in the Philips file is cut short.")
        out.append(_samples(lzw_decode(data[at:at + size], 2 * samples), first))
        at += size
    return out
