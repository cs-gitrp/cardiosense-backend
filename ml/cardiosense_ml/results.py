"""Results files: the only source of numbers for the website, the README and the papers.

Each run writes one JSON file with what was measured, on which data, by which
code, so any number can be traced and rebuilt.
"""
from __future__ import annotations

import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def _git_commit(cwd: Path) -> str | None:
    stamp = cwd / "BUILD"  # written by tools/kaggle_run.sh, where git is absent
    if stamp.exists():
        return stamp.read_text().strip() or None
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=cwd, capture_output=True, text=True, timeout=10
        ).stdout.strip() or None
    except Exception:
        return None


def stamp(payload: dict) -> dict:
    """payload with the run's code commit, time and Python in front of it.

    For results written straight to a file instead of through write(). Every result must carry the commit it was
    produced by: on 22 Dec 2026 a Kaggle job silently ran against a bundle 100+ commits old (tools/kaggle_run.sh now
    refuses that), and the results that could NOT be audited afterwards were exactly the ones missing this field.
    """
    return {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code_commit": _git_commit(Path(__file__).parent),
        "python": platform.python_version(),
        **payload,
    }


def write(out_dir: str | Path, name: str, payload: dict) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "name": name,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code_commit": _git_commit(Path(__file__).parent),
        "python": platform.python_version(),
        **payload,
    }
    path = out_dir / f"{name}.json"
    path.write_text(json.dumps(record, indent=2, sort_keys=False))
    return path
