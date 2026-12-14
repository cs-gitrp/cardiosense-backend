"""Turn a Kaggle job script into a notebook, so a run can be followed cell by cell on kaggle.com.

Cells are marked the usual way:
    # %% [markdown]          a markdown cell: the comment lines below it, without their leading "# "
    # %% Title of a step     a code cell; the title becomes a "# ===" banner at the top of the cell
A script without markers becomes: its module docstring as a markdown cell, then one code cell.

Usage: python script_to_notebook.py job.py job.ipynb
"""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

MARK = re.compile(r"^# %%(?P<md>\s*\[markdown\])?\s*(?P<title>.*)$")
BANNER = "# " + "=" * 58


def _lines(text: str) -> list[str]:
    lines = text.split("\n")
    while lines and not lines[-1].strip():
        lines.pop()
    while lines and not lines[0].strip():
        lines.pop(0)
    return [l + "\n" for l in lines[:-1]] + lines[-1:] if lines else []


def _cell(kind: str, text: str) -> dict:
    c = {"cell_type": kind, "metadata": {}, "source": _lines(text)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def convert(source: str) -> dict:
    cells, kind, title, buf = [], None, "", []

    def flush():
        if kind is None:  # text before the first marker: code, kept as is, unless it is only the docstring
            text = "\n".join(buf)
            if text.strip():
                tree = ast.parse(text)
                only_doc = len(tree.body) == 1 and ast.get_docstring(tree) is not None
                if not only_doc:
                    cells.append(_cell("code", text))
            return
        if kind == "markdown":
            cells.append(_cell("markdown", "\n".join(re.sub(r"^# ?", "", l) for l in buf)))
        else:
            body = "\n".join(buf)
            if title:
                body = f"{BANNER}\n# {title}\n{BANNER}\n\n{body.strip()}"
            if body.strip():
                cells.append(_cell("code", body))

    lines = source.split("\n")
    if not any(MARK.match(l) for l in lines):  # no markers: docstring as the title, the rest as one cell
        tree = ast.parse(source)
        doc = ast.get_docstring(tree)
        body = source
        if doc and tree.body and isinstance(tree.body[0], ast.Expr):
            body = "\n".join(lines[tree.body[0].end_lineno:])
            cells.append(_cell("markdown", doc))
        cells.append(_cell("code", body))
    else:
        for line in lines:
            m = MARK.match(line)
            if m:
                flush()
                kind, title, buf = ("markdown" if m.group("md") else "code"), m.group("title").strip(), []
            else:
                buf.append(line)
        flush()
    for k, c in enumerate(cells):  # nbformat 4.5: every cell has a unique id
        c["id"] = f"cell-{k:03d}"
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                        "name": "python3"},
                                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    compile(src.read_text(encoding="utf-8"), str(src), "exec")  # refuse a script that does not even parse
    dst.write_text(json.dumps(convert(src.read_text(encoding="utf-8")), indent=1), encoding="utf-8")
