#!/usr/bin/env python3
"""Turn the Colab ".py" exports in this folder back into .ipynb notebooks.

    python py_to_ipynb.py          # write NAME.ipynb beside every NAME.py
    python py_to_ipynb.py --check  # verify the notebooks on disk, write nothing

How an export is split into cells:
  - A triple-quoted string that is a whole top-level statement (the module
    docstring included) is a markdown cell. Strings inside a statement
    (assignments, function docstrings, call arguments) stay code.
  - The code between two markdown strings is one code cell. Lines starting
    with "!" or "%" are kept as written.
  - An export with no markdown besides its docstring is split at comment
    banners instead (a rule line, title line(s), a rule line), for example
        # ==========
        # CELL 1: Install
        # ==========
    The banner stays at the top of its code cell.
  - The first cell, when it is markdown, gets a "# " heading if it has none.

Standard library only. Notebooks carry no outputs.

Author: Pratinav Seth (Lexsi Labs, AI Safety)
"""

import ast
import io
import json
import re
import sys
import tokenize
from pathlib import Path

RULE = re.compile(r"#\s*(\W)\1{9,}\s*$")  # "# ==========" and the like
# ponytail: "!cmd" and "%magic" lines are swapped for `pass` so ast can read
# an export. A Python continuation line that starts with "%" would break this;
# write it another way if one ever shows up.
SHELL = re.compile(r"^([ \t]*)[!%].*$", re.M)
SAMPLE = '''# -*- coding: utf-8 -*-
"""Title

About.
"""

"""## 1. Install"""

!pip install x
%matplotlib inline

"""## 2. Code"""

PROMPT = """
not markdown
"""
def f():
    """Not markdown."""
print("""
## not markdown
""")
'''
BANNER_SAMPLE = '''"""
Title
"""
# ==========
# CELL 1: a
# ==========
x = 1

# ==========
# CELL 3: b
# ==========
y = 2
'''


def load(text):
    """Return (lines, parseable source, {first line: end line} per markdown string)."""
    lines = text.split("\n")
    if lines[0].startswith("# -*- coding"):
        lines[0] = ""  # blanked, not removed, so ast line numbers still match
    src = SHELL.sub(r"\1pass", "\n".join(lines))
    spans = {}
    for node in ast.parse(src).body:
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            raw = "\n".join(lines[node.lineno - 1 : node.end_lineno]).rstrip()
            if raw[:3] in ('"""', "'''") and raw.endswith(raw[:3]) and len(raw) >= 6:
                spans[node.lineno - 1] = node.end_lineno
    return lines, src, spans


def banner_starts(lines, src):
    """Line numbers of the rule line that opens each comment banner."""
    comments = {
        t.start[0] - 1
        for t in tokenize.generate_tokens(io.StringIO(src).readline)
        if t.type == tokenize.COMMENT and t.start[1] == 0
    }
    starts, i = set(), 0
    while i < len(lines):
        if i in comments and RULE.match(lines[i]):
            j = i + 1
            while j in comments and not RULE.match(lines[j]):
                j += 1
            if j > i + 1 and j in comments:  # rule, title line(s), rule
                starts.add(i)
                i = j
        i += 1
    return starts


def split(text):
    """Return the cells of one export as (cell_type, source) pairs."""
    lines, src, spans = load(text)
    starts = banner_starts(lines, src) if len(spans) <= 1 else set()
    cells, code = [], []

    def flush():
        while code and not code[0].strip():
            code.pop(0)
        while code and not code[-1].strip():
            code.pop()
        if code:
            cells.append(("code", "\n".join(code)))
        code.clear()

    i = 0
    while i < len(lines):
        if i in spans:
            flush()
            body = "\n".join(lines[i : spans[i]]).strip()[3:-3].strip()
            if body:
                cells.append(("markdown", body))
            i = spans[i]
            continue
        if i in starts:
            flush()
        code.append(lines[i])
        i += 1
    flush()
    if cells and cells[0][0] == "markdown" and not cells[0][1].startswith("#"):
        cells[0] = ("markdown", "# " + cells[0][1])
    return cells


def notebook(text):
    """Return the nbformat 4.5 notebook for one export, as a dict."""
    cells = []
    for n, (kind, source) in enumerate(split(text)):
        parts = source.split("\n")
        cell = {
            "cell_type": kind,
            "id": f"cell-{n}",
            "metadata": {},
            "source": [p + "\n" for p in parts[:-1]] + parts[-1:],
        }
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    metadata = {
        "colab": {"provenance": []},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    if re.search(r"cuda|\bgpu\b", text, re.I):
        metadata["accelerator"] = "GPU"
    return {"cells": cells, "metadata": metadata, "nbformat": 4, "nbformat_minor": 5}


def verify(text, nb):
    """Assert the code cells of nb hold every non-markdown line of text, in order."""
    lines, _, spans = load(text)
    marked = {i for first, end in spans.items() for i in range(first, end)}
    want = [line for i, line in enumerate(lines) if i not in marked and line.strip()]
    got = []
    for n, cell in enumerate(nb["cells"]):
        source = "".join(cell["source"])
        if cell["cell_type"] == "code":
            ast.parse(SHELL.sub(r"\1pass", source))  # a cell must not end mid-statement
            got += [line for line in source.split("\n") if line.strip()]
        else:
            assert source in text or (
                n == 0 and source[2:] in text
            ), f"markdown cell {n} is not in the source"
    assert got == want, "code cells do not reproduce the source lines"


def selftest():
    cells = split(SAMPLE)
    assert [kind for kind, _ in cells] == [
        "markdown",
        "markdown",
        "code",
        "markdown",
        "code",
    ], cells
    assert cells[0][1] == "# Title\n\nAbout."
    assert cells[2][1] == "!pip install x\n%matplotlib inline"
    assert cells[4][1].startswith("PROMPT") and cells[4][1].endswith('""")')
    cells = split(BANNER_SAMPLE)
    assert [kind for kind, _ in cells] == ["markdown", "code", "code"], cells
    assert cells[2][1].endswith("# CELL 3: b\n# ==========\ny = 2")
    for sample in (SAMPLE, BANNER_SAMPLE):
        verify(sample, notebook(sample))


def main():
    check = "--check" in sys.argv[1:]
    if check:
        selftest()
    me = Path(__file__).resolve()
    for py in sorted(me.parent.glob("*.py")):
        if py == me:
            continue
        text = py.read_text(encoding="utf-8")
        nb = notebook(text)
        out = py.with_suffix(".ipynb")
        if check:
            assert out.exists(), f"{out.name} is missing, run py_to_ipynb.py"
            assert (
                json.loads(out.read_text(encoding="utf-8")) == nb
            ), f"{out.name} is out of date, run py_to_ipynb.py"
            verify(text, nb)
        else:
            out.write_text(
                json.dumps(nb, indent=1, ensure_ascii=False, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        kinds = [cell["cell_type"] for cell in nb["cells"]]
        print(
            f"{'ok  ' if check else ''}{out.name}: {kinds.count('markdown')} markdown, {kinds.count('code')} code"
        )


if __name__ == "__main__":
    main()
