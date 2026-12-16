"""Notebook: turns a Jupyter notebook into one Python text the scanner can read.

Only code cells are used. Each one starts with a "# --- code cell N ---" line.
"""
import ast
import json
import re

# Lines that Jupyter understands but Python does not: !ls, %matplotlib, files = !ls, help?
SPECIAL = re.compile(r"^\s*([!%?]|[\w, ]+=\s*[!%])|\?\s*$")
PYTHON_MAGICS = {"%%time", "%%timeit", "%%capture", "%%prun"}  # the rest of the cell is Python


def to_python(cell: str) -> str:
    """The same number of lines, with Jupyter-only lines replaced by `pass`."""
    lines = cell.split("\n")
    first = next((line.split()[0] for line in lines if line.strip()), "")
    if first.startswith("%%") and first not in PYTHON_MAGICS:
        return "\n" * (len(lines) - 1)  # another language, such as %%bash

    result, continued = [], False
    for line in lines:
        if continued:  # the rest of a command split over several lines with \
            continued = line.rstrip().endswith("\\")
            result.append("")
        elif SPECIAL.search(line.split("#")[0]):
            continued = line.rstrip().endswith("\\")
            result.append(line[: len(line) - len(line.lstrip())] + "pass")
        else:
            result.append(line)
    return "\n".join(result)


def read(text: str) -> tuple[str, str, list[tuple[int, int]], str | None]:
    """(code to show, code to parse, [(first line, cell number)], note)."""
    data = json.loads(text)
    if not isinstance(data, dict) or not isinstance(data.get("cells"), list):
        raise ValueError("unknown notebook format")
    shown, parsed, starts, broken = [], [], [], []
    line = 1
    cells = [cell for cell in data["cells"] if cell.get("cell_type") == "code"]
    for number, cell in enumerate(cells, 1):
        code = "".join(cell.get("source", "")).replace("\r\n", "\n")
        if not code.strip():
            continue
        python = to_python(code)
        try:
            ast.parse(python)
        except (SyntaxError, ValueError, RecursionError):
            broken.append(number)
            python = "\n" * code.count("\n")  # one bad cell must not hide the others
        header = f"# --- code cell {number} ---"
        shown.append(f"{header}\n{code}")
        parsed.append(f"{header}\n{python}")
        starts.append((line, number))
        line += code.count("\n") + 2
    note = None
    if broken:
        note = f"the scanner only looked for passwords in code cells {', '.join(map(str, broken))} (not valid Python)"
    return "\n".join(shown), "\n".join(parsed), starts, note
