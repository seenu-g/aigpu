"""Scanner: finds the files, cuts them into pieces, and marks suspicious lines.

Exact, fast, ordinary code. No model and no GPU.
"""
import ast
import os
import re
import warnings
from pathlib import Path

import notebook

warnings.filterwarnings("ignore", category=SyntaxWarning)  # about the audited code, not ours

FILE_TYPES = (".py", ".ipynb")
SKIP_FOLDERS = {".git", "__pycache__", "node_modules", "build", "dist", "site-packages", ".ipynb_checkpoints"}
MAX_LINES = 250      # a piece must fit in the model's context (see worker.py)
MAX_CHARS = 12_000
MAX_LINE_CHARS = 500

RISKY_CALLS = {
    "eval": "runs text as code",
    "exec": "runs text as code",
    "os.system": "runs a shell command",
    "os.popen": "runs a shell command",
    "pickle.load": "can run code hidden in the data",
    "pickle.loads": "can run code hidden in the data",
    "marshal.loads": "unsafe with untrusted data",
    "yaml.unsafe_load": "can run code hidden in the data",
    "tempfile.mktemp": "temporary file name can be hijacked",
    "hashlib.md5": "weak hash",
    "hashlib.sha1": "weak hash",
}
SECRET_NAME = re.compile(r"(^|_)(password|passwd|secret|api_?key|access_token|auth_token|private_key)$", re.I)
# Used line by line when a file is not valid Python 3 and cannot be read properly.
SECRET_TEXT = re.compile(r"""\.(authenticate|login)\([^,#]+,\s*["'][^"']+["']"""
                         r"""|^[^#]*(password|passwd|secret|api_?key|access_token|auth_token)\s*=\s*["'][^"']+["']""", re.I)


def find_files(folder: str) -> list[Path]:
    """Every Python file and notebook under folder, skipping libraries and virtual environments."""
    files = []
    for here, folders, names in os.walk(folder):
        folders[:] = sorted(f for f in folders if f not in SKIP_FOLDERS
                            and not (Path(here) / f / "pyvenv.cfg").exists())
        files += [Path(here) / name for name in sorted(names) if name.endswith(FILE_TYPES)]
    return files


def full_names(tree: ast.AST) -> dict[str, str]:
    """Map local names to real ones: `from os import system as s` gives s -> os.system."""
    names = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                if item.asname:
                    names[item.asname] = item.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            for item in node.names:
                names[item.asname or item.name] = f"{node.module}.{item.name}"
    return names


def check_call(node: ast.Call, names: dict[str, str]) -> str | None:
    """Why this call looks risky, or None."""
    start, dot, rest = ast.unparse(node.func).partition(".")
    name = names.get(start, start) + dot + rest
    options = {k.arg: ast.unparse(k.value) for k in node.keywords if k.arg}

    if name in RISKY_CALLS:
        return f"{name}: {RISKY_CALLS[name]}"
    if name.endswith((".authenticate", ".login")) and len(node.args) > 1 \
            and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
        return f"{name}: password written in the code?"
    if name == "yaml.load" and "SafeLoader" not in ast.unparse(node):
        return "yaml.load: can run code hidden in the data"
    if name == "torch.load" and options.get("weights_only") != "True":
        return "torch.load without weights_only=True: may run code hidden in the file"
    if name.startswith("subprocess.") and options.get("shell") == "True":
        return f"{name} with shell=True: shell injection"
    if options.get("verify") == "False":
        return f"{name} with verify=False: certificate check is off"
    if name.endswith(".run") and options.get("debug") == "True":
        return f"{name} with debug=True: the debugger can let visitors run code"
    if name.endswith((".execute", ".executemany")) and node.args:
        sql = node.args[0]
        built = isinstance(sql, (ast.BinOp, ast.JoinedStr)) or (
            isinstance(sql, ast.Call) and ast.unparse(sql.func).endswith(".format"))
        if built:
            return f"{name}: SQL built from pieces of text"
    return None


def find_hints(tree: ast.AST) -> list[dict]:
    names = full_names(tree)
    hints = []

    def check_secret(name: str, value: ast.AST | None, line: int) -> None:
        if SECRET_NAME.search(name) and isinstance(value, ast.Constant) \
                and isinstance(value.value, str) and value.value:
            hints.append({"line": line, "hint": f"{name}: secret written in the code?"})

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            problem = check_call(node, names)
            if problem:
                hints.append({"line": node.lineno, "hint": problem})
            for option in node.keywords:
                check_secret(option.arg or "", option.value, option.value.lineno)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                name = ast.unparse(target)
                check_secret(name.split(".")[-1], node.value, node.lineno)
                if name.endswith((".config['DEBUG']", "app.debug")) and ast.unparse(node.value or node) == "True":
                    hints.append({"line": node.lineno, "hint": f"{name} = True: debug mode is on"})
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for inner in ast.walk(node):  # def get_password(...): return "..."
                if isinstance(inner, ast.Return):
                    check_secret(node.name, inner.value, inner.lineno)
    return sorted(hints, key=lambda h: h["line"])


def cut_points(tree: ast.AST) -> set[int]:
    """Lines where a function, class, method or top-level statement starts."""
    points = set()
    for parent in [tree, *(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef))]:
        for node in parent.body:
            decorators = getattr(node, "decorator_list", [])
            points.add(min([node.lineno, *(d.lineno for d in decorators)]))
    return points


def split(lines: list[str], points: set[int]) -> list[tuple[int, int]]:
    """Cut a file into (first, last) line ranges, between functions where possible."""
    pieces, first = [], 1
    while first <= len(lines):
        last, size = first, len(lines[first - 1])
        while last < len(lines) and last - first + 1 < MAX_LINES and size + len(lines[last]) <= MAX_CHARS:
            size += len(lines[last])
            last += 1
        if last < len(lines):
            good = [p for p in points if first < p <= last + 1]
            if good:
                last = max(good) - 1
        pieces.append((first, last))
        first = last + 1
    return pieces


def scan(path: Path) -> tuple[list[dict], str | None]:
    """Pieces of one file, ready for a worker, plus a note if it was not fully checked."""
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    note, hints, points, cells = None, [], set(), []
    code = text
    if path.suffix == ".ipynb":
        try:
            text, code, cells, note = notebook.read(text)
        except (ValueError, TypeError, AttributeError) as error:
            return [], f"notebook could not be read ({error})"
    try:
        tree = ast.parse(code)
        hints, points = find_hints(tree), cut_points(tree)
    except (SyntaxError, ValueError, RecursionError) as error:
        note = f"not valid Python 3 ({error}), so the scanner only looked for passwords"
    points |= {line for line, _ in cells}
    if note:
        seen = {h["line"] for h in hints}
        hints += [{"line": n, "hint": "password written in the code?"}
                  for n, line in enumerate(text.split("\n"), 1) if n not in seen and SECRET_TEXT.search(line)]

    if not text.strip():
        return [], note
    # Split on \n only, so line numbers match the ones Python uses.
    lines = [line[:MAX_LINE_CHARS] + (" [trimmed]" if len(line) > MAX_LINE_CHARS else "")
             for line in text.split("\n")]
    return [
        {
            "file": str(path), "first": first, "last": last, "cells": cells,
            "hints": [h for h in hints if first <= h["line"] <= last],
            "code": "\n".join(f"{n}: {lines[n - 1]}" for n in range(first, last + 1)),
        }
        for first, last in split(lines, points)
    ], note
