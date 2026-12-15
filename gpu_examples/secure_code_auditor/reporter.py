"""Reporter: receives each result as it finishes, then presents everything ranked."""
import asyncio

ORDER = {"high": 0, "medium": 1, "low": 2}


def where(piece: dict, line: int | None) -> str:
    """file:line, or the cell and the line inside it for a notebook."""
    if not line:
        return f"{piece['file']} (line not confirmed)"
    for first, cell in reversed(piece.get("cells", [])):
        if line >= first:
            return f"{piece['file']} code cell {cell}, line {max(1, line - first)}"
    return f"{piece['file']}:{line}"


def place(piece: dict) -> str:
    return f"{piece['file']}:{piece['first']}-{piece['last']}"


async def collect(result_queue: asyncio.Queue, total: int) -> list[dict]:
    done = []
    while len(done) < total:
        r = await result_queue.get()
        done.append(r)
        outcome = f"FAILED ({r['error']})" if r["error"] else f"{len(r['findings'])} findings"
        print(f"[{len(done):>3}/{total}] {place(r['piece'])}: {outcome} in {r['seconds']:.1f}s", flush=True)
    return done


def make_report(results: list[dict], notes: list[str], file_count: int) -> str:
    failed = [r for r in results if r["error"]]
    findings = [(ORDER[f["severity"]], r["piece"]["file"], f["line"] or 0, where(r["piece"], f["line"]), f)
                for r in results for f in r["findings"]]
    findings.sort(key=lambda item: item[:3])
    hints = sorted({(r["piece"]["file"], h["line"], where(r["piece"], h["line"]), h["hint"]) for r in results for h in r["piece"]["hints"]})

    out = ["# Security audit", "",
           f"{file_count} files, {len(results)} pieces reviewed, {len(failed)} failed. "
           + ", ".join(f"{sum(item[0] == n for item in findings)} {name}" for name, n in ORDER.items()) + ".",
           "", "These are leads to check by hand. The model can miss problems and raise false alarms.",
           "", "## Findings from the model", ""]
    for _, _, _, location, f in findings:
        out += [f"### {f['severity'].upper()}: {f['issue']}",
                f"- Where: {location}",
                f"- Untrusted input: {f['input']}", f"- Why: {f['reason']}", f"- Fix: {f['fix']}", ""]
    if not findings:
        out += ["None.", ""]

    # Shown separately, so a risky line stays visible even if the model dismissed it.
    out += ["## Lines marked by the scanner", ""]
    out += [f"- {location} {hint}" for _, _, location, hint in hints] or ["None."]
    if failed or notes:
        out += ["", "## Not fully checked", ""]
        out += [f"- {place(r['piece'])}: {r['error']}" for r in failed] + [f"- {note}" for note in notes]
    return "\n".join(out) + "\n"

