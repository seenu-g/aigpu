"""Reporter: shows progress, then presents everything ranked by severity. No LLM here."""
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


def describe(r: dict) -> str:
    """One progress line for a review or a check."""
    if "finding" in r:
        outcome = "kept" if r["real"] else "rejected"
        text = f"{where(r['piece'], r['finding']['line'])}: {outcome}, {r['finding']['issue']}"
    else:
        text = f"{place(r['piece'])}: {len(r['findings'])} possible problems"
    return f"{text} FAILED ({r['error']})" if r["error"] else text


async def collect(result_queue: asyncio.Queue, total: int) -> list[dict]:
    done = []
    while len(done) < total:
        r = await result_queue.get()
        done.append(r)
        print(f"[{len(done):>3}/{total}] {describe(r)} in {r['seconds']:.1f}s", flush=True)
    return done


def make_report(reviews: list[dict], checks: list[dict], notes: list[str], file_count: int) -> str:
    def severity(c: dict) -> str:  # the checker's view, if it has one
        return c["finding"]["severity"] if c["error"] else c["severity"]

    failed = [r for r in reviews if r["error"]]
    checks = sorted(checks, key=lambda c: (ORDER[severity(c)], c["piece"]["file"], c["finding"]["line"] or 0))
    kept = [c for c in checks if c["real"]]
    rejected = [c for c in checks if not c["real"]]
    hints = sorted({(r["piece"]["file"], h["line"], where(r["piece"], h["line"]), h["hint"])
                    for r in reviews for h in r["piece"]["hints"]})

    out = ["# Security audit", "",
           f"{file_count} files in {len(reviews)} pieces, {len(failed)} failed. "
           f"The model raised {len(checks)} possible problems; {len(kept)} survived checking: "
           + ", ".join(f"{sum(severity(c) == name for c in kept)} {name}" for name in ORDER) + ".",
           "", "These are leads to check by hand. The model can miss problems and raise false alarms.",
           "", "## Problems that survived checking", ""]
    for c in kept:
        f = c["finding"]
        out += [f"### {severity(c).upper()}: {f['issue']}", f"- Where: {where(c['piece'], f['line'])}",
                f"- Why: {f['reason']}"]
        out += [f"- NOT CHECKED: {c['error']}"] if c["error"] else [f"- Attack: {c['attack']}"]
        out += [f"- Fix: {f['fix']}", ""]
    if not kept:
        out += ["None.", ""]

    # Listed separately, so a risky line stays visible even if the model missed it.
    out += ["## Lines marked by the scanner", ""]
    out += [f"- {location} {hint}" for _, _, location, hint in hints] or ["None."]
    out += ["", "## Rejected by the checker", ""]
    out += [f"- {where(c['piece'], c['finding']['line'])} {c['finding']['issue']}. "
            f"Rejected: {c['explanation']}" for c in rejected] or ["None."]
    if failed or notes:
        out += ["", "## Not fully checked", ""]
        out += [f"- {place(r['piece'])}: {r['error']}" for r in failed] + [f"- {note}" for note in notes]
    return "\n".join(out) + "\n"
