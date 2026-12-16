"""Regression test: audits real repositories and compares with the results saved earlier.

    python3 regression.py            scanner only, needs no GPU; run before every check-in
    python3 regression.py --model    also the model, on the GPU server
    python3 regression.py --update   accept the new scanner results as the expected ones

test_repos.json holds the links, each fixed to one commit so the code never changes, and the
expected results. The code is downloaded for each run and always deleted again.
"""
import argparse
import asyncio
import json
from datetime import datetime
from pathlib import Path

import model
import orchestrator
import reporter
import runlog

DATA = Path(__file__).with_name("test_repos.json")
NEAR = 2  # lines apart that still count as the same place


def scan(link: str) -> tuple[dict, list[dict], list[str]]:
    files, pieces, notes = orchestrator.read_source(link)
    hints = sorted({f"{reporter.where(p, h['line'])} {h['hint']}" for p in pieces for h in p["hints"]})
    return {"files": files, "pieces": len(pieces), "scanner": hints}, pieces, notes


def differences(expected: dict, actual: dict) -> list[str]:
    old, new = set(expected["scanner"]), set(actual["scanner"])
    return ([f"{key}: expected {expected[key]}, got {actual[key]}"
             for key in ("files", "pieces") if expected[key] != actual[key]]
            + [f"no longer found: {line}" for line in sorted(old - new)]
            + [f"new: {line}" for line in sorted(new - old)])


def kept_by_model(place: str, checks: list[dict]) -> bool:
    file, line = place.rsplit(":", 1)
    return any(c["real"] and c["piece"]["file"] == file
               and abs((c["finding"]["line"] or -99) - int(line)) <= NEAR for c in checks)


def test_model(repos: list[dict], pieces: list[dict], notes: list[str], workers: int,
               started: datetime) -> list[str]:
    reviews, checks = asyncio.run(orchestrator.audit(pieces, workers))
    report = reporter.make_report(reviews, checks, notes, sum(r["files"] for r in repos))
    path = runlog.OUTPUT / f"{started:%Y-%m-%d_%H-%M-%S}_regression.md"
    path.write_text(report, encoding="utf-8")

    real = [place for r in repos for place in r["real"]]
    false_alarms = [place for r in repos for place in r["false_alarms"]]
    missed = [place for place in real if not kept_by_model(place, checks)]
    wrong = [place for place in false_alarms if kept_by_model(place, checks)]
    print(f"\nModel: {len(checks)} raised, {sum(c['real'] for c in checks)} survived checking")
    print(f"Known real problems reported: {len(real) - len(missed)} of {len(real)}")
    print(f"Known false alarms still reported: {len(wrong)} of {len(false_alarms)}")
    for place in wrong:
        print(f"  {place}")
    print(f"Report saved to {path}")
    failed = sum(bool(r["error"]) for r in reviews + checks)
    return [f"model missed {place}" for place in missed] + ([f"{failed} requests failed"] if failed else [])


def run(args: argparse.Namespace, started: datetime) -> None:
    if args.model:
        print(f"Model: {model.check_server(args.workers)}")
    repos = json.loads(DATA.read_text(encoding="utf-8"))
    problems, pieces, notes = [], [], []
    for repo in repos:
        actual, found, remarks = scan(repo["link"])
        changes = differences(repo, actual)
        print(f"{'CHANGED' if changes else 'same'}: {actual['files']} files, {actual['pieces']} pieces, "
              f"{len(actual['scanner'])} lines marked by the scanner")
        for change in changes:
            print(f"  {change}")
        if args.update:
            repo.update(actual)
        else:
            problems += changes
        pieces += found
        notes += remarks
    if args.update:
        DATA.write_text(json.dumps(repos, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"Saved as the expected results in {DATA.name}")
    if args.model:
        problems += test_model(repos, pieces, notes, args.workers, started)
    if problems:
        raise SystemExit(f"\nFAILED: {len(problems)} problems. If the scanner changes are intended, "
                         "save them with --update.")
    print("\nPASSED")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare the auditor with earlier results on real code.")
    parser.add_argument("--model", action="store_true", help="also test the model (needs llama-server)")
    parser.add_argument("--update", action="store_true", help="save the scanner results as the expected ones")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    started = datetime.now()
    with runlog.save("regression", started):
        run(args, started)


if __name__ == "__main__":
    main()
