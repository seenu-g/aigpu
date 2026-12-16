"""Score the auditor on samples/, where the right answers are known.

    python3 evaluate.py
    python3 evaluate.py --hints

Scores the scanner, the model before and after checking, and the final report.
"""
import argparse
import asyncio
from datetime import datetime
from pathlib import Path

import model
import orchestrator
import runlog
import scanner

SAMPLES = Path(__file__).with_name("samples")

# Text on each line that has a real problem. An empty dict means the file is safe.
ANSWERS = {
    "web_app.py": {
        "os.system(": "command injection",
        "db.execute(": "SQL injection",
        "pickle.loads(": "unsafe pickle loading",
        "send_file(": "path traversal",
    },
    "file_service.py": {
        "requests.get(": "server fetches any address",
        "open(STORE": "path traversal",
        "shell=True": "command injection",
        "<h1>Hello": "unescaped HTML",
    },
    "accounts.py": {
        "DB_PASSWORD =": "password in the code",
        "hashlib.md5(": "weak password hash",
        "random.choice(": "predictable reset code",
    },
    "mail_report.py": {
        "server.login(": "password in the code",
    },
    "queries.py": {},
    "reports.py": {},
    "training_text.py": {},
    "contacts.py": {},
    "copy_files.py": {},
    "word_count.py": {},
}
NEAR = 2  # a finding this many lines away still counts


def expected_lines() -> dict[tuple[str, int], str]:
    expected = {}
    for name, problems in ANSWERS.items():
        lines = (SAMPLES / name).read_text(encoding="utf-8").splitlines()
        for text, problem in problems.items():
            matches = [n for n, line in enumerate(lines, 1) if text in line]
            if len(matches) != 1:
                raise SystemExit(f"{name}: expected one line with {text!r}, found {len(matches)}")
            expected[name, matches[0]] = problem
    return expected


def score(title: str, reported: set[tuple[str, int]], expected: dict) -> None:
    def close(a: tuple[str, int], b: tuple[str, int]) -> bool:
        return a[0] == b[0] and abs(a[1] - b[1]) <= NEAR

    missed = [(place, problem) for place, problem in expected.items()
              if not any(close(place, r) for r in reported)]
    false_alarms = sorted(r for r in reported if not any(close(r, place) for place in expected))
    print(f"\n{title}: found {len(expected) - len(missed)} of {len(expected)}, "
          f"{len(false_alarms)} false alarms")
    for (name, line), problem in missed:
        print(f"  missed       {name}:{line} {problem}")
    for name, line in false_alarms:
        print(f"  false alarm  {name}:{line or '?'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the auditor on the samples.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--hints", action="store_true",
                        help="show the scanner's hints to the model (it found less with them)")
    args = parser.parse_args()
    with runlog.save("evaluate", datetime.now()):
        run(args)


def run(args: argparse.Namespace) -> None:
    expected = expected_lines()
    pieces = [piece for name in ANSWERS for piece in scanner.scan(SAMPLES / name)[0]]
    print(f"Model: {model.check_server(args.workers)}")
    reviews, checks = asyncio.run(orchestrator.audit(pieces, args.workers, args.hints))

    hints = {(Path(p["file"]).name, h["line"]) for p in pieces for h in p["hints"]}
    def places(results: list[dict]) -> set[tuple[str, int]]:
        return {(Path(c["piece"]["file"]).name, c["finding"]["line"] or 0) for c in results}

    kept = places([c for c in checks if c["real"]])
    score("Scanner", hints, expected)
    score("Model, before checking", places(checks), expected)
    score("Model, after checking", kept, expected)
    score("Final report (scanner + checked model)", hints | kept, expected)
    failed = sum(bool(r["error"]) for r in reviews + checks)
    if failed:
        print(f"\n{failed} requests failed, so the model's score is incomplete.")


if __name__ == "__main__":
    main()
