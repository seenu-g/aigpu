"""Audit Python code for security problems, using a model on the GPU.

    python3 orchestrator.py ~/aigpu/first
    python3 orchestrator.py https://github.com/OWNER/REPO

    source    --> opens the folder, or downloads the GitHub repository
    scanner   --> finds the files, cuts long ones into pieces, marks suspicious lines
    workers   --> the model reviews the pieces on the GPU, several at once
    checker   --> the model tries to disprove each finding, also in parallel
    reporter  --> shows progress, then one report ranked by severity

Start llama-server first, with as many slots (-np) as --workers. See README.md.
"""
import argparse
import asyncio
import time
from datetime import datetime
from pathlib import Path

import checker
import model
import reporter
import runlog
import scanner
import source
import worker


async def run_parallel(jobs: list, workers: int, step) -> list[dict]:
    """Run `step` on every job, `workers` at a time. This is what keeps the GPU supplied."""
    job_queue, result_queue = asyncio.Queue(), asyncio.Queue()
    for job in jobs:
        job_queue.put_nowait(job)

    async def run_worker() -> None:
        while not job_queue.empty():
            result_queue.put_nowait(await step(job_queue.get_nowait()))

    results, *_ = await asyncio.gather(
        reporter.collect(result_queue, len(jobs)), *(run_worker() for _ in range(workers)))
    return results


async def audit(pieces: list[dict], workers: int, use_hints: bool = False) -> tuple[list[dict], list[dict]]:
    """The fixed steps: review every piece, then check every finding."""
    print(f"\nReviewing {len(pieces)} pieces")
    reviews = await run_parallel(pieces, workers, lambda piece: worker.review(piece, use_hints))
    jobs = [(finding, r["piece"]) for r in reviews for finding in r["findings"]]
    print(f"\nChecking {len(jobs)} possible problems")
    checks = await run_parallel(jobs, workers, checker.check)
    return reviews, checks


def read_source(text: str) -> tuple[int, list[dict], list[str]]:
    """File count, pieces and notes for one folder or link. Downloads are gone afterwards."""
    pieces, notes = [], []
    with source.open_source(text) as (folder, name):
        files = scanner.find_files(str(folder))
        for path in files:
            shown = f"{name.rstrip('/')}/{path.relative_to(folder).as_posix()}"
            try:
                found, note = scanner.scan(path)
            except OSError as error:
                found, note = [], f"could not be read ({error})"
            pieces += [{**piece, "file": shown} for piece in found]
            if note:
                notes.append(f"{shown}: {note}")
    return len(files), pieces, notes


def main() -> None:
    parser = argparse.ArgumentParser(description="Security audit of Python code on the GPU.")
    parser.add_argument("sources", nargs="+", metavar="SOURCE",
                        help="folder, or link to a GitHub repository, folder or file")
    parser.add_argument("--workers", type=int, default=4, help="pieces to review at once (default 4)")
    parser.add_argument("--hints", action="store_true",
                        help="show the scanner's hints to the model (it found less with them)")
    parser.add_argument("--output", help="where to save the report (default: a dated file in output/)")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    started = datetime.now()
    with runlog.save("audit", started):
        run(args, started)


def run(args: argparse.Namespace, started: datetime) -> None:
    model_name = model.check_server(args.workers)
    file_count, pieces, notes = 0, [], []
    for text in args.sources:
        count, found, problems = read_source(text)
        file_count += count
        pieces += found
        notes += problems
    print(f"{file_count} files, {len(pieces)} pieces, {args.workers} at a time, model {model_name}")
    if not pieces:
        raise SystemExit("\n".join(["Nothing to review: no Python code found.", *notes]))

    t0 = time.perf_counter()
    reviews, checks = asyncio.run(audit(pieces, args.workers, args.hints))
    seconds = time.perf_counter() - t0

    report = reporter.make_report(reviews, checks, notes, file_count)
    print("\n" + report)
    tokens = sum(r["tokens"] for r in reviews + checks)
    print(f"Total time: {seconds:.1f}s, {tokens / seconds:.0f} tokens written per second")
    output = Path(args.output) if args.output else runlog.OUTPUT / f"{started:%Y-%m-%d_%H-%M-%S}_audit.md"
    output.parent.mkdir(parents=True, exist_ok=True)
    details = f"Audited: {', '.join(args.sources)}  \nStarted: {started:%Y-%m-%d %H:%M:%S}  \nModel: {model_name}"
    output.write_text(f"{report}\n---\n{details}\n", encoding="utf-8")
    print(f"Report saved to {output}")


if __name__ == "__main__":
    main()

