"""Audit Python code for security problems, using a model on the GPU.

    python3 orchestrator.py ~/aigpu/first
    python3 orchestrator.py https://github.com/OWNER/REPO

    source    --> opens the folder, or downloads the GitHub repository
    scanner   --> finds the files, cuts long ones into pieces, marks suspicious lines
    workers   --> the model reviews the pieces on the GPU, several at once
    reporter  --> shows progress, then one report ranked by severity

Start llama-server first, with as many slots (-np) as --workers. See README.md.
"""
import argparse
import asyncio
import time
from pathlib import Path

import reporter
import scanner
import source
import worker


async def run_worker(piece_queue: asyncio.Queue, result_queue: asyncio.Queue, use_hints: bool) -> None:
    """Take the next piece until none are left."""
    while not piece_queue.empty():
        piece = piece_queue.get_nowait()
        result_queue.put_nowait(await worker.review(piece, use_hints))


async def review_all(pieces: list[dict], workers: int, use_hints: bool = False) -> list[dict]:
    piece_queue, result_queue = asyncio.Queue(), asyncio.Queue()
    for piece in pieces:
        piece_queue.put_nowait(piece)
    results, *_ = await asyncio.gather(
        reporter.collect(result_queue, len(pieces)),
        *(run_worker(piece_queue, result_queue, use_hints) for _ in range(workers)),
    )
    return results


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
    parser.add_argument("--output", help="also save the report to this file")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    model = worker.check_server(args.workers)
    file_count, pieces, notes = 0, [], []
    for text in args.sources:
        count, found, problems = read_source(text)
        file_count += count
        pieces += found
        notes += problems
    print(f"{file_count} files, {len(pieces)} pieces, {args.workers} at a time, model {model}")
    if not pieces:
        raise SystemExit("\n".join(["Nothing to review: no Python code found.", *notes]))

    t0 = time.perf_counter()
    results = asyncio.run(review_all(pieces, args.workers, args.hints))
    seconds = time.perf_counter() - t0

    report = reporter.make_report(results, notes, file_count)
    print("\n" + report)
    tokens = sum(r["tokens"] for r in results)
    print(f"Review time: {seconds:.1f}s, {tokens / seconds:.0f} tokens written per second")
    if args.output:
        Path(args.output).write_text(report, encoding="utf-8")
        print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()

