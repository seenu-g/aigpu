"""Audit every Python file in a folder for security problems, using a model on the GPU.

    python3 orchestrator.py ~/aigpu/first
    python3 orchestrator.py ~/aigpu/first --model qwen2.5-coder:7b --workers 1

    scanner   --> finds the files, cuts long ones into pieces, marks suspicious lines
    workers   --> the model reviews the pieces on the GPU, several at once
    reporter  --> shows progress, then one report ranked by severity

Start Ollama with OLLAMA_NUM_PARALLEL equal to --workers, or requests wait in line.
"""
import argparse
import asyncio
import time
from pathlib import Path

import reporter
import scanner
import worker

MODEL = "qwen3-coder:30b"


async def run_worker(piece_queue: asyncio.Queue, result_queue: asyncio.Queue, model: str) -> None:
    """Take the next piece until none are left."""
    while not piece_queue.empty():
        piece = piece_queue.get_nowait()
        result_queue.put_nowait(await worker.review(piece, model))


async def review_all(pieces: list[dict], workers: int, model: str) -> list[dict]:
    piece_queue, result_queue = asyncio.Queue(), asyncio.Queue()
    for piece in pieces:
        piece_queue.put_nowait(piece)
    results, *_ = await asyncio.gather(
        reporter.collect(result_queue, len(pieces)),
        *(run_worker(piece_queue, result_queue, model) for _ in range(workers)),
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Security audit of Python files on the GPU.")
    parser.add_argument("folder", help="folder to audit, including subfolders")
    parser.add_argument("--model", default=MODEL, help=f"Ollama model (default {MODEL})")
    parser.add_argument("--workers", type=int, default=4, help="pieces to review at once (default 4)")
    parser.add_argument("--output", help="also save the report to this file")
    args = parser.parse_args()
    if not Path(args.folder).is_dir():
        parser.error(f"{args.folder} is not a folder")
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    files = scanner.find_files(args.folder)
    pieces, notes = [], []
    for path in files:
        try:
            found, note = scanner.scan(path)
        except OSError as error:
            found, note = [], f"could not be read ({error})"
        pieces += found
        if note:
            notes.append(f"{path}: {note}")
    print(f"{len(files)} files, {len(pieces)} pieces, {args.workers} at a time, model {args.model}")
    if not pieces:
        raise SystemExit("\n".join(["Nothing to review.", *notes]))

    worker.require_gpu(args.model)
    t0 = time.perf_counter()
    results = asyncio.run(review_all(pieces, args.workers, args.model))
    seconds = time.perf_counter() - t0

    report = reporter.make_report(results, notes, len(files))
    print("\n" + report)
    tokens = sum(r["tokens"] for r in results)
    print(f"Review time: {seconds:.1f}s, {tokens / seconds:.0f} tokens written per second")
    if args.output:
        Path(args.output).write_text(report, encoding="utf-8")
        print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()

