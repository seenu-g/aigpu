"""Find primes in a range, in parallel, on the GPU.

    python3 orchestrator.py 1000000000 1100000000
    python3 orchestrator.py 1000000                 (0 to 1,000,000)

    Orchestrator --> splits the full range into number ranges to suit the GPU
        workers  --> run the number ranges on the GPU, several at once
        analyst  --> reports each number range as it finishes, then a summary

Build the GPU program first:
    hipcc -O3 --offload-arch=gfx1151 prime_count.cpp -o prime_count
"""
import argparse
import asyncio
import time

import analyst
import worker

MAX_END = 4_000_000_000     # limit of prime_count.cpp (32-bit numbers)
THREADS_PER_UNIT = 1024     # threads one compute unit can hold at once (recent Radeons)
NUMBERS_PER_THREAD = 256    # how many rounds of work each number range gives the GPU


def split(start: int, end: int, size: int) -> list[tuple[int, int]]:
    return [(low, min(low + size - 1, end)) for low in range(start, end + 1, size)]


async def run_worker(range_queue: asyncio.Queue, result_queue: asyncio.Queue) -> None:
    """Take the next number range until none are left, so a fast worker never sits idle."""
    while not range_queue.empty():
        start, end = range_queue.get_nowait()
        result_queue.put_nowait(await worker.count_primes(start, end))


async def orchestrate(start: int, end: int, workers: int, range_size: int | None) -> int:
    units, name = await worker.gpu_info()
    range_size = range_size or units * THREADS_PER_UNIT * NUMBERS_PER_THREAD
    number_ranges = split(start, end, range_size)
    print(f"GPU: {name}, {units} compute units")
    print(f"Full range {start:,} to {end:,}: split into {len(number_ranges)} number ranges of up to {range_size:,}, "
          f"{workers} at a time\n")

    range_queue, result_queue = asyncio.Queue(), asyncio.Queue()
    for number_range in number_ranges:
        range_queue.put_nowait(number_range)

    t0 = time.perf_counter()
    # gather waits for everyone, so we cannot exit before the analyst has finished.
    total, *_ = await asyncio.gather(
        analyst.analyse(result_queue, len(number_ranges)),
        *(run_worker(range_queue, result_queue) for _ in range(workers)),
    )
    print(f"Total time:     {time.perf_counter() - t0:.2f}s")
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description="Find primes in a range on the GPU.")
    parser.add_argument("numbers", type=int, nargs="+", help="START END, or just END")
    parser.add_argument("--workers", type=int, default=2, help="number ranges to run at once (default 2)")
    parser.add_argument("--range-size", type=int, help="numbers per range (default: based on the GPU)")
    args = parser.parse_args()

    if len(args.numbers) > 2:
        parser.error("give START END, or just END")
    start, end = args.numbers if len(args.numbers) == 2 else (0, args.numbers[0])
    if not 0 <= start <= end <= MAX_END:
        parser.error(f"needs 0 <= START <= END <= {MAX_END:,}")
    if args.workers < 1 or (args.range_size is not None and args.range_size < 1):
        parser.error("--workers and --range-size must be at least 1")
    asyncio.run(orchestrate(start, end, args.workers, args.range_size))


if __name__ == "__main__":
    main()

