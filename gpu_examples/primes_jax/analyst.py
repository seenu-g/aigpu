"""Analyst: receives each number range's result as it finishes and reports to you."""
import asyncio
import math


async def analyse(result_queue: asyncio.Queue, range_total: int) -> int:
    """Runs until every number range has arrived, then prints the summary."""
    done = []
    total = 0
    while len(done) < range_total:
        r = await result_queue.get()  # sleeps here until a worker delivers something
        done.append(r)
        total += r["count"]
        print(f"[{len(done):>3}/{range_total}] {r['start']:>13,} to {r['end']:>13,}: "
              f"{r['count']:>9,} primes in {r['seconds']:.2f}s | total so far {total:,}",
              flush=True)

    # Number ranges can finish in any order, so use min and max rather than the order received.
    found = [r for r in done if r["count"]]
    # Prime Number Theorem: near n, about 1 number in ln(n) is prime.
    expected = sum((r["end"] - r["start"] + 1) / math.log(max(3, (r["start"] + r["end"]) / 2))
                   for r in done)
    print("\n=== Summary ===")
    print(f"Primes found:   {total:,}")
    if found:
        print(f"First and last: {min(r['first'] for r in found):,} and {max(r['last'] for r in found):,}")
    print(f"Theory expects: about {expected:,.0f}")
    print(f"Slowest range:  {max(r['seconds'] for r in done):.2f}s")
    return total

