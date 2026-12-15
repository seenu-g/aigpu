"""Worker: counts the primes in one number range by running the HIP program on the GPU."""
import asyncio
from pathlib import Path

PROGRAM = Path(__file__).with_name("prime_count")
COMMAND = [str(PROGRAM)]
BUILD = "hipcc -O3 --offload-arch=gfx1151 prime_count.cpp -o prime_count"


async def run_gpu_program(label: str, *args) -> list[str]:
    """Run prime_count and return the words after `label` in its output."""
    process = await asyncio.create_subprocess_exec(
        *COMMAND, *(str(a) for a in args),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    out, err = await process.communicate()  # other workers keep going meanwhile
    for line in out.decode().splitlines():
        if process.returncode == 0 and line.startswith(label + " "):
            return line.split()[1:]
    raise RuntimeError(f"prime_count failed:\n{out.decode()}{err.decode()}")


async def gpu_info() -> tuple[int, str]:
    """Number of compute units, and the GPU's name."""
    if not PROGRAM.exists():
        raise SystemExit(f"The GPU program is not built yet. In {PROGRAM.parent} run:\n  {BUILD}")
    units, *name = await run_gpu_program("INFO", "--info")
    return int(units), " ".join(name)


async def count_primes(start: int, end: int) -> dict:
    count, first, last, seconds = await run_gpu_program("RESULT", start, end)
    return {
        "start": start, "end": end, "count": int(count),
        "first": int(first), "last": int(last), "seconds": float(seconds),
    }

