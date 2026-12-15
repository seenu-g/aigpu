"""Worker: finds the primes in one number range on the GPU, using JAX.

You describe operations on whole arrays. JAX compiles them into GPU kernels and
chooses the threads and blocks for you. In ../primes_hip you write those yourself.
"""
import asyncio
import os
import time
from functools import partial

# Take GPU memory as needed. By default JAX reserves most of it at startup.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp

GROUP = 32  # primes tested per pass over the numbers


def gpu_name() -> str:
    """Name of the GPU. Stops the program if JAX would run on the CPU."""
    if jax.default_backend() != "gpu":
        raise SystemExit("JAX cannot see a GPU. Install JAX for ROCm (see orchestrator.py).")
    return jax.devices()[0].device_kind


def small_primes(limit: int) -> jax.Array:
    """Primes up to limit (at most 65,535), found on the GPU, in rows of GROUP."""
    n = jnp.arange(2, max(limit, 2) + 1, dtype=jnp.uint32)
    divisors = jnp.arange(2, 257, dtype=jnp.uint32)
    # A table with a row per number and a column per divisor.
    divides = (n[:, None] % divisors == 0) & (n[:, None] > divisors)
    primes = n[~divides.any(axis=1)]
    # Fill the last row by repeating the final prime, which changes nothing.
    return jnp.pad(primes, (0, -len(primes) % GROUP), mode="edge").reshape(-1, GROUP)


@partial(jax.jit, static_argnames="size")  # compiled for the GPU on first use
def find_primes(start, end, primes, size: int):
    """Test every number in the number range at the same time."""
    n = start + jnp.arange(size, dtype=jnp.uint32)

    def test_group(composite, group):
        # This loop is unrolled into one kernel, so each pass over memory does
        # GROUP tests. One test per pass would mostly wait for memory.
        for i in range(GROUP):
            composite |= (n % group[i] == 0) & (n != group[i])
        return composite, None

    not_prime = (n < 2) | (n > end)  # the last number range can be shorter than size
    not_prime, _ = jax.lax.scan(test_group, not_prime, primes)
    is_prime = ~not_prime

    count = is_prime.sum(dtype=jnp.uint32)
    first = jnp.where(is_prime, n, jnp.uint32(0xFFFFFFFF)).min()
    last = jnp.where(is_prime, n, jnp.uint32(0)).max()
    return count, first, last


def _count(start: int, end: int, primes: jax.Array, size: int) -> dict:
    t0 = time.perf_counter()
    answer = find_primes(jnp.uint32(start), jnp.uint32(end), primes, size)
    # JAX returns before the GPU has finished; int() waits for the real value.
    count, first, last = (int(value) for value in answer)
    return {
        "start": start, "end": end, "count": count,
        "first": first if count else 0, "last": last,
        "seconds": time.perf_counter() - t0,
    }


async def count_primes(start: int, end: int, primes: jax.Array, size: int) -> dict:
    # A separate thread lets the analyst and other workers keep going meanwhile.
    return await asyncio.to_thread(_count, start, end, primes, size)

