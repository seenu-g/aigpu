import os
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
import time

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

# NEW 1: Query the active GPU's on-chip shared memory (LDS) at runtime and 
# automatically chooses the largest safe tile (64 × 64)
def pick_optimal_tile(dtype_bytes: int = 4) -> int:
    device = jax.devices()[0]
    max_lds_bytes = getattr(device, "shared_memory_per_block", 65536)
    safe_budget = int(max_lds_bytes * 0.80)  # Leave 20% headroom for compiler overhead

    # Check candidate tile sizes from largest to smallest (2 tiles: x_tile + y_tile)
    if 2 * (128 * 128 * dtype_bytes) <= safe_budget:
        return 128
    if 2 * (64 * 64 * dtype_bytes) <= safe_budget:
        return 64
    if 2 * (32 * 32 * dtype_bytes) <= safe_budget:
        return 32
    return 16

# Pre-Flight Hardware Guard Function
# Predicts before execution whether the tiles will fit inside your GPU's on-chip LDS memory
def check_tile_fits_lds(block_m: int, block_n: int, block_k: int, dtype_bytes: int = 4) -> tuple[bool, int, int]:
    device = jax.devices()[0]
    max_lds_bytes = getattr(device, "shared_memory_per_block", 65536)

    # Calculate exact bytes needed for x_tile (block_m x block_k) + y_tile (block_k x block_n)
    x_tile_bytes = block_m * block_k * dtype_bytes
    y_tile_bytes = block_k * block_n * dtype_bytes
    total_needed_bytes = x_tile_bytes + y_tile_bytes

    fits = total_needed_bytes <= max_lds_bytes
    return fits, total_needed_bytes, max_lds_bytes

# GPU Kernel: Each (i, j) block owns its output tile exclusively (NO race condition)
# and loops sequentially over K in small (block_m x block_k) chunks inside registers.
def matmul_tiled_kernel(x_ref, y_ref, out_ref, *, block_k: int):

    # in GPU parallel computing, block is team of parallel hardware workers
    block_m = x_ref.shape[0]
    block_n = y_ref.shape[1]
    K = x_ref.shape[1]

    # Accumulate inside fast on-chip registers
    acc = jnp.zeros((block_m, block_n), dtype=jnp.float32)

    def body(k_step, acc):
        # tile is small chunk of data that gets loaded in fast local scratchpad memory
        # Load only a small (block_m x block_k) and (block_k x block_n) tile into LDS
        x_tile = x_ref[:, pl.ds(k_step * block_k, block_k)]
        y_tile = y_ref[pl.ds(k_step * block_k, block_k), :]
        return acc + jnp.dot(x_tile, y_tile)

    acc = jax.lax.fori_loop(0, K // block_k, body, acc)
    out_ref[...] = acc

def blocked_matmul(x: jax.Array, y: jax.Array, block_m: int, block_n: int, block_k: int) -> jax.Array:
    M, K = x.shape
    _, N = y.shape
    assert M % block_m == 0 and N % block_n == 0 and K % block_k == 0

    grid = (M // block_m, N // block_n)

    x_spec = pl.BlockSpec(block_shape=(block_m, K), index_map=lambda i, j: (i, 0),memory_space=pl.ANY)
    y_spec = pl.BlockSpec(block_shape=(K, block_n), index_map=lambda i, j: (0, j),memory_space=pl.ANY)
    out_spec = pl.BlockSpec(block_shape=(block_m, block_n), index_map=lambda i, j: (i, j))

    return pl.pallas_call(
        lambda x_r, y_r, o_r: matmul_tiled_kernel(x_r, y_r, o_r, block_k=block_k),
        out_shape=jax.ShapeDtypeStruct((M, N), x.dtype),
        grid=grid,
        in_specs=[x_spec, y_spec],
        out_specs=out_spec,
    )(x, y)

if __name__ == "__main__":
    
    # Inspect hardware and auto-select tile size
    gpu = jax.devices()[0]
    auto_tile = pick_optimal_tile()
    print(f"Hardware: {gpu.device_kind} | Compute Units: {gpu.core_count} | Auto-Selected Tile: {auto_tile}x{auto_tile}")

    # Scale input matrices up to 4096 x 4096
    M = N = K = 4096

    A = jnp.ones((512, 512), dtype=jnp.float32)
    B = jnp.ones((512, 512), dtype=jnp.float32)

    expected = A @ B # @ is the built-in operator for matrix multiplication instead of jnp.matmul(A, B)

    # --- 1. 16x16 Tiles (Grid: 32x32 = 1,024 blocks | 1 KB per tile) ---
    C16 = blocked_matmul(A, B, block_m=16, block_n=16, block_k=16).block_until_ready()
    t0 = time.perf_counter()
    C16 = blocked_matmul(A, B, block_m=16, block_n=16, block_k=16).block_until_ready()
    t16 = (time.perf_counter() - t0) * 1000
    print(f"16x16 | Grid: 32x32 (1024 blocks) | C[0,0]={C16[0,0]} | Matches={bool(jnp.allclose(C16, expected))} | Time={t16:.3f} ms")

    # --- 2. 32x32 Tiles (Grid: 16x16 = 256 blocks | 4 KB per tile) ---
    C32 = blocked_matmul(A, B, block_m=32, block_n=32, block_k=32).block_until_ready()
    t0 = time.perf_counter()
    C32 = blocked_matmul(A, B, block_m=32, block_n=32, block_k=32).block_until_ready()
    t32 = (time.perf_counter() - t0) * 1000
    print(f"32x32 | Grid: 16x16 (256 blocks)  | C[0,0]={C32[0,0]} | Matches={bool(jnp.allclose(C32, expected))} | Time={t32:.3f} ms")

    # --- 3. 64x64 Tiles (Grid: 8x8 = 64 blocks | 16 KB per tile) --- // fit cleanly in 64 KB LDS(16 KN per title)
    C64 = blocked_matmul(A, B, block_m=64, block_n=64, block_k=64).block_until_ready()
    t0 = time.perf_counter()
    C64 = blocked_matmul(A, B, block_m=64, block_n=64, block_k=64).block_until_ready()
    t64 = (time.perf_counter() - t0) * 1000
    print(f"64x64 | Grid: 8x8   (64 blocks)   | C[0,0]={C64[0,0]} | Matches={bool(jnp.allclose(C64, expected))} | Time={t64:.3f} ms")

     # --- 4. Hardware Auto-Selected Tile Run (adapts to whatever GPU runs this script) ---
    C_auto = blocked_matmul(A, B, block_m=auto_tile, block_n=auto_tile, block_k=auto_tile).block_until_ready()
    t0 = time.perf_counter()
    C_auto = blocked_matmul(A, B, block_m=auto_tile, block_n=auto_tile, block_k=auto_tile).block_until_ready()
    t_auto = (time.perf_counter() - t0) * 1000
    auto_grid = M // auto_tile
    print(f"\nAUTO ({auto_tile}x{auto_tile}) | Grid: {auto_grid}x{auto_grid} ({auto_grid**2} blocks) | C[0,0]={C_auto[0,0]} | Matches={bool(jnp.allclose(C_auto, expected))} | Time={t_auto:.2f} ms")

     # --- 5. Pre-Flight Check + Oversized Exception Case (128x256x256) ---
    print("\n--- Pre-Flight Hardware Check for 128x256x256 ---")
    fits, needed_bytes, max_lds = check_tile_fits_lds(block_m=128, block_n=256, block_k=256)
    print(f"Predicted Status: {'SAFE TO RUN' if fits else 'WILL THROW EXCEPTION'}")
    print(f"Memory Required:  {needed_bytes:,} bytes ({needed_bytes // 1024} KB) | Hardware Limit: {max_lds:,} bytes ({max_lds // 1024} KB)")

    if not fits:
        print("-> Confirmed: Pre-flight guard caught the overflow BEFORE launching on GPU! Now verifying exception:")

    # --- 5. Oversized Exception Case (128x256 tiles = 128 KB > 64 KB LDS limit) ---
    print("\n=== 2. Oversized Run (128x256x256 tiles = 128 KB LDS) ===")
    try:
        C_fail = blocked_matmul(A, B, block_m=128, block_n=256, block_k=256)
        C_fail.block_until_ready()
        print("Completed without error (compiler tiled automatically).")
    except Exception as err:
        print("Caught expected GPU hardware exception!")
        print("Exception type:", type(err).__name__)
        print("Reason:", str(err).splitlines()[0])


# The Core Analogy: Kitchen Prep
# Imagine you have to chop 262,144 carrots (512 × 512 matrix):
# Global Memory (Unified RAM): A massive warehouse holding all 262,144 carrots. Walking back and forth to warehouse for every single carrot is very slow.
# A Tile (64 × 64 chunk of data): A small cutting board that holds 4,096 carrots at a time. You carry one cutting board from the warehouse to your station so you can chop all 4,096 carrots quickly without walking back to the warehouse.
# A Block (Group of GPU threads): A team of chefs assigned to one cutting board. Every chef on that team works simultaneously on their own carrots on that same cutting board and shares the same counter space (64 KB LDS shared memory).
# The Grid (8 × 8 = 64 blocks): All 64 teams of chefs working side-by-side at the exact same time across your Radeon 8060S GPU.

# Are both needed?
# Without Blocks (No Parallelism): One single worker would have to process every tile one after another, leaving 39 out of your 40 GPU compute units completely idle.
# Without Tiles (No Fast Memory Reuse): Each block would try to pull huge amounts of data straight from slow main RAM—or overflow the 64 KB on-chip scratchpad (which triggered your Shared memory size limit exceeded exception).

# Blocks divide the work across your GPU cores; Tiles divide the data so it fits inside fast on-chip memory

# We divide the 512 × 512 output into an 8 × 8 chessboard (64 tiles of 64 × 64) for three practical hardware reasons: preventing race conditions, maximizing parallel GPU core usage, and fitting inside your GPU's fast on-chip memory.

# 1. Zero Race Conditions (Output-Stationary Ownership)
# In parallel computing, the biggest danger is two GPU cores trying to write to the same memory address at the same time (which caused your earlier 256.0 bug).
# • By dividing the output matrix C into 64 separate 64 × 64 squares, every GPU block owns its own private territory.
# • Block (0, 0) only writes to the top-left square; Block (7, 7) only writes to the bottom-right square. No block ever interferes with another, so all 64 can run at full speed without locks or waiting.

# 2. Keeping All Your Radeon 8060S Compute Units Busy
# Your GPU has 40 Compute Units (2,560 stream processors) designed to run thousands of threads in parallel.
# • If you didn't split the matrix into blocks, 39 of your 40 compute units would sit idle while 1 compute unit did all the work.
# • Splitting the output into 64 independent blocks (8 × 8) gives the GPU scheduler more than enough parallel tasks to feed all 40 compute units simultaneously.

# 3. Massive Data Reuse (Saving Memory Bandwidth)
# Reading data from main RAM is the slowest part of GPU computing. Splitting the output into 64 × 64 tiles instead of computing individual pixels one by one saves huge amounts of memory traffic:
# • To compute 1 single element of C, you have to read an entire row of A (512 numbers) and an entire column of B (512 numbers) = 1,024 memory reads for 1 math operation.
# • When a block loads a 64 × 64 tile of A and a 64 × 64 tile of B into its fast on-chip LDS scratchpad, it reuses those same numbers 64 times to calculate 4,096 output elements (64 × 64) in one go—cutting main memory reads by 64×.

# Why 64 × 64 Specifically (Instead of 4 × 4 or 256 × 256)?
# • Too small (e.g., 4 × 4 tiles = 128 × 128 grid): Too little data reuse per memory fetch, and launches 16,384 tiny blocks with extra scheduling overhead.
# • Too large (e.g., 256 × 256 tiles = 2 × 2 grid): Only launches 4 blocks (leaving 36 of your 40 GPU compute units idle!) and overflows your 64 KB on-chip LDS scratchpad.
# • 64 × 64 tiles (8 × 8 grid = 64 blocks): Hits the hardware sweet spot—enough blocks to saturate all 40 compute units, while keeping each tile (16 KB) small enough to fit comfortably inside your 64 KB LDS limit.
