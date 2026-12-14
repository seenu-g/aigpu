import os
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

# GPU Kernel: Each (i, j) block owns its output tile exclusively (NO race condition)
# and loops sequentially over K in small (block_m x block_k) chunks inside registers.
def matmul_tiled_kernel(x_ref, y_ref, out_ref, *, block_k: int):
    block_m = x_ref.shape[0]
    block_n = y_ref.shape[1]
    K = x_ref.shape[1]

    # Accumulate inside fast on-chip registers
    acc = jnp.zeros((block_m, block_n), dtype=jnp.float32)

    def body(k_step, acc):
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

    x_spec = pl.BlockSpec(block_shape=(block_m, K), index_map=lambda i, j: (i, 0))
    y_spec = pl.BlockSpec(block_shape=(K, block_n), index_map=lambda i, j: (0, j))
    out_spec = pl.BlockSpec(block_shape=(block_m, block_n), index_map=lambda i, j: (i, j))

    return pl.pallas_call(
        lambda x_r, y_r, o_r: matmul_tiled_kernel(x_r, y_r, o_r, block_k=block_k),
        out_shape=jax.ShapeDtypeStruct((M, N), x.dtype),
        grid=grid,
        in_specs=[x_spec, y_spec],
        out_specs=out_spec,
    )(x, y)

if __name__ == "__main__":
    A = jnp.ones((512, 512), dtype=jnp.float32)
    B = jnp.ones((512, 512), dtype=jnp.float32)

    # 1. WORKING CASE: 64x64 tiles fit cleanly in 64 KB LDS (16 KB per tile)
    print("=== 1. Working Run (64x64x64 tiles) ===")
    C = blocked_matmul(A, B, block_m=64, block_n=64, block_k=64)
    C.block_until_ready()
    print(f"Success! C[0, 0] = {C[0, 0]} | Matches jnp.matmul: {jnp.allclose(C, A @ B)}")

    # 2. EXCEPTION CASE: 128x256 tile = 131,072 bytes (128 KB > 64 KB LDS limit)
    print("\n=== 2. Oversized Run (128x256x256 tiles = 128 KB LDS) ===")
    try:
        C_fail = blocked_matmul(A, B, block_m=128, block_n=256, block_k=256)
        C_fail.block_until_ready()
        print("Completed without error (compiler tiled automatically).")
    except Exception as err:
        print("Caught expected GPU hardware exception!")
        print("Exception type:", type(err).__name__)
        print("Reason:", str(err).splitlines()[0])

