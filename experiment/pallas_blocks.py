import os
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

# 1. Define the GPU Kernel: Runs independently inside EACH parallel block
def add_blocks_kernel(x_ref, y_ref, out_ref):
    # Load this block's slice of data from main GPU memory into fast local registers/SRAM
    x_block = x_ref[...]
    y_block = y_ref[...]
    
    # Perform parallel vector math inside the block and write back
    out_ref[...] = x_block + y_block

def parallel_block_add(x: jax.Array, y: jax.Array, block_size: int = 256) -> jax.Array:
    n = x.shape[0]
    assert n % block_size == 0, "Array length must be divisible by block_size"
    
    # 2. Define the Grid: How many parallel blocks to launch across the GPU
    num_blocks = n // block_size
    grid = (num_blocks,)

    # 3. Map each Grid coordinate (i) to a specific chunk (BlockSpec) of the array
    block_spec = pl.BlockSpec(block_shape=(block_size,), index_map=lambda i: (i,))

    # 4. Launch the parallel GPU kernel across all blocks
    return pl.pallas_call(
        add_blocks_kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid=grid,
        in_specs=[block_spec, block_spec],
        out_specs=block_spec,
    )(x, y)

# Test with 1,024 elements split across 4 parallel GPU blocks of 256 elements each
x = jnp.full((1024,), 2.0, dtype=jnp.float32)
y = jnp.full((1024,), 3.0, dtype=jnp.float32)

result = parallel_block_add(x, y, block_size=256)
print("Result[0]:", result[0], "| Device:", result.devices())

