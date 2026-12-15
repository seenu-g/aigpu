# Primes on the GPU with HIP (C++)

Finds all primes in a range. You write the GPU kernel yourself, so this project
shows how threads, blocks, GPU memory and atomics work.

```
orchestrator.py --> splits the full range into number ranges
  worker.py     --> runs prime_count on the GPU for each number range
  analyst.py    --> prints each result as it arrives, then a summary
```

| File | Role |
| --- | --- |
| `orchestrator.py` | Start here. Splits the range and starts the workers |
| `worker.py` | Runs the compiled GPU program for one number range |
| `analyst.py` | Collects the results and prints the summary |
| `prime_count.cpp` | The GPU program: one thread tests one number |

## Needs

- An AMD GPU with ROCm and `hipcc`
- Python 3.10 or newer, with no extra packages

There is no CPU fallback. Without a GPU the program stops with an error.

## Build

```bash
hipcc -O3 --offload-arch=gfx1151 prime_count.cpp -o prime_count
./prime_count        # 0 to 10,000,000; should end with "Check: PASS"
```

`gfx1151` is the Radeon 8060S. For another GPU, find its name with `rocminfo | grep gfx`.

## Run

```bash
python3 orchestrator.py 1000000000 1100000000     # START END
python3 orchestrator.py 1000000                   # 0 to 1,000,000
```

| Option | Meaning | Default |
| --- | --- | --- |
| `--workers` | Number ranges to run at once | 2 |
| `--range-size` | Numbers in each range | Based on the GPU's compute units |

The largest END is 4,000,000,000, which keeps the maths in fast 32-bit numbers.

## Results

Radeon 8060S, 1,000,000,000 to 1,100,000,000, 1 worker. Both runs found the
correct 4,814,936 primes.

| Number ranges | GPU work | Total |
| --- | --- | --- |
| 20 (default size) | about 6.4 s | 8.26 s |
| 3 (`--range-size 50000000`) | 6.42 s | 6.71 s |

## What it teaches

- **Starting the program costs about 0.1 s each time**, so fewer, bigger ranges are faster.
- **Divergence:** threads run in lockstep groups, and a group waits for its slowest
  thread. One prime in the group keeps all the others waiting.
- **The method matters:** this kernel divides by every odd number. The JAX version
  divides only by primes, does about 4.7 times less work, and is faster.
