# Primes on the GPU with JAX (Python only)

Finds all primes in a range. You describe operations on whole arrays, and JAX
turns them into GPU kernels. Compare it with `../primes_hip`, where you write the
kernel yourself.

```
orchestrator.py --> splits the full range into number ranges
  worker.py     --> tests every number in a number range at once, on the GPU
  analyst.py    --> prints each result as it arrives, then a summary
```

| File | Role |
| --- | --- |
| `orchestrator.py` | Start here. Splits the range and starts the workers |
| `worker.py` | The GPU work: divides every number by each small prime |
| `analyst.py` | Collects the results and prints the summary |

## Needs

- An AMD GPU with ROCm
- Python 3.10 or newer, with a ROCm build of JAX

There is no CPU fallback. Check that JAX sees the GPU; this should print `gpu`:

```bash
source ~/jax-env/bin/activate
python3 -c "import jax; print(jax.default_backend())"
```

## Run

```bash
python3 orchestrator.py 1000000000 1100000000     # START END
python3 orchestrator.py 1000000                   # 0 to 1,000,000
```

| Option | Meaning | Default |
| --- | --- | --- |
| `--workers` | Number ranges to run at once | 2 |
| `--range-size` | Numbers in each range (at most 200,000,000) | 10,000,000 |

The largest END is 4,000,000,000. The `No SMI firmware peak` warnings did not
affect the results.

## Results

Radeon 8060S. Every run found the correct number of primes.

| Full range | Settings | Primes | Total |
| --- | --- | --- | --- |
| 1.0 to 1.1 billion | default (2 workers) | 4,814,936 | 2.21 s |
| 1.0 to 1.1 billion | `--workers 1` | 4,814,936 | 2.23 s |
| 1.0 to 1.1 billion | `--workers 4` | 4,814,936 | 2.21 s |
| 1.0 to 1.1 billion | `--range-size 1000000` | 4,814,936 | 2.23 s |
| 1.0 to 1.1 billion | `--range-size 50000000` | 4,814,936 | 2.67 s |
| 1 to 2 billion | `--workers 1` | 47,374,753 | 17.91 s |

## What it teaches

- **More workers do not help.** One number range already keeps the GPU busy, so a
  second one waits its turn.
- **Startup is a fixed cost** of about 0.8 s, mostly compiling. It matters less on bigger jobs.
- **Array sizes are fixed when JAX compiles.** A last range holding one number still
  costs as much as a full one.
