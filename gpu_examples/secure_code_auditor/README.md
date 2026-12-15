# Security audit of Python files, using a model on the GPU

Finds every Python file in a folder, has a language model review them in parallel
on the GPU, and prints one report ranked by severity.

```
scanner.py    --> finds the files, splits long ones, marks risky lines (CPU)
  worker.py   --> the model reviews each piece (GPU), several at once
  reporter.py --> shows progress, then the ranked report
```

| File | Role |
| --- | --- |
| `orchestrator.py` | Start here. Runs everything |
| `scanner.py` | Ordinary code: finds files and marks lines such as `os.system` |
| `worker.py` | Sends one piece to the model and checks the answer |
| `reporter.py` | Collects the results and writes the report |
| `prompts.py` | The instructions and the answer format |
| `samples/` | Unsafe and safe code for testing the auditor |
| `parallel_code_auditor.py` | The first version, kept for reference |

## Needs

- [llama.cpp](https://github.com/ggml-org/llama.cpp) built with GPU support
- A GPU that can hold the model (about 18 GB, plus working memory)
- Python 3.10 or newer, with no extra packages (only the first version needs
  `openai` and Ollama)

## Start the model

Download it once (18.6 GB):

```bash
mkdir -p ~/models && cd ~/models
curl -L -C - -O https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF/resolve/main/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf
```

Then leave this running in its own terminal. No admin rights are needed.

```bash
llama-server -m ~/models/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf -ngl 99 -np 4 -c 32768
```

| Option | Meaning |
| --- | --- |
| `-m` | The model file |
| `-ngl 99` | Put all of the model's layers on the GPU |
| `-np 4` | 4 slots, so 4 requests are answered at once |
| `-c 32768` | Total context, shared by the slots: 4 x 8192 tokens |

For another number of slots, set `-c` to slots x 8192. Check the startup messages:
they should say that all layers were offloaded to the GPU. The auditor cannot
check this for you.

## Run

```bash
python3 orchestrator.py ~/aigpu/first
python3 orchestrator.py ~/aigpu/first --workers 1
python3 orchestrator.py ~/aigpu/first --output report.md
```

| Option | Meaning | Default |
| --- | --- | --- |
| `--workers` | Pieces to review at once | 4 |
| `--output` | Also save the report to this file | Not saved |

If the server is not at `http://127.0.0.1:8080`, set `LLAMA_URL` to its address.

## Reading the report

- **Findings from the model** are leads to check by hand. The model can miss
  problems and raise false alarms.
- **Lines marked by the scanner** are listed separately, so a risky line stays
  visible even if the model dismissed it.
- **Not fully checked** lists anything that failed. Do not assume it is safe.

The report may quote secrets found in the code, so take care where you share it.

## Check that it works

`samples/known_problems.py` has four deliberate problems: command injection, SQL
injection, unsafe pickle loading and path traversal. The scanner marks the first
three; only the model can find the fourth. `samples/safe.py` should have none.

```bash
python3 orchestrator.py samples
```

## Limits

- Python files only.
- Each piece is reviewed alone, so problems that span several files can be missed.
- Virtual environments and folders such as `build` and `node_modules` are skipped.

## Results

Not measured yet. Compare `Review time` with `--workers 1` and `--workers 4`.
