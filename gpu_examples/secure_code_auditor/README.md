# Security audit of Python files, using a model on the GPU

Finds every Python file and Jupyter notebook in a folder or a GitHub repository, has a language model review them in parallel
on the GPU, and prints one report ranked by severity.

```
source.py     --> opens the folder, or downloads the GitHub repository
scanner.py    --> finds the files, splits long ones, marks risky lines (CPU)
  worker.py   --> the model reviews each piece (GPU), several at once
  reporter.py --> shows progress, then the ranked report
```

| File | Role |
| --- | --- |
| `orchestrator.py` | Start here. Runs everything |
| `source.py` | Opens a folder, or downloads a repository and deletes it afterwards |
| `scanner.py` | Ordinary code: finds files and marks lines such as `os.system` |
| `notebook.py` | Turns the code cells of a notebook into Python for the scanner |
| `worker.py` | Sends one piece to the model and checks the answer |
| `reporter.py` | Collects the results and writes the report |
| `prompts.py` | The instructions and the answer format |
| `evaluate.py` | Scores the auditor on `samples/`, where the answers are known |
| `samples/` | Unsafe and safe code for testing the auditor |
| `parallel_code_auditor.py` | Old first version, no longer used |

## Needs

- [llama.cpp](https://github.com/ggml-org/llama.cpp) built with GPU support
- A GPU that can hold the model (about 18 GB, plus working memory)
- Python 3.10 or newer, with no extra packages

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
python3 orchestrator.py https://github.com/OWNER/REPO
python3 orchestrator.py https://github.com/OWNER/REPO/tree/BRANCH/FOLDER
python3 orchestrator.py ~/aigpu/first --output report.md
```

You can give several folders or links at once and get one report. A repository is
downloaded as a zip into a temporary folder and deleted before the review starts. Only
its `.py` and `.ipynb` files are unpacked, and none of its code is run. Private repositories do not work.

| Option | Meaning | Default |
| --- | --- | --- |
| `--workers` | Pieces to review at once | 4 |
| `--hints` | Show the scanner's hints to the model | Not shown |
| `--output` | Also save the report to this file | Not saved |

If the server is not at `http://127.0.0.1:8080`, for example because that port is
taken, start it with `--port 8081` and tell the auditor:

```bash
export LLAMA_URL=http://127.0.0.1:8081
```

## Reading the report

- **Findings from the model** are leads to check by hand. The model can miss
  problems and raise false alarms.
- **Lines marked by the scanner** are listed separately, so a risky line stays
  visible even if the model dismissed it.
- **Not fully checked** lists anything that failed. Do not assume it is safe.

The report may quote secrets found in the code, so take care where you share it.

## Check how good it is

```bash
python3 evaluate.py
python3 evaluate.py --hints
```

This audits six sample files with 11 known problems; three of the files are safe. It
prints what was found, what was missed and the false alarms, for the scanner alone, the
model alone, and both together. Run it after changing the model or `prompts.py`. Six small files are a
quick check, not proof that the auditor is reliable.

## Limits

- Python only. In notebooks, only code cells are checked, not saved outputs or text.
- In a GitHub link, branch names containing `/` are not supported.
- Each piece is reviewed alone, so problems that span several files can be missed.
- Virtual environments and folders such as `build` and `node_modules` are skipped.

## Results

Radeon 8060S, llama.cpp, Qwen3-Coder-30B Q4_K_M, 4 slots, 20 files in 23 pieces.

| Workers | Review time |
| --- | --- |
| 1 | 25.5 s |
| 4 | 24.1 s |

**More workers barely helped.** Nearly all the time goes into reading code, and the model
reads many words at once, so one request can already fill the GPU. Extra workers should
help more when the answers are long, because answers are written one word at a time.

Score from `evaluate.py` (6 files, 11 known problems):

| | Found | False alarms |
| --- | --- | --- |
| Scanner alone | 6 of 11 | 0 |
| Model, shown the scanner's hints | 9 of 11 | 0 |
| Model, without hints | 10 of 11 | 0 |
| Scanner and model without hints, together | 11 of 11 | 0 |

**The two work better independently.** Shown the hints, the model confirmed them and missed
two other problems. Without them it found both, and the one it then missed is always caught
by the scanner. So hints are off by default. This rests on few runs and small samples.
