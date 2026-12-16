# Security audit of Python files, using a model on the GPU

Finds every Python file and Jupyter notebook in a folder or a GitHub repository, has a language model review them in parallel
on the GPU, has it check its own findings, and prints one report ranked by severity.

The steps are fixed in code. The model is asked for judgement in two of them, and never
decides what happens next.

```
source.py     --> opens the folder, or downloads the GitHub repository
scanner.py    --> finds the files, splits long ones, marks risky lines (CPU)
  worker.py   --> the model reviews each piece (GPU), several at once
  checker.py  --> the model tries to disprove each finding (GPU), several at once
  reporter.py --> shows progress, then the ranked report
```

| File | Role |
| --- | --- |
| `orchestrator.py` | Start here. Runs everything |
| `source.py` | Opens a folder, or downloads a repository and deletes it afterwards |
| `scanner.py` | Ordinary code: finds files and marks lines such as `os.system` |
| `notebook.py` | Turns the code cells of a notebook into Python for the scanner |
| `worker.py` | Has the model review one piece |
| `checker.py` | Has the model try to disprove one finding |
| `runlog.py` | Saves what a run prints in `output/` |
| `model.py` | The only file that talks to llama-server |
| `reporter.py` | Collects the results and writes the report |
| `prompts.py` | The instructions and the answer format |
| `regression.py` | Compares with earlier results on real repositories, listed in `test_repos.json` |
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
cd ~/llama.cpp
./build/bin/llama-server -m ~/models/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf -ngl 99 -np 4 -c 32768 --port 8081
```

| Option | Meaning |
| --- | --- |
| `-m` | The model file |
| `-ngl 99` | Put all of the model's layers on the GPU |
| `-np 4` | 4 slots, so 4 requests are answered at once |
| `-c 32768` | Total context, shared by the slots: 4 x 8192 tokens |
| `--port 8081` | Port to listen on. The default, 8080, is often taken |

For another number of slots, set `-c` to slots x 8192. Check the startup messages:
they should say that all layers were offloaded to the GPU. The auditor cannot
check this for you.

In a second terminal, check that it is ready. It should answer `{"status":"ok"}`:

```bash
curl http://127.0.0.1:8081/health
```

To stop it, press `Ctrl+C` in its terminal. To keep it running after you log out, start it
in the background instead:

```bash
cd ~/llama.cpp
nohup ./build/bin/llama-server -m ~/models/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf -ngl 99 -np 4 -c 32768 --port 8081 > ~/llama-server.log 2>&1 &
echo $! > ~/llama-server.pid
```

Its messages are then in `~/llama-server.log`. Stop it with `kill $(cat ~/llama-server.pid)`.

## Run

Tell the auditor where the server is, once in each new terminal. Without this it tries
port 8080.

```bash
export LLAMA_URL=http://127.0.0.1:8081
```

Then:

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
| `--output` | Where to save the report | A dated file in `output/` |

## Reading the report

- **Problems that survived checking** are leads to check by hand. The model can miss
  problems and raise false alarms.
- **Rejected by the checker** lists the rest, with the reason. Skim it, because the checker
  can be wrong too. A finding that could not be checked is kept, never dropped.
- **Lines marked by the scanner** are listed separately, so a risky line stays
  visible even if the model dismissed it.
- **Not fully checked** lists anything that failed. Do not assume it is safe.

Every run saves its report in `output/`, for example `output/2026-12-16_10-30-00_audit.md`.
Everything printed during a run, including `evaluate.py` scores and errors, is saved
next to it in a `.log` file. Both may quote secrets found in the code, so git ignores the
folder. Take care where you share them.

## Check how good it is

```bash
python3 evaluate.py
python3 evaluate.py --hints
```

This audits ten sample files with 12 known problems; six of the files are safe, everyday
code. It scores the scanner, the model before and after checking, and the final report.
Run it after changing the model or `prompts.py`. Small samples are a quick check, not proof
that the auditor is reliable.

## Test before every check-in

```bash
python3 regression.py            # scanner only, about a minute, no GPU needed
python3 regression.py --model    # also the model, on the GPU server
```

This audits the four repositories in `test_repos.json` and prints `PASSED` or `FAILED` with
the differences. Each link is fixed to one commit, so a difference comes from the auditor,
not from new code. About 370 MB is downloaded per run, and always deleted again before the
model starts.

With `--model` it also checks that known real problems are still reported, and shows how
many known false alarms remain. After an intended scanner change, save the new results with
`--update` and check in `test_repos.json`. To add a repository, add its link there with
empty results, then use `--update`.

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

### Before the checker was added

On the first six samples (11 known problems):

| | Found | False alarms |
| --- | --- | --- |
| Scanner alone | 6 of 11 | 0 |
| Model, shown the scanner's hints | 9 of 11 | 0 |
| Model, without hints | 10 of 11 | 0 |
| Scanner and model without hints, together | 11 of 11 | 0 |

**The two work better independently**, so hints are off by default.

On real code (80 pieces of old Python examples, 88.4 s with 4 workers), the model raised 25
findings. Checked by hand, one was clearly a real security problem, one was minor, and 23
were false alarms or ordinary bugs. The samples had been too easy. That is why the checker
and the everyday samples were added. The new version has not been measured yet.
