

import ast
import asyncio
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
from openai import AsyncOpenAI

client = AsyncOpenAI(
    base_url="http://localhost:11434/v1",
    api_key="not-needed",
)
# Qwen-Coder excels at real-world code & security audits; hermes3 works great too
MODEL = "qwen3-coder:30b"

# ==============================================================================
# 1. DETERMINISTIC STATIC ANALYZER (Runs on CPU — Fast & Exact, 0 GPU Tokens)
# ==============================================================================
RISKY_CALLS = {"eval", "exec", "subprocess", "os.system", "pickle.loads", "yaml.load"}


def scan_module_on_cpu(module_path_str: str) -> dict:
    """Parses Python AST to extract complexity, functions, and risky patterns."""
    t0 = time.perf_counter()
    path = Path(module_path_str)
    source = path.read_text(encoding="utf-8", errors="ignore")
    tree = ast.parse(source, filename=str(path))

    functions = []
    risky_hits = []
    try_blocks = 0

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append(node.name)
        elif isinstance(node, ast.Try):
            try_blocks += 1
        elif isinstance(node, ast.Call):
            call_name = ast.unparse(node.func)
            if any(risk in call_name for risk in RISKY_CALLS):
                risky_hits.append({"line": node.lineno, "call": call_name})

    return {
        "file": str(path),
        "lines_of_code": len(source.splitlines()),
        "function_count": len(functions),
        "functions": functions[:15],
        "try_except_blocks": try_blocks,
        "risky_calls": risky_hits,
        "code_preview": "\n".join(source.splitlines()[:60]),
        "cpu_scan_ms": round((time.perf_counter() - t0) * 1000, 2),
    }


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "scan_module_on_cpu",
            "description": "Run static AST security and complexity scan on a Python file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "module_path_str": {"type": "string"},
                },
                "required": ["module_path_str"],
            },
        },
    }
]


# ==============================================================================
# 2. PARALLEL CODE AUDITOR AGENT (Batched Concurrently on Radeon GPU)
# ==============================================================================
async def audit_module_on_gpu(agent_id: str, scan_report: dict) -> str:
    t0 = time.perf_counter()
    print(f"[{agent_id}] Auditing {scan_report['file']} on Radeon GPU...")
    resp = await client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a senior production security & reliability engineer. "
                    "Review the static scan report and code snippet. Give 3 actionable fixes."
                ),
            },
            {
                "role": "user",
                "content": f"Audit this module report:\n{json.dumps(scan_report, indent=2)}",
            },
        ],
        temperature=0.2,
    )
    print(f"[{agent_id}] Finished in {round(time.perf_counter() - t0, 2)}s")
    return resp.choices[0].message.content


# ==============================================================================
# 3. MAIN WORKFLOW (Discover Files -> GPU Plan -> Parallel CPU Scan -> Parallel GPU Audit)
# ==============================================================================
async def main(target_dir: str = "."):
    py_files = [str(p) for p in sorted(Path(target_dir).glob("*.py"))[:3]]
    if not py_files:
        print(f"No .py files found in {target_dir}")
        return

    print(f"Found {len(py_files)} Python modules to audit: {py_files}\n")

    # STEP 1: GPU Planner decides which files to scan in parallel
    print("=== STEP 1: GPU Planner (1 GPU Call) ===")
    plan_resp = await client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": "Call scan_module_on_cpu for every file listed by the user.",
            },
            {
                "role": "user",
                "content": f"Run static security scans on these files: {py_files}",
            },
        ],
        tools=TOOLS,
        tool_choice="auto",
    )
    tool_calls = plan_resp.choices[0].message.tool_calls or []
    print(f"Planner scheduled {len(tool_calls)} parallel CPU scans.\n")

    # STEP 2: Parallel AST Static Scans across CPU cores
    print("=== STEP 2: Static AST Scans (Parallel CPU Processes) ===")
    loop = asyncio.get_running_loop()
    with ProcessPoolExecutor() as pool:
        tasks = [
            loop.run_in_executor(
                pool,
                scan_module_on_cpu,
                json.loads(tc.function.arguments)["module_path_str"],
            )
            for tc in tool_calls
        ]
        scan_reports = await asyncio.gather(*tasks)

    for r in scan_reports:
        print(
            f"Scanned {r['file']} ({r['lines_of_code']} LOC, "
            f"{len(r['risky_calls'])} risky calls) in {r['cpu_scan_ms']} ms"
        )
    print()

    # STEP 3: Parallel GPU Code Auditors (1 shared model, N concurrent KV caches)
    print("=== STEP 3: Parallel Code Auditors (Batched on Radeon GPU) ===")
    t_gpu = time.perf_counter()
    audits = await asyncio.gather(
        *[
            audit_module_on_gpu(f"Auditor-{i+1}", report)
            for i, report in enumerate(scan_reports)
        ]
    )
    print(
        f"All {len(audits)} GPU audits finished in {round(time.perf_counter() - t_gpu, 2)}s total!\n"
    )

    for report, review in zip(scan_reports, audits):
        print(f"=== Security & Reliability Review: {report['file']} ===\n{review}\n")


if __name__ == "__main__":
    asyncio.run(main("."))
