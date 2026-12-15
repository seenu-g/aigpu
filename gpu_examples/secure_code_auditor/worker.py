"""Worker: sends one piece of code to the model on the GPU and checks the answer."""
import asyncio
import json
import os
import time
import urllib.error
import urllib.request

import prompts

SERVER_URL = os.environ.get("LLAMA_URL", "http://127.0.0.1:8080").rstrip("/")
CONTEXT = 8192      # tokens each slot needs for one piece: code plus answer
MAX_ANSWER = 1500   # tokens kept for the answer
TIMEOUT = 600       # seconds


def _call(path: str, body: dict | None = None) -> dict:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(SERVER_URL + path, data, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as reply:
            return json.load(reply)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"the server said: {error.read().decode(errors='replace')}") from error


def check_server(workers: int) -> str:
    """Stop early if llama-server is not ready for this job. Returns the model's name."""
    try:
        info = _call("/props")
    except (OSError, RuntimeError) as error:
        raise SystemExit(f"Cannot use llama-server at {SERVER_URL}: {error}\nSee README.md to start it.")
    slots = info["total_slots"]
    context = info["default_generation_settings"]["n_ctx"]
    if context < CONTEXT:
        raise SystemExit(f"Each slot holds {context} tokens but {CONTEXT} are needed. "
                         f"Restart llama-server with: -np {slots} -c {slots * CONTEXT}")
    if slots < workers:
        print(f"Note: the server has {slots} slots for {workers} workers, so some requests will wait.")
    return os.path.basename(info.get("model_path") or "unknown")


def _review(piece: dict, use_hints: bool) -> dict:
    if use_hints:
        hints = json.dumps(piece["hints"]) if piece["hints"] else "none"
    else:
        hints = "not given for this review"
    reply = _call("/v1/chat/completions", {
        "temperature": 0,
        "max_tokens": MAX_ANSWER,
        "cache_prompt": False,  # no reuse from earlier runs, so timings are comparable
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {  # forces valid JSON in this shape
            "type": "json_schema",
            "json_schema": {"name": "audit", "strict": True, "schema": prompts.ANSWER_SCHEMA},
        },
        "messages": [
            {"role": "system", "content": prompts.SYSTEM},
            {"role": "user", "content": prompts.USER.format(
                file=piece["file"], first=piece["first"], last=piece["last"],
                hints=hints, code=piece["code"])},
        ],
    })
    choice = reply["choices"][0]
    if choice["finish_reason"] == "length":
        raise RuntimeError("the answer was cut off")
    findings = json.loads(choice["message"]["content"])["findings"]
    for finding in findings:
        # Models sometimes invent line numbers. None means "could not be confirmed".
        if not piece["first"] <= finding["line"] <= piece["last"]:
            finding["line"] = None
    return {"findings": findings, "tokens": reply["usage"]["completion_tokens"]}


async def review(piece: dict, use_hints: bool = False) -> dict:
    """Never raises: one bad piece must not stop the audit, but it must be reported."""
    result = {"piece": piece, "findings": [], "tokens": 0, "seconds": 0.0, "error": None}
    t0 = time.perf_counter()
    try:
        # A separate thread lets the other workers keep going while the GPU answers.
        result.update(await asyncio.to_thread(_review, piece, use_hints))
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
    result["seconds"] = time.perf_counter() - t0  # failed pieces take time too
    return result
