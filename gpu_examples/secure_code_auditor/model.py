"""Model: the only file that talks to the LLM server (llama-server)."""
import json
import os
import urllib.error
import urllib.request

SERVER_URL = os.environ.get("LLAMA_URL", "http://127.0.0.1:8080").rstrip("/")
CONTEXT = 8192      # tokens each slot needs for one request: code plus answer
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


def ask(system: str, user: str, schema: dict) -> tuple[dict, int]:
    """One question to the model. Returns its answer in the given shape, and the tokens written."""
    reply = _call("/v1/chat/completions", {
        "temperature": 0,
        "max_tokens": MAX_ANSWER,
        "cache_prompt": False,  # no reuse from earlier runs, so timings are comparable
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {  # forces valid JSON in this shape
            "type": "json_schema",
            "json_schema": {"name": "answer", "strict": True, "schema": schema},
        },
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    })
    choice = reply["choices"][0]
    if choice["finish_reason"] == "length":
        raise RuntimeError("the answer was cut off")
    return json.loads(choice["message"]["content"]), reply["usage"]["completion_tokens"]
