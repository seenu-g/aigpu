"""Worker: sends one piece of code to the model on the GPU and checks the answer."""
import asyncio
import json
import time
import urllib.error
import urllib.request

import prompts

OLLAMA_URL = "http://localhost:11434"
CONTEXT = 8192      # tokens the model can hold for one piece: code plus answer
MAX_ANSWER = 1500   # tokens kept for the answer
TIMEOUT = 600       # seconds


def _post(path: str, body: dict) -> dict:
    request = urllib.request.Request(
        OLLAMA_URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as reply:
            return json.load(reply)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"Ollama said: {error.read().decode(errors='replace')}") from error


def require_gpu(model: str) -> None:
    """Load the model, and stop the program unless all of it is on the GPU."""
    try:
        _post("/api/generate", {"model": model, "options": {"num_ctx": CONTEXT}})
        with urllib.request.urlopen(OLLAMA_URL + "/api/ps", timeout=30) as reply:
            loaded = json.load(reply)["models"]
    except (OSError, RuntimeError) as error:
        raise SystemExit(f"Cannot load {model}: {error}\nIs Ollama running? Try: ollama pull {model}")
    wanted = model if ":" in model else model + ":latest"
    for item in loaded:
        if item["name"] == wanted:
            if item["size_vram"] >= item["size"]:
                return
            percent = 100 * item["size_vram"] // item["size"]
            raise SystemExit(f"{model} is only {percent}% on the GPU. Use a smaller model or fewer workers.")
    raise SystemExit(f"Ollama did not load {model}.")


def _review(piece: dict, model: str) -> dict:
    t0 = time.perf_counter()
    reply = _post("/api/chat", {
        "model": model,
        "stream": False,
        "think": False,
        "format": prompts.ANSWER_SCHEMA,  # forces valid JSON in this shape
        "options": {"temperature": 0, "num_ctx": CONTEXT, "num_predict": MAX_ANSWER},
        "messages": [
            {"role": "system", "content": prompts.SYSTEM},
            {"role": "user", "content": prompts.USER.format(
                file=piece["file"], first=piece["first"], last=piece["last"],
                hints=json.dumps(piece["hints"]) if piece["hints"] else "none",
                code=piece["code"])},
        ],
    })
    if reply.get("done_reason") == "length":
        raise RuntimeError("the answer was cut off")
    findings = json.loads(reply["message"]["content"])["findings"]
    for finding in findings:
        # Models sometimes invent line numbers. None means "could not be confirmed".
        if not piece["first"] <= finding["line"] <= piece["last"]:
            finding["line"] = None
    return {"findings": findings, "tokens": reply.get("eval_count", 0),
            "seconds": time.perf_counter() - t0}


async def review(piece: dict, model: str) -> dict:
    """Never raises: one bad piece must not stop the audit, but it must be reported."""
    result = {"piece": piece, "findings": [], "tokens": 0, "seconds": 0.0, "error": None}
    try:
        # A separate thread lets the other workers keep going while the GPU answers.
        result.update(await asyncio.to_thread(_review, piece, model))
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
    return result

