"""Worker: has the model review one piece of code and list possible problems."""
import asyncio
import json
import time

import model
import prompts


def _review(piece: dict, use_hints: bool) -> dict:
    if use_hints:
        hints = json.dumps(piece["hints"]) if piece["hints"] else "none"
    else:
        hints = "not given for this review"
    answer, tokens = model.ask(
        prompts.REVIEW_SYSTEM,
        prompts.REVIEW_USER.format(file=piece["file"], first=piece["first"], last=piece["last"],
                                   hints=hints, code=piece["code"]),
        prompts.REVIEW_SCHEMA)
    for finding in answer["findings"]:
        # Models sometimes invent line numbers. None means "could not be confirmed".
        if not piece["first"] <= finding["line"] <= piece["last"]:
            finding["line"] = None
    return {"findings": answer["findings"], "tokens": tokens}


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
