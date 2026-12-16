"""Checker: has the model try to disprove one finding from a worker.

A finding survives only if an outsider can attack it, or if it needs no input at all,
such as a password in the code.
"""
import asyncio
import time

import model
import prompts

ATTACKABLE = ("outsider", "not needed")


def _check(finding: dict, piece: dict) -> dict:
    answer, tokens = model.ask(
        prompts.CHECK_SYSTEM,
        prompts.CHECK_USER.format(file=piece["file"], line=finding["line"] or "unknown",
                                  issue=finding["issue"], reason=finding["reason"], code=piece["code"]),
        prompts.CHECK_SCHEMA)
    # The model must be consistent: "real" does not count if it says nobody can attack it.
    real = answer["verdict"] == "real" and answer["controlled_by"] in ATTACKABLE
    return {**answer, "real": real, "tokens": tokens}


async def check(job: tuple[dict, dict]) -> dict:
    """Never raises. A finding that could not be checked is kept, never dropped silently."""
    finding, piece = job
    result = {"piece": piece, "finding": finding, "real": True, "tokens": 0, "error": None}
    t0 = time.perf_counter()
    try:
        result.update(await asyncio.to_thread(_check, finding, piece))
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
    result["seconds"] = time.perf_counter() - t0
    return result
