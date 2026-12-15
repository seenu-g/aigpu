import random
from pathlib import Path


def load_text(folder: str) -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in sorted(Path(folder).glob("*.txt")))


def shuffle_lines(text: str, seed: int) -> list[str]:
    lines = text.splitlines()
    random.Random(seed).shuffle(lines)
    return lines
