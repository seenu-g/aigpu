"""Run log: copies everything a run prints into a dated file in output/."""
import contextlib
import sys
import traceback
from datetime import datetime
from pathlib import Path

OUTPUT = Path(__file__).with_name("output")


class _Both:
    """Writes to the screen and to the log file."""

    def __init__(self, screen, file):
        self.screen, self.file = screen, file

    def write(self, text: str) -> int:
        self.file.write(text)
        self.file.flush()  # so `tail -f` shows progress, and a crash loses nothing
        return self.screen.write(text)

    def flush(self) -> None:
        self.screen.flush()


@contextlib.contextmanager
def save(name: str, started: datetime):
    OUTPUT.mkdir(exist_ok=True)
    path = OUTPUT / f"{started:%Y-%m-%d_%H-%M-%S}_{name}.log"
    with path.open("w", encoding="utf-8") as file:
        file.write(f"Command: {' '.join(sys.argv)}\nStarted: {started:%Y-%m-%d %H:%M:%S}\n\n")
        try:
            with contextlib.redirect_stdout(_Both(sys.stdout, file)):
                yield
                print(f"Log saved to {path}")
        except SystemExit as stop:
            file.write(f"\nStopped: {stop}\n")
            raise
        except BaseException:  # including Ctrl+C
            file.write("\n" + traceback.format_exc())
            raise
