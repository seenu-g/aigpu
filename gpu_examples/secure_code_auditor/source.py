"""Source: turns a local folder or a GitHub link into a folder the scanner can read.

GitHub code is downloaded as a zip into a temporary folder, which is always deleted
afterwards. Only Python files and notebooks are unpacked, and nothing in them is ever run.
"""
import tempfile
import urllib.error
import urllib.request
import zipfile
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from urllib.parse import quote, unquote, urlsplit

from scanner import FILE_TYPES

MAX_DOWNLOAD = 1_000_000_000  # bytes
MAX_UNPACKED = 500_000_000    # bytes of code files; stops a hostile zip filling the disk
TIMEOUT = 60                  # seconds without any data


def is_link(text: str) -> bool:
    return text.startswith(("https://", "http://"))


def parse_link(link: str) -> tuple[str, str, str]:
    """('owner/repo', branch, path inside the repo). 'HEAD' means the default branch."""
    url = urlsplit(link)
    parts = [unquote(p) for p in url.path.split("/") if p]
    if url.hostname not in ("github.com", "www.github.com") or len(parts) < 2:
        raise SystemExit(f"Not a GitHub repository link: {link}")
    repo = f"{parts[0]}/{parts[1].removesuffix('.git')}"
    if len(parts) == 2:
        return repo, "HEAD", ""
    if parts[2] in ("tree", "blob") and len(parts) > 3:
        return repo, parts[3], "/".join(parts[4:])
    raise SystemExit(f"Use a link to a repository, folder or file: {link}")


def download(repo: str, branch: str, target: Path) -> None:
    url = f"https://codeload.github.com/{quote(repo)}/zip/{quote(branch)}"
    print(f"Downloading {repo} ...", end=" ", flush=True)
    size = 0
    try:
        with urllib.request.urlopen(url, timeout=TIMEOUT) as reply, open(target, "wb") as file:
            while block := reply.read(1 << 20):
                size += len(block)
                if size > MAX_DOWNLOAD:
                    raise SystemExit(f"stopped: larger than {MAX_DOWNLOAD // 1_000_000} MB")
                file.write(block)
    except urllib.error.HTTPError as error:
        reason = "not found, or private" if error.code == 404 else f"GitHub answered {error.code}"
        raise SystemExit(f"failed: {reason} (branch {branch})") from error
    except OSError as error:
        raise SystemExit(f"failed: {error}") from error
    print(f"{size / 1_000_000:.1f} MB")


def unpack(archive: Path, inside: str, target: Path) -> None:
    """Unpack the code files at or below `inside`."""
    wanted = PurePosixPath(inside)
    unpacked, matched = 0, False
    with zipfile.ZipFile(archive) as zip_file:
        for item in zip_file.infolist():
            path = PurePosixPath(*PurePosixPath(item.filename).parts[1:])  # drop "repo-branch/"
            if not path.is_relative_to(wanted):
                continue
            matched = True
            if item.is_dir() or path.suffix not in FILE_TYPES:
                continue
            unpacked += item.file_size
            if unpacked > MAX_UNPACKED:
                raise SystemExit(f"Stopped: more than {MAX_UNPACKED // 1_000_000} MB of code files.")
            item.filename = str(path)
            zip_file.extract(item, target)  # also removes unsafe parts such as ".."
    if not matched:
        raise SystemExit(f"There is no {inside!r} in that repository.")


@contextmanager
def open_source(text: str):
    """Gives (folder, name to show in the report). A download is deleted on leaving."""
    if not is_link(text):
        if not Path(text).is_dir():
            raise SystemExit(f"{text} is not a folder or a GitHub link")
        yield Path(text), text
        return
    repo, branch, inside = parse_link(text)
    with tempfile.TemporaryDirectory(prefix="auditor-") as temporary:
        archive, folder = Path(temporary) / "repo.zip", Path(temporary) / "code"
        folder.mkdir()
        download(repo, branch, archive)
        unpack(archive, inside, folder)
        yield folder, repo
    print("Deleted the downloaded copy.")
