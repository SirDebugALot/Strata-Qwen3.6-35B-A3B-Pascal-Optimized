"""Download or verify the two pinned Qwen4 UD-IQ3_S benchmark shards."""
import argparse
import hashlib
import http.client
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import NamedTuple
import urllib.error
import urllib.request


DEFAULT_DIR = Path(__file__).resolve().parents[1] / "models" / "UD-IQ3_S"
REVISION = "3260a77d6f04ad2a5b227b1915b6a1d148140fad"
BASE = f"https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/{REVISION}/UD-IQ3_S/"
BLOCK = 4 * 1024**2
RETRIES = 5


class Shard(NamedTuple):
    name: str
    size: int
    sha256: str
    base: str = BASE


SHARDS = (
    Shard("Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf", 18_288_935_008,
          "f90fbe8b2910dab37fb5302320f68282c760370834011f3b914f07641f02380b"),
    Shard("Qwen4-35B-A3B-UD-IQ3_S-00002-of-00002.gguf", 11_520_258_240,
          "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
)


def _conflict(path, reason):
    raise RuntimeError(f"{reason} for {path}. File preserved. Move it aside or use another directory.")


def _status(action, done, total):
    print(f"  {action} {100 * done / total:5.1f}%  {done / 1024**3:.2f} / "
          f"{total / 1024**3:.2f} GiB", flush=True)


def verify_file(path, shard):
    if not path.is_file() or path.stat().st_size != shard.size:
        _conflict(path, f"Expected {shard.size:,} bytes")
    print(f"Checking SHA-256 of {path.name}", flush=True)
    digest = hashlib.sha256()
    tick = time.monotonic()
    with path.open("rb") as f:
        while data := f.read(BLOCK):
            digest.update(data)
            if time.monotonic() - tick >= 5:
                _status("Verified", f.tell(), shard.size)
                tick = time.monotonic()
    if digest.hexdigest() != shard.sha256:
        _conflict(path, f"SHA-256 mismatch (expected {shard.sha256}, got {digest.hexdigest()})")
    print(f"  SHA-256 OK  {shard.name}", flush=True)


def _partial_size(path, shard):
    # Never append through a link to some other file.
    if path.is_symlink():
        _conflict(path, "Unexpected symbolic link")
    if not path.exists():
        return 0
    stat = path.stat()
    if not path.is_file() or stat.st_nlink != 1 or stat.st_size > shard.size:
        _conflict(path, "Invalid partial download")
    return stat.st_size


def _transfer(part, shard, offset):
    headers = {"Accept-Encoding": "identity", "User-Agent": "Strata-Pascal-Benchmark"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    req = urllib.request.Request(shard.base + shard.name, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as response:
        end = shard.size
        if response.status == 206:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
            if not match or int(match[1]) != offset or int(match[3]) != shard.size:
                raise RuntimeError(f"Unexpected Content-Range for {part}. Partial download preserved.")
            end = int(match[2]) + 1
            if not offset < end <= shard.size:
                raise RuntimeError(f"Invalid range end for {part}. Partial download preserved.")
        elif response.status != 200:
            raise RuntimeError(f"Unexpected HTTP status {response.status} for {shard.name}")
        length = response.headers.get("Content-Length")
        start = offset if response.status == 206 else 0
        if length is not None and length != str(end - start):
            raise RuntimeError(f"Unexpected Content-Length for {shard.name}. Check the download URL.")
        if response.headers.get("Content-Encoding", "identity") != "identity":
            raise RuntimeError(f"Unexpected encoded response for {shard.name}")

        # Some proxies ignore Range. In that case validate the existing prefix
        # before accepting the remainder, without truncating the partial file.
        if offset and start == 0:
            print("  Server ignored Range. Comparing the saved prefix.", flush=True)
            with part.open("rb") as saved:
                while start < offset:
                    data = response.read(min(BLOCK, offset - start))
                    if not data:
                        raise ConnectionError("Download interrupted while checking the saved prefix")
                    if saved.read(len(data)) != data:
                        _conflict(part, "Downloaded prefix mismatch")
                    start += len(data)

        with part.open("ab") as f:
            # A second double-click must not append another copy of this range.
            if os.name == "nt":
                import msvcrt
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                f.seek(0, os.SEEK_END)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if _partial_size(part, shard) != offset:
                _conflict(part, "Partial download changed during the request")
            pos = offset
            tick = time.monotonic()
            while pos < end:
                data = response.read(min(BLOCK, end - pos))
                if not data:
                    raise ConnectionError(f"Transfer ended at byte {pos:,}")
                f.write(data)
                pos += len(data)
                if time.monotonic() - tick >= 5:
                    _status("Downloaded", pos, shard.size)
                    tick = time.monotonic()


def _download(part, target, shard):
    retries = 0
    while (offset := _partial_size(part, shard)) < shard.size:
        print(f"Downloading {shard.name} from byte {offset:,}", flush=True)
        try:
            _transfer(part, shard, offset)
        except (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError) as exc:
            retry = True
            if isinstance(exc, urllib.error.HTTPError):
                retry = exc.code in (408, 429) or 500 <= exc.code < 600
                exc.close()
            if not retry or retries >= RETRIES:
                raise RuntimeError(f"Download failed for {shard.name} ({exc}). Run again to resume.") from exc
            delay = 2 ** retries
            retries += 1
            print(f"  {exc}. Retrying in {delay}s ({retries}/{RETRIES}).", flush=True)
            time.sleep(delay)
    verify_file(part, shard)
    publish(part, target)


def publish(part, target):
    # Publish without replacing an existing file, even if it appeared mid-download.
    if os.name == "nt":
        part.rename(target)
    else:
        os.link(part, target)
        part.unlink()


def ensure_files(root, files, *, reserve=0, offline=False):
    """Check every local file and total required space before any transfers."""
    root.mkdir(parents=True, exist_ok=True)
    pending = []
    needed = 0
    for shard in files:
        target = root / shard.name
        if target.exists() or target.is_symlink():
            verify_file(target, shard)
        else:
            part = root / (shard.name + ".strata.part")
            needed += shard.size - _partial_size(part, shard)
            pending.append((part, target, shard))
    if needed and offline:
        raise RuntimeError(f"Offline mode requires {pending[0][1]} or matching CUDA libraries.")
    if needed + reserve:
        free = shutil.disk_usage(root).free
        if needed + reserve > free:
            raise RuntimeError(f"Insufficient space on {root}. Need {needed + reserve:,} bytes "
                               f"({(needed + reserve) / 1024**3:.2f} GiB), have {free / 1024**3:.2f} GiB free.")
    if needed:
        print(f"Downloading {needed / 1024**3:.2f} GiB. Run again to resume if interrupted.", flush=True)
    for args in pending:
        _download(*args)


def ensure_model(directory=DEFAULT_DIR):
    """Return the first verified shard, downloading only missing files."""
    root = Path(directory).expanduser().absolute()
    if root.suffix.lower() == ".gguf":
        if root.name != SHARDS[0].name:
            raise RuntimeError(f"Select {SHARDS[0].name} or its directory.")
        root = root.parent
    print(f"Unsloth Qwen4 UD-IQ3_S ({REVISION[:7]}) in {root}", flush=True)
    ensure_files(root, SHARDS)
    return root / SHARDS[0].name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--model-dir", type=Path, default=DEFAULT_DIR, help="Folder to check or create")
    group.add_argument("--model", type=Path, help="First shard or model folder")
    args = parser.parse_args()
    try:
        print(ensure_model(args.model or args.model_dir))
    except (RuntimeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Download stopped. Run again to resume.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
