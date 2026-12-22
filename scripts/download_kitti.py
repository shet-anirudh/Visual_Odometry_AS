"""Download only chosen KITTI odometry sequences, without the full 22 GB zip.

A zip file keeps its index at the end, so this reads the index and then fetches
only the parts of the file that hold the sequences you ask for.

Log in to KITTI, copy the link to the grayscale odometry zip, then run:

    python scripts/download_kitti.py "LINK" --sequences 04 07 --dry-run
    python scripts/download_kitti.py "LINK" --sequences 04 07

Re-running skips finished files, so it is safe to stop and restart.
Uses only the Python standard library.
"""

from __future__ import annotations

import argparse
import io
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

CHUNK = 8 * 1024 * 1024
SPARE_BYTES = 2 * 1024**3
ENTRY = re.compile(r"(?:^|/)sequences/(\d{2})/((?:image_[01]/\d+\.png)|calib\.txt|times\.txt)$")


class RemoteFile(io.RawIOBase):
    """Read-only, seekable view of a file on a server that supports ranges."""

    def __init__(self, url: str, retries: int = 5) -> None:
        self.url, self.retries = url, retries
        self.pos, self.buf, self.buf_start = 0, b"", 0
        self.size = 0
        self.fetched = 0
        self._fetch(0, 1)

    def _fetch(self, start: int, length: int) -> bytes:
        end = start + length - 1
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        for attempt in range(self.retries):
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    if response.status != 206:
                        sys.exit(
                            "This link does not allow partial downloads, or it opened a web page "
                            "instead of the zip. Copy the direct .zip link after logging in."
                        )
                    self.size = int(response.headers["Content-Range"].rsplit("/", 1)[1])
                    data = response.read()
                expected = min(length, self.size - start)
                if len(data) != expected:
                    raise OSError(f"got {len(data)} of {expected} bytes")
                self.fetched += len(data)
                return data
            except urllib.error.HTTPError as error:
                if error.code < 500:
                    sys.exit(f"Server refused the link (HTTP {error.code}). Get a fresh link.")
                problem: Exception = error
            except OSError as error:
                problem = error
            if attempt + 1 < self.retries:
                time.sleep(2**attempt)
        sys.exit(f"\nDownload failed: {problem}. Run the same command again to resume.")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = max(0, base + offset)
        return self.pos

    def read(self, count: int = -1) -> bytes:
        if count is None or count < 0:
            count = self.size - self.pos
        count = max(0, min(count, self.size - self.pos))
        parts = []
        while count > 0:
            offset = self.pos - self.buf_start
            if not 0 <= offset < len(self.buf):
                self.buf_start = self.pos
                self.buf = self._fetch(self.pos, min(CHUNK, self.size - self.pos))
                offset = 0
            part = self.buf[offset : offset + count]
            parts.append(part)
            self.pos += len(part)
            count -= len(part)
        return b"".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("url", help="direct link to the grayscale odometry zip")
    parser.add_argument("--sequences", nargs="+", default=["04", "07"], metavar="XX")
    parser.add_argument("--out", type=Path, default=Path("data/kitti"))
    parser.add_argument("--dry-run", action="store_true", help="show sizes only")
    args = parser.parse_args()
    wanted = {s.zfill(2) for s in args.sequences}

    remote = RemoteFile(args.url)
    try:
        archive = zipfile.ZipFile(remote)
    except zipfile.BadZipFile:
        sys.exit("That link is not a zip file. Copy the direct .zip link after logging in.")

    todo, sizes, found = [], dict.fromkeys(sorted(wanted), 0), set()
    for info in archive.infolist():
        match = ENTRY.search(info.filename)
        if not match or match[1] not in wanted:
            continue
        found.add(match[1])
        sizes[match[1]] += info.file_size
        target = args.out / "sequences" / match[1] / match[2]
        # Never replace text files: KITTI's separate calibration zip has the newer calib.txt.
        is_text = target.suffix == ".txt"
        if not (target.exists() and (is_text or target.stat().st_size == info.file_size)):
            todo.append((info, target))
    if missing := wanted - found:
        sys.exit(f"Not in this zip: {', '.join(sorted(missing))}")

    for name, size in sizes.items():
        print(f"sequence {name}: {size / 1e9:.2f} GB")
    need = sum(info.file_size for info, _ in todo)
    args.out.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(args.out).free
    print(f"still to download: {need / 1e9:.2f} GB in {len(todo)} files; free: {free / 1e9:.1f} GB")
    if args.dry_run:
        return
    if need + SPARE_BYTES > free:
        sys.exit("Not enough space (this keeps 2 GB free). Choose fewer sequences.")

    todo.sort(key=lambda item: item[0].header_offset)
    done = 0
    for number, (info, target) in enumerate(todo, 1):
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        with archive.open(info) as source, open(partial, "wb") as sink:
            shutil.copyfileobj(source, sink)
        partial.replace(target)
        done += info.file_size
        if number % 50 == 0 or number == len(todo):
            print(f"\r{number}/{len(todo)} files, {done / 1e9:.2f} GB", end="", flush=True)
    print("\nDone." if todo else "Nothing to do.")


if __name__ == "__main__":
    main()
