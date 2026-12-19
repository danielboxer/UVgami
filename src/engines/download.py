import hashlib
import http.client
import time
import urllib.error
import urllib.request
from pathlib import Path

ENGINE_DOWNLOADS_URL = "https://uvgami.com/downloads"

_CHUNK = 1 << 20
_ATTEMPTS = 4
_BACKOFF = 2.0
# 416 and 429 are the only 4xx a retry can clear: a stale range and rate limiting
_RETRIED_CLIENT_CODES = (416, 429)


class DownloadError(RuntimeError):
    pass


class CorruptDownloadError(DownloadError):
    pass


def with_retries(url, call, attempts=_ATTEMPTS, backoff=_BACKOFF):
    error = None
    tried = 0
    while tried < attempts:
        if tried:
            time.sleep(backoff * tried)
        tried += 1
        try:
            return call()
        except (OSError, http.client.IncompleteRead, DownloadError) as caught:
            error = caught
            client_error = (
                isinstance(caught, urllib.error.HTTPError) and 400 <= caught.code < 500
            )
            if client_error and caught.code not in _RETRIED_CLIENT_CODES:
                break
    tail = f" after {tried} attempts" if tried > 1 else ""
    raise DownloadError(f"failed to fetch {url}{tail}: {error}")


def download_file(url, dest, attempts=_ATTEMPTS, backoff=_BACKOFF, progress=None):
    dest = Path(dest)
    part = dest.with_name(dest.name + ".part")

    def attempt():
        try:
            _fetch(url, part, progress)
        except urllib.error.HTTPError as error:
            # full-size .part files yield an unsatisfiable range
            if error.code == 416:
                part.unlink(missing_ok=True)
            raise
        part.replace(dest)

    with_retries(url, attempt, attempts, backoff)


DOWNLOAD_TIMEOUT_SECONDS = 30


def _fetch(url, part, progress):
    resume_from = part.stat().st_size if part.is_file() else 0
    request = urllib.request.Request(url, headers={"User-Agent": "UVgami"})
    if resume_from:
        request.add_header("Range", f"bytes={resume_from}-")
    with urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
        resumed = response.status == 206
        if not resumed:
            resume_from = 0
        length = response.headers.get("Content-Length")
        expected = resume_from + int(length) if length is not None else None
        done = resume_from
        with open(part, "ab" if resumed else "wb") as file:
            while chunk := response.read(_CHUNK):
                file.write(chunk)
                done += len(chunk)
                if progress is not None:
                    progress(done, expected)
    written = part.stat().st_size
    if expected is not None and written != expected:
        raise DownloadError(f"expected {expected} bytes from {url}, got {written}")


def verify_sha256(path, expected):
    with open(path, "rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    if actual != expected:
        raise CorruptDownloadError(f"{Path(path).name} does not match its sha256")
