"""Read parts of parquet files on Hugging Face over HTTP range requests."""
import io
import threading
import time

import requests

HUB = "https://huggingface.co"
_local = threading.local()


def session():
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
    return _local.s


def get(url, tries=6, **kw):
    for attempt in range(tries):
        try:
            r = session().get(url, timeout=60, **kw)
            if r.status_code < 400:
                return r
            if r.status_code not in (403, 408, 429) and r.status_code < 500:
                r.raise_for_status()
            wait = float(r.headers.get("Retry-After", 2 ** attempt))
        except requests.ConnectionError:
            wait = 2 ** attempt
        time.sleep(min(wait, 60))
    raise OSError(f"giving up on {url.split('?')[0]}")


def list_files(repo, folder):
    url, out = f"{HUB}/api/datasets/{repo}/tree/main/{folder}?limit=1000", []
    while url:
        r = get(url)
        out += [(f["path"], f["size"]) for f in r.json() if f["path"].endswith(".parquet")]
        url = r.links.get("next", {}).get("url")
    return out


class RangeFile(io.RawIOBase):
    """Seekable read-only file. The signed download URL is renewed before it expires."""

    def __init__(self, repo, path, size):
        self.url, self.size, self.pos = f"{HUB}/datasets/{repo}/resolve/main/{path}", size, 0
        self.signed, self.at = None, 0.0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off + (0, self.pos, self.size)[whence]
        return self.pos

    def read(self, n=-1):
        end = self.size if n is None or n < 0 else min(self.size, self.pos + n)
        if end <= self.pos:
            return b""
        for _ in range(3):
            if self.signed is None or time.time() - self.at > 1200:
                r = get(self.url, allow_redirects=False)
                self.signed, self.at = r.headers.get("Location", self.url), time.time()
            data = get(self.signed, headers={"Range": f"bytes={self.pos}-{end - 1}"}).content
            if len(data) == end - self.pos:
                self.pos = end
                return data
            self.signed = None
        raise OSError("short read")

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)
