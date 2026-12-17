import time
import urllib.error
import urllib.request


def fetch(url, method="GET", headers=None, retries=5):
    req = urllib.request.Request(url, method=method, headers=headers or {})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.headers, r.read()
        except urllib.error.HTTPError:
            raise
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(3)


class RemoteFile:
    BLOCK = 256 * 1024

    def __init__(self, url):
        self.url = url
        self.size = int(fetch(url, "HEAD")[0]["Content-Length"])
        self.pos = 0
        self.cache = {}

    def _block(self, i):
        if i not in self.cache:
            start = i * self.BLOCK
            end = min(start + self.BLOCK, self.size) - 1
            self.cache[i] = fetch(self.url, headers={"Range": f"bytes={start}-{end}"})[1]
            if len(self.cache) > 64:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[i]

    def seekable(self):
        return True

    def seek(self, off, whence=0):
        self.pos = [off, self.pos + off, self.size + off][whence]
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        n = self.size - self.pos if n is None or n < 0 else min(n, self.size - self.pos)
        out = bytearray()
        while len(out) < n:
            i, off = divmod(self.pos, self.BLOCK)
            chunk = self._block(i)[off:off + n - len(out)]
            out += chunk
            self.pos += len(chunk)
        return bytes(out)
