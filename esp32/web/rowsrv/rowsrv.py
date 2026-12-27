"""Expert row server for the ESP32 demo. It does no arithmetic: it returns stored 68-byte records (4-bit up and down rows, each with an fp16 scale).

GET /esp32llm/rows?l=<fetch layer>&ids=<comma-separated expert ids>
  -> the records of those experts, in request order (64 int8 + fp16 scale for the up row, the same
     for the down row). At most 256 ids per request; each token makes one request per fetch layer.
"""
import mmap
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

REC, N, MAXIDS = 68, 65536, 256
DIR = os.environ.get("BANK_DIR", os.path.dirname(os.path.abspath(__file__)))
BANKS = {}
for l in range(8):
    p = os.path.join(DIR, f"bank_l{l}.bin")
    if os.path.exists(p):
        f = open(p, "rb")
        BANKS[l] = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        assert len(BANKS[l]) == REC * N, p


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        u = urlparse(self.path)
        if u.path.rstrip("/") == "/esp32llm/rows/health":
            return self.send(200, b"ok", "text/plain")
        if u.path.rstrip("/") != "/esp32llm/rows":
            return self.send(404, b"not found", "text/plain")
        q = parse_qs(u.query)
        try:
            l = int(q["l"][0])
            ids = [int(v) for v in q["ids"][0].split(",")]
            assert l in BANKS and 0 < len(ids) <= MAXIDS and all(0 <= i < N for i in ids)
        except (KeyError, ValueError, AssertionError):
            return self.send(400, b"expected l=<fetch layer>&ids=<up to 256 ids below 65536>", "text/plain")
        b = BANKS[l]
        self.send(200, b"".join(b[i * REC:(i + 1) * REC] for i in ids), "application/octet-stream")

    def send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):  # no per-request logging
        pass


if __name__ == "__main__":
    print("banks:", sorted(BANKS), flush=True)
    ThreadingHTTPServer(("0.0.0.0", 8000), H).serve_forever()
