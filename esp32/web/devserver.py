# Local preview: serves site/ and answers /esp32llm/rows with the row server's handler.
import os, sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "rowsrv"))
import rowsrv
SITE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "site")
class H(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k): super().__init__(*a, directory=SITE, **k)
    def do_GET(self):
        if self.path.startswith("/esp32llm/rows"): return rowsrv.H.do_GET(self)
        return super().do_GET()
    send = rowsrv.H.send
    def log_message(self, *a): pass
ThreadingHTTPServer(("127.0.0.1", 8765), H).serve_forever()
