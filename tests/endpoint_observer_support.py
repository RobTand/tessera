"""Shared fixtures for endpoint observer tests."""
from __future__ import annotations
import copy
import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit
from tessera import endpoint_observer as eo
from tessera import endpoint_witness as ew
from _endpoint_fixture import resign


@contextmanager
def server(value, publication, *, status=200, envelope=True, replace=False, cached=False):
    original = copy.deepcopy(value)
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.reply(False)

        def do_POST(self):
            self.reply(True)

        def reply(self, publish):
            calls.append(publish)
            current = copy.deepcopy(original)
            if not cached:
                request_id = parse_qs(urlsplit(self.path).query)["request_id"][0]
                current["lifetime"]["request_id"] = request_id
                current["tokenizer"]["request_id"] = request_id
                for rank in current["artifacts"]:
                    rank["request_id"] = request_id
            if replace and len(calls) > 1:
                current["listener"]["owner"]["start_ticks"] += 1
                current["launch"]["attempt_id"] = ew.attempt_id(current["listener"]["owner"])
            resign(current)
            path = eo.publish_witness(publication, witness=current) if publish else None
            payload = {"receipt": current, "public_receipt_path": str(path) if path else None} if envelope else {"data": [{"id": "fixture"}]}
            raw = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *args):
            pass

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    host, port = http.server_address
    url = f"http://{host}:{port}"
    original["listener"]["endpoint"] = url
    resign(original)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    try:
        yield url, original, calls
    finally:
        http.shutdown()
        http.server_close()
        thread.join()
