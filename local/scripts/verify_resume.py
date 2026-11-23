"""Exercise real HTTP dispatch, logged retry, and resume on a tiny fixture."""
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
import tempfile
from threading import Thread

from full_inputs import Schedule, load
from run_local import LMStudio, complete_scope, export
import gzip


class Stub(BaseHTTPRequestHandler):
    calls = 0

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Stub.calls += 1
        if Stub.calls == 2:
            self.send_error(503)
            return
        body = json.dumps({"model": payload["model"], "choices": [
            {"message": {"content": "B."}, "finish_reason": "stop"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        pass


def main():
    schedule = Schedule(load().items[:3], [])
    server = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    Thread(target=server.serve_forever, daemon=True).start()
    api = LMStudio(f"http://127.0.0.1:{server.server_port}/v1", 5)
    try:
        with tempfile.TemporaryDirectory() as directory, sqlite3.connect(":memory:") as db:
            output = Path(directory)
            db.execute("CREATE TABLE attempts(seq INTEGER PRIMARY KEY, request_id TEXT, completed INTEGER, record TEXT, phase TEXT)")
            cfg = {"passes_per_invocation": 1}
            try:
                complete_scope(db, api, "stub", schedule, "main", "evaluation", 1, cfg, output)
            except RuntimeError as exc:
                assert "1 unresolved" in str(exc)
            else:
                raise AssertionError("Expected one unresolved request")
            assert Stub.calls == 12
            complete_scope(db, api, "stub", schedule, "main", "evaluation", 1, cfg, output)
            complete_scope(db, api, "stub", schedule, "main", "evaluation", 1, cfg, output)
            assert Stub.calls == 13
            assert Counter(value for value, in db.execute("SELECT completed FROM attempts")) == {1: 12, 0: 1}
            export(db, output)
            with gzip.open(output / "attempts.jsonl.gz", "rt", encoding="utf-8") as file:
                assert len([json.loads(line) for line in file]) == 13
            print("PASS: HTTP transport, retry/resume, retained invalid answers, and compressed export")
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
