"""Downloads must survive dropped connections and give back exactly the original bytes."""
import http.server, sys, threading
from pathlib import Path

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "experiments" / d) for d in ("forgetting_profile", "forgetting_formula")]
fetch = pytest.importorskip("fetch")
DATA = np.random.default_rng(0).bytes(1_000_003)


@pytest.fixture
def server():
    seen = {}

    class H(http.server.BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(DATA)))
            self.end_headers()

        def do_GET(self):
            s, e = map(int, self.headers["Range"].split("=")[1].split("-"))
            seen[s] = seen.get(s, 0) + 1
            body = DATA[s:e + 1]
            self.send_response(206)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body if seen[s] > 2 else body[: len(body) // 2])   # the first two tries are cut off

        def log_message(self, *a):
            pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/f", seen
    srv.shutdown()


def test_dropped_connections_are_retried(server, tmp_path, monkeypatch):
    url, seen = server
    monkeypatch.setattr(fetch, "PIECE", 100_000)
    monkeypatch.setattr(fetch, "WAIT", 0)
    fetch.fetch(url, tmp_path / "f")
    assert (tmp_path / "f").read_bytes() == DATA
    assert set(seen.values()) == {3} and len(seen) == 11
    assert [p.name for p in tmp_path.iterdir()] == ["f"]


def test_finished_pieces_are_kept(server, tmp_path, monkeypatch):
    url, seen = server
    monkeypatch.setattr(fetch, "WAIT", 0)
    p = tmp_path / "00000"
    fetch.fetch_piece(url, p, 0, 9)
    fetch.fetch_piece(url, p, 0, 9)
    assert p.read_bytes() == DATA[:10] and seen[0] == 3
