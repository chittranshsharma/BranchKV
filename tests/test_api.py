import json
import time

from fastapi.testclient import TestClient
from branchkv.server import create_app

ORIGIN = {"origin": "http://127.0.0.1:8765"}


def test_writer_and_redaction():
    with TestClient(create_app(empty=True), base_url=ORIGIN["origin"]) as client:
        assert client.get("/api/ready").status_code == 200
        run = client.get("/api/snapshot").json()["run"]

        def post(cmd, **args):
            return client.post("/api/command", headers=ORIGIN, json=dict(run=run, command=cmd, **args))

        assert (
            client.post("/api/command", headers={"origin": "https://untrusted.example"}, json={}).status_code
            == 403
        )
        assert post("bad", action="prefill", n=9999).status_code == 422
        assert post("bad", action="prefill", target="../system").status_code == 422
        assert post("bad", action="generate", id="root", n=513).status_code == 422
        with client.websocket_connect("ws://127.0.0.1:8765/api/events", headers=ORIGIN) as ws:
            assert ws.receive_json()["events"][0]["type"] == "snapshot"
            assert post("c1", action="prefill", n=31).json()["status"] == "accepted"
            assert post("c1", action="prefill", n=31).status_code == 200
            assert post("c1", action="prefill", n=32).status_code == 409
            assert post("c2", action="fork", id="root", target="other").is_success
            assert post("c3", action="append", id="other", task="private-thing").is_success
            assert post("c4", action="generate", id="other", n=3).is_success
            text = None
            finished = False
            for _ in range(32):
                chunk = ws.receive_json()
                text = chunk.get("text", text)
                finished |= any(
                    x["op"] == "c4" and x.get("status") == "completed" for x in chunk.get("events", [])
                )
                if text and finished:
                    break
            assert text["id"] == "other" and finished
        snap = client.get("/api/snapshot").json()
        assert len(snap["branches"]) == 2
        assert next(b for b in snap["branches"] if b["id"] == "root")["length"] == 31
        trace = client.get("/api/trace").text
        assert "private-thing" not in trace and '"output"' not in trace
        assert any(json.loads(line)["type"] == "copy" for line in trace.splitlines())
        assert post("c5", action="reset").status_code == 200
        for _ in range(100):
            if client.get("/api/snapshot").json()["run"] != run:
                break
            time.sleep(0.02)
        assert post("old", action="prefill").status_code == 409
