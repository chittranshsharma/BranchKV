"""Exercise a disposable, fresh CUDA server. Save structural evidence without model text."""

import argparse
import collections
import json
import time
import uuid
from pathlib import Path

import httpx
from websockets.sync.client import connect
from branchkv.protocol import Replica, replay


def verify(port):
    url = f"http://127.0.0.1:{port}"
    with (
        httpx.Client(base_url=url, trust_env=False, timeout=10) as client,
        connect(
            f"ws://127.0.0.1:{port}/api/events",
            origin=url,
            max_size=16 << 20,
        ) as socket,
    ):

        def snapshot():
            return client.get("/api/snapshot").raise_for_status().json()

        init = snapshot()
        assert init["config"]["backend"] == "cuda"
        assert init["config"]["direct"]
        assert {b["id"] for b in init["branches"]} == {"root", "explain", "tests", "review", "optimize"}
        assert all(not b["generated"] for b in init["branches"])
        replica = Replica()
        outputs = {}
        received = collections.Counter()

        def issue(action, **args):
            op = uuid.uuid4().hex
            payload = dict(run=snapshot()["run"], command=op, action=action, **args)
            client.post("/api/command", json=payload).raise_for_status()
            deadline = time.monotonic() + 120
            done = False
            while time.monotonic() < deadline:
                message = json.loads(socket.recv(timeout=60))
                if "text" in message:
                    name = message["text"]["id"]
                    outputs[name] = message["text"]["output"]
                    received[name] += 1
                for event in message.get("events", []):
                    replica.apply(event)
                    if event["op"] == op and "status" in event:
                        assert event["status"] == "completed", event["reason"]
                        done = True
                if done and (action != "generate8" or len(outputs) == 8):
                    break
            assert done, "command timeout"
            state = snapshot()
            assert replica.tables() == Replica(state).tables()
            return state

        pressure = issue("preset", preset="Memory pressure")
        assert pressure["metrics"]["restore_bytes"] > 0
        split = issue("preset", preset="Copy on write")
        tails = {b["id"]: b["pages"][-1] for b in split["branches"]}
        assert tails["root"] == tails["saved"] and len(set(tails.values())) == 3
        before = issue("stress")
        assert len(before["branches"]) == 9
        assert sum(len(p["owners"]) == 9 for p in before["pages"]) == 512
        after = issue("generate8", n=32)
        assert len(outputs) == 8 and all(outputs.values())
        assert len(set(outputs.values())) == 8
        assert sum(b["generated"] for b in after["branches"]) > 0
        assert all(n > 1 for n in received.values())
        assert sum(len(p["owners"]) == 9 for p in after["pages"]) == 512
        raw = client.get("/api/trace").raise_for_status().text
        assert all(text not in raw for text in outputs.values())
        path = Path("artifacts/live-cuda.jsonl")
        path.write_text(raw, encoding="utf8")
        assert replay(path).tables() == replica.tables()
        result = dict(
            config=after["config"],
            pressure_restore_bytes=pressure["metrics"]["restore_bytes"],
            tail_keys=tails,
            shared_root_pages=512,
            independent_nonempty_streams=len(set(outputs.values())),
            stream_updates=dict(received),
            generated={b["id"]: b["generated"] for b in after["branches"]},
            metrics=after["metrics"],
            replay_verified=True,
        )
        Path("artifacts/live-cuda.json").write_text(json.dumps(result, indent=2), encoding="utf8")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--disposable-port", required=True, type=int)
    verify(parser.parse_args().disposable_port)
