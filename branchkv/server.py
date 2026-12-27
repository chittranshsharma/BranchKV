"""Local control plane. A single thread owns model weights and all mutable inference state."""

import asyncio
import hashlib
import time
import traceback
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .engine import Engine, AdmissionError
from .model import Model
from .protocol import Replica, export_trace
from .scenarios import PRESETS, fanout, initial, instruction, preset, root_ids, unique

Name = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_-]{1,48}$")]


class Command(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    run: Name
    command: Name
    action: Literal[
        "prefill",
        "fork",
        "fork8",
        "append",
        "generate",
        "pause",
        "resume",
        "checkpoint",
        "restore",
        "release",
        "cancel",
        "reset",
        "quota",
        "preset",
        "stress",
        "generate8",
    ]
    id: Name | None = None
    target: Name | None = None
    task: Annotated[str, Field(max_length=240)] | None = None
    preset: str | None = None
    n: Annotated[int, Field(ge=1, le=16384)] | None = None

    @model_validator(mode="after")
    def check(self):
        if self.action not in {"prefill", "reset", "quota", "preset", "stress", "generate8"} and not self.id:
            raise ValueError("Select a branch")
        if self.action == "preset" and self.preset not in PRESETS:
            raise ValueError("Choose a named preset")
        if self.action == "restore" and not self.target:
            raise ValueError("Select a checkpoint")
        if self.action == "quota" and not self.n:
            raise ValueError("Quota is required")
        if self.action in ("generate", "generate8") and (self.n or 1) > 512:
            raise ValueError("Request at most 512 tokens per branch")
        if self.action == "prefill" and (self.n or 1) > 8192:
            raise ValueError("Root limit is 8192 tokens")
        return self


@dataclass
class Job:
    command: Command
    remaining: int
    arrival: float
    first: bool = True


class Feed:
    """Bounded immutable deltas. Slow readers restart from a retained checkpoint."""

    def __init__(self):
        self.lock = Lock()
        self.replica = Replica()
        self.history = deque(maxlen=1024)
        self.checkpoints = deque(maxlen=9)
        self.streams = {}
        self.clients = 0

    def publish(self, event):
        with self.lock:
            if event["type"] == "snapshot":
                self.history.clear()
                self.checkpoints.clear()
                self.streams.clear()
            self.replica.apply(event)
            self.history.append(event)
            for name in event["removed"]:
                self.streams.pop(name, None)
            if event["seq"] % 128 == 0:
                self.checkpoints.append(self._snapshot())

    def _snapshot(self):
        e = self.history[-1]
        return {k: e[k] for k in ("v", "run", "seq", "ms", "policy", "metrics")} | dict(
            type="snapshot",
            op="",
            reason="Current page tables",
            config=self.replica.config,
            pages=list(self.replica.pages.values()),
            branches=list(self.replica.branches.values()),
            removed=[],
        )

    def snapshot(self):
        with self.lock:
            return self._snapshot()

    def since(self, run=None, seq=-1):
        with self.lock:
            first = self.history[0]
            if run != first["run"] or seq < first["seq"] - 1:
                if first["type"] == "snapshot":
                    events = list(self.history)
                else:
                    anchor = next(e for e in self.checkpoints if e["seq"] >= first["seq"] - 1)
                    events = [anchor] + [e for e in self.history if e["seq"] > anchor["seq"]]
            elif seq == self.replica.seq:
                events = []
            else:
                events = [e for e in self.history if e["seq"] > seq]
            return events, dict(self.streams)


class Runner:
    def __init__(self, backend, direct, capacity, host_capacity, policy, empty):
        self.options = (backend, direct, capacity, host_capacity, policy, empty)
        self.ready = Event()
        self.stop = Event()
        self.error = None
        self.feed = Feed()
        self.requests = Queue(maxsize=64)
        self.known = OrderedDict()
        self.jobs = {}
        self.group_errors = {}
        self.outputs = {}
        self.thread = Thread(target=self.run, name="BranchKV", daemon=True)

    def start_run(self):
        e = self.engine
        self.jobs.clear()
        self.outputs.clear()
        e.reset()
        e.on_event = self.feed.publish
        self.feed.publish(e.events[0])

    def submit(self, cmd):
        key = (cmd.run, cmd.command)
        digest = hashlib.sha256(cmd.model_dump_json().encode()).digest()
        with self.feed.lock:
            if key in self.known:
                previous, result = self.known[key]
                if previous != digest:
                    raise HTTPException(409, "Command ID was already used")
                return result
            if cmd.run != self.feed.replica.run:
                raise HTTPException(409, "Run has changed. Reconnect before retrying.")
            try:
                self.requests.put_nowait((cmd, time.monotonic()))
            except Full:
                raise HTTPException(429, "Command queue full")
            result = {"status": "accepted"}
            self.known[key] = (digest, result)
            if len(self.known) > 4096:
                done = next(k for k, (_, r) in self.known.items() if r["status"] != "accepted")
                del self.known[done]
            return result

    def finish(self, cmd, error=None):
        status = "failed" if error else "completed"
        detail = error or f"{cmd.action} complete"
        e = self.engine
        e.op = cmd.command
        e.emit("error" if error else "command", detail, status=status)
        with self.feed.lock:
            key = (cmd.run, cmd.command)
            self.known[key] = (self.known[key][0], dict(status=status, detail=detail))

    def retire(self, name, error=None):
        job = self.jobs.pop(name, None)
        if not job:
            return
        if error:
            self.group_errors[job.command.command] = error
        if not any(j.command is job.command for j in self.jobs.values()):
            self.finish(job.command, self.group_errors.pop(job.command.command, None))

    def command(self, c, arrival):
        e = self.engine
        action, name = c.action, c.id
        if c.run != e.run:
            self.finish(c, "Run has changed")
            return
        e.op = c.command
        if action in ("reset", "preset", "stress"):
            for key in list(self.jobs):
                self.retire(key, "Session replaced")
            e.policy = self.options[4]
            e.quota = e.capacity
            self.start_run()
            e.op = c.command
            if action == "preset":
                preset(e, c.preset)
            elif action == "stress":
                initial(e, 8192, 8)
        elif action == "prefill":
            e.prefill(c.target or unique(e, "root"), root_ids(e.model, c.n or 2048))
        elif action == "fork":
            target = c.target or unique(e, "branch")
            if c.task:
                suffix = instruction(e.model, e._get(name).ids, c.task)
                e.fork_tasks(name, [(target, "Fork", suffix)])
            else:
                e.fork(name, target)
        elif action == "fork8":
            e._get(name)
            fanout(e, name, 8)
        elif action == "append":
            if name in self.jobs:
                raise ValueError("Finish or cancel generation before appending")
            e.append(name, instruction(e.model, e._get(name).ids, c.task or "Describe one invariant."))
        elif action in ("generate", "generate8"):
            targets = (
                [name]
                if action == "generate"
                else [b.id for b in e.branches.values() if b.parent and b.phase != "checkpoint"][:8]
            )
            if not targets:
                raise ValueError("Fork coding tasks first")
            budget = c.n or 128
            for target in targets:
                b = e._get(target)
                if target in self.jobs or b.phase in ("paused", "checkpoint") or not b.ids:
                    raise ValueError("Choose a nonempty, ready branch")
                if len(b.ids) + budget > e.model.max_length:
                    raise ValueError("Generation would exceed the model context limit")
            for target in targets:
                self.jobs[target] = Job(c, budget, arrival)
                e.phase(target, "running")
            return
        elif action == "pause":
            e.pause(name)
        elif action == "resume":
            e.phase(name, "running" if name in self.jobs else "ready")
        elif action == "checkpoint":
            key = c.target or unique(e, "saved")
            e.checkpoint(name, key)
            self.outputs[key] = self.outputs.get(name, []).copy()
            if self.outputs[key]:
                self.send_text(key)
        elif action == "restore":
            if name in self.jobs:
                raise ValueError("Finish generation before restoring a checkpoint")
            e.restore(name, c.target)
            self.outputs[name] = self.outputs.get(c.target, []).copy()
            self.send_text(name)
        elif action in ("cancel", "release"):
            self.retire(name, "Generation stopped")
            e.op = c.command
            (e.cancel if action == "cancel" else e.release)(name)
            self.outputs.pop(name, None)
        elif action == "quota":
            e.set_quota(c.n)
        self.finish(c)

    def send_text(self, name):
        ids = self.outputs[name]
        content = (
            self.engine.model.decode(ids) if self.engine.cuda else "Token IDs · " + " ".join(map(str, ids))
        )
        with self.feed.lock:
            self.feed.streams[name] = content[-65536:]

    def step(self, name):
        e = self.engine
        job = self.jobs.pop(name)
        self.jobs[name] = job
        e.op = job.command.command
        e.set_queue([k for k in self.jobs if k != name and e.branches[k].phase != "paused"])
        token = e.generate(name, 1, arrival=job.arrival, ongoing=not job.first)[0]
        self.outputs.setdefault(name, []).append(token)
        self.send_text(name)
        job.first = False
        job.remaining -= 1
        if not job.remaining or token in e.model.eos:
            e.phase(name, "done")
            self.retire(name)

    @staticmethod
    def explain(exc):
        if isinstance(exc, (AdmissionError, ValueError)):
            return str(exc)[:240]
        return f"{type(exc).__name__} during inference. Check the local worker log."

    def run(self):
        backend, direct, capacity, host_capacity, policy, empty = self.options
        try:
            self.engine = Engine(Model(backend, direct=direct), capacity, host_capacity, policy=policy)
            self.start_run()
            if not empty:
                initial(self.engine)
        except Exception as exc:
            self.error = exc
            self.ready.set()
            return
        self.ready.set()
        while not self.stop.is_set():
            name = next((k for k in self.jobs if self.engine.branches[k].phase != "paused"), None)
            try:
                cmd, arrival = self.requests.get(timeout=0 if name else 0.1)
            except Empty:
                if name:
                    try:
                        self.step(name)
                    except Exception as exc:
                        traceback.print_exc()
                        self.engine.phase(name, "ready")
                        self.retire(name, self.explain(exc))
                continue
            try:
                self.command(cmd, arrival)
            except Exception as exc:
                if not isinstance(exc, (ValueError, AdmissionError)):
                    traceback.print_exc()
                self.finish(cmd, self.explain(exc))
        self.engine.emit("run_end", "Worker stopped")


def create_app(
    backend="fixture",
    direct=False,
    capacity=1024,
    host_capacity=128,
    policy="lru",
    empty=False,
    port=8765,
    *,
    runner=None,
):
    worker = runner or Runner(backend, direct, capacity, host_capacity, policy, empty)
    feed = worker.feed
    origins = {f"http://{host}:{p}" for host in ["127.0.0.1", "localhost"] for p in (port, 5173)}

    @asynccontextmanager
    async def lifespan(app):
        worker.thread.start()
        await asyncio.to_thread(worker.ready.wait)
        if worker.error:
            raise worker.error
        try:
            yield
        finally:
            worker.stop.set()
            await asyncio.to_thread(worker.thread.join)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.middleware("http")
    async def restrict(request: Request, call_next):
        if "origin" in request.headers and request.headers["origin"] not in origins:
            return JSONResponse({"detail": "Origin refused"}, status_code=403)
        result = await call_next(request)
        result.headers["X-Content-Type-Options"] = "nosniff"
        result.headers["X-Frame-Options"] = "DENY"
        if request.url.path.startswith("/api/"):
            result.headers["Cache-Control"] = "no-store"
        return result

    @app.get("/api/health")
    @app.get("/api/ready")
    def ready():
        if not worker.thread.is_alive():
            raise HTTPException(503, "Worker offline")
        return {"ready": True, "backend": backend, "clients": feed.clients}

    @app.get("/api/snapshot")
    def snapshot():
        return feed.snapshot()

    @app.get("/api/trace")
    def trace():
        return Response(
            export_trace(feed.since()[0]),
            media_type="application/x-ndjson",
            headers={"Content-Disposition": 'attachment; filename="branchkv.jsonl"'},
        )

    @app.post("/api/command")
    async def command(request: Request):
        if request.headers.get("content-type", "").split(";")[0].lower() != "application/json":
            raise HTTPException(415, "Body must be JSON")
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > 4096:
                raise HTTPException(413, "Maximum command size is 4096 bytes")
            body.extend(chunk)
        try:
            cmd = Command.model_validate_json(body)
        except ValidationError as exc:
            raise HTTPException(422, exc.errors(include_input=False)[0]["msg"])
        return worker.submit(cmd)

    @app.websocket("/api/events")
    async def events(ws: WebSocket):
        if ws.headers.get("origin") not in origins:
            await ws.close(code=1008)
            return
        await ws.accept()
        run, seq, sent = None, -1, {}
        feed.clients += 1
        try:
            while True:
                batch, streams = feed.since(run, seq)
                if batch:
                    if batch[0]["type"] == "snapshot":
                        sent = {}
                    for i in range(0, len(batch), 48):
                        await asyncio.wait_for(ws.send_json({"events": batch[i : i + 48]}), timeout=4)
                    run, seq = batch[-1]["run"], batch[-1]["seq"]
                for name, output in streams.items():
                    if output != sent.get(name):
                        await asyncio.wait_for(
                            ws.send_json({"text": {"id": name, "output": output}}), timeout=4
                        )
                sent = streams
                try:
                    message = await asyncio.wait_for(ws.receive(), timeout=0.032)
                    if message["type"] == "websocket.disconnect":
                        break
                except TimeoutError:
                    pass
        except (WebSocketDisconnect, TimeoutError, OSError):
            pass
        finally:
            feed.clients -= 1

    dist = Path(__file__).resolve().parents[1] / "web" / "dist"
    if dist.is_dir():
        app.mount("/", StaticFiles(directory=dist, html=True), name="viewer")
    return app
