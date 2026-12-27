"""Single-writer page tables. Physical storage is bounded independently of the test quota."""

from __future__ import annotations

import re
import time
import uuid
from collections import deque
from dataclasses import dataclass, field

import torch

SIZE = 16
POLICIES = ("lru", "queue", "hint")


class AdmissionError(RuntimeError):
    """Insufficient capacity without discarding live KV."""


@dataclass(eq=False)
class Page:
    tier: str
    slot: int
    gen: int
    start: int
    valid: int = 0
    owners: set[str] = field(default_factory=set)
    used: int = 0
    pins: int = 0
    state: str = "resident"
    last: str = "allocate"
    reason: str = ""

    @property
    def key(self):
        return f"{self.tier}{self.slot}"

    def record(self):
        return dict(
            key=self.key,
            gen=self.gen,
            start=self.start,
            valid=self.valid,
            owners=sorted(self.owners),
            state=self.state,
            last=self.last,
            reason=self.reason,
        )


@dataclass
class Branch:
    id: str
    parent: str | None
    task: str
    color: int
    rng: torch.Generator
    model_id: str
    phase: str = "ready"
    ids: list[int] = field(default_factory=list)
    pages: list[Page] = field(default_factory=list)
    logits: torch.Tensor | None = None
    generated: int = 0

    def record(self):
        return dict(
            id=self.id,
            parent=self.parent,
            task=self.task,
            phase=self.phase,
            color=self.color,
            length=len(self.ids),
            generated=self.generated,
            pages=[p.key for p in self.pages],
        )


class Engine:
    def __init__(self, model, capacity=1024, host_capacity=128, quota=None, policy="lru", telemetry=True):
        quota = capacity if quota is None else quota
        if not (1 <= quota <= capacity <= 16384 and 0 <= host_capacity <= 16384 and policy in POLICIES):
            raise ValueError("Invalid capacity, quota or policy")
        self.model, self.policy, self.telemetry = model, policy, telemetry
        self.capacity, self.host_capacity, self.quota = capacity, host_capacity, quota
        self.cuda = model.device.type == "cuda"
        self.page_bytes = model.bytes_per_token * SIZE
        if self.page_bytes * host_capacity > 2 << 30:
            raise AdmissionError("Host cache exceeds 2 GiB")
        self._headroom(capacity * self.page_bytes)
        shape = (model.layers, 2, SIZE, model.kv_heads, model.head_dim)
        self.slab = torch.empty((capacity, *shape), device=model.device, dtype=model.dtype)
        self.host = torch.empty(
            (host_capacity, *shape),
            dtype=model.dtype,
            pin_memory=self.cuda and self.page_bytes * host_capacity <= 512 << 20,
        )
        self.on_event = None
        self.reset()

    def _headroom(self, extra=0):
        if self.cuda:
            margin = max(self.model.memory.get("transient_peak_bytes", 0), 512 << 20)
            if torch.cuda.mem_get_info()[0] < (2 << 30) + margin + extra:
                raise AdmissionError("Insufficient free VRAM for operation, workspace and 2 GiB reserve")

    def reset(self):
        if self.cuda:
            torch.cuda.synchronize()
        self.run = uuid.uuid4().hex
        self.model_id = f"{self.model.name}@{self.model.revision}/{self.model.dtype}/{self.run}"
        self.t0 = time.monotonic()
        self.op = ""
        self.branches: dict[str, Branch] = {}
        self.slots: dict[str, Page] = {}
        self.generations = {t: [0] * n for t, n in (("g", self.capacity), ("h", self.host_capacity))}
        self.clock = self.colors = self.cancellations = self.reused = 0
        self.spill_bytes = self.restore_bytes = 0
        self.wait_ms = 0.0
        self.ttft_ms = None
        self.queue = []
        self.hints = {}
        self.events = deque(maxlen=4096)
        self.seq = 0
        if self.telemetry:
            self.events.append(self.snapshot())

    def metrics(self):
        token = self.model.bytes_per_token
        gpu = sum(p.tier == "g" for p in self.slots.values())
        free, total = torch.cuda.mem_get_info() if self.cuda else (None, None)
        return dict(
            unique_bytes=sum(p.valid for p in self.slots.values()) * token,
            independent_bytes=sum(len(b.ids) for b in self.branches.values() if b.phase != "checkpoint")
            * token,
            occupied=len(self.slots),
            device_pages=gpu,
            host_pages=len(self.slots) - gpu,
            occupied_bytes=len(self.slots) * self.page_bytes,
            pool_bytes=self.capacity * self.page_bytes,
            transfer_bytes=self.spill_bytes + self.restore_bytes,
            spill_bytes=self.spill_bytes,
            restore_bytes=self.restore_bytes,
            wait_ms=self.wait_ms,
            ttft_ms=self.ttft_ms,
            quota=self.quota,
            free_bytes=free,
            total_bytes=total,
            allocated_bytes=torch.cuda.memory_allocated() if self.cuda else None,
            reserved_bytes=torch.cuda.memory_reserved() if self.cuda else None,
            cancellations=self.cancellations,
            reused_tokens=self.reused,
        )

    def _event(self, kind, reason, pages=(), branches=(), removed=(), **extra):
        return dict(
            v=1,
            run=self.run,
            seq=self.seq,
            ms=(time.monotonic() - self.t0) * 1000,
            type=kind,
            op=self.op,
            policy=self.policy,
            reason=reason,
            pages=list(pages),
            branches=[self.branches[i].record() for i in sorted(set(branches))],
            removed=list(removed),
            metrics=self.metrics(),
            **extra,
        )

    def snapshot(self):
        config = dict(
            backend="cuda" if self.cuda else "fixture",
            model=self.model.name,
            capacity=self.capacity,
            host_capacity=self.host_capacity,
            page_size=SIZE,
            bytes_per_token=self.model.bytes_per_token,
            direct=self.model.direct,
            dtype=str(self.model.dtype),
            revision=self.model.revision,
        )
        return self._event(
            "snapshot",
            "Current page tables",
            [self.slots[k].record() for k in sorted(self.slots)],
            self.branches,
            config=config,
        )

    def emit(self, kind, reason, *args, **kwargs):
        if not self.telemetry:
            return
        self.seq += 1
        event = self._event(kind, reason, *args, **kwargs)
        self.events.append(event)
        if self.on_event:
            self.on_event(event)

    def current(self, key, generation):
        return key in self.slots and self.slots[key].gen == generation

    def _claim(self, tier, slot, start):
        self.generations[tier][slot] += 1
        return Page(tier, slot, self.generations[tier][slot], start)

    def _vacant(self, tier):
        return [i for i in range(len(self.generations[tier])) if f"{tier}{i}" not in self.slots]

    def _free_record(self, p, why):
        return dict(
            key=p.key, gen=p.gen, start=0, valid=0, owners=[], state="free", last="release", reason=why
        )

    def _move(self, p, slot, reason):
        if p.pins or p.state != "resident":
            raise AdmissionError("Slot is still in use")
        out = p.tier == "g"
        src = p.key
        dest = self._claim("h" if out else "g", slot, p.start)
        p.state = "out" if out else "in"
        p.pins += 1
        dest.state = p.state
        dest.last = "transfer_start"
        dest.reason = reason
        fields = dict(src=src, dst=dest.key, bytes=self.page_bytes)
        self.emit("transfer_start", reason, [p.record(), dest.record()], **fields)
        start = time.perf_counter()
        try:
            source, target = (self.slab, self.host) if out else (self.host, self.slab)
            target[slot].copy_(source[p.slot], non_blocking=False)
        except Exception:
            p.state = "resident"
            self.emit(
                "error", "Transfer aborted", [p.record(), self._free_record(dest, "Copy failed")], **fields
            )
            raise
        finally:
            p.pins -= 1
        self.wait_ms += (time.perf_counter() - start) * 1000
        if out:
            self.spill_bytes += self.page_bytes
        else:
            self.restore_bytes += self.page_bytes
        freed = self._free_record(p, "Transfer completed")
        del self.slots[src]
        p.tier, p.slot, p.gen, p.state = dest.tier, slot, dest.gen, "resident"
        self.slots[p.key] = p
        p.last, p.reason = "transfer_end", reason
        self.emit("transfer_end", reason, [freed, p.record()], p.owners, **fields)

    def set_queue(self, ids):
        self.queue = list(ids)

    def hint(self, id, delay, children=1, age=0):
        self._get(id)
        if min(delay, children, age) < 0:
            raise ValueError("Hints must be nonnegative")
        self.hints[id] = (delay, children, self.clock - age)

    def _victims(self, count, protected):
        candidates = [p for p in self.slots.values() if p.tier == "g" and not p.pins and p not in protected]
        ranks = {name: len(self.queue) - i for i, name in enumerate(self.queue)}

        def bonus(owner):
            if owner not in self.hints:
                return 0
            delay, children, then = self.hints[owner]
            age = self.clock - then
            return (1 + children) / (1 + delay + age) if age <= 16 else 0

        def score(p, policy):
            return (
                max(map(bonus, p.owners)) if policy == "hint" else 0,
                max(ranks.get(i, 0) for i in p.owners) if policy != "lru" else 0,
                p.used,
                p.valid < SIZE,
                p.slot,
            )

        if count > len(candidates):
            raise AdmissionError("Active working set is pinned or exceeds the page quota")
        if count == 0:
            return []
        orders = {pol: sorted(candidates, key=lambda p: score(p, pol))[:count] for pol in POLICIES}
        result = []
        for i, p in enumerate(orders[self.policy]):
            choices = ", ".join(f"{k} {v[i].key}" for k, v in orders.items())
            reason = f"Quota pressure · {self.policy} chose {p.key} · last use {p.used} · {choices}"
            result.append((p, reason))
        return result

    def _reserve(self, protected, count, journal):
        restored = [p for p in protected if p.tier == "h"]
        if count + len(protected) > self.quota:
            raise AdmissionError("Active working set including any copy source exceeds quota")
        used = sum(p.tier == "g" for p in self.slots.values())
        spills = max(0, used + len(restored) + count - self.quota)
        if not spills and not restored:
            return
        available = self.host_capacity - len(self.slots) + used
        if spills > available + len(restored) or (spills and not available and used >= self.quota):
            raise AdmissionError("Host cache full. Release a branch or increase the device quota.")
        victims = deque(self._victims(spills, set(protected)))
        pending = deque(restored)
        free_gpu, free_host = deque(self._vacant("g")), deque(self._vacant("h"))
        while pending or victims:
            if pending and used < self.quota:
                p, slot, reason = pending.popleft(), free_gpu.popleft(), "Required by active attention"
                free_host.append(p.slot)
                used += 1
            else:
                p, reason = victims.popleft()
                slot = free_host.popleft()
                free_gpu.append(p.slot)
                used -= 1
            old = p.slot
            self._move(p, slot, reason)
            journal.append((p, old))

    def set_quota(self, n):
        if not 1 <= n <= self.capacity:
            raise ValueError(f"Quota must be between 1 and {self.capacity}")
        old = self.quota
        self.quota = n
        journal = []
        try:
            self._reserve([], 0, journal)
        except Exception:
            self.quota = old
            for p, slot in reversed(journal):
                self._move(p, slot, "Quota rollback")
            raise
        self.emit("metrics", f"Quota set to {n} slots")

    def _get(self, id):
        if id not in self.branches:
            raise ValueError("Unknown branch")
        return self.branches[id]

    def name_available(self, id):
        return id not in self.branches and all(b.parent != id for b in self.branches.values())

    def _new(self, id, parent, task):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", id) or id in self.branches:
            raise ValueError("Invalid or duplicate branch ID")
        if not self.name_available(id):
            raise AdmissionError("A surviving child still references this parent name")
        if len(self.branches) >= 64:
            raise AdmissionError("Limit of 64 branches and checkpoints")
        rng = torch.Generator(device="cpu").manual_seed(42 + self.colors)
        return Branch(id, parent, task, self.colors % 8, rng, self.model_id)

    def prefill(self, id, ids, task="Repository"):
        b = self._new(id, None, task)
        self._write(b, list(ids))
        self.colors += 1
        return b.logits

    def append(self, id, ids):
        b = self._get(id)
        if b.phase == "checkpoint":
            raise ValueError("Fork a checkpoint before writing")
        self._write(b, list(ids))
        return b.logits

    @torch.inference_mode()
    def _write(self, b, ids, generated=False):
        start = len(b.ids)
        end = start + len(ids)
        if end > self.model.max_length:
            raise ValueError(f"Request exceeds {self.model.max_length} positions")
        if any(type(i) is not int or not 0 <= i < self.model.vocab_size for i in ids):
            raise ValueError("Token outside vocabulary")
        if not ids:
            self.branches[b.id] = b
            self.emit("append", "Empty input", branches=[b.id], id=b.id)
            return
        self._headroom()
        existing = b.pages
        tail = existing[-1] if start % SIZE else None
        cow = tail is not None and len(tail.owners) > 1
        kept = existing[:-1] if cow else existing
        need = (end + SIZE - 1) // SIZE - len(kept)
        journal = []
        try:
            self._reserve(existing, need, journal)
            for p in existing:
                p.pins += 1
            try:
                slots = self._vacant("g")[:need] if need else []
                fresh = [self._claim("g", i, (len(kept) + j) * SIZE) for j, i in enumerate(slots)]
                pages = kept + fresh
                if cow:
                    self.slab[fresh[0].slot, :, :, : tail.valid].copy_(
                        self.slab[tail.slot, :, :, : tail.valid]
                    )
                logits = self.model.forward(ids, start, self.slab, [p.slot for p in pages])
                if self.cuda:
                    torch.cuda.current_stream().synchronize()
            finally:
                for p in existing:
                    p.pins -= 1
        except Exception:
            if self.cuda:
                torch.cuda.current_stream().synchronize()
            for p, slot in reversed(journal):
                self._move(p, slot, "Reservation rollback")
            raise

        self.clock += 1
        b.ids.extend(ids)
        b.pages, b.logits = pages, logits
        b.generated += int(generated)
        self.branches[b.id] = b
        changed = []
        if cow:
            tail.owners.remove(b.id)
            tail.last = "copy"
            tail.reason = "Shared tail retained"
            changed.append(tail)
        for p in fresh:
            self.slots[p.key] = p
            p.owners.add(b.id)
        for p in pages:
            p.used = self.clock
        for p in pages[start // SIZE :]:
            p.valid = min(SIZE, end - p.start)
            p.last = "append"
            p.reason = "Private continuation" if start else "Prefill"
            changed.append(p)
        if cow:
            fresh[0].last = "copy"
            fresh[0].reason = f"Copied {tail.valid} valid tokens from {tail.key} before append"
        if self.telemetry:
            records = [p.record() for p in changed]
            if fresh:
                self.emit("allocate", f"Committed {need} new slots", records, [b.id], id=b.id)
            if cow:
                self.emit(
                    "copy",
                    fresh[0].reason,
                    records,
                    [b.id],
                    id=b.id,
                    src=tail.key,
                    dst=fresh[0].key,
                    bytes=tail.valid * self.model.bytes_per_token,
                )
            self.emit(
                "append",
                f"Cached positions [{start}, {end})",
                records,
                [b.id],
                id=b.id,
                bytes=len(ids) * self.model.bytes_per_token,
            )

    def fork(self, parent, child, task="Fork", *, checkpoint=False):
        source = self._get(parent)
        b = self._new(child, parent, task)
        b.ids, b.pages, b.logits = source.ids.copy(), source.pages.copy(), source.logits
        if checkpoint:
            b.phase = "checkpoint"
            b.rng.set_state(source.rng.get_state())
            b.generated = source.generated
        else:
            self.reused += len(b.ids)
        self.colors += 1
        self.branches[child] = b
        for p in b.pages:
            p.owners.add(child)
            p.last, p.reason = "share", "Exact prefix shared by reference"
        if self.telemetry:
            self.emit("share", "No KV copied", [p.record() for p in b.pages], [child], id=child)
            self.emit("checkpoint" if checkpoint else "fork", f"From {parent}", branches=[child], id=child)
        return b.logits

    def fork_tasks(self, parent, tasks):
        """Admit the entire fanout before publishing a child or its private suffix."""
        root = self._get(parent)
        names = [name for name, _, _ in tasks]
        if len(self.branches) + len(names) > 64:
            raise AdmissionError("Limit of 64 branches and checkpoints")
        if len(set(names)) != len(names) or not all(self.name_available(k) for k in names):
            raise ValueError("Duplicate or reserved branch name")
        length = len(root.ids)
        if any(length + len(ids) > self.model.max_length for _, _, ids in tasks):
            raise ValueError("Task would exceed the context limit")
        need = sum((length % SIZE + len(ids) + SIZE - 1) // SIZE for _, _, ids in tasks if ids)
        counters = self.colors, self.clock, self.reused
        journal = []
        try:
            self._reserve(root.pages, need, journal)
            state = [(p, p.used, p.last, p.reason) for p in root.pages]
            history, publish, seq = self.events, self.on_event, self.seq
            pending = []
            self.events, self.on_event = pending, None
            try:
                for name, task, ids in tasks:
                    self.fork(parent, name, task)
                    self.append(name, ids)
            except Exception:
                for name in names:
                    if name in self.branches:
                        self.release(name)
                for p, used, last, reason in state:
                    p.used, p.last, p.reason = used, last, reason
                self.colors, self.clock, self.reused = counters
                self.seq = seq
                raise
            finally:
                self.events, self.on_event = history, publish
        except Exception:
            for page, slot in reversed(journal):
                self._move(page, slot, "Fanout rollback")
            raise
        for event in pending:
            history.append(event)
            if publish:
                publish(event)
        return names

    def checkpoint(self, parent, child):
        self.fork(parent, child, "Checkpoint", checkpoint=True)

    def _drop(self, p, id, why):
        p.owners.remove(id)
        if p.owners:
            p.last, p.reason = "release", why
            return p.record()
        del self.slots[p.key]
        return self._free_record(p, why)

    def restore(self, id, checkpoint):
        b = self._get(id)
        saved = self._get(checkpoint)
        if b.phase == "checkpoint" or saved.phase != "checkpoint":
            raise ValueError("Restore needs a mutable branch and a checkpoint")
        if any(p.pins for p in b.pages):
            raise AdmissionError("Branch in use")
        changes = [self._drop(p, id, "Restore") for p in set(b.pages) - set(saved.pages)]
        b.ids, b.pages, b.logits = saved.ids.copy(), saved.pages.copy(), saved.logits
        b.rng.set_state(saved.rng.get_state())
        b.phase, b.generated = "ready", saved.generated
        for p in b.pages:
            p.owners.add(id)
            changes.append(p.record())
        self.emit("restore", f"Restored {checkpoint}", changes, [id], id=id)

    def release(self, id):
        b = self._get(id)
        if any(p.pins for p in b.pages):
            raise AdmissionError("Branch in use")
        del self.branches[id]
        self.hints.pop(id, None)
        records = [self._drop(p, id, f"Released {id}") for p in b.pages]
        self.emit("release", "Released branch references", records, removed=[id], id=id)

    def cancel(self, id):
        if id in self.branches:
            self.release(id)
            self.cancellations += 1
            self.emit("cancel", "Cancelled and released", id=id)

    def phase(self, id, phase):
        b = self._get(id)
        if b.phase == "checkpoint":
            raise ValueError("Checkpoint is read-only")
        b.phase = phase
        self.emit("phase", phase, branches=[id], id=id)

    def pause(self, id):
        self.phase(id, "paused")

    def resume(self, id):
        self.phase(id, "ready")

    def generate(self, id, n, temperature=0.0, *, arrival=None, ongoing=False):
        b = self._get(id)
        if b.phase in {"paused", "checkpoint"} or b.logits is None:
            raise ValueError("Generation needs an active nonempty branch")
        if not 1 <= n <= 512 or n + len(b.ids) > self.model.max_length or not 0 <= temperature <= 2:
            raise ValueError("Invalid generation budget or temperature")
        arrival = time.monotonic() if arrival is None else arrival
        tokens = []
        for _ in range(n):
            if temperature:
                rng_before = b.rng.get_state()
                probs = (b.logits.float().cpu() / temperature).softmax(-1)
                token = torch.multinomial(probs, 1, generator=b.rng).item()
            else:
                token = b.logits.argmax().item()
            try:
                self._write(b, [token], generated=True)
            except Exception:
                if temperature:
                    b.rng.set_state(rng_before)
                raise
            tokens.append(token)
            if len(tokens) == 1 and not ongoing:
                self.ttft_ms = (time.monotonic() - arrival) * 1000
                self.emit("metrics", "First token ready", id=id)
            if token in self.model.eos:
                break
        return tokens

    def check(self):
        owners = {}
        for name, b in self.branches.items():
            assert b.model_id == self.model_id and len(b.pages) == (len(b.ids) + 15) // 16
            for i, p in enumerate(b.pages):
                assert self.slots[p.key] is p and p.start == SIZE * i
                assert p.valid == min(SIZE, len(b.ids) - p.start)
                assert p.gen == self.generations[p.tier][p.slot] and p.pins == 0
                assert 0 <= p.slot < len(self.generations[p.tier]) and p.state == "resident"
                owners.setdefault(p.key, set()).add(name)
        assert owners == {k: p.owners for k, p in self.slots.items()}
        assert sum(p.tier == "g" for p in self.slots.values()) <= self.quota
        return True
