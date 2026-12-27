# Local protocol v1

The production server listens on `127.0.0.1:8765`. Use an HTTP origin on localhost or 127.0.0.1 at the configured server port or the development port 5173. A WebSocket requires this Origin. Host checks exclude external hostnames. The Vite proxy forwards `/api` and upgrades WebSockets. Non-browser HTTP clients may omit Origin. This single-user service has no authentication. Keep it on loopback and avoid forwarding its port.

## HTTP and commands

| Method and route | Contract |
|---|---|
| GET /api/health or /api/ready | Worker availability, backend and viewer count. Startup waits for the model. |
| GET /api/snapshot | Current structural snapshot without output text |
| GET /api/trace | Retained snapshot and events, newline-delimited UTF-8 JSON |
| POST /api/command | A JSON object up to 4,096 bytes. HTTP 200 means accepted or a cached result. |
| WS /api/events | Ordered batches and separate text messages |

A command includes the current `run` from the snapshot and a fresh `command` ID. Both are strings of 1–48 ASCII letters, digits, underscores or hyphens, as are branch and checkpoint names. Repeating the same request returns its current status. Reusing an ID for different data or submitting a stale run returns 409. The worker retains up to 4,096 command entries and never evicts an active job. The FIFO holds 64 commands. A full queue returns 429. Malformed commands return 422, excessive size 413 and unexpected media type 415.

```python
import uuid, httpx

with httpx.Client(base_url="http://127.0.0.1:8765") as client:
    run = client.get("/api/snapshot").json()["run"]
    response = client.post("/api/command", json=dict(
        run=run, command=uuid.uuid4().hex, action="fork", id="root", target="study"
    ))
    print(response.raise_for_status().json())
```

| Action | Additional fields and effect |
|---|---|
| prefill | Optional target and n. Load the example with 1–8,192 root tokens, default 2,048. |
| fork | id of source, optional target and instruction task. Omit task for an exact fork. |
| fork8 | id of source. Atomically admit eight distinct instructions from the task catalog. |
| append | id and optional task. Maximum 240 characters per instruction. |
| generate, generate8 | Single id or up to eight existing child branches in insertion order. n defaults to 128 and accepts 1–512. |
| pause, resume | id. A paused branch keeps pages and pending budget. |
| checkpoint | id and optional target for the saved branch |
| restore | id to replace and target checkpoint to read |
| cancel, release | id. Stop any job and release its references. A repeated cancellation is harmless. |
| quota | n between 1 and the preallocated device capacity |
| preset | preset equal to Shared prefix, Copy on write, Memory pressure, Bad prediction or Independent vs shared |
| stress, reset | Replace the run with the 8,192-token example or an empty session |

The UI shows pending before POST, then accepted. The final event has matching `op`, type `command` or `error` and status `completed` or `failed`. A generation group settles after the last member. Interrupting one member lets the others finish and marks the group failed. Session replacement creates a new run ID and a fresh history. A task exceeding its quota fails explicitly.

## Events and units

[The shared JSON Schema](../schemas/event.json) is draft-07. The TypeScript client validates with Ajv and Python tests validate captured events with jsonschema. WebSocket frames contain either `{"events":[...]}` or `{"text":{"id":"tests","output":"..."}}`. Output replaces the previous display string, capped at 65,536 characters. Messages may coalesce tokens. The fixture emits numerical token IDs. Model text remains inert.

Each event has `v=1`, run, integer seq, monotonic milliseconds ms since reset, type, op, policy, reason, pages, branches, removed and metrics. A snapshot also includes model, revision, backend, dtype, direct flag, device and host capacities, page_size in tokens and bytes_per_token. The initial snapshot has seq 0. A resynchronization snapshot carries the sequence it describes.

| Event | Interpretation |
|---|---|
| allocate, append | Committed slot reservations and valid length changes. Appended intervals are zero-based and end-exclusive. |
| share, fork, checkpoint | Updated owner lists and derived branch tables. The owner count is the reference count, including snapshots. |
| copy | src and dst identify slots. bytes counts copied valid positions across all layers. |
| transfer_start, transfer_end | Source stays owned until the blocking copy completes. Direction follows g to h for spill and h to g for restore. bytes counts one full slot. |
| phase, restore | Scheduling changes or checkpoint restoration |
| release, cancel | Branch removal and resulting page ownership. Only a last reference makes a slot free. |
| metrics, command, error, run_end | Gauge refresh, command result, failure or terminal marker |

Upsert entire page records by key and branch records by id, then delete IDs in removed. A page contains gen, start, valid, owners, state, last operation and reason. A missing slot is free. The same key may acquire a new generation. Branch pages are ordered slot keys. An ownership delta is computed from the two successive owner sets. Unique bytes sum valid positions once per occupied slot. Independent bytes sum token lengths of non-checkpoint sessions, including a retained root. Occupied bytes include tail slack. The pool is the full device slab. Transfers and cancellations are cumulative. TTFT is the most recent engine-side time to first token, in milliseconds. CUDA free and total describe the entire device. Allocated and reserved describe PyTorch. Unavailable gauges are null.

## Recovery and privacy

The server keeps 1,024 events and a checkpoint every 128 events. A client that falls behind receives an authoritative snapshot plus consecutive changes, in batches of at most 48. Slow sends have a four-second timeout. The browser retains 2,048 events and materializes a frame every 64. It ignores repeats, rejects gaps and generation regressions before publication and reconnects for a snapshot. Resync clears old streams before receiving current output. Scrubbing keeps live ingestion separate and disables mutation. Replay starts from a recorded snapshot and makes no command requests.

Structural exports exclude prompts, token histories, completions, pointers and model tensors. Branch names and operation IDs remain visible, so use nonsensitive identifiers. Keep text out of these fields. Screenshot export filters the output panel. Replay reconstructs ownership and gauges only. Use `python -m branchkv replay --trace artifacts/demo.jsonl` for the local reducer or open `/?trace=1` for the fixture and `/?trace=cuda` for the recorded eight-branch Qwen run. Both browser replays stay disconnected from the command API and the WebSocket.
