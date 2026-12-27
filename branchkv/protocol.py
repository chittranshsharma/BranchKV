"""Version 1 trace persistence and independent replay reducer."""

import json


class Gap(ValueError):
    pass


class Replica:
    def __init__(self, snapshot=None):
        self.run = None
        self.seq = -1
        self.pages = {}
        self.branches = {}
        if snapshot:
            self.apply(snapshot)

    def apply(self, event):
        if event["v"] != 1:
            raise ValueError("Unsupported event version")
        snapshot = event["type"] == "snapshot"
        if not snapshot:
            if event["run"] != self.run:
                raise Gap("Run changed")
            if event["seq"] <= self.seq:
                return
            if event["seq"] != self.seq + 1:
                raise Gap("Snapshot required after sequence gap")
            for page in event["pages"]:
                old = self.pages.get(page["key"])
                if old and old["gen"] > page["gen"]:
                    raise Gap("Stale slot generation")
        else:
            if event["run"] == self.run and event["seq"] < self.seq:
                return
            self.pages = {}
            self.branches = {}
            self.config = event["config"]
        self.seq, self.run = event["seq"], event["run"]
        self.metrics = event["metrics"]
        self.pages.update((p["key"], p) for p in event["pages"])
        self.branches.update((b["id"], b) for b in event["branches"])
        for name in event["removed"]:
            self.branches.pop(name, None)

    def tables(self):
        return dict(
            seq=self.seq,
            pages=[self.pages[k] for k in sorted(self.pages) if self.pages[k]["valid"]],
            branches=[self.branches[k] for k in sorted(self.branches)],
        )


FIELDS = set(
    "v run seq ms type op policy reason pages branches removed metrics config id src dst bytes status".split()
)


def export_trace(events):
    return "".join(
        json.dumps({k: v for k, v in event.items() if k in FIELDS}, separators=(",", ":"), allow_nan=False)
        + "\n"
        for event in events
    )


def replay(path):
    replica = Replica()
    with open(path, encoding="utf8") as file:
        for line in file:
            if len(line) > 16_000_000:
                raise ValueError("Oversized trace record")
            replica.apply(json.loads(line))
    if not replica.run:
        raise Gap("No snapshot")
    return replica
