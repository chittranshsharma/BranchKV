"""Run the third viewer trial with a real WebSocket consumer on a separate loopback port."""

import argparse
import time
from pathlib import Path

import torch
import uvicorn

from branchkv.benchmark import _metadata, _write
from branchkv.server import Runner, create_app
from branchkv.workloads import viewer_workload


class MeasurementRunner(Runner):
    @torch.inference_mode()
    def command(self, cmd, arrival):
        if cmd.action != "prefill" or cmd.target != "measure" or not self.feed.clients:
            raise ValueError("Use the attached viewer measurement client.")
        backend = self.options[0]
        e = self.engine
        cases = [dict(telemetry=True, browser=True)]
        data = _metadata(e.model, "viewer", backend, cases, [])
        data["command"] = f"python scripts/attached.py --backend {backend} + node scripts/attached.mjs"
        out = Path("artifacts/attached")
        out.mkdir(exist_ok=True, parents=True)
        try:
            for trial in range(-2, 5):
                if not self.feed.clients:
                    raise RuntimeError("Browser disconnected")
                self.start_run()
                if e.cuda:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                time.sleep(0.18)
                row = viewer_workload(e)
                data["rows"].append(dict(case="telemetry and live 3D", trial=trial, status="ok", **row))
                if not self.feed.clients or row["released_pages_left"]:
                    raise RuntimeError("Missing browser or unreleased pages")
                time.sleep(0.12)
            assert len({r["tokens_sha256"] for r in data["rows"]}) == 1
        except Exception:
            data["status"] = "failed"
            raise
        finally:
            _write(out / f"viewer-{backend}", data)
        self.finish(cmd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["fixture", "cuda"], required=True)
    args = parser.parse_args()
    runner = MeasurementRunner(args.backend, False, 1024, 128, "lru", True)
    uvicorn.run(
        create_app(backend=args.backend, port=8767, runner=runner),
        host="127.0.0.1",
        port=8767,
        proxy_headers=False,
        access_log=False,
    )
