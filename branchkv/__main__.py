"""Local commands. Import model and CUDA dependencies only where required."""

import argparse
import importlib.metadata
import json
import platform
import shutil
import sys
from pathlib import Path


def doctor(kernel):
    import torch
    import psutil

    data = {
        "os": platform.freedesktop_os_release().get("PRETTY_NAME"),
        "kernel": platform.release(),
        "venv": sys.prefix != sys.base_prefix,
        "python": platform.python_version(),
        "free_disk_bytes": shutil.disk_usage(".").free,
        "available_ram_bytes": psutil.virtual_memory().available,
        "torch": torch.__version__,
        "transformers": importlib.metadata.version("transformers"),
        "torch_cuda": torch.version.cuda,
        "cuda": torch.cuda.is_available(),
        "kernel_smoke": "not requested" if not kernel else "skipped: CUDA unavailable",
    }
    try:
        data["triton"] = importlib.metadata.version("triton")
    except importlib.metadata.PackageNotFoundError:
        data["triton"] = None
    data["triton_candidate"] = False
    if data["cuda"]:
        free, total = torch.cuda.mem_get_info()
        cap = torch.cuda.get_device_capability()
        data.update(
            gpu=torch.cuda.get_device_name(),
            capability=cap,
            free_bytes=free,
            total_bytes=total,
            bf16=torch.cuda.is_bf16_supported(including_emulation=False),
            triton_candidate=bool(data["triton"] and cap >= (8, 0)),
        )
        if free < 3 << 30:
            raise MemoryError("Doctor requires 3 GiB free including the display reserve")
        x = torch.arange(4, device="cuda", dtype=torch.float)
        data["cuda_math"] = x.dot(x).item() == 14
        if kernel:
            from .kernel import smoke

            data["kernel_smoke"] = smoke()
    return data


def main():
    cli = argparse.ArgumentParser(prog="python -m branchkv")
    commands = cli.add_subparsers(required=True, dest="command")
    commands.add_parser("doctor").add_argument("--kernel", action="store_true")
    srv = commands.add_parser("serve")
    srv.add_argument("--model", choices=["qwen-coder-1.5b"], default="qwen-coder-1.5b")
    srv.add_argument("--direct", action="store_true", help="Use Triton for single-token CUDA decode")
    srv.add_argument("--empty", action="store_true", help="Start without an example")
    srv.add_argument("--port", type=int, default=8765)
    srv.add_argument("--capacity", type=int, default=1024)
    srv.add_argument("--host-capacity", type=int, default=128)
    srv.add_argument("--policy", choices=["lru", "queue", "hint"], default="lru")
    bench = commands.add_parser("benchmark")
    bench.add_argument(
        "--suite", choices=["smoke", "correctness", "sharing", "pressure", "kernel", "viewer"], required=True
    )
    bench.add_argument("--out", type=Path)
    for parser in [srv, bench]:
        parser.add_argument("--backend", choices=["fixture", "cuda"])
    commands.add_parser("replay").add_argument("--trace", required=True, type=Path)
    args = cli.parse_args()
    if args.command == "doctor":
        print(json.dumps(doctor(args.kernel), indent=2))
    elif args.command == "benchmark":
        from .benchmark import run

        kernel = args.suite == "kernel"
        if kernel and args.backend == "fixture":
            cli.error("Kernel timing requires --backend cuda")
        print(
            run(
                args.suite,
                args.backend or ("cuda" if kernel else "fixture"),
                args.out or Path("artifacts/kernel" if kernel else "artifacts/bench"),
            )
        )
    elif args.command == "replay":
        from .protocol import replay

        state = replay(args.trace)
        print(
            json.dumps(
                dict(
                    run=state.run,
                    seq=state.seq,
                    backend=state.config["backend"],
                    branches=list(state.branches),
                    metrics=state.metrics,
                ),
                indent=2,
            )
        )
    else:
        from .server import create_app
        import uvicorn

        if not 1024 <= args.port <= 65535:
            cli.error("Choose a port between 1024 and 65535")
        app = create_app(
            args.backend or "fixture",
            args.direct,
            args.capacity,
            args.host_capacity,
            args.policy,
            args.empty,
            args.port,
        )
        uvicorn.run(
            app,
            host="127.0.0.1",
            port=args.port,
            proxy_headers=False,
            ws_max_size=8192,
            ws_max_queue=2,
            access_log=False,
        )


if __name__ == "__main__":
    main()
