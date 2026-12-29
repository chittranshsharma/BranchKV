"""Publish the reviewed demo files to an existing personal ZeroGPU Space."""

import sys
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

ROOT = Path(__file__).resolve().parents[1]
FILES = {
    "README.md": "space/README.md",
    "app.py": "space/app.py",
    "requirements.txt": "space/requirements.txt",
    "space.css": "space/space.css",
    "viewer.js": "web/dist/space/viewer.js",
    **{
        f"branchkv/{name}.py": f"branchkv/{name}.py"
        for name in ("__init__", "engine", "kernel", "model", "public_demo")
    },
}


def publish(repo):
    api = HfApi()
    if repo != api.whoami()["name"] + "/BranchKV":
        raise SystemExit("Expected the signed-in account's personal BranchKV Space.")
    runtime = api.get_space_runtime(repo)
    if (runtime.requested_hardware or runtime.hardware) != "zero-a10g":
        raise SystemExit("Select free ZeroGPU on the Space before publishing.")
    paths = {item.path: item for item in api.list_repo_tree(repo, repo_type="space", recursive=True)}
    import hashlib

    changes = []
    for name, src in FILES.items():
        body = (ROOT / src).read_bytes()
        blob = hashlib.sha1(b"blob %d\0" % len(body) + body).hexdigest()
        if name not in paths or paths[name].blob_id != blob:
            changes.append(CommitOperationAdd(path_in_repo=name, path_or_fileobj=body))
    if not changes:
        print("Space is up to date.")
        return
    print("Updating", [op.path_in_repo for op in changes])
    print(
        api.create_commit(
            repo_id=repo,
            repo_type="space",
            operations=changes,
            commit_message="Stream isolated Qwen CUDA branches in 3D",
        ).commit_url
    )


if __name__ == "__main__":
    publish(sys.argv[1])
