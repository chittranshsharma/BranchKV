"""Bounded two-way Qwen inference for a Space. Only weights persist across requests."""

import time

import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from .engine import SIZE, Engine
from .model import NAME, REVISION, Model, _check_config

MAX_PROMPT = 4096
MAX_TASK = 512
MAX_TOKENS = 64
MAX_CONTEXT = 1024


class _SpaceModel(Model):
    """Place the pinned local snapshot on emulated CUDA before a ZeroGPU lease."""

    def __init__(self, path, direct):
        self.path = path
        super().__init__("cuda", direct=direct)

    def _load_cuda(self):
        self.name, self.revision = NAME, REVISION
        self.dtype = torch.bfloat16
        options = dict(local_files_only=True, trust_remote_code=False)
        cfg = Qwen2Config.from_pretrained(self.path, **options)
        _check_config(cfg)
        self.tokenizer = AutoTokenizer.from_pretrained(self.path, **options)
        self.net = Qwen2ForCausalLM.from_pretrained(
            self.path,
            config=cfg,
            torch_dtype=self.dtype,
            use_safetensors=True,
            attn_implementation="sdpa",
            **options,
        ).to("cuda")
        if self.net.lm_head.weight is not self.net.model.embed_tokens.weight:
            raise ValueError("expected tied input and output embeddings")
        self.device = self.net.model.embed_tokens.weight.device
        eos = self.net.generation_config.eos_token_id
        self.eos = set(eos) if isinstance(eos, list) else {eos}

    def _warmup(self):
        # CUDA memory queries and kernel launches require an active GPU lease.
        pass


def build_model(path, *, direct=True):
    """Load once at module scope. The caller resolves NAME at REVISION."""
    return _SpaceModel(path, direct)


def _validate(text, field, cap):
    if not isinstance(text, str) or len(text) > cap or not text.strip():
        raise ValueError(f"{field} must be nonempty text of at most {cap} characters.")
    if any(marker in text for marker in ("<|im_start|>", "<|im_end|>", "<|endoftext|>")):
        raise ValueError(f"Remove Qwen chat markers from {field}.")


def stream(model, prompt, task_a, task_b, limit):
    """Yield full snapshots and cumulative plain text, one committed token per update."""
    _validate(prompt, "Prompt", MAX_PROMPT)
    _validate(task_a, "Task A", MAX_TASK)
    _validate(task_b, "Task B", MAX_TASK)
    if type(limit) is not int or not 1 <= limit <= MAX_TOKENS:
        raise ValueError(f"Choose an integer between 1 and {MAX_TOKENS} tokens per branch.")

    # Split a single Qwen chat turn at the start of the private instruction.
    prefix = model.encode(
        "<|im_start|>system\nYou are a helpful assistant. Answer concisely.<|im_end|>\n"
        f"<|im_start|>user\n{prompt}\n\n"
    )
    tasks = [
        (name, f"Task {name}", model.encode(f"{task.strip()}<|im_end|>\n<|im_start|>assistant\n"))
        for name, task in (("A", task_a), ("B", task_b))
    ]
    context = min(MAX_CONTEXT, model.max_length)
    if any(len(prefix) + len(ids) + limit > context for _, _, ids in tasks):
        raise ValueError(f"Shorten the prompt or tasks to fit {context} tokens including chat and output.")

    # Each child shares full pages and needs a private copy of any partial tail.
    full, tail = divmod(len(prefix), SIZE)
    capacity = full + bool(tail) + sum((tail + len(ids) + limit + SIZE - 1) // SIZE for _, _, ids in tasks)
    engine = Engine(model, capacity=capacity, host_capacity=0)
    texts = ["", ""]

    def frame(stage, active):
        return dict(snapshot=engine.snapshot(), texts=texts.copy(), stage=stage, active=active)

    arrival = time.monotonic()
    engine.prefill("root", prefix, "Shared prompt")
    yield frame("prefill", "root")
    names = engine.fork_tasks("root", tasks)
    yield frame("fork", None)

    generated = [[], []]
    finished = set()
    while len(finished) < len(names):
        for i, name in enumerate(names):
            if name in finished:
                continue
            (token,) = engine.generate(name, 1, arrival=arrival, ongoing=engine.ttft_ms is not None)
            generated[i].append(token)
            texts[i] = model.decode(generated[i])
            if token in model.eos or len(generated[i]) == limit:
                finished.add(name)
            yield frame("done" if len(finished) == len(names) else "decode", name)
