"""One weight owner, an independent HF reference and a page-table driven Qwen2 forward."""

import os

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from .kernel import PAGE, gather_kv, paged_decode

NAME = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
REVISION = "2e1fd397ee46e1388853d2af2c993145b0f1098a"
CHUNK = 256
GIB = 1024**3


def _check_config(cfg):
    geometry = (
        cfg.model_type,
        cfg.num_hidden_layers,
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.hidden_size // cfg.num_attention_heads,
        cfg.max_position_embeddings,
        cfg.tie_word_embeddings,
    )
    if geometry != ("qwen2", 28, 12, 2, 128, 32768, True):
        raise ValueError(f"unexpected Qwen geometry {geometry}")
    if cfg.use_sliding_window or set(cfg.layer_types) != {"full_attention"}:
        raise ValueError("BranchKV requires full attention")


def _finite(logits):
    if not torch.isfinite(logits).all().item():
        raise FloatingPointError("Qwen returned non-finite logits")
    return logits


class Model:
    """Methods are serialized by the engine. No page tables or private KV retained here."""

    max_length = 12288

    def __init__(self, backend="fixture", direct=False):
        self.backend = backend
        self.direct = direct
        self.memory = {}
        if backend == "fixture":
            if direct:
                raise ValueError("direct paged attention requires CUDA")
            self.name = "Qwen2 byte fixture"
            self.revision = "seed-4242"
            self.tokenizer = None
            self.eos = set()
            self.device = torch.device("cpu")
            self.dtype = torch.float32
            # Avoid mutating caller RNG state, downloading assets or initializing CUDA.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(4242)
                cfg = Qwen2Config(
                    vocab_size=256,
                    hidden_size=64,
                    intermediate_size=128,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    max_position_embeddings=32768,
                    tie_word_embeddings=True,
                    rope_theta=1e6,
                    attn_implementation="sdpa",
                )
                self.net = Qwen2ForCausalLM(cfg)
        elif backend == "cuda":
            self._load_cuda()
        else:
            raise ValueError(f"unknown backend {backend!r}")
        self.net.eval().requires_grad_(False)
        cfg = self.net.config
        self.vocab_size = cfg.vocab_size
        self.layers = cfg.num_hidden_layers
        self.heads = cfg.num_attention_heads
        self.kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.hidden_size // self.heads
        self.bytes_per_token = 2 * self.layers * self.kv_heads * self.head_dim * self.dtype.itemsize
        if backend == "cuda":
            self._warmup()

    def _load_cuda(self):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Use --backend fixture for CPU tests.")
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.dtype = (
            torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
        )
        self.name, self.revision = NAME, REVISION
        source = os.environ.get("BRANCHKV_MODEL") or NAME
        options = dict(revision=REVISION, trust_remote_code=False, local_files_only=source != NAME)
        cfg = Qwen2Config.from_pretrained(source, **options)
        _check_config(cfg)
        self.tokenizer = AutoTokenizer.from_pretrained(source, **options)
        free, total = torch.cuda.mem_get_info()
        # Pinned 1.5B checkpoint < 3 GiB, plus 1 GiB workspace and 2 GiB display reserve.
        if free < 6 * GIB:
            raise MemoryError("Qwen loading needs 6 GiB free VRAM including 2 GiB display reserve")
        baseline = torch.cuda.memory_allocated()
        self.net = Qwen2ForCausalLM.from_pretrained(
            source,
            config=cfg,
            use_safetensors=True,
            torch_dtype=self.dtype,
            attn_implementation="sdpa",
            device_map={"": self.device},
            **options,
        )
        if self.net.lm_head.weight is not self.net.model.embed_tokens.weight:
            raise ValueError("expected tied input and output embeddings")
        eos = self.net.generation_config.eos_token_id
        self.eos = set(eos) if isinstance(eos, list) else {eos}
        torch.cuda.synchronize()
        self.memory.update(
            total_bytes=total,
            free_before_load_bytes=free,
            model_bytes=torch.cuda.memory_allocated() - baseline,
            free_after_load_bytes=torch.cuda.mem_get_info()[0],
        )

    @torch.inference_mode()
    def _warmup(self):
        if torch.cuda.mem_get_info()[0] < 3 * GIB:
            raise MemoryError("insufficient workspace and display reserve after model load")
        pages = 1 + CHUNK // PAGE
        slab = torch.empty(
            (pages, self.layers, 2, PAGE, self.kv_heads, self.head_dim),
            dtype=self.dtype,
            device=self.device,
        )
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        ids = self.encode("def read_page(slot): return slot + 1\n" * CHUNK)[: CHUNK + 1]
        self.forward(ids[:-1], 0, slab, list(range(pages - 1)))
        self.forward(ids[-1:], CHUNK, slab, list(range(pages)))
        torch.cuda.synchronize()
        del slab
        self.memory.update(
            transient_peak_bytes=torch.cuda.max_memory_allocated() - baseline,
            free_after_warmup_bytes=torch.cuda.mem_get_info()[0],
            allocated_after_warmup_bytes=torch.cuda.memory_allocated(),
            reserved_after_warmup_bytes=torch.cuda.memory_reserved(),
        )

    def encode(self, text):
        if self.tokenizer is None:
            return list(text.encode("utf-8"))
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, ids):
        if self.tokenizer is None:
            return bytes(ids).decode("utf-8", errors="replace")
        return self.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def _validate(self, ids, start):
        if not ids or start < 0 or start + len(ids) > self.max_length:
            raise ValueError(f"nonempty append required within the {self.max_length}-token context limit")
        if any(type(i) is not int or not 0 <= i < self.vocab_size for i in ids):
            raise ValueError("token ID outside vocabulary")

    @torch.inference_mode()
    def dense(self, ids):
        """Independent dynamic cache, no experimental attention or page tables."""
        self._validate(ids, 0)
        if self.device.type == "cuda" and torch.cuda.mem_get_info()[0] < 3 * GIB:
            raise MemoryError("dense reference requires 1 GiB workspace plus 2 GiB reserve")
        tokens = torch.tensor([ids], device=self.device)
        past = None
        for chunk in tokens.split(CHUNK, dim=1):
            result = self.net(chunk, use_cache=True, past_key_values=past, logits_to_keep=1)
            past = result.past_key_values
        return _finite(result.logits[0, -1])

    @torch.inference_mode()
    def forward(self, ids, start, slab, slots):
        """Write reserved positions only. The engine publishes on successful completion."""
        self._validate(ids, start)
        end = start + len(ids)
        if (
            len(slots) != (end + PAGE - 1) // PAGE
            or len(set(slots)) != len(slots)
            or any(type(slot) is not int or not 0 <= slot < len(slab) for slot in slots)
        ):
            raise ValueError("invalid page table for requested sequence")
        if (
            slab.shape[1:] != (self.layers, 2, PAGE, self.kv_heads, self.head_dim)
            or slab.dtype != self.dtype
            or slab.device != self.device
        ):
            raise ValueError("slab must match model shape, dtype and device")
        table = torch.tensor(slots, device=self.device)
        tokens = torch.tensor([ids], device=self.device)
        for chunk in tokens.split(CHUNK, dim=1):
            n = chunk.size(1)
            used = (start + n + PAGE - 1) // PAGE
            hidden = self._chunk(chunk, start, slab, table[:used])
            start += n
        return _finite(self.net.lm_head(self.net.model.norm(hidden[0, -1])))

    def _chunk(self, tokens, start, slab, table):
        core = self.net.model
        n = tokens.size(1)
        end = start + n
        x = core.embed_tokens(tokens)
        positions = torch.arange(start, end, device=x.device)
        cos, sin = core.rotary_emb(x, positions[None])
        pages, offset = table[positions // PAGE], positions % PAGE
        # SDPA is_causal uses the upper left corner. Appends need a shifted triangle.
        mask = None
        if n > 1 and start:
            mask = positions[:, None] >= torch.arange(end, device=x.device)
        lengths = positions + 1 if self.direct and n == 1 else None
        for layer_id, layer in enumerate(core.layers):
            a = layer.self_attn
            norm = layer.input_layernorm(x)
            q = a.q_proj(norm).view(1, n, self.heads, self.head_dim).transpose(1, 2)
            k = a.k_proj(norm).view(1, n, self.kv_heads, self.head_dim).transpose(1, 2)
            v = a.v_proj(norm).view(n, self.kv_heads, self.head_dim)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            cache = slab[:, layer_id]
            cache[pages, 0, offset] = k[0].transpose(0, 1)
            cache[pages, 1, offset] = v
            if lengths is not None:
                out = paged_decode(q[:, :, 0], cache, table[None], lengths).unsqueeze(2)
            else:
                keys, values = gather_kv(cache, table[None], self.heads, end)
                out = F.scaled_dot_product_attention(
                    q.contiguous(),
                    keys,
                    values,
                    attn_mask=mask,
                    is_causal=n > 1 and not start,
                    scale=a.scaling,
                )
                del keys, values
            x = x + a.o_proj(out.transpose(1, 2).reshape(1, n, -1))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return x
