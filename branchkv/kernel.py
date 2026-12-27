"""Decode attention for a single layer. The slab slice is [page, 2, 16, kv_head, dim]."""

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

PAGE = 16


def gather_kv(cache, table, heads, end):
    """Stage one layer as [batch, q_head, token, dim], including explicit GQA expansion."""
    repeats = heads // cache.shape[-2]

    def stage(part):
        selected = cache[:, part][table].flatten(1, 2)[:, :end]
        return selected.transpose(1, 2).repeat_interleave(repeats, dim=1)

    return stage(0), stage(1)


def gather_decode(q, cache, table, lengths):
    """Ragged control. Zero uninitialized slots because NaN multiplied by zero remains NaN."""
    width = table.shape[1] * PAGE
    k, v = gather_kv(cache, table, q.shape[1], width)
    visible = torch.arange(width, device=q.device) < lengths[:, None]
    invalid = ~visible[:, None, :, None]
    k.masked_fill_(invalid, 0)
    v.masked_fill_(invalid, 0)
    return F.scaled_dot_product_attention(q.unsqueeze(2), k, v, attn_mask=visible[:, None, None, :]).squeeze(
        2
    )


if triton is not None:

    @triton.jit(do_not_specialize=["width", "capacity"])
    def _walk(
        Q,
        Cache,
        Table,
        Length,
        Dest,
        width,
        capacity,
        STRIDE: tl.constexpr,
        H: tl.constexpr,
        KV: tl.constexpr,
        D: tl.constexpr,
        P: tl.constexpr,
        S: tl.constexpr,
    ):
        # Each program visits one residue class of pages for one (row, query head).
        row = tl.program_id(0)
        split = tl.program_id(1)
        b = row // H
        kh = (row % H) // (H // KV)
        count = tl.load(Length + b)
        d = tl.arange(0, D)
        t = tl.arange(0, P)
        q = tl.load(Q + row * D + d).to(tl.float32)
        m = tl.full((), -float("inf"), tl.float32)
        z = tl.full((), 0.0, tl.float32)
        a = tl.zeros((D,), tl.float32)
        valid = (count > 0) & (count <= width * P)
        for j in range(split, tl.minimum(tl.cdiv(count, P), width), S):
            page = tl.load(Table + b * width + j)
            good = (page >= 0) & (page < capacity)
            valid = valid & good
            offset = page * STRIDE + (t * KV + kh)[:, None] * D + d[None, :]
            visible = j * P + t < count
            mask = visible[:, None] & good
            k = tl.load(Cache + offset, mask, 0.0).to(tl.float32)
            scores = tl.sum(k * q[None, :], 1) * (D**-0.5)
            scores = tl.where(visible, scores, -float("inf"))
            maximum = tl.maximum(m, tl.max(scores, 0))
            correction = tl.exp(m - maximum)
            weights = tl.exp(scores - maximum)
            v = tl.load(Cache + offset + P * KV * D, mask, 0.0).to(tl.float32)
            a = a * correction + tl.sum(v * weights[:, None], 0)
            z = z * correction + tl.sum(weights, 0)
            m = maximum
        z = tl.where(valid, z, float("nan"))
        if S == 1:
            tl.store(Dest + row * D + d, a / z)
        else:
            base = (row * S + split) * (D + 2)
            tl.store(Dest + base + d, a)
            tl.store(Dest + base + D, m)
            tl.store(Dest + base + D + 1, z)

    @triton.jit
    def _merge(Partial, Output, D: tl.constexpr, S: tl.constexpr):
        row = tl.program_id(0)
        d = tl.arange(0, D)
        base = (row * S + tl.arange(0, S)) * (D + 2)
        m = tl.load(Partial + base + D)
        z = tl.load(Partial + base + D + 1)
        weight = tl.exp(m - tl.max(m, 0))
        partial = tl.load(Partial + base[:, None] + d[None, :])
        acc = tl.sum(partial * weight[:, None], 0)
        tl.store(Output + row * D + d, acc / tl.sum(z * weight, 0))


def paged_decode(q, cache, table, lengths):
    """Q [B,H,D], layer cache [slots,2,16,KV,D], padded table [B,ceil(T/16)], lengths [B].

    The allocator validates table entries on the host. Invalid device entries
    are also masked in _walk and reported as nonfinite output, avoiding a host
    synchronization for each layer.
    """
    if triton is None or not q.is_cuda:
        raise RuntimeError("direct paged decode requires Triton and CUDA")
    batch, heads, dim = q.shape
    n, both, size, kv, d = cache.shape
    if (
        cache.dtype != q.dtype
        or q.dtype not in (torch.float16, torch.bfloat16)
        or any(x.device != q.device for x in (cache, table, lengths))
        or table.ndim != 2
        or table.size(0) != batch
        or lengths.shape != (batch,)
        or any(x.dtype not in (torch.int32, torch.int64) for x in (lengths, table))
        or any(not x.is_contiguous() for x in (q, table, lengths))
        or not n
        or not cache[0].is_contiguous()
        or both != 2
        or size != PAGE
        or d != dim
        or d not in (16, 32, 64, 128)
        or kv < 1
        or heads % kv
    ):
        raise ValueError("invalid layout for paged decode")
    width = table.size(1)
    splits = 1 if width <= 8 else 4 if width <= 64 else 16 if width <= 256 else 32
    result = torch.empty_like(q)
    target = result
    if splits > 1:
        target = torch.empty(batch * heads, splits, dim + 2, device=q.device, dtype=torch.float32)
    _walk[(batch * heads, splits)](
        q,
        cache,
        table,
        lengths,
        target,
        width,
        n,
        cache.stride(0),
        heads,
        kv,
        dim,
        PAGE,
        splits,
        num_warps=2,
    )
    if splits > 1:
        _merge[(batch * heads,)](target, result, dim, splits, num_warps=4)
    return result


@torch.inference_mode()
def smoke():
    """Small nonsorted page table for the doctor command. No model required."""
    q = torch.ones(1, 12, 128, device="cuda", dtype=torch.float16)
    cache = torch.zeros(2, 2, 16, 2, 128, device=q.device, dtype=q.dtype)
    cache[1, 1].fill_(1)
    table = torch.tensor([[1, 0]], device=q.device)
    lengths = torch.tensor([17], device=q.device)
    actual = paged_decode(q, cache, table, lengths)
    torch.testing.assert_close(actual, torch.full_like(q, 16 / 17), atol=0.001, rtol=0)
    return {"passed": True, "max_abs": (actual.float() - 16 / 17).abs().max().item()}
