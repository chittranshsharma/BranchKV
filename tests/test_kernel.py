"""The reference deliberately indexes individual tokens, independent of the implementation."""

import unittest

import pytest
import torch


class TestGather(unittest.TestCase):
    def test_masks_partial_and_padded_pages_and_maps_gqa_heads(self):
        from branchkv.kernel import gather_decode

        g = torch.Generator().manual_seed(456)
        table = torch.tensor([[3, 0], [2, 1]])
        cache = torch.randn(4, 2, 16, 2, 16, generator=g)
        q = torch.randn(2, 6, 16, generator=g)
        lengths = torch.tensor([18, 9])
        output = gather_decode(q, cache, table, lengths)
        for b in range(2):
            for h in range(6):
                tokens = torch.stack([cache[table[b, t // 16], :, t % 16, h // 3] for t in range(lengths[b])])
                p = (tokens[:, 0] @ q[b, h] / 4).softmax(dim=0)
                torch.testing.assert_close(output[b, h], p @ tokens[:, 1])


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton requires an NVIDIA GPU")
@pytest.mark.parametrize(
    "lengths",
    ([1, 15, 16, 17, 31, 32, 33], [31, 333, 129], [8192, 2047, 512, 1]),
)
@pytest.mark.parametrize(
    "dtype, max_error, mean_error, relative",
    [(torch.float16, 0.003, 0.0002, 0.002), (torch.bfloat16, 0.03, 0.0015, 0.015)],
)
def test_direct_walks_real_strides_and_ignores_poisoned_tail(lengths, dtype, max_error, mean_error, relative):
    from branchkv.kernel import gather_decode, paged_decode

    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("native BF16 unavailable")
    g = torch.Generator(device="cuda").manual_seed(839)
    rows = len(lengths)
    cols = (max(lengths) + 15) // 16
    table = torch.randperm(rows * cols, generator=g, device="cuda").view(rows, cols)
    cache = torch.randn(rows * cols, 2, 2, 16, 2, 128, device="cuda", dtype=dtype, generator=g)[:, 1]
    for i, length in enumerate(lengths):
        if length % 16:
            cache[table[i, length // 16], :, length % 16 :] = torch.nan
        table[i, (length + 15) // 16 :] = 0
    q = torch.randn(rows, 12, 128, generator=g, device="cuda", dtype=dtype)
    lens = torch.tensor(lengths, device="cuda")
    expected = gather_decode(q, cache, table, lens)
    result = paged_decode(q, cache, table, lens)
    assert torch.isfinite(result).all()
    err = (result.float() - expected.float()).abs()
    assert err.max() <= max_error
    assert err.mean() <= mean_error
    assert err.norm() / expected.float().norm() <= relative


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton requires an NVIDIA GPU")
def test_direct_workspace_is_smaller_than_one_dense_layer():
    from branchkv.kernel import paged_decode

    q = torch.ones((1, 12, 128), dtype=torch.float16, device="cuda")
    cache = torch.ones((512, 2, 16, 2, 128), dtype=q.dtype, device=q.device)
    table = torch.arange(512, device=q.device).view(1, -1)
    lens = torch.tensor([8192], device=q.device)
    paged_decode(q, cache, table, lens)
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = paged_decode(q, cache, table, lens)
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() - baseline < cache.nbytes
    torch.testing.assert_close(result, q)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="kernel measurements require NVIDIA hardware")
def test_benchmark_captures_both_paths_and_contiguous_control():
    from branchkv.kernel_bench import measure

    row = measure([31, 24], torch.float16)
    assert row["status"] == "ok"
    assert row["lengths"] == [31, 24]
    for path in ("direct", "gather", "sdpa"):
        samples = row[path + "_us"]
        assert len(samples) >= 5
        assert min(samples) > 0
    assert row["gather_peak_bytes"] > row["direct_peak_bytes"]
    assert row["max_abs"] <= 0.003
