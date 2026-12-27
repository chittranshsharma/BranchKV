"""Behavior of an independent HF reference and a paged, explicitly indexed forward pass."""

import os
import unittest


def allocate(model, capacity):
    import torch

    return torch.full(
        (capacity, model.layers, 2, 16, model.kv_heads, model.head_dim),
        float("nan"),
        device=model.device,
        dtype=model.dtype,
    )


class TestModel(unittest.TestCase):
    def setUp(self):
        from branchkv.model import Model

        self.model = Model()

    def test_fixture_preserves_input_and_seed(self):
        import torch

        from branchkv.model import Model

        ids = self.model.encode("branch Ω")
        assert ids == [98, 114, 97, 110, 99, 104, 32, 206, 169]
        assert self.model.decode(ids) == "branch Ω"
        scores = self.model.dense(ids)
        assert scores.shape == (256,)
        assert scores.isfinite().all()
        assert scores.std() > 0
        assert torch.equal(scores, Model().dense(ids))

    def test_permuted_chunked_prefill_and_ragged_decode(self):
        import torch

        # Vary append lengths independently of both page and chunk boundaries.
        model = self.model
        ids = list(range(64)) * 5
        slots = [18, 7, 1, 13, 5, 19, 3, 2, 14, 10, 8, 12, 6, 15, 4, 16, 11, 17, 0, 9]
        slab = allocate(model, 20)
        start = 0
        for end in [1, 15, 16, 17, 31, 32, 33, 314, 315, 320]:
            used = slots[: (end + 15) // 16]
            actual = model.forward(ids[start:end], start, slab, used)
            torch.testing.assert_close(actual, model.dense(ids[:end]), atol=2e-5, rtol=0)
            assert slab[used[-1], :, :, (end - 1) % 16].isfinite().all()
            if end % 16:
                assert slab[used[-1], :, :, end % 16 :].isnan().all()
            start = end

    def test_invalid_request_does_not_write(self):
        model = self.model
        slab = allocate(model, 2)
        for ids, start, slots in [
            ([], 0, []),
            ([256], 0, [0]),
            ([-1], 0, [0]),
            ([1], -1, [0]),
            ([1], 0, [-1]),
            ([1], 0, [2]),
            ([1], 16, [0]),
            ([1], 16, [0, 0]),
            ([1], model.max_length, [0]),
        ]:
            with self.assertRaises(ValueError):
                model.forward(ids, start, slab, slots)
            assert slab.isnan().all()
        with self.assertRaises(ValueError):
            model.dense([1] * (model.max_length + 1))

    def test_nonfinite_cache_is_detected(self):
        model = self.model
        with self.assertRaises(FloatingPointError):
            model.forward([1], 1, allocate(model, 1), [0])


@unittest.skipUnless(
    os.environ.get("BRANCHKV_GPU_TESTS") == "1", "set BRANCHKV_GPU_TESTS=1 for pinned CUDA weights"
)
class TestCUDA(unittest.TestCase):
    def test_shared_slot_and_sibling_preservation(self):
        import torch

        from branchkv.engine import Engine
        from branchkv.model import Model

        model = Model("cuda")
        assert model.bytes_per_token == 28672
        assert model.memory["transient_peak_bytes"] > 0
        ids = model.encode("def branch_test(x):\n    return x + 2\n" * 8)[:31]
        assert len(ids) == 31
        engine = Engine(model, capacity=5, host_capacity=1)
        sibling_scores = engine.prefill("a", ids)
        engine.fork("a", "b")
        a = engine.branches["a"]
        b = engine.branches["b"]
        slab = engine.slab
        for p, q in zip(a.pages, b.pages, strict=True):
            assert slab[p.slot].data_ptr() == slab[q.slot].data_ptr()
        sibling_slots = [p.slot for p in a.pages]
        reference = model.dense(ids)
        limit = 1.5 if model.dtype == torch.bfloat16 else 0.25
        assert (sibling_scores - reference).abs().max() <= limit
        before = slab[sibling_slots].clone()
        saved = a.logits.clone()
        model.direct = True
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            new = engine.append("b", ids[:1])
        # The single-token path must never stage expanded GQA heads.
        assert "aten::repeat_interleave" not in {e.key for e in prof.key_averages()}
        assert a.pages[0].slot == b.pages[0].slot
        assert a.pages[1].slot != b.pages[1].slot
        torch.testing.assert_close(slab[sibling_slots], before, rtol=0, atol=0, equal_nan=True)
        assert torch.equal(a.logits, saved)
        assert torch.equal(reference, model.dense(ids))
        assert (new - model.dense(ids + ids[:1])).abs().max() <= limit
        assert torch.isfinite(new).all()
        engine.release("a")
        engine.release("b")
        engine.check()
        assert engine.metrics()["occupied"] == 0
