"""Tests for the store and inject patches. They need only torch, not ComfyUI."""

import contextlib
import io
import pathlib
import sys
import unittest

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from omg_attention import Patch, Store, SummaryAtLastStep  # noqa: E402

HEADS, DIM, QUERIES, TOKENS = 2, 8, 6, 5


def extra(sigma=1.0, block=("input", 4), block_index=0):
    return {"sigmas": torch.tensor([sigma]), "n_heads": HEADS, "block": block, "block_index": block_index}


def tensors(seed, batch=1):
    g = torch.Generator().manual_seed(seed)

    def r(n):
        return torch.randn(batch, n, HEADS * DIM, generator=g)

    return r(QUERIES), r(TOKENS), r(TOKENS)


def reference(q, k, v):
    b = q.shape[0]

    def h(t):
        return t.view(b, -1, HEADS, DIM).transpose(1, 2)

    out = torch.nn.functional.scaled_dot_product_attention(h(q), h(k), h(v))
    return out.transpose(1, 2).reshape(b, -1, HEADS * DIM)


class PatchTest(unittest.TestCase):
    def setUp(self):
        self.store = Store(sigma_start=2.0)
        self.save = Patch(self.store, "store")
        self.inject = Patch(self.store, "inject")

    def test_store_returns_normal_attention(self):
        q, k, v = tensors(0)
        torch.testing.assert_close(self.save(q, k, v, extra()), reference(q, k, v), atol=1e-4, rtol=1e-4)
        self.assertEqual(self.store.stored, 1)

    def test_nothing_stored_before_start(self):
        q, k, v = tensors(0)
        torch.testing.assert_close(self.save(q, k, v, extra(sigma=5.0)), reference(q, k, v), atol=1e-4, rtol=1e-4)
        self.assertEqual(self.store.stored, 0)

    def test_inject_uses_stage1_maps_when_keys_match(self):
        q1, k, v = tensors(0)
        self.save(q1, k, v, extra())
        q2, _, _ = tensors(1)  # stage 2 has another latent, so other queries, but the same global prompt keys
        out = self.inject(q2, k, v, extra())
        torch.testing.assert_close(out, reference(q1, k, v), atol=2e-3, rtol=2e-3)
        self.assertEqual((self.store.injected, self.store.missed), (1, 0))

    def test_lora_pass_keeps_its_own_attention(self):
        q1, k, v = tensors(0)
        self.save(q1, k, v, extra())
        q2, k2, v2 = tensors(2)  # a hooked LoRA pass: other keys
        torch.testing.assert_close(self.inject(q2, k2, v2, extra()), reference(q2, k2, v2), atol=1e-4, rtol=1e-4)
        self.assertEqual((self.store.injected, self.store.missed), (0, 1))

    def test_map_is_used_once_and_freed(self):
        q1, k, v = tensors(0)
        self.save(q1, k, v, extra())
        q2, _, _ = tensors(1)
        self.inject(q2, k, v, extra())
        self.inject(q2, k, v, extra())
        self.assertEqual((self.store.injected, self.store.missed), (1, 1))
        self.assertEqual(self.store.maps[(1.0, "input", 4, 0)], [])

    def test_maps_are_kept_per_layer_and_step(self):
        q1, k, v = tensors(0)
        self.save(q1, k, v, extra(block_index=0))
        q2, _, _ = tensors(1)
        self.inject(q2, k, v, extra(block_index=1))
        self.inject(q2, k, v, extra(sigma=1.5))
        self.assertEqual((self.store.injected, self.store.missed), (0, 2))

    def test_batch_of_prompt_and_negative(self):
        q1, k, v = tensors(0, batch=2)
        self.save(q1, k, v, extra())
        q2, _, _ = tensors(1, batch=2)
        out = self.inject(q2, k.flip(0), v.flip(0), extra())  # batch order can change in stage 2
        torch.testing.assert_close(out, reference(q1, k, v).flip(0), atol=2e-3, rtol=2e-3)
        self.assertEqual(self.store.injected, 2)

    def test_summary_printed_at_last_stored_step(self):
        q1, k, v = tensors(0)
        self.save(q1, k, v, extra(sigma=1.5))
        self.save(q1, k, v, extra(sigma=1.0))
        wrapper = SummaryAtLastStep(self.store)
        calls = []

        def apply_model(x, t, **c):
            calls.append(float(t[0]))
            return x

        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            for sigma in (1.5, 1.0):
                wrapper(apply_model, {"input": torch.zeros(1), "timestep": torch.tensor([sigma]), "c": {}})
        self.assertEqual(calls, [1.5, 1.0])
        self.assertEqual(printed.getvalue().count("[omg] injected"), 1)

    def test_unknown_mode(self):
        with self.assertRaises(ValueError):
            Patch(self.store, "other")


if __name__ == "__main__":
    unittest.main()
