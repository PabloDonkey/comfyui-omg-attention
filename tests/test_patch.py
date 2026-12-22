"""Tests for the store and inject patches. They need only torch, not ComfyUI."""

import contextlib
import io
import pathlib
import sys
import types
import unittest

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from omg_attention import Patch, Store, SummaryAfterSampling, hook_ready  # noqa: E402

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

    def test_batch_with_one_match_injects_only_that_row(self):
        q1, k, v = tensors(0)
        self.save(q1, k, v, extra())
        q2, _, _ = tensors(1)
        q3, k3, v3 = tensors(2)  # a LoRA pass in the same batch
        out = self.inject(torch.cat([q3, q2]), torch.cat([k3, k]), torch.cat([v3, v]), extra())
        expected = torch.cat([reference(q3, k3, v3), reference(q1, k, v)])
        torch.testing.assert_close(out, expected, atol=2e-3, rtol=2e-3)
        self.assertEqual((self.store.injected, self.store.missed), (1, 1))

    def test_summary_printed_once_after_sampling(self):
        q1, k, v = tensors(0)
        self.save(q1, k, v, extra())
        q2, _, _ = tensors(1)
        wrapper = SummaryAfterSampling(self.store)

        def sample(*args):
            # Several model calls at the last step: the global pass and the LoRA passes.
            self.inject(q2, k, v, extra())
            self.inject(*tensors(2), extra())
            return "latent"

        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            self.assertEqual(wrapper(sample, "noise"), "latent")
        expected = "[omg] injected 1 of 1 stored maps, 1 passes kept their own attention"
        self.assertEqual(printed.getvalue().strip(), expected)

    def test_unknown_mode(self):
        with self.assertRaises(ValueError):
            Patch(self.store, "other")


class HookReadyTest(unittest.TestCase):
    def test_dynamic_model_gives_its_shared_copy(self):
        copy = object()
        self.assertIs(hook_ready(types.SimpleNamespace(get_non_dynamic_delegate=lambda: copy)), copy)

    def test_other_model_is_used_as_it_is(self):
        model = object()
        self.assertIs(hook_ready(model), model)


if __name__ == "__main__":
    unittest.main()
