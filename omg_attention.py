"""Attention injection from the OMG paper, for ComfyUI.

Paper: Kong et al. 2024, "OMG: Occlusion-friendly Personalized Multi-concept Generation in Diffusion Models",
arXiv 2403.10983.

Stage 1 makes the image with the global prompt and no LoRA. `OMGAttentionStore` records its cross-attention maps.
Stage 2 makes the image again from the same noise. Each character LoRA works only inside its mask: ComfyUI hook LoRAs
with masked conditioning blend the predictions at each step (equation 6 of the paper). `OMGAttentionInject` puts the
stage-1 maps back into the global pass of stage 2 (equation 7), so the layout stays.

The patch finds the global pass by its attention keys. A hook LoRA or another prompt gives other keys, so those passes
keep their own attention. The patch uses each stored map once and then frees it.
"""

import torch

# The value of comfy.patcher_extension.WrappersMP.OUTER_SAMPLE. A literal, so the tests run without ComfyUI.
OUTER_SAMPLE = "outer_sample"

# The UNet blocks that can hold cross-attention. A block with no attention never calls the patch.
BLOCKS = [("input", i) for i in range(12)] + [("middle", 0)] + [("output", i) for i in range(12)]


class Store:
    """The stage-1 maps, by step and by attention layer."""

    def __init__(self, sigma_start):
        self.sigma_start = sigma_start
        self.maps = {}  # (sigma, block name, block number, block index) -> [(fingerprint, probs on the CPU)]
        self.stored = 0
        self.injected = 0
        self.missed = 0

    def summary(self):
        return (
            f"[omg] injected {self.injected} of {self.stored} stored maps, "
            f"{self.missed} passes kept their own attention"
        )


def _fingerprints(k):
    """One fingerprint for each row of the batch, with one copy from the GPU."""
    return k[:, :, :16].float().cpu()


def _take_match(entries, fingerprint, shape):
    """Remove and return the first stored map with this fingerprint and shape, or None."""
    for j, (stored, probs) in enumerate(entries):
        if (
            stored.shape == fingerprint.shape
            and probs.shape == shape
            and torch.allclose(stored, fingerprint, atol=1e-2, rtol=1e-2)
        ):
            return entries.pop(j)[1]
    return None


def _heads(t, b, heads):
    return t.view(b, -1, heads, t.shape[-1] // heads).transpose(1, 2)


def _attention(q, k, v, heads):
    b = q.shape[0]
    out = torch.nn.functional.scaled_dot_product_attention(
        _heads(q, b, heads), _heads(k, b, heads), _heads(v, b, heads)
    )
    return out.transpose(1, 2).reshape(b, -1, q.shape[-1])


def _probs(q, k, heads):
    b = q.shape[0]
    qh, kh = _heads(q, b, heads), _heads(k, b, heads)
    scale = qh.shape[-1] ** -0.5
    return (torch.matmul(qh.float(), kh.float().transpose(-1, -2)) * scale).softmax(dim=-1)


def _apply(probs, v, heads, dtype):
    b = v.shape[0]
    vh = _heads(v, b, heads)
    out = torch.matmul(probs.to(vh.dtype), vh)
    return out.transpose(1, 2).reshape(b, -1, heads * vh.shape[-1]).to(dtype)


class Patch:
    """An attn2 replace patch. `mode` is "store" (stage 1) or "inject" (stage 2)."""

    def __init__(self, store, mode):
        if mode not in ("store", "inject"):
            raise ValueError(f"Unknown mode: {mode!r}")
        self.store, self.mode = store, mode

    def __call__(self, q, k, v, extra):
        sigma = float(extra["sigmas"].flatten()[0])
        heads = extra["n_heads"]
        if sigma > self.store.sigma_start * (1 + 1e-4):
            # Before T*, stage 1 and stage 2 are the same computation: nothing to store or inject.
            return _attention(q, k, v, heads)
        block = extra.get("block") or ("?", 0)
        key = (round(sigma, 5), block[0], block[1], extra.get("block_index", 0))
        if self.mode == "store":
            return self._save(key, q, k, v, heads)
        return self._inject(key, q, k, v, heads)

    def _save(self, key, q, k, v, heads):
        probs = _probs(q, k, heads)
        entries = self.store.maps.setdefault(key, [])
        entries.extend(zip(_fingerprints(k), probs.half().cpu(), strict=True))
        self.store.stored += q.shape[0]
        return _apply(probs, v, heads, q.dtype)

    def _inject(self, key, q, k, v, heads):
        entries = self.store.maps.get(key, [])
        shape = (heads, q.shape[1], k.shape[1])
        found = [_take_match(entries, fp, shape) for fp in _fingerprints(k)] if entries else [None] * k.shape[0]
        hits = [i for i, probs in enumerate(found) if probs is not None]
        self.store.injected += len(hits)
        self.store.missed += len(found) - len(hits)  # a LoRA (hooked) pass, or a pass with other keys
        if len(hits) == len(found):
            return _apply(torch.stack(found).to(v.device), v, heads, q.dtype)
        # The full map of a pass is slow to make, so a pass with no stored map uses the fast attention.
        out = _attention(q, k, v, heads)
        for i in hits:
            out[i] = _apply(found[i][None].to(v.device), v[i : i + 1], heads, q.dtype)[0]
        return out


class SummaryAfterSampling:
    """Sampler wrapper: prints the injection counts once, when the stage-2 sampler is done."""

    def __init__(self, store):
        self.store = store

    def __call__(self, executor, *args, **kwargs):
        out = executor(*args, **kwargs)
        print(self.store.summary())
        return out


def hook_ready(model):
    """The copy of the model that hook LoRAs need, when ComfyUI uses dynamic VRAM.

    To make this copy, ComfyUI reads the checkpoint from the disk again, and `model` keeps the copy. Stage 1, stage 2,
    and the hires pass then share one copy. Without this, the three samplers use three copies, which fills the RAM.
    """
    make_copy = getattr(model, "get_non_dynamic_delegate", None)
    return make_copy() if make_copy else model


def patched(model, patch):
    m = hook_ready(model).clone()
    for name, number in BLOCKS:
        m.set_model_attn2_replace(patch, name, number)
    return m


class OMGAttentionStore:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "start_percent": (
                    "FLOAT",
                    {
                        "default": 0.3,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "Where the LoRA blending of stage 2 starts (T*). "
                        "The node stores the maps from here on.",
                    },
                ),
            }
        }

    RETURN_TYPES = ("MODEL", "OMG_STORE")
    FUNCTION = "run"
    CATEGORY = "omg"
    DESCRIPTION = "Stage 1: records the cross-attention maps of the global prompt."

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")  # a new store for each run

    def run(self, model, start_percent):
        store = Store(model.get_model_object("model_sampling").percent_to_sigma(start_percent))
        return (patched(model, Patch(store, "store")), store)


class OMGAttentionInject:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "store": ("OMG_STORE",),
                "stage1": ("LATENT", {"tooltip": "The stage-1 sampler output. It makes stage 1 run before stage 2."}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "run"
    CATEGORY = "omg"
    DESCRIPTION = "Stage 2: puts the stage-1 maps back into the global (no LoRA) pass."

    def run(self, model, store, stage1):
        print(f"[omg] stored {store.stored} attention maps from stage 1")
        m = patched(model, Patch(store, "inject"))
        m.add_wrapper_with_key(OUTER_SAMPLE, "omg_summary", SummaryAfterSampling(store))
        return (m,)


NODE_CLASS_MAPPINGS = {"OMGAttentionStore": OMGAttentionStore, "OMGAttentionInject": OMGAttentionInject}
NODE_DISPLAY_NAME_MAPPINGS = {"OMGAttentionStore": "OMG Attention Store", "OMGAttentionInject": "OMG Attention Inject"}
