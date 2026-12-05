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


def _fingerprint(k_row):
    return k_row[:, :16].float().cpu()


def _heads(t, b, heads):
    return t.view(b, -1, heads, t.shape[-1] // heads).transpose(1, 2)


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
            b = q.shape[0]
            out = torch.nn.functional.scaled_dot_product_attention(
                _heads(q, b, heads), _heads(k, b, heads), _heads(v, b, heads)
            )
            return out.transpose(1, 2).reshape(b, -1, q.shape[-1])
        block = extra.get("block") or ("?", 0)
        key = (round(sigma, 5), block[0], block[1], extra.get("block_index", 0))
        probs = _probs(q, k, heads)
        if self.mode == "store":
            entries = self.store.maps.setdefault(key, [])
            for i in range(q.shape[0]):
                entries.append((_fingerprint(k[i]), probs[i].half().cpu()))
                self.store.stored += 1
        else:
            self._inject(key, k, probs)
        return _apply(probs, v, heads, q.dtype)

    def _inject(self, key, k, probs):
        entries = self.store.maps.get(key, [])
        for i in range(k.shape[0]):
            fp = _fingerprint(k[i])
            for j, (sfp, sprobs) in enumerate(entries):
                if (
                    sfp.shape == fp.shape
                    and sprobs.shape == probs[i].shape
                    and torch.allclose(sfp, fp, atol=1e-2, rtol=1e-2)
                ):
                    probs[i] = sprobs.to(probs.device, probs.dtype)
                    entries.pop(j)
                    self.store.injected += 1
                    break
            else:
                self.store.missed += 1  # a LoRA (hooked) pass, or a pass with other keys


class SummaryAtLastStep:
    """UNet wrapper: prints the injection counts after each model call at the last stored step."""

    def __init__(self, store):
        self.store = store

    def __call__(self, apply_model, args):
        out = apply_model(args["input"], args["timestep"], **args["c"])
        last = min((key[0] for key in self.store.maps), default=None)
        if last is not None and round(float(args["timestep"].flatten()[0]), 5) == last:
            print(self.store.summary())
        return out


def patched(model, patch):
    m = model.clone()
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
        m.set_model_unet_function_wrapper(SummaryAtLastStep(store))
        return (m,)


NODE_CLASS_MAPPINGS = {"OMGAttentionStore": OMGAttentionStore, "OMGAttentionInject": OMGAttentionInject}
NODE_DISPLAY_NAME_MAPPINGS = {"OMGAttentionStore": "OMG Attention Store", "OMGAttentionInject": "OMG Attention Inject"}
