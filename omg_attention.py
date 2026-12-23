"""Attention injection from the OMG paper, for ComfyUI.

Paper: Kong et al. 2024, "OMG: Occlusion-friendly Personalized Multi-concept Generation in Diffusion Models",
arXiv 2403.10983.

Stage 1 makes the image with the global prompt and no LoRA. Stage 2 makes it again from the same noise. Each character
LoRA works only on its own prompt, and masked conditioning blends the predictions at each step (equation 6).
The global pass of stage 2 uses the cross-attention maps of stage 1 (equation 7), so the layout stays.

The maps are large: about 7 GB for one image. But a map is `softmax(queries * keys)`, and the keys come only from the
text, which is the same in both stages. So `Stage1Recorder` saves only the small model input of each step. At each step
of stage 2, `Injector` runs that input next to the global pass, in the same batch, and gives its queries to the global
pass.
"""

import torch

from .character_lora import COND_KEY, prompts, rows_of

# Values of comfy.patcher_extension.WrappersMP. Literals, so the tests run without ComfyUI.
OUTER_SAMPLE, PREDICT_NOISE, DIFFUSION_MODEL = "outer_sample", "predict_noise", "diffusion_model"

# The UNet blocks that can hold cross-attention. A block with no attention never calls the patch.
BLOCKS = [("input", i) for i in range(12)] + [("middle", 0)] + [("output", i) for i in range(12)]


class Store:
    """What stage 1 leaves for stage 2."""

    def __init__(self, sigma_start):
        self.sigma_start = sigma_start  # T*
        self.texts = []  # the text embeddings of the stage-1 prompts
        self.inputs = []  # (sigma, model input on the CPU), one for each step from T* on


class Steps:
    """Sampler wrappers that count the steps from T* on. A step is one prediction of the sampler.

    One step can have more than one model call, because ComfyUI splits the batch when the GPU memory is low.
    """

    key = ""

    def __init__(self, store):
        self.store = store
        self.step = -1

    def add_to(self, model):
        model.add_wrapper_with_key(OUTER_SAMPLE, self.key, self.sample)
        model.add_wrapper_with_key(PREDICT_NOISE, self.key, self.predict)
        model.add_wrapper_with_key(DIFFUSION_MODEL, self.key, self.model_call)

    def sample(self, executor, *args, **kwargs):
        self.step = -1
        self.start(prompts(executor.class_obj))
        return executor(*args, **kwargs)

    def predict(self, executor, x, timestep, *args, **kwargs):
        if self.active(timestep):
            self.step += 1
        return executor(x, timestep, *args, **kwargs)

    def active(self, sigmas):
        """Before T*, stage 1 and stage 2 are the same computation: there is nothing to record or inject."""
        return float(sigmas.flatten()[0]) <= self.store.sigma_start * (1 + 1e-4)


class Stage1Recorder(Steps):
    key = "omg_record"

    def start(self, conds):
        self.store.texts = [cond["cross_attn"] for cond in conds]
        self.store.inputs = []

    def model_call(self, executor, x, timesteps, context, y, control, transformer_options, **kwargs):
        sigmas, uuids = transformer_options["sigmas"], transformer_options["uuids"]
        if self.active(sigmas) and len(self.store.inputs) == self.step:
            # All the prompts have the same input, so the rows of the first prompt are enough.
            self.store.inputs.append((float(sigmas.flatten()[0]), x[: x.shape[0] // len(uuids)].cpu()))
        return executor(x, timesteps, context, y, control, transformer_options, **kwargs)


def _heads(t, heads):
    return t.view(t.shape[0], -1, heads, t.shape[-1] // heads).transpose(1, 2)


def _attention(q, k, v, heads):
    out = torch.nn.functional.scaled_dot_product_attention(_heads(q, heads), _heads(k, heads), _heads(v, heads))
    return out.transpose(1, 2).reshape(q.shape)


def _add_rows(t, index):
    """The batch, plus a copy of these rows at the end. Some models have no `y`, so None stays None."""
    return None if t is None else torch.cat([t, t[index]])


class Injector(Steps):
    key = "omg_inject"

    def __init__(self, store):
        super().__init__(store)
        self.global_prompts = set()  # uuids
        self.injected = set()  # the steps with injection
        self.swap = None  # (rows of the global pass, their stage-1 rows), for the current model call

    def add_to(self, model):
        super().add_to(model)
        for name, number in BLOCKS:
            model.set_model_attn2_replace(self.attention, name, number)

    def start(self, conds):
        if any("hooks" in cond for cond in conds):
            raise ValueError(
                "This workflow uses ComfyUI hook LoRAs. OMG Attention Inject now needs the nodes OMG Load Character "
                "LoRA and OMG Set Character LoRA. Open the new example workflow."
            )
        self.injected = set()
        self.global_prompts = {
            cond["uuid"]
            for cond in conds
            if COND_KEY not in cond and any(torch.equal(cond["cross_attn"], text) for text in self.store.texts)
        }

    def sample(self, executor, *args, **kwargs):
        out = super().sample(executor, *args, **kwargs)
        print(self.summary())
        return out

    def summary(self):
        return f"[omg] injected {len(self.injected)} of {len(self.store.inputs)} steps"

    def stage1_input(self, x, sigmas):
        """The stage-1 input of this step, or None when stage 1 did not make the same step."""
        if not self.active(sigmas) or not 0 <= self.step < len(self.store.inputs):
            return None
        sigma, stage1 = self.store.inputs[self.step]
        if abs(sigma - float(sigmas.flatten()[0])) > 1e-4 * sigma or stage1.shape[1:] != x.shape[1:]:
            return None
        return stage1.to(x)

    def model_call(self, executor, x, timesteps, context, y, control, transformer_options, **kwargs):
        batch, uuids = x.shape[0], transformer_options["uuids"]
        rows = [row for uuid, r in rows_of(uuids, batch).items() if uuid in self.global_prompts for row in r]
        stage1 = self.stage1_input(x, transformer_options["sigmas"]) if rows else None
        if stage1 is None:
            return executor(x, timesteps, context, y, control, transformer_options, **kwargs)
        if control is not None:
            raise ValueError("OMG Attention Inject does not support ControlNet.")
        index = torch.tensor(rows, device=x.device)
        x = torch.cat([x, stage1.repeat(len(rows) // stage1.shape[0], *[1] * (x.ndim - 1))])
        timesteps, context, y = (_add_rows(t, index) for t in (timesteps, context, y))
        self.swap = (index, torch.arange(batch, x.shape[0], device=x.device))
        try:
            out = executor(x, timesteps, context, y, control, transformer_options, **kwargs)
        finally:
            self.swap = None
        self.injected.add(self.step)
        return out[:batch]

    def attention(self, q, k, v, extra):
        """An attn2 replace patch. The keys and values of both stages are equal, so the queries make the stage-1 map."""
        if self.swap:
            global_rows, stage1_rows = self.swap
            q = q.clone()
            q[global_rows] = q[stage1_rows]
        return _attention(q, k, v, extra["n_heads"])
