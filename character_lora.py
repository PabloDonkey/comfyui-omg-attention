"""Character LoRAs that do not change the model weights.

A ComfyUI hook LoRA writes into the model weights before each pass. For this, ComfyUI turns off dynamic VRAM, loads a
second copy of the model, and saves a set of weights for each LoRA. Here, each layer calculates `base(x) + lora(x)`
instead, and only for the batch rows whose prompt has that LoRA. The weights never change, so none of this is needed.
"""

import contextlib

import torch

# Values of comfy.patcher_extension.WrappersMP. Literals, so the tests run without ComfyUI.
OUTER_SAMPLE, DIFFUSION_MODEL = "outer_sample", "diffusion_model"

COND_KEY = "omg_lora"  # where a prompt holds its CharacterLora


class CharacterLora:
    """The weights of one LoRA file, and its strength on the image model."""

    def __init__(self, name, weights, strength):
        if any(key.endswith("dora_scale") for key in weights):
            raise ValueError(f"{name} is a DoRA. The OMG nodes support only LoRAs with no DoRA weights.")
        self.name, self.weights, self.strength = name, weights, strength


def tag(cond, lora):
    """The same prompt, with this LoRA."""
    return [[embedding, {**options, COND_KEY: lora}] for embedding, options in cond]


def prompts(guider):
    """All the prompts of a sampler."""
    return [cond for group in guider.conds.values() for cond in group or []]


def rows_of(uuids, batch):
    """The batch rows of each prompt: {uuid: [row, ...]}. ComfyUI puts the same number of rows for each uuid."""
    size = batch // len(uuids)
    return {uuid: list(range(i * size, (i + 1) * size)) for i, uuid in enumerate(uuids)}


class LoraLayer:
    """The new forward of one layer. It adds each LoRA to the rows of that LoRA."""

    def __init__(self, module, rows):
        self.module, self.rows = module, rows  # rows: {CharacterLora: index tensor}, for the current model call
        self.base = module.forward
        self.adapters = {}

    def __call__(self, x, *args, **kwargs):
        out = self.base(x, *args, **kwargs)
        for lora, index in self.rows.items():
            adapter = self.adapters.get(lora)
            if adapter is not None:
                base = out[index]
                out[index] = adapter.g(base + adapter.h(x[index], base)).to(out.dtype)
        return out


@contextlib.contextmanager
def replaced_forwards(layers):
    """Use the new forwards, then put back what each module had."""
    names = ("forward", "comfy_force_forward")
    saved = [(layer.module, {n: vars(layer.module)[n] for n in names if n in vars(layer.module)}) for layer in layers]
    try:
        for layer in layers:
            layer.module.forward = layer
            layer.module.comfy_force_forward = True  # ComfyUI has faster paths that skip `forward`
        yield
    finally:
        for module, attributes in saved:
            for name in names:
                vars(module).pop(name, None)
            vars(module).update(attributes)


def load_layers(model, loras, rows):
    """One LoraLayer for each layer of the model that a LoRA changes."""
    import comfy.lora
    import comfy.lora_convert
    import comfy.model_management
    import comfy.utils
    from comfy.weight_adapter import WeightAdapterBase
    from comfy.weight_adapter.bypass import BypassForwardHook

    device = comfy.model_management.get_torch_device()
    key_map = comfy.lora.model_lora_keys_unet(model, {})
    layers = {}
    for lora in loras:
        adapters = comfy.lora.load_lora(comfy.lora_convert.convert_lora(lora.weights), key_map, log_missing=False)
        if not adapters:
            raise ValueError(f"{lora.name} has no weights for this model. Is it a LoRA for another base model?")
        for key, adapter in adapters.items():
            if (
                not isinstance(key, str)
                or not isinstance(adapter, WeightAdapterBase)
                or type(adapter).bypass_forward is not WeightAdapterBase.bypass_forward
            ):
                raise ValueError(f"{lora.name}: the OMG nodes do not support this kind of LoRA weight ({key}).")
            name = key.removesuffix(".weight")
            if name not in layers:
                layers[name] = LoraLayer(comfy.utils.get_attr(model, name), rows)
            BypassForwardHook(layers[name].module, adapter, lora.strength)  # tells the adapter the layer type
            adapter.weights = tuple(w.to(device) if isinstance(w, torch.Tensor) else w for w in adapter.weights)
            layers[name].adapters[lora] = adapter
    return list(layers.values())


class CharacterLoras:
    """Sampler wrappers that use the LoRA of each prompt."""

    def __init__(self):
        self.lora_of = {}  # {prompt uuid: CharacterLora}
        self.rows = {}  # {CharacterLora: index tensor}, for the current model call

    def add_to(self, model):
        model.add_wrapper_with_key(OUTER_SAMPLE, "omg_loras", self.sample)
        model.add_wrapper_with_key(DIFFUSION_MODEL, "omg_loras", self.model_call)

    def sample(self, executor, *args, **kwargs):
        guider = executor.class_obj
        self.lora_of = {cond["uuid"]: cond[COND_KEY] for cond in prompts(guider) if COND_KEY in cond}
        loras = dict.fromkeys(self.lora_of.values())  # each LoRA once, in order
        layers = load_layers(guider.model_patcher.model, loras, self.rows) if loras else []
        with replaced_forwards(layers):
            return executor(*args, **kwargs)

    def model_call(self, executor, x, timesteps, context, y, control, transformer_options, **kwargs):
        rows = {}
        for uuid, indexes in rows_of(transformer_options["uuids"], x.shape[0]).items():
            if uuid in self.lora_of:
                rows.setdefault(self.lora_of[uuid], []).extend(indexes)
        self.rows.update({lora: torch.tensor(indexes, device=x.device) for lora, indexes in rows.items()})
        try:
            return executor(x, timesteps, context, y, control, transformer_options, **kwargs)
        finally:
            self.rows.clear()
