"""Character LoRAs that do not change the model weights.

A ComfyUI hook LoRA writes into the model weights before each pass. For this, ComfyUI turns off dynamic VRAM, loads a
second copy of the model, and saves a set of weights for each LoRA. Here, each layer calculates `base(x) + lora(x)`
instead, and only for the batch rows whose prompt has that LoRA. The weights never change, so none of this is needed.

The LoRA comes from any ComfyUI loader. A loader can change its MODEL output in two ways:
- It adds weight patches (LoraLoader). `LoraLayer` calculates them for the rows of the character.
- It sets a function that runs around each model call (a T-LoRA loader). The rows of the character then get their own
  model call, inside that function.
"""

import contextlib
import copy

import torch

# Values of comfy.patcher_extension.WrappersMP. Literals, so the tests run without ComfyUI.
OUTER_SAMPLE, DIFFUSION_MODEL = "outer_sample", "diffusion_model"

COND_KEY = "omg_lora"  # where a prompt holds its Character
WRAPPER = "model_function_wrapper"


class Character:
    """The MODEL output of the LoRA loader of one character."""

    def __init__(self, model):
        self.model = model

    def patches(self, base):
        """The weight patches that the loader added: [(key, patch), ...], without the patches of the base model."""
        return [
            (key, patch)
            for key, patches in self.model.patches.items()
            for patch in patches
            if not _contains(base.patches.get(key, []), patch)
        ]

    def check(self, base):
        """An error for a MODEL that the OMG nodes cannot use, because a wrong image is worse than an error."""
        if self.model.model is not base.model:
            raise ValueError("The LoRA loader of a character must use the same checkpoint as the sampler.")
        for name in ("object_patches", "injections", "hook_patches", "weight_wrapper_patches", "wrappers"):
            if _adds(getattr(self.model, name), getattr(base, name)):
                raise ValueError(f"The OMG nodes do not support what the loader of a character changes ({name}).")
        options = {key: value for key, value in self.model.model_options.items() if key != WRAPPER}
        if _adds(options, base.model_options):
            raise ValueError("The OMG nodes do not support what the loader of a character changes (model_options).")


def _contains(items, item):
    return any(item is other for other in items)


def _adds(new, old):
    """True when `new` has something that `old` does not have. A clone of a model copies only the dicts and lists."""
    if isinstance(new, dict) and isinstance(old, dict):
        return any(key not in old or _adds(value, old[key]) for key, value in new.items())
    if isinstance(new, list) and isinstance(old, list):
        return any(not _contains(old, item) for item in new)
    return new is not old


def tag(cond, character):
    """The same prompt, with this character."""
    return [[embedding, {**options, COND_KEY: character}] for embedding, options in cond]


def prompts(guider):
    """All the prompts of a sampler."""
    return [cond for group in guider.conds.values() for cond in group or []]


def rows_of(uuids, batch):
    """The batch rows of each prompt: {uuid: [row, ...]}. ComfyUI puts the same number of rows for each uuid."""
    size = batch // len(uuids)
    return {uuid: list(range(i * size, (i + 1) * size)) for i, uuid in enumerate(uuids)}


def take_rows(value, index, batch):
    """These rows of each tensor in the arguments of a model call. A tensor with one row is for the whole batch."""
    if isinstance(value, torch.Tensor):
        return value[index] if value.ndim and value.shape[0] == batch else value
    if isinstance(value, dict):
        return {key: take_rows(item, index, batch) for key, item in value.items()}
    if isinstance(value, list):
        return [take_rows(item, index, batch) for item in value]
    return value


class LoraLayer:
    """The new forward of one layer. It adds the LoRAs of each character to the rows of that character."""

    def __init__(self, module, rows):
        self.module, self.rows = module, rows  # rows: {Character: index tensor}, for the current model call
        self.base = module.forward
        self.adapters = {}  # {Character: [adapter, ...]}

    def __call__(self, x, *args, **kwargs):
        out = self.base(x, *args, **kwargs)
        for character, index in self.rows.items():
            for adapter in self.adapters.get(character, []):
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


def load_layers(base, characters, rows):
    """One LoraLayer for each layer of the model that a character changes with weight patches."""
    import comfy.model_management
    import comfy.utils
    from comfy.weight_adapter import WeightAdapterBase
    from comfy.weight_adapter.bypass import BypassForwardHook

    device = comfy.model_management.get_torch_device()
    layers = {}
    for character in characters:
        for key, (strength, adapter, strength_model, offset, function) in character.patches(base):
            if (
                not isinstance(adapter, WeightAdapterBase)
                or type(adapter).bypass_forward is not WeightAdapterBase.bypass_forward
                or strength_model != 1.0
                or offset is not None
                or function is not None
            ):
                raise ValueError(f"The OMG nodes do not support this kind of LoRA weight ({key}).")
            if any(name.endswith("dora_scale") for name in adapter.loaded_keys):
                raise ValueError("The OMG nodes do not support a DoRA. Use a LoRA with no DoRA weights.")
            name = key.removesuffix(".weight")
            if name not in layers:
                layers[name] = LoraLayer(comfy.utils.get_attr(base.model, name), rows)
            adapter = copy.copy(adapter)  # the loader keeps its own adapter, on the CPU
            BypassForwardHook(layers[name].module, adapter, strength)  # tells the adapter the layer type
            adapter.weights = tuple(w.to(device) if isinstance(w, torch.Tensor) else w for w in adapter.weights)
            layers[name].adapters.setdefault(character, []).append(adapter)
    return list(layers.values())


class CharacterLoras:
    """Sampler wrappers that use the LoRA of each prompt."""

    def __init__(self):
        self.character_of = {}  # {prompt uuid: Character}
        self.rows = {}  # {Character: index tensor}, for the current model call
        self.functions = {}  # {Character: the function that its loader runs around a model call}
        self.previous = None  # the same function of the base model, or None

    def add_to(self, model):
        self.previous = model.model_options.get(WRAPPER)
        model.set_model_unet_function_wrapper(self.split_call)
        model.add_wrapper_with_key(OUTER_SAMPLE, "omg_loras", self.sample)
        model.add_wrapper_with_key(DIFFUSION_MODEL, "omg_loras", self.model_call)

    def sample(self, executor, *args, **kwargs):
        guider = executor.class_obj
        base = guider.model_patcher
        self.character_of = {cond["uuid"]: cond[COND_KEY] for cond in prompts(guider) if COND_KEY in cond}
        self.functions = {}
        characters = list(dict.fromkeys(self.character_of.values()))  # each one once, in order
        for character in characters:
            character.check(base)
            function = character.model.model_options.get(WRAPPER)
            if function is not None and function is not self.previous:
                self.functions[character] = function
            elif not character.patches(base):
                raise ValueError("The MODEL of a character has no LoRA. Connect the output of a LoRA loader.")
        layers = load_layers(base, characters, self.rows) if characters else []
        with replaced_forwards(layers):
            return executor(*args, **kwargs)

    def split_call(self, apply_model, args):
        """One model call for each character with its own function, and one for all the other rows."""
        x, options = args["input"], args["c"]["transformer_options"]
        batch, uuids = x.shape[0], options["uuids"]
        groups = {}  # {Character or None: positions in uuids}
        for i, uuid in enumerate(uuids):
            character = self.character_of.get(uuid)
            groups.setdefault(character if character in self.functions else None, []).append(i)
        if list(groups) == [None]:
            return self.call(self.previous, apply_model, args)
        rows, out = rows_of(uuids, batch), None
        for character, positions in groups.items():
            # On the CPU: this index works for a tensor on any device, and ComfyUI keeps some prompt data on the CPU.
            index = torch.tensor([row for i in positions for row in rows[uuids[i]]])
            part = take_rows({**args, "c": {**args["c"], "transformer_options": None}}, index, batch)
            kinds = [args["cond_or_uncond"][i] for i in positions]
            part["cond_or_uncond"] = kinds
            part["c"]["transformer_options"] = {
                **options,
                "uuids": [uuids[i] for i in positions],
                "cond_or_uncond": kinds,
            }
            result = self.call(self.functions.get(character, self.previous), apply_model, part)
            if out is None:
                out = result.new_empty((batch, *result.shape[1:]))
            out[index] = result
        return out

    @staticmethod
    def call(function, apply_model, args):
        if function is None:
            return apply_model(args["input"], args["timestep"], **args["c"])
        return function(apply_model, args)

    def model_call(self, executor, x, timesteps, context, y, control, transformer_options, **kwargs):
        rows = {}
        for uuid, indexes in rows_of(transformer_options["uuids"], x.shape[0]).items():
            if uuid in self.character_of:
                rows.setdefault(self.character_of[uuid], []).extend(indexes)
        self.rows.update({character: torch.tensor(indexes, device=x.device) for character, indexes in rows.items()})
        try:
            return executor(x, timesteps, context, y, control, transformer_options, **kwargs)
        finally:
            self.rows.clear()
