"""The ComfyUI nodes."""

from .character_lora import CharacterLora, CharacterLoras, tag
from .omg_attention import Injector, Stage1Recorder, Store

CATEGORY = "omg"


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
                        "The node records the steps from here on.",
                    },
                ),
            }
        }

    RETURN_TYPES = ("MODEL", "OMG_STORE")
    FUNCTION = "run"
    CATEGORY = CATEGORY
    DESCRIPTION = "Stage 1: records the steps of the global prompt."

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")  # a new store for each run

    def run(self, model, start_percent):
        store = Store(model.get_model_object("model_sampling").percent_to_sigma(start_percent))
        model = model.clone()
        Stage1Recorder(store).add_to(model)
        return (model, store)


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
    CATEGORY = CATEGORY
    DESCRIPTION = "Stage 2: uses the character LoRAs, and puts the stage-1 attention into the global (no LoRA) pass."

    def run(self, model, store, stage1):
        model = model.clone()
        CharacterLoras().add_to(model)  # first: it must see the batch before Injector adds the stage-1 rows
        Injector(store).add_to(model)
        return (model,)


class OMGCharacterModel:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",)}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "run"
    CATEGORY = CATEGORY
    DESCRIPTION = "Uses the character LoRAs with no attention injection, for example in the hires pass."

    def run(self, model):
        model = model.clone()
        CharacterLoras().add_to(model)
        return (model,)


class OMGLoadCharacterLora:
    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths

        strength = {"default": 1.0, "min": -20.0, "max": 20.0, "step": 0.01}
        return {
            "required": {
                "clip": ("CLIP",),
                "lora_name": (folder_paths.get_filename_list("loras"),),
                "strength_model": ("FLOAT", strength),
                "strength_clip": ("FLOAT", strength),
            }
        }

    RETURN_TYPES = ("CLIP", "OMG_LORA")
    FUNCTION = "run"
    CATEGORY = CATEGORY
    DESCRIPTION = "Loads the LoRA of one character. Write the prompts of this character with the CLIP output."

    def run(self, clip, lora_name, strength_model, strength_clip):
        import comfy.lora
        import comfy.lora_convert
        import comfy.utils
        import folder_paths

        weights = comfy.utils.load_torch_file(folder_paths.get_full_path_or_raise("loras", lora_name), safe_load=True)
        key_map = comfy.lora.model_lora_keys_clip(clip.cond_stage_model, {})
        patches = comfy.lora.load_lora(comfy.lora_convert.convert_lora(weights), key_map, log_missing=False)
        if patches:  # many LoRAs do not change the text encoder
            clip = clip.clone()
            clip.add_patches(patches, strength_clip)
        return (clip, CharacterLora(lora_name, weights, strength_model))


class OMGSetCharacterLora:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"positive": ("CONDITIONING",), "negative": ("CONDITIONING",), "lora": ("OMG_LORA",)}}

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING")
    RETURN_NAMES = ("positive", "negative")
    FUNCTION = "run"
    CATEGORY = CATEGORY
    DESCRIPTION = (
        "Gives the LoRA to the prompts of one character. "
        "The sampler must use the model of OMG Attention Inject or OMG Character Model."
    )

    def run(self, positive, negative, lora):
        return (tag(positive, lora), tag(negative, lora))


NODE_CLASS_MAPPINGS = {
    "OMGAttentionStore": OMGAttentionStore,
    "OMGAttentionInject": OMGAttentionInject,
    "OMGCharacterModel": OMGCharacterModel,
    "OMGLoadCharacterLora": OMGLoadCharacterLora,
    "OMGSetCharacterLora": OMGSetCharacterLora,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "OMGAttentionStore": "OMG Attention Store",
    "OMGAttentionInject": "OMG Attention Inject",
    "OMGCharacterModel": "OMG Character Model",
    "OMGLoadCharacterLora": "OMG Load Character LoRA",
    "OMGSetCharacterLora": "OMG Set Character LoRA",
}
