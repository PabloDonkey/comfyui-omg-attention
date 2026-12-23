"""Build tools/omg_two_characters_api.json (ComfyUI API format).

The API file is for scripts and tests. Users load example_workflows/omg_two_characters.json (UI format).

Run: python3 tools/build_example.py. Edit the constants, not the JSON.
"""

import json
import pathlib

CHECKPOINT = "your_sdxl_checkpoint.safetensors"
SAM3 = "sam3.1_multiplex_fp16.safetensors"
LORA_A, LORA_B = "character_a.safetensors", "character_b.safetensors"
WORD_A, WORD_B = "knight", "wizard"  # SAM3 text prompts: the class word of each character
SCENE = "standing side by side, arm around shoulders, smile, full body, simple background"
GLOBAL = f"duo, a knight in silver armor and a wizard in a blue robe, {SCENE}"
PROMPT_A = f"character_a, knight, duo, {SCENE}"  # trigger word + class + scene
PROMPT_B = f"character_b, wizard, duo, {SCENE}"
NEGATIVE = "lowres, bad anatomy, bad hands, extra digits, fewer digits, worst quality, jpeg artifacts, watermark"
SEED, T_STAR, HIRES_DENOISE = 202, 0.3, 0.35
SAMPLER = {"steps": 20, "cfg": 5, "sampler_name": "euler_ancestral", "scheduler": "normal"}
HIRES_SAMPLER = {**SAMPLER, "steps": 12}  # at denoise 0.35, 20 steps give no visible gain

g = {}


def node(key, cls, **inputs):
    g[key] = {"class_type": cls, "inputs": inputs, "_meta": {"title": key}}
    return [key, 0]


def text(key, clip, t):
    return node(key, "CLIPTextEncode", clip=clip, text=t)


ck = "ckpt"
node(ck, "CheckpointLoaderSimple", ckpt_name=CHECKPOINT)
lat = node("latent", "EmptyLatentImage", width=896, height=1152, batch_size=1)
gp, gn = text("global +", [ck, 1], GLOBAL), text("global -", [ck, 1], NEGATIVE)

# Stage 1: global prompt, no LoRA. The store node records the steps.
node("omg store", "OMGAttentionStore", model=[ck, 0], start_percent=T_STAR)
node(
    "stage 1",
    "KSampler",
    model=["omg store", 0],
    positive=gp,
    negative=gn,
    latent_image=lat,
    seed=SEED,
    denoise=1.0,
    **SAMPLER,
)
node("stage 1 image", "VAEDecode", samples=["stage 1", 0], vae=[ck, 2])
node("save stage 1", "SaveImage", images=["stage 1 image", 0], filename_prefix="omg/stage1")

# Masks: SAM3 on the stage-1 image, holes closed, then made exclusive (character B wins where both claim a pixel).
node("sam3", "CheckpointLoaderSimple", ckpt_name=SAM3)
masks = {}
for tag, word in (("A", WORD_A), ("B", WORD_B)):
    node(
        f"sam3 {tag}",
        "SAM3_Detect",
        model=["sam3", 0],
        image=["stage 1 image", 0],
        threshold=0.4,
        refine_iterations=2,
        individual_masks=False,
        conditioning=text(f"sam3 text {tag}", ["sam3", 1], word),
    )
    node(f"grow {tag}", "GrowMask", mask=[f"sam3 {tag}", 0], expand=5, tapered_corners=True)
    masks[tag] = node(f"close {tag}", "GrowMask", mask=[f"grow {tag}", 0], expand=-5, tapered_corners=True)
masks["A"] = node(
    "mask A minus B", "MaskComposite", destination=masks["A"], source=masks["B"], x=0, y=0, operation="subtract"
)
for tag in ("A", "B"):
    node(f"mask image {tag}", "MaskToImage", mask=masks[tag])
    node(f"preview mask {tag}", "PreviewImage", images=[f"mask image {tag}", 0])

# Stage 2: same seed and latent. Global only before T*, then each LoRA in its mask, with the stage-1 attention injected.
node("omg inject", "OMGAttentionInject", model=[ck, 0], store=["omg store", 1], stage1=["stage 1", 0])
node("after T*", "ConditioningTimestepsRange", start_percent=T_STAR, end_percent=1.0)
chars = []
for tag, lora, prompt in (("A", LORA_A, PROMPT_A), ("B", LORA_B, PROMPT_B)):
    lora_node = f"lora {tag}"
    node(
        lora_node,
        "LoraLoader",
        model=[ck, 0],
        clip=[ck, 1],
        lora_name=lora,
        strength_model=1.0,
        strength_clip=1.0,
    )
    clip = [lora_node, 1]
    key = f"character {tag}"
    node(
        key,
        "OMGSetCharacterLora",
        model=[lora_node, 0],
        positive=text(f"{tag} +", clip, prompt),
        negative=text(f"{tag} -", clip, NEGATIVE),
    )
    chars.append(([key, 0], [key, 1], masks[tag]))


def conditioning(prefix, staged):
    common = {"strength": 1.0, "set_cond_area": "default"}
    prev = None
    if staged:
        prev = f"{prefix} global"
        node(
            prev, "PairConditioningSetProperties", positive_NEW=gp, negative_NEW=gn, timesteps=["after T*", 1], **common
        )
    for tag, (cp, cn, m) in zip(("A", "B"), chars, strict=True):
        inputs = dict(positive_NEW=cp, negative_NEW=cn, mask=m, **common)
        if staged:
            inputs["timesteps"] = ["after T*", 0]
        key = f"{prefix} {tag}"
        if prev is None:
            node(key, "PairConditioningSetProperties", **inputs)
        else:
            node(key, "PairConditioningSetPropertiesAndCombine", positive=[prev, 0], negative=[prev, 1], **inputs)
        prev = key
    key = f"{prefix} background"
    node(
        key,
        "PairConditioningSetDefaultCombine",
        positive=[prev, 0],
        negative=[prev, 1],
        positive_DEFAULT=gp,
        negative_DEFAULT=gn,
    )
    return [key, 0], [key, 1]


sp, sn = conditioning("stage 2", staged=True)
node(
    "stage 2",
    "KSampler",
    model=["omg inject", 0],
    positive=sp,
    negative=sn,
    latent_image=lat,
    seed=SEED,
    denoise=1.0,
    **SAMPLER,
)

# Hires: 1.5x, the same masked LoRAs for all steps, no injection.
hp, hn = conditioning("hires", staged=False)
node("upscale", "LatentUpscaleBy", samples=["stage 2", 0], upscale_method="bislerp", scale_by=1.5)
node("hires model", "OMGCharacterModel", model=[ck, 0])
node(
    "hires",
    "KSampler",
    model=["hires model", 0],
    positive=hp,
    negative=hn,
    latent_image=["upscale", 0],
    seed=SEED,
    denoise=HIRES_DENOISE,
    **HIRES_SAMPLER,
)
node("final image", "VAEDecode", samples=["hires", 0], vae=[ck, 2])
node("save final", "SaveImage", images=["final image", 0], filename_prefix="omg/final")

out = pathlib.Path(__file__).resolve().parent / "omg_two_characters_api.json"
out.write_text(json.dumps(g, indent=2) + "\n")
print("wrote", out, len(g), "nodes")
