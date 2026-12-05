# ComfyUI OMG Attention

Two character LoRAs (Low-Rank Adaptations) in one SDXL image, with no bleed between them.

This custom node adds the attention injection of the OMG paper to ComfyUI:
Kong et al. 2024, [OMG: Occlusion-friendly Personalized Multi-concept Generation in Diffusion Models](https://arxiv.org/abs/2403.10983).
The other parts of the method use ComfyUI core nodes.

## How it works

1. **Stage 1.** The model makes the image with the global prompt and no LoRA. This gives the pose and the layout. `OMG Attention Store` records the cross-attention maps.
2. **Masks.** SAM3 finds each character in the stage-1 image from a text prompt, for example "knight" and "wizard".
3. **Stage 2.** The model makes the image again, from the same seed and the same empty latent:
   - Before T* (30 % of the steps by default), only the global prompt is active. Stage 2 is then the same as stage 1.
   - After T*, each LoRA works only inside its own mask, with hook LoRAs and masked conditioning. ComfyUI blends the masked predictions at each step. This is equation 6 of the paper.
   - `OMG Attention Inject` puts the stage-1 maps back into the global pass. This is equation 7 of the paper. It keeps the layout of stage 1.
4. **Hires.** A 1.5× pass with the same masked LoRAs.

The inject patch finds the global pass by its attention keys. A LoRA pass has other keys, so it keeps its own attention.

## Install

Clone this repository into `ComfyUI/custom_nodes/`, then restart ComfyUI:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/PabloDonkey/comfyui-omg-attention
```

The node needs only `torch`, which ComfyUI already has.

## Nodes

| Node | Inputs | Output |
|---|---|---|
| OMG Attention Store | `model`, `start_percent` (T*, default 0.3) | the model for the stage-1 sampler, and the store |
| OMG Attention Inject | `model`, `store`, `stage1` (the stage-1 latent) | the model for the stage-2 sampler |

The `stage1` input makes ComfyUI run stage 1 before stage 2.

## Example workflow

`example_workflows/omg_two_characters_api.json` is one graph in the ComfyUI API format: stage 1, SAM3 masks, stage 2, and hires. Load it in ComfyUI, then change these values:

| Node | Value |
|---|---|
| `ckpt` | your SDXL checkpoint |
| `sam3` | your SAM3 checkpoint. It was tested with `sam3.1_multiplex_fp16.safetensors` |
| `hook A`, `hook B` | your two character LoRAs |
| `global +` | the scene: both characters, the pose, the background. No LoRA trigger words |
| `A +`, `B +` | the trigger word, the class, and the scene, for each character |
| `sam3 text A`, `sam3 text B` | the class word of each character, as SAM3 must find it in the stage-1 image |

To change the workflow, edit the constants in `tools/build_example.py`, then run `python3 tools/build_example.py`.

When it runs, the ComfyUI log shows a line like this:

```
[omg] injected 1960 of 1960 stored maps, 3920 passes kept their own attention
```

If fewer maps are injected than stored, the global pass of stage 2 is not the same as in stage 1. Check that both samplers use the same seed, latent, prompt, and sampler settings.

## Tips

- Generate a few stage-1 images first (the global prompt only) and choose the pose. Then run the full graph with that seed.
- Write the gender of each character in the global prompt, for example `(male knight), (female wizard)`. Without it, the base model can change it.
- Use the class word of each character as the SAM3 text. The masks must not overlap. The example subtracts mask B from mask A.

## Limits

- Stage 1 stores the maps on the CPU, about 250 MB for each step at 896×1152 for the prompt and the negative prompt. The node frees each map after it uses it.
- A run takes about 3 minutes on an RTX 5070 Ti (stage 1, stage 2, and hires).
- The paper uses T* = 35 of 50 DDIM steps. The default 0.3 follows the paper. It is not tuned for other samplers.
- Tested only with SDXL models.

## Tests

The tests need only `torch`:

```bash
pytest tests        # or: python -m unittest discover -s tests
ruff check . && ruff format --check .
```

## License

MIT. The method is from the OMG paper (Kong et al. 2024). Its code is at https://github.com/kongzhecn/OMG.
