# ComfyUI OMG Attention

Two character LoRAs (Low-Rank Adaptations) in one SDXL image, with no bleed between them.

This custom node adds the attention injection of the OMG paper to ComfyUI:
Kong et al. 2024, [OMG: Occlusion-friendly Personalized Multi-concept Generation in Diffusion Models](https://arxiv.org/abs/2403.10983).
The other parts of the method use ComfyUI core nodes.

## Example

| Step 1: the pose, with no LoRA | Step 2: one mask for each character | Step 2: the result, with two LoRAs |
|---|---|---|
| ![A brown bear and a grey donkey in hoodies, side by side](images/step1_pose.jpg) | ![The same image, with the bear mask in blue and the donkey mask in red](images/step2_masks.jpg) | ![The same pose, with a red bear and the donkey character](images/step2_result.jpg) |

- **Step 1** makes the pose from the scene prompt. The bear and the donkey are generic, because no LoRA is active.
- **Step 2** makes the image again with the same seed. The donkey LoRA works only in the red mask, and the bear LoRA works only in the blue mask. The pose stays the same.

SAM3 made these masks. The small errors in them did not spoil the result. The prints on the two hoodies were removed from the result image afterwards.

## How it works

1. **Stage 1.** The model makes the image with the global prompt and no LoRA. This gives the pose and the layout. `OMG Attention Store` records the cross-attention maps.
2. **Masks.** Each character needs a mask. You paint the masks by hand, or SAM3 makes them from a text prompt.
3. **Stage 2.** The model makes the image again, from the same seed and the same empty latent:
   - Before T* (30 % of the steps by default), only the global prompt is active. Stage 2 is then the same as stage 1.
   - After T*, each LoRA works only inside its own mask, with hook LoRAs and masked conditioning. ComfyUI blends the masked predictions at each step. This is equation 6 of the paper.
   - `OMG Attention Inject` puts the stage-1 maps back into the global pass. This is equation 7 of the paper. It keeps the layout of stage 1.
4. **Hires.** A 1.5× pass with the same masked LoRAs.

The inject patch finds the global pass by its attention keys. A LoRA pass has other keys, so it keeps its own attention.

## Requirements

- ComfyUI. The node was tested with version 0.48.1.
- An SDXL checkpoint. The node was tested only with SDXL models.
- Two character LoRAs for that checkpoint.
- Optional: SAM3, to make the masks from text. It needs ComfyUI v0.20.0 or newer. Download [sam3.1_multiplex_fp16.safetensors](https://huggingface.co/Comfy-Org/sam3.1/resolve/main/checkpoints/sam3.1_multiplex_fp16.safetensors) from Hugging Face and put it in `ComfyUI/models/checkpoints/`.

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

## Example workflows

| Workflow | Masks |
|---|---|
| `omg_two_characters` | you paint them in the ComfyUI mask editor. No other model is necessary |
| `omg_two_characters_sam3` | SAM3 makes them from one or two words for each character |

To open a workflow, use one of these ways:

- In ComfyUI, open **Templates**, then **comfyui-omg-attention**, then the workflow.
- Or drag the file from the `example_workflows` folder onto the ComfyUI page.

Each workflow has two groups. A note in each group gives the steps. The nodes to change are red.

### Step 1: find a pose

1. Select your checkpoint.
2. Write the scene: both characters, the pose, the background. Do not write LoRA trigger words.
3. Click **Run**. If you do not like the pose, change **Seed** and run again.

Step 1 is fast, because step 2 is off when you open the workflow.

### Step 2: add the two characters

1. Make the masks:
   - **Painted masks:** copy the image from step 1 with **Copy (Clipspace)**. Paste it into **Mask A** and **Mask B** with **Paste (Clipspace)**. Then right-click each one, select **Open in MaskEditor**, make **Thickness** larger, and paint one character.
   - **SAM3:** write one or two words for each character in **Find A** and **Find B**, for example `knight`.
2. Select your two LoRAs.
3. In **Prompt A** and **Prompt B**, replace `character_a` and `character_b` with the trigger words of your LoRAs. If you keep the placeholder words, the LoRAs have almost no effect.
4. Right-click the title of the group **Step 2**, then select **Set Group Nodes to Always**.
5. Click **Run**.

Do not change the seed, the scene prompt, or the sampler settings between step 1 and step 2. Step 1 runs again with step 2, because the attention maps are only in memory.

When it runs, the ComfyUI log shows a line like this:

```
[omg] injected 1960 of 1960 stored maps, 3920 passes kept their own attention
```

The node prints this line once, when stage 2 is done. If fewer maps are injected than stored, the global pass of stage 2 is not the same as in stage 1. Check that the step 1 and step 2 samplers have the same latent, prompt, and settings.

## Tips

- Write the gender of each character in the scene prompt, for example `(male knight), (female wizard)`. Without it, the base model can change it.
- The masks can touch. Where they overlap, character B wins, because the workflow subtracts mask B from mask A.

## Limits

- Stage 1 stores the maps on the CPU, about 250 MB for each step at 896×1152 for the prompt and the negative prompt. The node frees each map after it uses it.
- Memory: on a PC with 32 GB of RAM and an RTX 5070 Ti (16 GB), ComfyUI used about 24 GB of RAM and almost all of the GPU memory.
- Time on that PC, with the SAM3 workflow: about 170 seconds for the first run, which loads the models from a hard disk, and 70 to 90 seconds for the next runs.
- The paper uses T* = 35 of 50 DDIM steps. The default 0.3 follows the paper. It is not tuned for other samplers.
- Tested only with SDXL models.

## Tests

The tests need only `torch`:

```bash
python -m unittest discover -s tests
ruff check . && ruff format --check .
```

`tools/build_example.py` writes `tools/omg_two_characters_api.json`, the SAM3 workflow in the ComfyUI API format, for scripts. To change it, edit the constants in the script, then run `python3 tools/build_example.py`.

## License

MIT. The method is from the OMG paper (Kong et al. 2024). Its code is at https://github.com/kongzhecn/OMG.
