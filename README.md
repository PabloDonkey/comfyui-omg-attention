# ComfyUI OMG Attention

![Three images of a bear and a donkey: the pose with no LoRA, one mask for each character, and the result with two LoRAs](images/example.jpg)

Two character LoRAs (Low-Rank Adaptations) in one SDXL image, with no bleed between them.

This custom node adds the attention injection of the OMG paper to ComfyUI:
Kong et al. 2024, [OMG: Occlusion-friendly Personalized Multi-concept Generation in Diffusion Models](https://arxiv.org/abs/2403.10983).
The other parts of the method use ComfyUI core nodes.

## Example

The image at the top shows both steps:

- **Step 1** makes the pose from the scene prompt. The bear and the donkey are generic, because no LoRA is active.
- **Step 2** makes the image again with the same seed. The donkey LoRA works only in the red mask, and the bear LoRA works only in the blue mask. The pose stays the same.

SAM3 made these masks. The small errors in them did not spoil the result. The prints on the two hoodies were removed from the result image afterwards.

### Example with OpenPose

![Three images: a pose image with two skeletons, a donkey and a rat in that pose with no LoRA, and the result with two LoRAs](images/example_openpose.jpg)

Here, a pose image and a ControlNet set the pose. ControlNet is a second model that guides the image. In step 1, the two generic characters take the pose of the skeletons: one waves, and the other has both hands on the hips. In step 2, each LoRA changes only its own character, and the bodies stay in place. The pose is a guide, not a strict rule: in the pose image, the donkey's other arm hangs down, but in the result that hand is on the hip. To try it, open the workflow `omg_two_characters_sam3_openpose`.

## How it works

1. **Stage 1.** The model makes the image with the global prompt and no LoRA. This gives the pose and the layout. `OMG Attention Store` records the steps.
2. **Masks.** Each character needs a mask. You paint the masks by hand, or SAM3 makes them from a text prompt.
3. **Stage 2.** The model makes the image again, from the same seed and the same empty latent:
   - Before T* (30 % of the steps by default), only the global prompt is active. Stage 2 is then the same as stage 1.
   - After T*, each LoRA works only inside its own mask, with masked conditioning. ComfyUI blends the masked predictions at each step. This is equation 6 of the paper.
   - `OMG Attention Inject` uses the stage-1 attention maps in the global pass, for the positive prompt only. This is equation 7 of the paper. It keeps the layout of stage 1.
4. **Hires.** A 1.5× pass with the same masked LoRAs.

Two things keep the memory use low:

- **The LoRAs do not change the model weights.** Each layer adds the LoRA result only for the prompts of that character. So ComfyUI needs only one copy of the model, and dynamic VRAM (video memory) stays on. ComfyUI hook LoRAs need a second copy.
- **The attention maps are not saved.** They would use about 7 GB. The node saves only the small model input of each step, and runs stage 1 again next to stage 2, in the same batch. This gives the same maps.

## Requirements

- ComfyUI. The node was tested with version 0.48.1.
- An SDXL checkpoint. The node was tested only with SDXL models.
- Two character LoRAs for that checkpoint.
- Optional: SAM3, to make the masks from text. It needs ComfyUI v0.20.0 or newer. Download [sam3.1_multiplex_fp16.safetensors](https://huggingface.co/Comfy-Org/sam3.1/resolve/main/checkpoints/sam3.1_multiplex_fp16.safetensors) from Hugging Face and put it in `ComfyUI/models/checkpoints/`.
- Optional: a ControlNet model, to set the pose. The OpenPose example was tested with [diffusion_pytorch_model_promax.safetensors](https://huggingface.co/xinsir/controlnet-union-sdxl-1.0/resolve/main/diffusion_pytorch_model_promax.safetensors) from Hugging Face. Put it in `ComfyUI/models/controlnet/`.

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
| OMG Set Character LoRA | `model` (the output of a LoRA loader), `positive`, `negative` | the same prompts, with the LoRA |
| OMG Character Model | `model` | the model for a sampler with character LoRAs and no injection, such as the hires pass |

The `stage1` input makes ComfyUI run stage 1 before stage 2.

### LoRA loaders

The LoRA of a character comes from a normal LoRA loader, not from an OMG node:

1. Connect the checkpoint to the loader, for example **Load LoRA**.
2. Connect the `MODEL` output of the loader to **OMG Set Character LoRA**.
3. Write the prompts of the character with the `CLIP` output of the loader. If the loader has no `CLIP` output, use the `CLIP` of the checkpoint.

To give two LoRAs to one character, put two loaders in a chain.

A T-LoRA (timestep-dependent LoRA) uses only a part of its weights when the image has much noise. Its loader runs a function around each model call. The node then gives each of these characters its own model call.

## Example workflows

| Workflow | Masks |
|---|---|
| `omg_two_characters` | you paint them in the ComfyUI mask editor. No other model is necessary |
| `omg_two_characters_sam3` | SAM3 makes them from one or two words for each character |
| `omg_two_characters_sam3_openpose` | the same as `omg_two_characters_sam3`. An OpenPose image also sets the pose of both characters |

To open a workflow, use one of these ways:

- In ComfyUI, open **Templates**, then **comfyui-omg-attention**, then the workflow.
- Or drag the file from the `example_workflows` folder onto the ComfyUI page.

Each workflow has two groups. A note in each group gives the steps. The nodes to change are red.

### Step 1: find a pose

1. Select your checkpoint.
2. Write the scene: both characters, the pose, the background. Do not write LoRA trigger words, or the fur, hair, or skin colors of your characters.
3. Click **Run**. If you do not like the pose, change **Seed** and run again.

In the OpenPose workflow, also select the ControlNet model and load an image with two skeletons in **Pose image**. You can use [the example](images/openpose_two_characters.png). To make one from a photo, use a pose preprocessor, for example **DWPose Estimator** from [comfyui_controlnet_aux](https://github.com/Fannovel16/comfyui_controlnet_aux).

Step 1 is fast, because step 2 is off when you open the workflow.

### Step 2: add the two characters

1. Make the masks:
   - **Painted masks:** copy the image from step 1 with **Copy (Clipspace)**. Paste it into **Mask A** and **Mask B** with **Paste (Clipspace)**. Then right-click each one, select **Open in MaskEditor**, make **Thickness** larger, and paint one character.
   - **SAM3:** write one or two words for each character in **Find A** and **Find B**, for example `knight`.
2. Select your two LoRAs.
3. In **Prompt A** and **Prompt B**, replace `character_a` and `character_b` with the trigger words of your LoRAs. If you keep the placeholder words, the LoRAs have almost no effect.
4. Right-click the title of the group **Step 2**, then select **Set Group Nodes to Always**.
5. Click **Run**.

Do not change the seed, the scene prompt, or the sampler settings between step 1 and step 2. Step 1 runs again with step 2, because its recorded steps are only in memory.

When it runs, the ComfyUI log shows a line like this:

```
[omg] injected 14 of 14 steps
```

The node prints this line once, when stage 2 is done. If the first number is smaller, stage 2 does not have the same steps or the same global prompt as stage 1. Check that the step 1 and step 2 samplers have the same latent, prompt, and settings.

## Tips

- The OpenPose workflow has the ControlNet connected. To add ControlNet to another workflow, put one **Apply ControlNet** node after the scene prompt and its negative prompt. Connect its two outputs to **Step 1 sampler**, **stage 2 global**, and **stage 2 background**. The character prompts do not need it. If the two steps do not have the same ControlNet, the node gives an error.
- Write a color only when the LoRA does not set it, for example for clothes. Do not write the fur, hair, or skin colors of your characters. In step 1 the base model would draw these colors, and the LoRAs start after 30 % of the steps, so they can be too late to correct them. In our tests, the traits of the characters were much stronger with no fur colors in the scene prompt.
- Write the gender of each character in the scene prompt, for example `(male knight), (female wizard)`. Without it, the base model can change it.
- The masks can touch. Where they overlap, character B wins, because the workflow subtracts mask B from mask A.

## Limits

- Memory: on a PC with 32 GB of RAM and an RTX 5070 Ti (16 GB), ComfyUI used about 11 GB of RAM with the SAM3 workflow, and up to 15 GB of GPU memory.
- Time on that PC, with the SAM3 workflow: about 100 seconds for the first run, which loads the models from a hard disk, and about 40 seconds for the next runs.
- LoRAs: tested with standard LoRAs and with T-LoRAs. DoRAs (LoRAs with an extra magnitude weight) give an error. A loader that changes the model in another way also gives an error.
- T-LoRA time: step 2 took about 15 seconds instead of 11 seconds, because each character has its own model call.
- ControlNet: tested with one OpenPose ControlNet. The layout copy is not exact with ControlNet, because the node uses the stage 2 ControlNet data for the stage 1 rows. In the tests, the characters kept their pose.
- ControlNet memory: on the same PC, one SDXL ControlNet increased the RAM use from about 11 GB to about 16 GB.
- Older workflows use ComfyUI hook LoRAs, or the node **OMG Load Character LoRA**, which does not exist now. Open the new example workflow.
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
