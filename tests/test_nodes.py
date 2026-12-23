"""Tests for the sampler wrappers. They need only torch, not ComfyUI."""

import contextlib
import importlib.util
import io
import pathlib
import sys
import types
import unittest

import torch

# ComfyUI loads this folder as a package, so the tests do the same.
ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("omg", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
sys.modules["omg"] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sys.modules["omg"])

from omg.character_lora import (  # noqa: E402
    COND_KEY,
    WRAPPER,
    Character,
    CharacterLoras,
    LoraLayer,
    replaced_forwards,
    tag,
)
from omg.nodes import OMGAttentionInject, OMGAttentionStore, OMGCharacterModel, OMGSetCharacterLora  # noqa: E402
from omg.omg_attention import BLOCKS, Injector, Stage1Recorder, Store  # noqa: E402

HEADS, DIM = 2, 8
GLOBAL, NEGATIVE, CHARACTER = (torch.full((1, 5, 4), float(n)) for n in (1, 2, 3))


def cond(uuid, text, **options):
    return {"uuid": uuid, "cross_attn": text, **options}


def guider(conds):
    """The ComfyUI object that holds the prompts of a sampler."""
    groups = {"positive": [], "negative": []}
    for c in conds:
        groups["negative" if c["cross_attn"] is NEGATIVE else "positive"].append(c)
    return types.SimpleNamespace(conds=groups, model_patcher=None)


class Executor:
    """What ComfyUI gives to a wrapper: a call to the next function, and the guider."""

    def __init__(self, function, conds=()):
        self.function = function
        self.class_obj = guider(conds)

    def __call__(self, *args, **kwargs):
        return self.function(*args, **kwargs)


class Unet:
    """Records the batch of each model call. The output is the input, so the tests can follow the rows."""

    def __init__(self):
        self.calls = []

    def __call__(self, x, timesteps, context, y, control, transformer_options):
        self.calls.append(types.SimpleNamespace(x=x, timesteps=timesteps, context=context, y=y, control=control))
        return x


def controlnet(strength=1.0, hint=0.5, previous=None):
    """The parts of a ComfyUI ControlNet that the injector compares."""
    return types.SimpleNamespace(
        control_model="model",
        strength=strength,
        timestep_percent_range=(0.0, 1.0),
        cond_hint_original=torch.full((1, 3, 2, 2), hint),
        previous_controlnet=previous,
    )


def run_steps(wrapper, conds, steps, unet, split=False, control=None):
    """A sampler: `steps` is a list of (sigma, value of the latent). `split` gives each prompt its own model call.

    `control` makes the ControlNet data from the number of rows.
    """
    outputs = []

    def sampler():
        for sigma, value in steps:
            sigmas = torch.tensor([sigma])

            def predict(x, timestep, sigmas=sigmas):
                for group in [[c] for c in conds] if split else [conds]:
                    n = len(group)
                    options = {"sigmas": sigmas, "uuids": [c["uuid"] for c in group]}
                    context = torch.cat([c["cross_attn"] for c in group])
                    data = control(n) if control else None
                    x_n, sigmas_n = x.repeat(n, 1, 1, 1), sigmas.repeat(n)
                    outputs.append(wrapper.model_call(Executor(unet), x_n, sigmas_n, context, None, data, options))

            wrapper.predict(Executor(predict), torch.full((1, 4, 2, 2), value), sigmas)

    with contextlib.redirect_stdout(io.StringIO()):
        wrapper.sample(Executor(sampler, conds))
    return outputs


class AttentionInjectionTest(unittest.TestCase):
    STAGE1 = [(9.0, 0.1), (2.0, 0.2), (1.0, 0.3)]  # T* is at sigma 2

    def setUp(self):
        self.store = Store(sigma_start=2.0)
        run_steps(Stage1Recorder(self.store), [cond("p", GLOBAL), cond("n", NEGATIVE)], self.STAGE1, Unet())
        self.injector, self.unet = Injector(self.store), Unet()
        self.conds = [cond("p2", GLOBAL), cond("a", CHARACTER, **{COND_KEY: object()}), cond("n2", NEGATIVE)]

    def test_stage1_records_one_input_for_each_step_from_t_star(self):
        self.assertEqual([sigma for sigma, _ in self.store.inputs], [2.0, 1.0])
        self.assertEqual([tuple(x.shape) for _, x in self.store.inputs], [(1, 4, 2, 2)] * 2)
        self.assertAlmostEqual(float(self.store.inputs[1][1].mean()), 0.3, places=5)

    def test_stage1_records_once_when_comfyui_splits_the_batch(self):
        recorder = Stage1Recorder(Store(sigma_start=2.0))
        run_steps(recorder, [cond("p", GLOBAL), cond("n", NEGATIVE)], self.STAGE1, Unet(), split=True)
        self.assertEqual([sigma for sigma, _ in recorder.store.inputs], [2.0, 1.0])

    def test_two_steps_with_the_same_sigma_are_two_inputs(self):
        recorder = Stage1Recorder(Store(sigma_start=2.0))  # for example, the sampler "heun"
        run_steps(recorder, [cond("p", GLOBAL)], [(2.0, 0.1), (1.0, 0.2), (1.0, 0.3)], Unet())
        self.assertEqual([round(float(x.mean()), 1) for _, x in recorder.store.inputs], [0.1, 0.2, 0.3])

    def test_only_the_positive_global_prompt_runs_with_its_stage1_input(self):
        outputs = run_steps(self.injector, self.conds, [(9.0, 0.1), (2.0, 0.7), (1.0, 0.8)], self.unet)
        self.assertEqual([call.x.shape[0] for call in self.unet.calls], [3, 4, 4])  # nothing before T*
        last = self.unet.calls[-1]
        torch.testing.assert_close(last.x[3:], torch.full((1, 4, 2, 2), 0.3))
        torch.testing.assert_close(last.context[3:], GLOBAL)
        self.assertEqual(last.timesteps.shape[0], 4)
        torch.testing.assert_close(outputs[-1], torch.full((3, 4, 2, 2), 0.8))  # no stage-1 row in the output
        self.assertEqual(self.injector.summary(), "[omg] injected 2 of 2 steps")

    def test_injection_when_comfyui_splits_the_batch(self):
        run_steps(self.injector, self.conds, [(2.0, 0.7), (1.0, 0.8)], self.unet, split=True)
        self.assertEqual([call.x.shape[0] for call in self.unet.calls], [2, 1, 1] * 2)
        self.assertEqual(self.injector.summary(), "[omg] injected 2 of 2 steps")

    def test_other_steps_are_not_injected(self):
        run_steps(self.injector, self.conds, [(1.9, 0.7), (1.0, 0.8)], self.unet)
        self.assertEqual(self.injector.summary(), "[omg] injected 1 of 2 steps")

    def test_other_prompt_is_not_injected(self):
        run_steps(self.injector, [cond("x", CHARACTER)], [(2.0, 0.7), (1.0, 0.8)], self.unet)
        self.assertEqual(self.injector.summary(), "[omg] injected 0 of 2 steps")

    def test_attention_uses_the_stage1_map(self):
        q, k, v = (torch.randn(3, n, HEADS * DIM) for n in (6, 5, 5))
        k[2], v[2] = k[0], v[0]  # row 2 is the stage-1 pass of row 0: the same text
        self.injector.swap = (torch.tensor([0]), torch.tensor([2]))
        out = self.injector.attention(q, k, v, {"n_heads": HEADS})

        def heads(t):
            return t.view(3, -1, HEADS, DIM).transpose(1, 2)

        maps = (heads(q) @ heads(k).transpose(-1, -2) * DIM**-0.5).softmax(-1)
        maps[0] = maps[2]  # equation 7 of the paper
        expected = (maps @ heads(v)).transpose(1, 2).reshape(q.shape)
        torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)

    def test_stage1_rows_get_the_controlnet_data_of_their_global_prompt(self):
        def control(rows):
            residual = torch.arange(float(rows)).view(rows, 1, 1, 1)
            return {"input": [residual, None], "middle": [torch.ones(1, 1, 1, 1)], "output": []}

        run_steps(self.injector, self.conds, [(2.0, 0.7)], self.unet, control=control)
        data = self.unet.calls[0].control
        self.assertEqual(data["input"][0].flatten().tolist(), [0, 1, 2, 0])  # row 0 is the positive global prompt
        self.assertIsNone(data["input"][1])
        self.assertEqual(data["middle"][0].shape[0], 1)  # one row for the whole batch
        self.assertEqual(data["output"], [])

    def start_with_controlnet(self, stage1, stage2):
        store = Store(sigma_start=2.0)
        Stage1Recorder(store).start(guider([cond("p", GLOBAL, **stage1)]))
        Injector(store).start(guider([cond("p2", GLOBAL, **stage2)]))

    def test_the_same_controlnet_in_both_stages_is_correct(self):
        self.start_with_controlnet({"control": controlnet()}, {"control": controlnet()})
        self.start_with_controlnet({}, {})

    def test_a_different_controlnet_gives_a_clear_error(self):
        one = {"control": controlnet()}
        for other in (
            {},
            {"control": controlnet(strength=0.5)},
            {"control": controlnet(hint=0.1)},
            {"control": controlnet(previous=controlnet())},
        ):
            for stages in ((one, other), (other, one)):
                with self.subTest(stages=stages), self.assertRaisesRegex(ValueError, "same ControlNet"):
                    self.start_with_controlnet(*stages)

    def test_hook_loras_give_a_clear_error(self):
        with self.assertRaisesRegex(ValueError, "hook LoRAs"):
            run_steps(self.injector, [cond("a", CHARACTER, hooks=object())], [], self.unet)


class AddOne:
    """An adapter that adds its value."""

    def __init__(self, value):
        self.value = value

    def h(self, x, base):
        return torch.full_like(base, self.value)

    def g(self, y):
        return y


class CharacterLoraTest(unittest.TestCase):
    def test_each_lora_changes_only_its_rows(self):
        a, b = Character(FakeModel()), Character(FakeModel())
        loras = CharacterLoras()
        loras.character_of = {"a+": a, "a-": a, "b+": b}
        module = torch.nn.Linear(4, 4, bias=False)
        layer = LoraLayer(module, loras.rows)
        layer.adapters = {a: [AddOne(1.0), AddOne(2.0)], b: [AddOne(10.0)]}  # two LoRA loaders in a chain for a
        x = torch.zeros(4, 3, 4)
        options = {"uuids": ["a+", "global", "b+", "a-"]}
        with torch.no_grad(), replaced_forwards([layer]):
            out = loras.model_call(Executor(lambda x, *_: module(x)), x, None, None, None, None, options)
        self.assertEqual(out[:, 0, 0].tolist(), [3.0, 0.0, 10.0, 3.0])
        self.assertEqual(loras.rows, {})

    def split(self, loras, uuids):
        """Run one model call with one row for each prompt. Returns the output and the prompts of each call."""
        calls = []

        def apply_model(x, sigma, c_crossattn, control, transformer_options):
            n = x.shape[0]
            self.assertEqual([len(sigma), len(c_crossattn), len(control["input"][0])], [n] * 3)
            self.assertEqual(len(transformer_options["cond_or_uncond"]), n)
            calls.append(transformer_options["uuids"])
            return x.clone()

        rows = torch.arange(float(len(uuids))).view(-1, 1)
        kinds = [0] * len(uuids)
        c = {"c_crossattn": rows, "control": {"input": [rows]}}
        c["transformer_options"] = {"uuids": uuids, "cond_or_uncond": kinds}
        args = {"input": rows, "timestep": rows[:, 0], "c": c, "cond_or_uncond": kinds}
        return loras.split_call(apply_model, args)[:, 0].tolist(), calls

    def test_a_loader_function_runs_only_around_its_own_character(self):
        def add_100(apply_model, args):
            return apply_model(args["input"], args["timestep"], **args["c"]) + 100

        a, b = Character(FakeModel()), Character(FakeModel())
        loras = CharacterLoras()
        loras.character_of, loras.functions = {"a+": a, "a-": a, "b+": b}, {a: add_100}
        out, calls = self.split(loras, ["a+", "global", "b+", "a-"])
        self.assertEqual(out, [100, 1, 2, 103])
        self.assertEqual(calls, [["a+", "a-"], ["global", "b+"]])

    def test_one_call_when_no_loader_has_a_function(self):
        out, calls = self.split(CharacterLoras(), ["global", "a+"])
        self.assertEqual((out, calls), ([0, 1], [["global", "a+"]]))

    def test_patches_of_the_base_model_are_not_patches_of_the_character(self):
        base = FakeModel()
        style, own = (1.0, "style"), (1.0, "own")
        base.patches = {"layer.weight": [style]}
        model = base.clone()
        model.patches["layer.weight"].append(own)
        self.assertEqual(Character(model).patches(base), [("layer.weight", own)])

    def test_a_character_model_that_cannot_work_gives_a_clear_error(self):
        base = FakeModel()
        Character(base.clone()).check(base)
        other = base.clone()
        other.model = object()
        changed = base.clone()
        changed.object_patches["model_sampling"] = object()
        patched = base.clone()
        patched.model_options["transformer_options"]["patches"] = {}
        for model, message in ((other, "same checkpoint"), (changed, "object_patches"), (patched, "model_options")):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                Character(model).check(base)

    def test_a_character_with_no_lora_gives_a_clear_error(self):
        base = FakeModel()
        executor = Executor(lambda: None, [cond("a", CHARACTER, **{COND_KEY: Character(base.clone())})])
        executor.class_obj.model_patcher = base
        with self.assertRaisesRegex(ValueError, "has no LoRA"):
            CharacterLoras().sample(executor)

    def test_forwards_come_back_after_an_error(self):
        module, other = torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)
        other.forward = previous = object()  # another custom node changed this layer before
        with self.assertRaises(RuntimeError), replaced_forwards([LoraLayer(m, {}) for m in (module, other)]):
            raise RuntimeError
        self.assertNotIn("forward", vars(module))
        self.assertNotIn("comfy_force_forward", vars(module))
        self.assertIs(other.forward, previous)

    def test_tag_does_not_change_the_input(self):
        lora, prompt = object(), [[GLOBAL, {"pooled_output": 1}]]
        self.assertEqual(tag(prompt, lora)[0][1], {"pooled_output": 1, COND_KEY: lora})
        self.assertEqual(prompt[0][1], {"pooled_output": 1})


class FakeModel:
    """The parts of a ComfyUI model patcher that the nodes use."""

    def __init__(self):
        self.model = "weights"
        self.added, self.blocks = [], []
        self.patches, self.object_patches, self.injections = {}, {}, {}
        self.hook_patches, self.weight_wrapper_patches, self.wrappers = {}, {}, {}
        self.model_options = {"transformer_options": {}}

    def clone(self):
        new = FakeModel()
        new.model = self.model
        new.patches = {key: list(patches) for key, patches in self.patches.items()}
        new.model_options = {
            **self.model_options,
            "transformer_options": dict(self.model_options["transformer_options"]),
        }
        return new

    def set_model_unet_function_wrapper(self, function):
        self.model_options[WRAPPER] = function

    def get_model_object(self, name):
        return types.SimpleNamespace(percent_to_sigma=lambda percent: 10 * (1 - percent))

    def add_wrapper_with_key(self, kind, key, wrapper):
        self.added.append((kind, key))

    def set_model_attn2_replace(self, patch, name, number):
        self.blocks.append((name, number))


class NodesTest(unittest.TestCase):
    def test_store_node(self):
        model, store = OMGAttentionStore().run(FakeModel(), 0.3)
        self.assertAlmostEqual(store.sigma_start, 7.0)
        self.assertEqual({key for _, key in model.added}, {"omg_record"})

    def test_inject_node_adds_the_loras_before_the_injection(self):
        source = FakeModel()
        (model,) = OMGAttentionInject().run(source, Store(1.0), None)
        keys = [key for kind, key in model.added if kind == "diffusion_model"]
        self.assertEqual(keys, ["omg_loras", "omg_inject"])
        self.assertEqual(model.blocks, BLOCKS)
        self.assertEqual(source.added, [])

    def test_character_model_node(self):
        (model,) = OMGCharacterModel().run(FakeModel())
        self.assertEqual({key for _, key in model.added}, {"omg_loras"})
        self.assertEqual(model.blocks, [])

    def test_set_lora_node(self):
        model = FakeModel()
        positive, negative = OMGSetCharacterLora().run(model, [[GLOBAL, {}]], [[NEGATIVE, {}]])
        self.assertIs(positive[0][1][COND_KEY].model, model)
        self.assertIs(negative[0][1][COND_KEY], positive[0][1][COND_KEY])


if __name__ == "__main__":
    unittest.main()
