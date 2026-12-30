"""PAN 2 through Forge Neo's own loader on CPU: detection, the DiT loaded by the loader's branch, the text encoder built
without the vision tower, the extra files put where the model expects them, the default negative prompt, and the
first frame stacked onto the latent with its guidance rule."""

import sys
import unittest
from types import SimpleNamespace
from unittest import mock

from forge_env import FIXTURES, FORGE, headers, layout_problems

if FORGE:
    import huggingface_guess
    import torch
    from backend import loader
    from backend.operations import using_forge_operations

    from forge_pan2 import integration, negative
    from forge_pan2.native import (
        detect,
        engine,
        model,
        patches,
        text_engine,
        transformer,
        vae,
    )
    from forge_pan2.native.forge_dit import ForgePAN2

    patches.apply()


def tiny_checkpoint():
    reference = torch.load(FIXTURES / "pan2_dit_tiny_reference.pt", weights_only=False)
    return reference, {f"model.diffusion_model.{k}": v.clone() for k, v in reference["state_dict"].items()}


@unittest.skipUnless(FORGE, "needs a Forge Neo checkout (PAN2_FORGE_DIR)")
class LoaderTests(unittest.TestCase):
    def test_a_pan2_dit_is_guessed_as_pan2(self):
        reference, sd = tiny_checkpoint()
        guess = huggingface_guess.guess(sd)
        self.assertIsInstance(guess, model.PAN2)
        self.assertEqual(guess.unet_config["num_layers"], reference["config"]["num_layers"])
        self.assertEqual(guess.unet_config["in_channels"], reference["config"]["in_channels"])

    def test_the_loader_builds_the_dit_and_it_runs(self):
        reference, sd = tiny_checkpoint()
        guess = huggingface_guess.guess(sd)
        guess.unet_config.update({"rope_axes_dim": reference["config"]["rope_axes_dim"]})
        dit_sd = {k[len("model.diffusion_model."):]: v for k, v in sd.items()}
        dit = loader.load_huggingface_component(guess, "transformer", "diffusers", "PAN2Transformer3DModel", model.CONFIG_DIR, dit_sd)
        self.assertIsInstance(dit, ForgePAN2)
        case = reference["cases"][0]
        latent, condition = case["x"][:, :4], case["x"][:, 4:]
        dit.condition = condition
        with torch.no_grad():
            out = dit(latent.to(dit.computation_dtype), case["timestep"], case["context"].to(dit.computation_dtype))
        torch.testing.assert_close(out.float(), case["out"], rtol=1e-4, atol=1e-4)

    def test_text_to_video_stacks_zeros(self):
        reference, _ = tiny_checkpoint()
        with using_forge_operations(device=torch.device("cpu"), dtype=torch.float32):
            dit = ForgePAN2(**reference["config"])
        x = torch.randn(2, 4, 3, 4, 6)
        cond = dit.conditioning(x)
        self.assertEqual(tuple(cond.shape), (2, 5, 3, 4, 6))
        self.assertEqual(cond.abs().sum().item(), 0.0)

    def test_a_first_frame_of_another_size_is_refused(self):
        reference, _ = tiny_checkpoint()
        with using_forge_operations(device=torch.device("cpu"), dtype=torch.float32):
            dit = ForgePAN2(**reference["config"])
        dit.condition = torch.zeros(1, 5, 3, 4, 4)
        with self.assertRaisesRegex(RuntimeError, "first frame"):
            dit.conditioning(torch.zeros(1, 4, 3, 4, 6))


@unittest.skipUnless(FORGE, "needs a Forge Neo checkout (PAN2_FORGE_DIR)")
class FastPAN2Tests(unittest.TestCase):
    """FastPAN2 through the loader, and Forge's sampler on its grid."""

    def checkpoint(self):
        reference = torch.load(FIXTURES / "pan2_fast_tiny_reference.pt", weights_only=False)
        return reference, {f"model.diffusion_model.{k}": v.clone() for k, v in reference["state_dict"].items()}

    def test_the_loader_builds_fastpan2_and_it_runs(self):
        reference, sd = self.checkpoint()
        guess = huggingface_guess.guess(sd)
        self.assertIsInstance(guess, model.PAN2)
        self.assertTrue(detect.is_fast(guess.unet_config))
        guess.unet_config.update({"rope_axes_dim": reference["config"]["rope_axes_dim"]})
        dit_sd = {k[len("model.diffusion_model."):]: v for k, v in sd.items()}
        dit = loader.load_huggingface_component(guess, "transformer", "diffusers", "PAN2Transformer3DModel", model.CONFIG_DIR, dit_sd)
        self.assertFalse(any("to_gate_compress" in name for name, _ in dit.named_parameters()))
        case = reference["cases"][1]
        dit.condition = case["x"][:, 4:]
        with torch.no_grad():
            out = dit(case["x"][:, :4].to(dit.computation_dtype), case["timestep"], case["context"].to(dit.computation_dtype),
                      transformer_options={"sampling_sigmas": case["sigmas"]})
        torch.testing.assert_close(out.float(), case["out"], rtol=1e-4, atol=1e-4)

    def test_simple_at_8_steps_samples_every_fourth_grid_point(self):
        def simple_scheduler(n, inner_model):
            # Forge's modules/sd_schedulers.py simple_scheduler (the module needs Forge's options to import)
            ss = len(inner_model.sigmas) / n
            return torch.FloatTensor([float(inner_model.sigmas[-(1 + int(x * ss))]) for x in range(n)] + [0.0])

        _, sd = self.checkpoint()
        guess = huggingface_guess.guess(sd)
        grid = transformer.pdd_grid(32)
        predictor = engine.PDDPrediction(guess, grid)
        predictor.set_parameters(shift=3.0)  # the Shift slider: no effect on the grid
        sigmas = simple_scheduler(8, predictor)
        torch.testing.assert_close(sigmas, torch.tensor(grid[::4], dtype=torch.float32))
        # the model is handed the sigma itself (times 1000), which its timestep table and heads read, as in ComfyUI
        self.assertAlmostEqual(float(predictor.timestep(torch.tensor(grid[12]))), grid[12] * 1000, places=3)


@unittest.skipUnless(FORGE, "needs a Forge Neo checkout (PAN2_FORGE_DIR)")
class TextEncoderTests(unittest.TestCase):
    def test_published_text_encoders_fill_the_model_without_vision(self):
        h = headers()
        with using_forge_operations(device=torch.device("meta"), dtype=torch.bfloat16):
            te = text_engine.PAN2TextModel({})
        self.assertFalse(hasattr(te, "visual"))
        for name in ("IFM/PAN2 text_encoder", "PAN2_qwen3_5_int8_convrot.safetensors", "PAN2_qwen3_5_nvfp4.safetensors",
                     "qwen3.5_9b_int8_convrot.safetensors"):
            with self.subTest(name):
                tensors = h[name]["tensors"]
                # each key where the extension puts it, mapped back to its name in the file (bare or vision-language)
                placed = patches.text_encoder_keys({k: k for k in tensors})
                described = {k: tensors[original] for k, original in placed.items()}
                self.assertEqual(layout_problems(te, described), [])

    def test_vision_language_layout_is_read_too(self):
        asd = {"model.language_model.layers.0.linear_attn.A_log": 1, "model.language_model.norm.weight": 2,
               "model.visual.blocks.0.attn.qkv.weight": 3, "lm_head.weight": 4, "mtp.fc.weight": 5}
        self.assertTrue(patches.is_text_encoder(asd))
        self.assertEqual(patches.text_encoder_keys(asd), {"model.layers.0.linear_attn.A_log": 1, "model.norm.weight": 2})


@unittest.skipUnless(FORGE, "needs a Forge Neo checkout (PAN2_FORGE_DIR)")
class ExtraFileTests(unittest.TestCase):
    def guess(self):
        _, sd = tiny_checkpoint()
        return huggingface_guess.guess(sd), sd

    def test_text_encoder_file_goes_under_the_text_prefix(self):
        guess, sd = self.guess()
        asd = {"layers.0.linear_attn.A_log": torch.zeros(1), "embed_tokens.weight": torch.zeros(2, 2)}
        sd = loader.replace_state_dict(sd, asd, guess, "te.safetensors")
        self.assertIn(model.TEXT_PREFIX + "model.layers.0.linear_attn.A_log", sd)
        self.assertIn(model.TEXT_PREFIX + "model.embed_tokens.weight", sd)

    def test_diffusers_vae_file_is_converted_under_vae(self):
        guess, sd = self.guess()
        reference = torch.load(FIXTURES / "pan2_vae_tiny_reference.pt", weights_only=False)
        asd = dict(reference["state_dict"])
        # the released VAE has 48 latent channels; the tiny one 4
        asd["encoder.conv_out.weight"] = torch.zeros(96, 1, 1, 1, 1)
        sd = loader.replace_state_dict(sd, asd, guess, "vae.safetensors")
        self.assertIn("vae.decoder.head.0.gamma", sd)
        self.assertIn("vae.conv1.weight", sd)
        self.assertFalse(any(k.startswith("vae.decoder.mid_block") for k in sd))

    def test_other_models_are_left_to_forge(self):
        sd = {"model.diffusion_model.x": torch.zeros(1)}
        self.assertIsNone(model.detect_config(sd, "model.diffusion_model."))


@unittest.skipUnless(FORGE, "needs a Forge Neo checkout (PAN2_FORGE_DIR)")
class GenerationRuleTests(unittest.TestCase):
    def test_default_negative_is_the_released_one(self):
        reference = torch.load(FIXTURES / "pan2_text_tiny_reference.pt", weights_only=False)
        self.assertEqual(negative.default_negative(121, 24), reference["cases"][-1]["prompt"])

    def test_first_frame_follows_the_positive_prediction(self):
        cond = torch.randn(1, 4, 3, 2, 2)
        uncond = torch.randn(1, 4, 3, 2, 2)
        denoised = uncond + 2.5 * (cond - uncond)
        out = engine.first_frame_unguided({"denoised": denoised.clone(), "cond_denoised": cond, "uncond_denoised": uncond})
        torch.testing.assert_close(out[:, :, :1], cond[:, :, :1])
        torch.testing.assert_close(out[:, :, 1:], denoised[:, :, 1:])

    def test_the_video_writer(self):
        saved = []

        def writer(p, frames, fps=16, *, info=None):
            saved.append(fps)
            return "clip.mp4"

        p = SimpleNamespace()
        for is_pan2, on, given, fps, written in ((True, True, p, 24, 1), (True, False, p, 24, 0), (False, True, p, 16, 0), (True, True, "extras", 24, 0)):
            forge = SimpleNamespace(images=SimpleNamespace(save_video=writer),
                                    shared=SimpleNamespace(sd_model=SimpleNamespace(is_pan2=is_pan2), opts=SimpleNamespace(pan2_save_json=on)))
            with self.subTest(is_pan2=is_pan2, on=on, given=given), mock.patch.dict(sys.modules, modules=forge), \
                    mock.patch.object(patches, "_video_hooked", False), mock.patch.object(integration, "write_settings") as write:
                self.assertTrue(patches.hook_save_video())
                self.assertEqual(forge.images.save_video(given, [0] * 5, info="text"), "clip.mp4")
                self.assertEqual(saved[-1], fps)
                self.assertEqual(write.call_args_list, [mock.call(p, "clip.mp4", 5, fps, "text")] * written)

    def test_vae_settings_match_the_release(self):
        settings = vae.wan22_settings()
        self.assertEqual((settings["dim"], settings["dec_dim"], settings["z_dim"], settings["patch_size"]), (160, 256, 48, 2))
        self.assertEqual(settings["temporal_downsample"], [False, True, True])


if __name__ == "__main__":
    unittest.main()
