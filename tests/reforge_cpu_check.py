"""reForge CPU check of PAN 2's first frame recipe, prompts, defaults and token counter (no weights, no GPU).
Not part of the unittest suite (it needs a reForge install). From the reForge folder, with its venv:
    venv\\Scripts\\python.exe <extension>\\tests\\reforge_cpu_check.py <extension folder>"""
import json
import os
import re
import sys
import types

REFORGE = os.getcwd()
EXT = sys.argv[1]
sys.argv = sys.argv[:1]  # the WebUI's own argument parser reads the command line when its modules load
sys.path[:0] = [REFORGE, EXT]

import comfy.cli_args  # noqa: E402
import torch  # noqa: E402

comfy.cli_args.args.cpu = True
import comfy.supported_models  # noqa: E402
from modules import initialize  # noqa: E402

initialize.imports()
from modules import shared_init  # noqa: E402

shared_init.initialize()
from comfy.text_encoders.pan2 import PAN2Tokenizer  # noqa: E402
from modules import script_callbacks, sd_hijack, sd_models  # noqa: E402
from modules_forge import (  # noqa: E402
    families,
    family_controls,
    family_hints,
    family_ui,
    native_pipeline,
)

from forge_pan2 import reforge  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""))


def family_now():
    return families.describe(comfy.supported_models.PAN2({"image_model": "pan2"}))


check("reforge.available()", reforge.available())
problems = reforge.check()
check("reforge.check() finds nothing missing", not problems, "; ".join(problems))
check("before apply: no First frame mode for PAN 2", "Image" not in family_ui.video_capabilities(family_now(), "None")["modes"])
reforge.apply()
reforge.apply()
family = family_now()
check("recipe registered once", (family_hints.HINTS["PAN2"].get("recipes") or ()).count(reforge.RECIPE) == 1)
check("reForge offers text and first frame", family_ui.video_capabilities(family, "None")["modes"] == ("Text", "Image"), str(family_ui.video_capabilities(family, "None")["modes"]))
check("the Image mode shows the First frame field", family_controls.video_mode_specs(family, "None", "Image")[2] == {"first_frame"})
check("24 fps, 4n + 1 frames, sides in steps of 32", family.frames_rule == {"step": 4, "offset": 1, "fps": 24} and family.size_multiple == 32)

# released settings, by file name
slow, fast = (family_controls.detect_variant(family, f"D:/m/{name}.safetensors") for name in ("pan2_int8_convrot", "fastpan2_int8_convrot"))
check("PAN 2: 50 steps at CFG 2.5", [family_controls.family_defaults(family, slow)[k] for k in ("steps", "cfg", "sampler", "scheduler")] == [50, 2.5, "euler", "simple"])
check("FastPAN2: 8 steps at CFG 1", [family_controls.family_defaults(family, fast)[k] for k in ("steps", "cfg")] == [8, 1.0], fast)
check("both keep the first frame recipe", all(reforge.RECIPE in family_ui.active_recipe_names(family, v) for v in (slow, fast)))


# the recipe, through reForge's own call
class FakeVae:
    def encode(self, x):
        self.shape = tuple(x.shape)
        return torch.full((1, 48, 1, x.shape[1] // 16, x.shape[2] // 16), 0.5)


def request(**extra):
    return types.SimpleNamespace(**{**dict(sd_model=types.SimpleNamespace(family=family), width=640, height=384, frames=121, batch_size=1, init_latent=None,
                                           extra_generation_params={}, variant_recipes=None, variant_recipe=None, recipes=None, first_frame=None), **extra})


vae = FakeVae()
for name, frame in (("text", None), ("first frame", "@")):
    p = request()
    if frame:
        from PIL import Image

        p.first_frame = Image.new("RGB", (900, 500), (200, 40, 40))
    parts = [[[(20, [[torch.zeros(1, 4, 8), {}]])]], [[(20, [[torch.zeros(1, 4, 8), {}]])]]]
    made = native_pipeline.conditioned_video(p, family, types.SimpleNamespace(vae=vae), parts, native_pipeline.video_cond(p, family))
    check(f"{name}: a 121 frame clip of 640x384", tuple(p.video_latent.shape) == (1, 48, 31, 24, 40), str(tuple(p.video_latent.shape)))
    if not frame:
        check("text: no mask, an empty latent", "noise_mask" not in made and not p.video_latent.any())
        continue
    mask = made["noise_mask"]
    check("first frame: the picture fills the frame", vae.shape == (1, 384, 640, 3), str(vae.shape))
    check("first frame: only the first latent frame is given", not mask[:, :, :1].any() and bool(mask[:, :, 1:].all()) and bool((p.video_latent[:, :, :1] == 0.5).all()))
    inside = comfy.supported_models.PAN2.latent_format().process_in(p.video_latent)
    check("first frame: the rest is empty in the model's latent space", float(inside[:, :, 1:].abs().max()) < 1e-5)

    # what ComfyUI's model makes of it: the known frame and its mask as the DiT's condition
    import comfy.model_base

    cond = comfy.model_base.PAN2.concat_cond(None, noise=torch.zeros_like(inside), denoise_mask=mask, latent_image=inside)
    check("the DiT's condition: the clean first frame and its mask", cond.shape[1] == 49 and bool((cond[:, 48, 0] == 1).all()) and not cond[:, 48, 1:].any() and torch.equal(cond[:, :48, :1], inside[:, :, :1]))

# prompts
caption = {"video_style": "realistic (handheld) footage", "subjects_lifecycle": [{"subject_id": "<|Subject1|>", "display_name": "potter", "subject_attribute": "apron #B5651D"}],
           "events": [{"event_index": 0, "time_range_sec": "0 to 5", "event_description": "<|Subject1|> shapes the clay"}]}
written = json.dumps(caption, indent=1) + "\n<lora:some_style:0.8>"
cut = re.sub(r"[^\S\n]*(#|//).*", "", json.dumps(caption, indent=1)).replace("{", "").replace("}", "")
p = types.SimpleNamespace(prompt=written, prompts=[cut, cut], negative_prompt="", negative_prompts=["", ""])
reforge.restore_captions(p)
check("description back as written, without its LoRA tag", all(json.loads(x) == caption for x in p.prompts) and "lora" not in p.prompts[0])
p = types.SimpleNamespace(prompt="a {red|blue} car", prompts=["a red car"], negative_prompt="", negative_prompts=[""])
reforge.restore_captions(p)
check("an ordinary prompt stays as it came", p.prompts == ["a red car"])


def model(fast):
    config = types.SimpleNamespace(unet_config={"pdd_sigmas": [1.0, 0.0]} if fast else {})
    return types.SimpleNamespace(family=family, forge_objects=types.SimpleNamespace(unet=types.SimpleNamespace(model=types.SimpleNamespace(model_config=config))))


def negatives(fast=False, cfg=2.5, frames=121, given=""):
    p = types.SimpleNamespace(sd_model=model(fast), cfg_scale=cfg, steps=8, frames=frames, fps=24, all_negative_prompts=[given], extra_generation_params={})
    reforge.fill_negative(p)
    return p.all_negative_prompts[0]


check("empty negative: the released one, timed to the clip", '0 to 5' in negatives() and json.loads(negatives())["video_style"].startswith("low quality"))
check("... 10 seconds with 239 frames, which run as 241", "0 to 10" in negatives(frames=239))
check("a written negative stays", negatives(given="rain") == "rain")
check("FastPAN2, CFG 1 and stills get none", negatives(fast=True) == negatives(cfg=1.0) == negatives(frames=1) == "")

# the token counter, with the real tokenizer
tokenizer = PAN2Tokenizer()
fake = types.SimpleNamespace(tokenize=tokenizer.tokenize_with_weights)
one = reforge.caption_tokens(tokenizer.tokenize_with_weights("cat"))
check("counted: the description and the template after it", one == reforge.caption_tokens(tokenizer.tokenize_with_weights("cat cat")) - 1, str(one))
loaded = getattr(sd_models.model_data, "sd_model", None)
sd_models.model_data.sd_model = types.SimpleNamespace(family=family)
params = script_callbacks.BeforeTokenCounterParams(written, 50, [], is_positive=True)
script_callbacks.before_token_counter_callback(params)
whole = reforge.caption_tokens(tokenizer.tokenize_with_weights(json.dumps(caption, indent=1)))
check("the counter shows a description whole, of 1536", sd_hijack.model_hijack.get_prompt_lengths("a piece of it", fake) == (whole, 1536), f"{whole}/1536")
sd_models.model_data.sd_model = types.SimpleNamespace(family=types.SimpleNamespace(name="MingImage"))
check("other models keep reForge's counter", sd_hijack.model_hijack.get_prompt_lengths("cat", fake)[1] is None)
sd_models.model_data.sd_model = loaded
print("\nRESULT:", "ALL PASS" if ok else "SOME FAILED")
