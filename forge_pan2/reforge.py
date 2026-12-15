"""PAN 2 and FastPAN2 on reForge (Panchovix).

reForge loads and samples both models itself, on ComfyUI's code (comfy/ldm/pan2, its Qwen3.5 text encoder, the Wan 2.2
VAE), in its Video tab. What it lacks, and this module adds:
  - the first frame: a recipe (pan2_first_frame) for reForge's own "First frame" field. The picture becomes the first
    latent frame, kept clean by the noise mask, which ComfyUI's PAN2 model also reads as its condition;
  - the negative prompt PAN 2 was released with, timed to the clip, when the negative prompt is left empty;
  - the scene description kept as written: sd-dynamic-prompts reads its { } and | as variants, and reForge's prompt
    comments cut at "#" and "//";
  - the released settings as the family's defaults (PAN 2: 50 steps, CFG 2.5, 24 fps; FastPAN2: 8 steps, CFG 1);
  - the token counter's limit of 1536, with a notice when a description goes past it.
All in memory, before any model loads; no reForge file is edited.
"""

import re
import sys
import threading
import types

from .contracts import FPS, FRAME_STEP, SIZE_STEP
from .integration import is_caption
from .negative import default_negative

TAG = "[PAN 2]"
SCRIPT_TITLE = "PAN 2"  # the title of the extension's script, as reForge lists it
FAMILY = "PAN2"
RECIPE = "pan2_first_frame"
RECIPE_MODULE = "pan2_extension"  # a module of the extension's own under modules_forge.comfy_recipes
FUNCTION = "pan2_image_to_video"
INFOTEXT_NEGATIVE = "PAN 2 negative prompt"
MAX_TOKENS = 1536
USER_HEADER = [248045, 846, 198]  # <|im_start|>user\n, after which the tokens PAN 2 reads start
DEFAULTS = {"steps": 50, "cfg": 2.5, "sampler": "euler", "scheduler": "simple"}
FAST_VARIANT = {"match": "fastpan", "defaults": {"steps": 8, "cfg": 1.0}}

_EXTRA_NETWORK = re.compile(r"<\w+:[^>]+>")
_typed = threading.local()


def available() -> bool:
    try:
        import comfy.ldm.pan2.model  # noqa: F401
        import modules_forge.comfy_recipes  # noqa: F401
        import modules_forge.family_hints  # noqa: F401
    except Exception:
        return False
    return True


def check() -> list[str]:
    problems = []
    try:
        from modules_forge import family_hints, family_ui, native_pipeline

        if not isinstance(getattr(family_hints, "RECIPES", None), dict) or FAMILY not in (getattr(family_hints, "HINTS", None) or {}):
            problems.append(f"reForge has no {FAMILY} family")
        if not hasattr(native_pipeline, "video_cond"):
            problems.append("modules_forge.native_pipeline has no video conditioning recipes")
        if not isinstance(getattr(family_ui, "VIDEO_COND_MODES", None), dict):
            problems.append("modules_forge.family_ui has no VIDEO_COND_MODES")
    except Exception as e:
        problems.append(f"{type(e).__name__}: {e}")
    return problems


def report(problems: list[str]) -> None:
    print(f"{TAG} reForge is missing what the extension needs, so it stays disabled (reForge is unchanged):")
    for problem in problems:
        print(f"    - {problem}")


def is_pan2(p) -> bool:
    return getattr(getattr(getattr(p, "sd_model", None), "family", None), "name", None) == FAMILY


def is_fast(p) -> bool:
    """Whether the loaded model is FastPAN2: its file carries the sigma grid its output heads were distilled on."""
    try:
        return "pdd_sigmas" in p.sd_model.forge_objects.unet.model.model_config.unet_config
    except AttributeError:
        return False


# --- the first frame -------------------------------------------------------------------------------------------------

def pan2_image_to_video(positive, negative, vae, width, height, length, batch_size, start_image=None):
    """The pan2_first_frame recipe: an empty clip, or one whose first latent frame is the picture."""
    import comfy.latent_formats
    import comfy.model_management
    import comfy.utils
    import torch

    frames = (length - 1) // FRAME_STEP + 1
    latent = torch.zeros([1, 48, frames, height // 16, width // 16], device=comfy.model_management.intermediate_device())
    if start_image is None:
        return positive, negative, {"samples": latent.repeat(batch_size, 1, 1, 1, 1)}
    # scaled to cover the frame and center cropped, as PAN 2 was trained
    image = comfy.utils.common_upscale(start_image[:1].movedim(-1, 1), width, height, "lanczos", "center").movedim(1, -1)
    first = vae.encode(image[:, :, :, :3]).to(latent)
    mask = torch.ones([1, 1, frames, latent.shape[-2], latent.shape[-1]], device=latent.device)
    mask[:, :, :1] = 0.0
    latent[:, :, :1] = first[:, :, :1]
    # the other frames are zeros in the model's own latent space, as in a clip made from text
    latent = comfy.latent_formats.Wan22().process_out(torch.zeros_like(latent)) * mask + latent * (1.0 - mask)
    return positive, negative, {"samples": latent.repeat(batch_size, 1, 1, 1, 1), "noise_mask": mask.repeat(batch_size, 1, 1, 1, 1)}


# --- the prompts -----------------------------------------------------------------------------------------------------

def clip_frames(p) -> int:
    """The frames the clip runs with: reForge rounds them up to 4n + 1."""
    frames = int(getattr(p, "frames", None) or 0)
    return frames if frames <= 1 else frames + -(frames - 1) % FRAME_STEP


def fill_negative(p) -> None:
    """An empty negative prompt becomes the released one, timed to the clip. FastPAN2 runs without guidance: none."""
    if is_fast(p):
        if float(p.cfg_scale) != FAST_VARIANT["defaults"]["cfg"]:
            print(f"{TAG} FastPAN2 is made for 8 steps at CFG 1 (the Family defaults button sets them); this run uses "
                  f"{p.steps} steps at CFG {p.cfg_scale:g}")
        return
    frames = clip_frames(p)
    if frames <= 1 or float(p.cfg_scale) == 1.0 or all((n or "").strip() for n in p.all_negative_prompts):
        return
    negative = default_negative(frames, getattr(p, "fps", None) or FPS)
    p.all_negative_prompts = [n if (n or "").strip() else negative for n in p.all_negative_prompts]
    p.extra_generation_params[INFOTEXT_NEGATIVE] = "released default"


def restore_captions(p) -> None:
    """A PAN 2 description goes to the model as it was written, whatever sd-dynamic-prompts and the prompt comments did
    to it. reForge has already taken the <lora:...> tags out of the batch's prompts by then."""
    restored = False
    for attribute, source in (("prompts", "prompt"), ("negative_prompts", "negative_prompt")):
        prompts, written = getattr(p, attribute, None), getattr(p, source, None)
        if not isinstance(prompts, list) or not prompts:
            continue
        sources = written if isinstance(written, list) and written else [written]
        for i, text in enumerate(prompts):
            original = sources[min(i, len(sources) - 1)]
            original = _EXTRA_NETWORK.sub("", original).strip() if isinstance(original, str) else None
            if original and original != text and is_caption(original) and text.strip() != original:
                prompts[i], restored = original, True
    if restored:
        print(f"{TAG} the PAN 2 description is used as written (Dynamic Prompts or the prompt comments had changed it)")


def caption_tokens(tokens: dict) -> int:
    """How many tokens PAN 2 reads of a tokenized prompt: those after the user header of its chat template."""
    ids = [t[0] for t in tokens["qwen35_9b"][0]]
    start = next((i + 3 for i in range(len(ids) - 2) if ids[i:i + 3] == USER_HEADER), 0)
    return len(ids) - start


def warn_long(p) -> None:
    from modules_forge import native_pipeline

    longest = max((caption_tokens(p.sd_model.forge_objects.clip.tokenize(text)) for text in p.prompts), default=0)
    if longest > MAX_TOKENS:
        native_pipeline.notice(p, f"PAN 2 was trained on descriptions of up to {MAX_TOKENS} tokens: this one has {longest}")


# --- the token counter -----------------------------------------------------------------------------------------------

def _loaded_family():
    from modules import sd_models

    return getattr(getattr(getattr(sd_models.model_data, "sd_model", None), "family", None), "name", None)


def remember_typed(params) -> None:
    """The counter splits a prompt at A1111's [ ] and : before it counts; a description is counted whole."""
    text = _EXTRA_NETWORK.sub("", params.prompt or "").strip()
    _typed.caption = text if is_caption(text) else None


def hook_counter() -> None:
    from modules import script_callbacks, sd_hijack

    script_callbacks.on_before_token_counter(remember_typed)
    # ahead of reForge's own callback, which takes the prompt comments ("#" and what follows) out of the text
    callbacks = script_callbacks.callback_map["callbacks_before_token_counter"]
    callbacks.insert(0, callbacks.pop())
    hijack = sd_hijack.model_hijack
    original = getattr(hijack, "_pan2_prompt_lengths", None) or hijack.get_prompt_lengths
    hijack._pan2_prompt_lengths = original

    def get_prompt_lengths(text, cond_stage_model):
        if _loaded_family() != FAMILY:
            return original(text, cond_stage_model)
        return caption_tokens(cond_stage_model.tokenize(getattr(_typed, "caption", None) or text)), MAX_TOKENS

    hijack.get_prompt_lengths = get_prompt_lengths


# --- registration ----------------------------------------------------------------------------------------------------

def mark_verified() -> None:
    """The extension's script in reForge's list of verified third-party scripts, for every family: it acts on PAN 2 only,
    so reForge's "not verified with third-party scripts" notice need not name it."""
    try:
        from modules_forge import feature_gate
    except Exception:
        return
    entries = tuple(getattr(feature_gate, "VERIFIED_THIRD_PARTY", None) or ())
    pattern = SCRIPT_TITLE.lower()
    if all(entry[0] != pattern for entry in entries):
        feature_gate.VERIFIED_THIRD_PARTY = entries + ((pattern, "*"),)


def apply() -> None:
    mark_verified()
    hook_counter()
    from modules_forge import comfy_recipes, family_hints, family_ui

    name = f"{comfy_recipes.__name__}.{RECIPE_MODULE}"
    module = sys.modules.get(name)
    if module is None:
        module = types.ModuleType(name, "PAN 2 first frame recipe of the pan2-forge-neo extension")
        sys.modules[name] = module
        setattr(comfy_recipes, RECIPE_MODULE, module)
    setattr(module, FUNCTION, pan2_image_to_video)
    family_hints.RECIPES[RECIPE] = {"function": f"{RECIPE_MODULE}.{FUNCTION}", "applies_to": "video_cond",
                                    "inputs": {"first_frame": "start_image"}, "infotext": "PAN 2 recipe"}
    family_ui.VIDEO_COND_MODES[RECIPE] = "Image"
    hints = family_hints.HINTS[FAMILY]
    recipes = tuple(hints.get("recipes") or ())
    if RECIPE in recipes:
        return  # a UI reload imports the script again
    hints["recipes"] = recipes + (RECIPE,)
    defaults = hints.setdefault("defaults", {})
    defaults.setdefault("recipes", {}).setdefault(RECIPE, {})
    for key, value in DEFAULTS.items():
        defaults.setdefault(key, value)
    variants = hints.setdefault("variants", {})
    variants.setdefault("fastpan2", FAST_VARIANT)
    hints.setdefault("size_multiple", SIZE_STEP)
    hints.setdefault("frames_rule", {"step": FRAME_STEP, "offset": 1, "fps": FPS})
    print(f"{TAG} reForge: PAN 2 and FastPAN2 start from a first frame, with the released settings and negative prompt, "
          "and scene descriptions kept as written")
