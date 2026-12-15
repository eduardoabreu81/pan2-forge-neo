"""The "pan2" and "fastpan2" UI presets, added at runtime, in whichever preset system the installed Forge Neo has:
  - the preset registry (Forge Neo's presets rewrite): presets are JSON files, and an extension adds an architecture
    with register_arch from on_ui_settings, since Forge clears them before every UI build. The presets then show in the
    Presets Editor, where the user can change them (user.json keeps the changes);
  - before it: PresetArch gains a member and the preset's options are registered through Forge Neo's own
    presets.register, so they match every other preset (as in the LTX and H3 extensions).

PAN 2 is a video preset like Wan's: the batch slider becomes Frames, stepping by the frame rate (24), which keeps every
value on PAN 2's 4n + 1 grid (241 frames is 10 s).
"""

from enum import Enum
from typing import NamedTuple

from modules_forge import presets

PRESET = "pan2"
NAME = "PAN 2"  # the preset's name in the registry: the UI Preset dropdown shows it

# the reference sampler: 50 steps of Euler on uniform sigmas shifted by 9, CFG 2.5
SAMPLER = "Euler"
SCHEDULER = "Simple"
STEPS = 50
CFG = 2.5
SHIFT = 9.0
FPS = 24
FRAMES = 241

# FastPAN2: 8 steps without guidance (fastvideo_inference.json); Simple at 8 steps lands on its grid (engine.py), and
# the grid is fixed, so the Shift slider stays hidden
FAST_PRESET = "fastpan2"
FAST_NAME = "FastPAN 2"
FAST_STEPS = 8
FAST_CFG = 1.0


class Spec(NamedTuple):
    arch: str
    name: str
    steps: int
    cfg: float
    show_shift: bool


SPECS = (Spec(PRESET, NAME, STEPS, CFG, True), Spec(FAST_PRESET, FAST_NAME, FAST_STEPS, FAST_CFG, False))


def _add_enum_member(enum_cls: type[Enum], name: str) -> Enum:
    if name in enum_cls.__members__:
        return enum_cls[name]

    value = max(m.value for m in enum_cls) + 1
    member = object.__new__(enum_cls)
    member._name_ = name
    member._value_ = value
    member.__objclass__ = enum_cls
    member._sort_order_ = len(enum_cls._member_names_)

    # EnumType.__setattr__ refuses new members, so go through type
    type.__setattr__(enum_cls, name, member)
    enum_cls._member_map_[name] = member
    enum_cls._member_names_.append(name)
    enum_cls._value2member_map_[value] = member
    if hasattr(enum_cls, "_hashable_values_"):
        enum_cls._hashable_values_.append(value)
    return member


def _is_preset_option(key: str, arch: str) -> bool:
    return key.startswith(f"{arch}_") or key.endswith(f"_{arch}")


def uses_registry() -> bool:
    """Whether this Forge Neo has the preset registry (register_arch) rather than the per-architecture tables."""
    return hasattr(presets, "register_arch")


def preset(arch: str = PRESET) -> dict:
    """A preset for register_arch: the same values in txt2img, Hires. fix and img2img, 241 frames at 24 fps, as Forge's
    own Wan preset sets its frames and frame rate; a size of 0 keeps the one on screen."""
    spec = next(s for s in SPECS if s.arch == arch)
    first = {"sampler": SAMPLER, "scheduler": SCHEDULER, "step": spec.steps, "cfg": spec.cfg, "width": 0, "height": 0,
             "batch_size": FRAMES, "shift": SHIFT}
    hires = {"sampler": "Use same sampler", "scheduler": "Use same scheduler", "step": spec.steps, "cfg": spec.cfg,
             "width": 0, "height": 0, "shift": SHIFT}
    return {"name": spec.name, "arch": spec.arch, "shift": spec.show_shift, "t2i": first, "hr": hires, "i2i": dict(first),
            "fps": FPS}


def _register_arch() -> None:
    for spec in SPECS:
        try:
            if spec.arch not in presets.PresetArch.choices():  # already there: Forge's own, or registered this UI build
                presets.register_arch(spec.arch, preset(spec.arch))
        except Exception as e:
            # the model still works with the sampler set by hand
            print(f"[PAN 2] could not add the {spec.name} UI preset: {e}")


def hook() -> None:
    """With the preset registry, register the preset at every UI build. scripts/forge_pan2.py calls this on every load
    of the extension's scripts, a UI reload included, since Forge clears the callbacks then."""
    if not uses_registry():
        return
    from modules import script_callbacks

    script_callbacks.on_ui_settings(_register_arch)


def register() -> None:
    """The per-architecture tables of a Forge Neo without the preset registry (with it, hook() does the work)."""
    if uses_registry():
        return
    from modules import shared

    for spec in SPECS:
        arch = _add_enum_member(presets.PresetArch, spec.arch)
        presets.SAMPLERS[arch] = SAMPLER
        presets.SCHEDULERS[arch] = SCHEDULER
        presets.STEPS[arch] = spec.steps
        presets.CFG[arch] = spec.cfg
        presets.SHIFT[arch] = SHIFT
        presets.FRAMES[arch.name] = FPS

    templates: dict = {}
    presets.register(templates)
    for spec in SPECS:
        # Forge's video presets start at 1 frame; PAN 2's reference length is 241 (10 s)
        for key in (f"{spec.arch}_t2i_batch_size", f"{spec.arch}_i2i_batch_size"):
            if key in templates:
                templates[key].default = FRAMES
        for key, info in templates.items():
            if _is_preset_option(key, spec.arch) and key not in shared.opts.data_labels:
                shared.opts.add_option(key, info)
