"""Forge Neo and reForge discover this always-on script when the extension is installed."""

import sys
import traceback
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from modules import script_callbacks, scripts, shared

from forge_pan2 import integration, reforge

ENABLED = False  # Forge Neo: the extension's own PAN 2 engine
REFORGE = False  # reForge (Panchovix): reForge's own PAN 2, with what it lacks (forge_pan2/reforge.py)

try:
    if reforge.available():
        _problems = reforge.check()
        if _problems:
            reforge.report(_problems)
        else:
            reforge.apply()
            REFORGE = True
    else:
        from forge_pan2.native import compat

        _problems = compat.check()
        if _problems:
            compat.report(_problems)
        else:
            from forge_pan2.native import patches

            patches.apply()
            ENABLED = True
except Exception:
    print("[PAN 2] failed to enable, the WebUI is unchanged:")
    traceback.print_exc()

if ENABLED:
    try:
        from forge_pan2.native import presets

        presets.hook()  # Forge Neo's preset registry: on every load, since a UI reload clears the callbacks
    except Exception as e:
        print(f"[PAN 2] could not add its UI preset: {e}")

    def settings():
        shared.opts.add_option(integration.JSON_SETTING, shared.OptionInfo(
            True, "Save the settings in a .json file next to each video", section=("pan2", "PAN 2")).info("they are always inside the video too"))

    script_callbacks.on_ui_settings(settings)


if REFORGE:

    class ReforgeScript(scripts.Script):
        def title(self):
            return reforge.SCRIPT_TITLE

        def show(self, is_img2img):
            return scripts.AlwaysVisible

        def ui(self, is_img2img):
            return []

        def process(self, p, *args):
            if reforge.is_pan2(p):
                reforge.fill_negative(p)

        def process_batch(self, p, *args, **kwargs):
            if reforge.is_pan2(p):
                reforge.restore_captions(p)
                reforge.warn_long(p)


class Script(scripts.Script):
    sorting_priority = 10
    create_group = False

    def title(self):
        return "PAN 2"

    def show(self, is_img2img):
        return scripts.AlwaysVisible if ENABLED else False

    def ui(self, is_img2img):
        return []

    def before_process(self, p, *args):
        integration.script_before_process(p)

    def process(self, p, *args):
        integration.process(p)

    def before_process_batch(self, p, *args, **kwargs):
        integration.before_batch(p)

    def process_before_every_sampling(self, p, *args, **kwargs):
        integration.before_sampling(p)

    def postprocess(self, p, processed, *args):
        integration.postprocess(p)
