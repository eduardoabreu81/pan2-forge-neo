"""The pan2 and fastpan2 UI presets in both preset systems of Forge Neo: the registry (register_arch, from on_ui_settings) and the
older per-architecture tables (PresetArch member + presets.register). Stand-ins for Forge's modules, no Forge needed."""

import enum
import importlib
import sys
import types
import unittest
from unittest.mock import patch

SAMPLING = {"sampler", "scheduler", "step", "cfg", "width", "height", "batch_size", "dcfg", "shift"}


def module(name, **attributes):
    result = types.ModuleType(name)
    for key, value in attributes.items():
        setattr(result, key, value)
    return result


def registry(builtin=("sd", "wan")):
    registered = {}

    class PresetArch:
        @staticmethod
        def choices():
            return list(builtin) + list(registered)

    def register_arch(arch, preset):
        assert arch not in PresetArch.choices()
        registered[arch] = preset

    return module("modules_forge.presets", PresetArch=PresetArch, register_arch=register_arch), registered


class PresetCase(unittest.TestCase):
    def load(self, stubs):
        """forge_pan2.native.presets imported against the stand-ins, and dropped again after the test."""
        patcher = patch.dict(sys.modules, {"modules": module("modules"), "modules_forge": module("modules_forge"),
                                           **stubs})
        patcher.start()
        self.addCleanup(patcher.stop)
        sys.modules.pop("forge_pan2.native.presets", None)
        self.addCleanup(sys.modules.pop, "forge_pan2.native.presets", None)
        return importlib.import_module("forge_pan2.native.presets")


class RegistryTests(PresetCase):
    def setUp(self):
        self.added = []
        self.callbacks = module("modules.script_callbacks", on_ui_settings=self.added.append)

    def test_registers_at_ui_settings(self):
        presets_module, registered = registry()
        presets = self.load({"modules_forge.presets": presets_module, "modules.script_callbacks": self.callbacks})
        self.assertTrue(presets.uses_registry())
        presets.register()  # the tables' path does nothing here
        self.assertEqual(registered, {})
        presets.hook()
        self.assertEqual(len(self.added), 1)
        self.added[0]()
        self.added[0]()  # a second UI build in the same run: already there, no error
        preset = registered["pan2"]
        self.assertEqual((preset["name"], preset["arch"], preset["shift"], preset["fps"]), ("PAN 2", "pan2", True, 24))
        self.assertEqual((preset["t2i"]["sampler"], preset["t2i"]["scheduler"], preset["t2i"]["step"],
                          preset["t2i"]["cfg"], preset["t2i"]["shift"]), ("Euler", "Simple", 50, 2.5, 9.0))
        self.assertEqual(preset["hr"]["sampler"], "Use same sampler")
        # 241 frames (10 s) in both tabs, as Forge's Wan preset sets its 81
        self.assertEqual((preset["t2i"]["batch_size"], preset["i2i"]["batch_size"]), (241, 241))
        self.assertNotIn("batch_size", preset["hr"])
        for part in ("t2i", "hr", "i2i"):
            self.assertLessEqual(set(preset[part]), SAMPLING)
            self.assertEqual((preset[part]["width"], preset[part]["height"], preset[part]["shift"]), (0, 0, 9.0))

    def test_fastpan2_has_its_own_preset(self):
        presets_module, registered = registry()
        presets = self.load({"modules_forge.presets": presets_module, "modules.script_callbacks": self.callbacks})
        presets.hook()
        self.added[0]()
        preset = registered["fastpan2"]
        # 8 steps without guidance, on its fixed grid: no Shift slider
        self.assertEqual((preset["name"], preset["arch"], preset["shift"], preset["fps"]), ("FastPAN 2", "fastpan2", False, 24))
        self.assertEqual((preset["t2i"]["sampler"], preset["t2i"]["scheduler"], preset["t2i"]["step"], preset["t2i"]["cfg"]),
                         ("Euler", "Simple", 8, 1.0))
        self.assertEqual((preset["hr"]["step"], preset["i2i"]["step"], preset["i2i"]["batch_size"]), (8, 8, 241))

    def test_leaves_a_built_in_pan2_alone(self):
        presets_module, registered = registry(builtin=("sd", "pan2"))
        presets = self.load({"modules_forge.presets": presets_module, "modules.script_callbacks": self.callbacks})
        presets.hook()
        self.added[0]()
        self.assertEqual(list(registered), ["fastpan2"])


class TablesTests(PresetCase):
    def test_adds_member_options_and_frames(self):
        PresetArch = enum.Enum("PresetArch", {"sd": 1, "wan": 2})
        tables = {name: {} for name in ("SAMPLERS", "SCHEDULERS", "STEPS", "CFG", "SHIFT", "FRAMES")}

        def register(templates):
            for arch in PresetArch:
                templates[f"{arch.name}_t2i_step"] = types.SimpleNamespace(default=tables["STEPS"].get(arch, 20))
                if arch.name in tables["FRAMES"]:
                    for tab in ("t2i", "i2i"):
                        templates[f"{arch.name}_{tab}_batch_size"] = types.SimpleNamespace(default=1)

        added = {}
        opts = types.SimpleNamespace(data_labels={}, add_option=added.__setitem__)
        presets = self.load({"modules_forge.presets": module("modules_forge.presets", PresetArch=PresetArch,
                                                             register=register, **tables),
                             "modules.shared": module("modules.shared", opts=opts)})
        self.assertFalse(presets.uses_registry())
        presets.hook()  # nothing to hook without the registry
        presets.register()
        self.assertIn("pan2", PresetArch.__members__)
        self.assertEqual((tables["SHIFT"][PresetArch["pan2"]], tables["FRAMES"]["pan2"]), (9.0, 24))
        self.assertEqual(sorted(added), ["fastpan2_i2i_batch_size", "fastpan2_t2i_batch_size", "fastpan2_t2i_step",
                                         "pan2_i2i_batch_size", "pan2_t2i_batch_size", "pan2_t2i_step"])
        self.assertEqual((added["pan2_t2i_step"].default, added["pan2_t2i_batch_size"].default), (50, 241))
        self.assertEqual((added["fastpan2_t2i_step"].default, tables["CFG"][PresetArch["fastpan2"]]), (8, 1.0))


if __name__ == "__main__":
    unittest.main()
