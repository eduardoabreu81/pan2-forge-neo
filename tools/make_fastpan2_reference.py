"""Builds tests/fixtures/pan2_fast_tiny_reference.pt with ComfyUI's own PAN2 model in FastPAN2's form: a timestep table
(adaln_t_table), the gate of the sparse attention (unused by the dense forward) and PDD output heads, on a tiny model.
It is the reference for the FastPAN2 parts of forge_pan2.native.transformer; diffusers cannot run the student.

Needs ComfyUI (comfyanonymous/ComfyUI, revision 35415ae or later) and its core requirements in a separate environment
(CPU is enough):

    D:/pan2-forge-dev/comfy-venv/Scripts/python.exe tools/make_fastpan2_reference.py D:/pan2-forge-dev/comfyui-official
"""

import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "pan2_fast_tiny_reference.pt"

# the dense reference (make_dit_reference.py) with FastPAN2's parts: a 17-row table of 8 curves, 8 output heads
CONFIG = dict(patch_size=(1, 2, 2), in_channels=9, out_channels=4, num_attention_heads=4, attention_head_dim=16,
              num_layers=2, num_refiner_layers=2, mlp_ratio=8.0, context_mlp_ratio=4.0, refiner_mlp_ratio=4.0,
              text_embed_dim=24, rope_axes_dim=(4, 6, 6), rope_theta=256.0, rope_temporal_scale=16 / 24,
              adaln_curve_grid=17, adaln_curve_dim=8, pdd_steps=8)
F, H, W = 3, 4, 6


def grid(steps, shift=9.0, top=0.999):
    return [top * shift * (1 - k / steps) / (1 + (shift - 1) * (1 - k / steps)) for k in range(steps + 1)]


def main():
    comfy_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "D:/pan2-forge-dev/comfyui-official")
    sys.path.insert(0, str(comfy_dir))
    sys.argv = [sys.argv[0], "--cpu"]
    import comfy.options

    comfy.options.enable_args_parsing()
    import comfy.model_management
    import comfy.ops
    import torch
    from comfy.ldm.pan2.model import PAN2

    # the plain torch paths of the norms, the rotary embedding and the feed-forward (the fused kernels are CUDA's)
    comfy.model_management.in_training = True

    sigmas = grid(CONFIG["pdd_steps"])
    torch.manual_seed(0)
    model = PAN2(in_channels=CONFIG["in_channels"], out_channels=CONFIG["out_channels"],
                 dim=CONFIG["num_attention_heads"] * CONFIG["attention_head_dim"], num_heads=CONFIG["num_attention_heads"],
                 num_layers=CONFIG["num_layers"], mlp_ratio=CONFIG["mlp_ratio"], context_mlp_ratio=CONFIG["context_mlp_ratio"],
                 text_dim=CONFIG["text_embed_dim"], num_refiner_layers=CONFIG["num_refiner_layers"],
                 patch_size=CONFIG["patch_size"], rope_axes_dim=CONFIG["rope_axes_dim"], rope_theta=CONFIG["rope_theta"],
                 rope_temporal_scale=CONFIG["rope_temporal_scale"], adaln_curve_grid=CONFIG["adaln_curve_grid"],
                 adaln_curve_dim=CONFIG["adaln_curve_dim"], gate_compress=True, pdd_sigmas=sigmas,
                 dtype=torch.float32, device="cpu", operations=comfy.ops.disable_weight_init).eval()
    with torch.no_grad():
        for _, p in [*model.named_parameters(), *model.named_buffers()]:
            p.copy_(torch.randn_like(p) * (0.5 if p.ndim == 1 else 0.2))

    g = torch.Generator().manual_seed(1)
    four = torch.tensor(sigmas[::2], dtype=torch.float32)  # a 4-step schedule: two heads a step
    eight = torch.tensor(sigmas, dtype=torch.float32)       # the grid itself: one head a step
    cases = []
    for name, tokens, schedule, i in (("first_of_4", 5, four, 0), ("third_of_4", 9, four, 2), ("last_of_4", 5, four, 3),
                                      ("fourth_of_8", 7, eight, 3)):
        x = torch.randn(1, CONFIG["in_channels"], F, H, W, generator=g)
        context = torch.randn(1, tokens, CONFIG["text_embed_dim"], generator=g)
        sigma = schedule[i:i + 1]
        with torch.no_grad():
            out = model(x, sigma, context, transformer_options={"sample_sigmas": schedule})
        # Forge hands the model sigma * 1000 and the schedule as sampling_sigmas
        cases.append({"name": name, "x": x, "timestep": sigma * 1000.0, "context": context, "sigmas": schedule, "out": out})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": CONFIG, "state_dict": model.state_dict(), "cases": cases}, OUT)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
