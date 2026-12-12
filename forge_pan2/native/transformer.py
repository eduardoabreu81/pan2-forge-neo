"""The PAN 2 diffusion transformer, ported from ComfyUI comfy/ldm/pan2/model.py (speedyrulz/ComfyUI), which follows
diffusers' PAN2Transformer3DModel and keeps its parameter names: the released checkpoint loads as it is.

A stack of joint-attention blocks over [video; text]. Each stream has its own projections and feed-forward network;
the video stream is modulated by the timestep, the text stream by a learned table, and only the video stream is
rotated. The text first goes through four self-attention refiner blocks.

Inference only. Linear, Conv3d and RMSNorm are plain torch.nn names, which Forge Neo's loader swaps for its own
operations while it builds the model (dtype, quantization, offload).

FastPAN2 (IFM/FastPAN2, Comfy-Org's fastpan2_int8_convrot) is the same network distilled to 8 calls, as ComfyUI
(comfy/ldm/pan2/model.py, revision 35415ae) loads it:
- its timestep embedding is a table, adaln_t_table, of silu(time_embedder(t)) read off a small basis: rows lerped over
  t in [0, 1], and the modulation layers take that basis instead of the model width;
- its output projection stacks one head per interval of its PDD sigma grid; a sampler step takes the mean of the heads
  of the grid intervals it spans, weighted by their sigma deltas;
- its attention was trained block-sparse (VSA). Like ComfyUI without its sparse attention node, this port runs it dense
  and leaves out the gate of the sparse branch (attn.to_gate_compress).
"""

import math

import torch
from backend.attention import attention_function
from backend.memory_management import cast_to
from torch import nn

# The reference runs the rotary embedding, the norms with their shift/scale and the gated residuals in float32 on the
# whole sequence. Each of them works on every token by itself, so they run over slices of the token axis: the same
# numbers, without several float32 copies of a long video sequence at once (ComfyUI does the same).
TOKEN_CHUNK = 8192

# FastPAN2's sigma grid (fastvideo_inference.json): pdd_steps intervals, the flow shift 9 on uniform time, and the first
# sigma at 0.999 (grid_max_t); the same 33 sigmas as the pdd_sigmas of Comfy-Org's file
PDD_SHIFT = 9.0
PDD_TOP = 0.999
# a sigma this close to a scheduled one is that step's own (the schedule is float32, the sampler may hand it over in
# another dtype)
PDD_SIGMA_TOLERANCE = 1e-3
VSA_GATE = ".attn.to_gate_compress."


def pdd_grid(steps: int, shift: float = PDD_SHIFT, top: float = PDD_TOP) -> tuple[float, ...]:
    """The steps + 1 sigmas a PDD student's heads were distilled on, decreasing from `top` to 0."""
    grid = []
    for k in range(steps + 1):
        t = 1.0 - k / steps
        grid.append(top * shift * t / (1.0 + (shift - 1.0) * t))
    return tuple(grid)


def pdd_step(sigma: float, sample_sigmas) -> tuple[float, float]:
    """The sampler step a model call at `sigma` belongs to, as its (start, end) sigmas (minimax-h3-forge-neo pdd_step).

    A call at a scheduled sigma starts its step and ends at the next scheduled sigma, which is ComfyUI's nearest-sigma
    lookup. A call between two scheduled sigmas (the midpoint of DPM2 or DPM++ 2S) belongs to the step it lies in."""
    listed = torch.as_tensor(sample_sigmas).detach().to(device="cpu", dtype=torch.float32).flatten().tolist()
    above = [s for s in listed if s >= sigma - PDD_SIGMA_TOLERANCE]
    below = [s for s in listed if s < sigma - PDD_SIGMA_TOLERANCE]
    start = min(above) if above else sigma
    end = max(below) if below else min(listed)
    return start, end


def pdd_heads(grid, sigma: float, sample_sigmas) -> tuple[int, int, list[float]]:
    """(start, stop, weights) of the heads a step at `sigma` takes: the grid points nearest the step's two ends, each
    interval between them weighted by its sigma delta (ComfyUI pdd_proj_out)."""
    if sample_sigmas is None:
        raise ValueError("[PAN 2] FastPAN2's output heads need the sampler's sigma schedule")
    n = len(grid) - 1
    start, stop = (min(range(n + 1), key=lambda j: abs(grid[j] - s)) for s in pdd_step(sigma, sample_sigmas))
    start = min(start, n - 1)
    stop = max(stop, start + 1)
    dt = [grid[j] - grid[j + 1] for j in range(start, stop)]
    return start, stop, [d / sum(dt) for d in dt]


def timestep_embedding(t: torch.Tensor, dim: int = 256, max_period: int = 10000) -> torch.Tensor:
    # diffusers Timesteps(flip_sin_to_cos=True, downscale_freq_shift=0): [cos, sin]
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def rope_freqs(sizes, axes_dim, theta: float, temporal_scale: float, device) -> tuple[torch.Tensor, torch.Tensor]:
    """(cos, sin), each [T * H * W, sum(axes_dim)]; only the frame positions are rescaled."""
    grids = torch.meshgrid(*[torch.arange(s, device=device, dtype=torch.float32) for s in sizes], indexing="ij")
    cos, sin = [], []
    for i, dim in enumerate(axes_dim):
        pos = grids[i].reshape(-1)
        if i == 0:
            pos = pos * temporal_scale
        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device)[: dim // 2] / dim))
        freqs = torch.outer(pos, freqs)
        cos.append(freqs.cos().repeat_interleave(2, dim=1))
        sin.append(freqs.sin().repeat_interleave(2, dim=1))
    return torch.cat(cos, dim=1), torch.cat(sin, dim=1)


def sliced(fn, x: torch.Tensor, *seq: torch.Tensor) -> torch.Tensor:
    """fn(x, *seq), a tensor of x's shape and dtype, over slices of the token axis (dim 1) that x and seq share."""
    if x.shape[1] <= TOKEN_CHUNK:
        return fn(x, *seq)
    out = torch.empty_like(x)
    for a in range(0, x.shape[1], TOKEN_CHUNK):
        b = a + TOKEN_CHUNK
        out[:, a:b] = fn(x[:, a:b], *[t[:, a:b] for t in seq])
    return out


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x_real, x_imag = x.reshape(*x.shape[:-1], -1, 2).unbind(-1)
    x_rotated = torch.stack([-x_imag, x_real], dim=-1).flatten(3)
    return (x.float() * cos + x_rotated.float() * sin).to(x.dtype)


def apply_rope(x: torch.Tensor, pe: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    # x: [B, S, heads, head_dim]
    return sliced(_rope, x, pe[0][None, :, None, :], pe[1][None, :, None, :])


def layer_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return torch.nn.functional.layer_norm(x, x.shape[-1:], None, None, eps)


def modulated_norm(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return sliced(lambda t: (layer_norm(t.float(), eps) * (1 + scale) + shift).to(t.dtype), x)


def gated_residual(x: torch.Tensor, y: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return sliced(lambda t, u: (t.float() + u * gate).to(t.dtype), x, y)


class FeedForward(nn.Module):
    # diffusers FeedForward: net.0.proj, activation, net.2
    def __init__(self, dim: int, inner_dim: int, swiglu: bool = False, bias: bool = True):
        super().__init__()
        self.swiglu = swiglu
        proj = nn.Module()
        proj.proj = nn.Linear(dim, inner_dim * 2 if swiglu else inner_dim, bias=bias)
        self.net = nn.ModuleList([proj, nn.Identity(), nn.Linear(inner_dim, dim, bias=bias)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # the wide intermediate (8x the model width for video) is only ever held for one slice of the sequence
        return sliced(self._forward, x)

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.net[0].proj(x)
        if self.swiglu:
            x, gate = x.chunk(2, dim=-1)
            x = x * torch.nn.functional.silu(gate)
        else:
            x = torch.nn.functional.gelu(x, approximate="tanh")
        return self.net[2](x)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, dim_head: int, eps: float, bias: bool = True, joint: bool = False):
        super().__init__()
        self.heads = heads
        self.to_q = nn.Linear(dim, dim, bias=bias)
        self.to_k = nn.Linear(dim, dim, bias=bias)
        self.to_v = nn.Linear(dim, dim, bias=bias)
        self.norm_q = nn.RMSNorm(dim_head, eps=eps)
        self.norm_k = nn.RMSNorm(dim_head, eps=eps)
        self.to_out = nn.ModuleList([nn.Linear(dim, dim, bias=bias)])
        if joint:
            self.add_q_proj = nn.Linear(dim, dim, bias=bias)
            self.add_k_proj = nn.Linear(dim, dim, bias=bias)
            self.add_v_proj = nn.Linear(dim, dim, bias=bias)
            self.norm_added_q = nn.RMSNorm(dim_head, eps=eps)
            self.norm_added_k = nn.RMSNorm(dim_head, eps=eps)
            self.to_add_out = nn.Linear(dim, dim, bias=bias)

    def _heads(self, t: torch.Tensor) -> torch.Tensor:
        return t.unflatten(-1, (self.heads, -1))

    def forward(self, x, context=None, pe=None, transformer_options={}):
        q = self.norm_q(self._heads(self.to_q(x)))
        if pe is not None:  # only the video stream is rotated
            q = apply_rope(q, pe)
        if context is not None:
            q = torch.cat([q, self.norm_added_q(self._heads(self.add_q_proj(context)))], dim=1)
        k = self.norm_k(self._heads(self.to_k(x)))
        if pe is not None:
            k = apply_rope(k, pe)
        if context is not None:
            k = torch.cat([k, self.norm_added_k(self._heads(self.add_k_proj(context)))], dim=1)
        v = self._heads(self.to_v(x))
        if context is not None:
            v = torch.cat([v, self._heads(self.add_v_proj(context))], dim=1)
        # no mask: every prompt is its own sequence without padding
        out = attention_function(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), self.heads, skip_reshape=True,
                                 transformer_options=transformer_options)
        del q, k, v
        if context is None:
            return self.to_out[0](out)
        n = x.shape[1]
        return self.to_out[0](out[:, :n]), self.to_add_out(out[:, n:])


class TokenRefinerBlock(nn.Module):
    def __init__(self, dim: int, heads: int, dim_head: int, mlp_ratio: float, eps: float):
        super().__init__()
        self.norm1 = nn.RMSNorm(dim, eps=eps)
        self.attn = Attention(dim, heads, dim_head, eps, bias=False)
        self.norm2 = nn.RMSNorm(dim, eps=eps)
        self.ff = FeedForward(dim, int(dim * mlp_ratio), swiglu=True, bias=False)

    def forward(self, x, transformer_options={}):
        x = x + self.attn(self.norm1(x), transformer_options=transformer_options)
        return x + self.ff(self.norm2(x))


class AdaLayerNorm(nn.Module):
    # holds the `linear` of diffusers' AdaLayerNormZero / AdaLayerNormContinuous; it takes silu(temb), or FastPAN2's
    # table row, which has adaln_dim features instead of dim
    def __init__(self, dim: int, chunks: int, adaln_dim: int | None = None):
        super().__init__()
        self.linear = nn.Linear(adaln_dim or dim, chunks * dim)

    def forward(self, vec: torch.Tensor) -> torch.Tensor:
        return self.linear(vec)


class TransformerBlock(nn.Module):
    # As in the reference, the norms, their shift/scale and the gated residuals run in float32.
    def __init__(self, dim: int, heads: int, dim_head: int, mlp_ratio: float, context_mlp_ratio: float, eps: float = 1e-6,
                 adaln_dim: int | None = None):
        super().__init__()
        self.eps = eps
        self.norm1 = AdaLayerNorm(dim, 6, adaln_dim)
        self.scale_shift_table_context = nn.Parameter(torch.empty(6 * dim))
        self.attn = Attention(dim, heads, dim_head, eps, joint=True)
        self.ff = FeedForward(dim, int(dim * mlp_ratio))
        self.ff_context = FeedForward(dim, int(dim * context_mlp_ratio))

    def forward(self, x, context, temb, pe, transformer_options={}):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.norm1(temb).float().unsqueeze(1).chunk(6, dim=-1)
        table = cast_to(self.scale_shift_table_context, dtype=torch.float32, device=x.device)
        c_shift_msa, c_scale_msa, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp = table.chunk(6, dim=-1)

        norm_x = modulated_norm(x, scale_msa, shift_msa, self.eps)
        norm_c = modulated_norm(context, c_scale_msa, c_shift_msa, self.eps)
        attn_x, attn_c = self.attn(norm_x, norm_c, pe, transformer_options=transformer_options)
        del norm_x, norm_c
        x = gated_residual(x, attn_x, gate_msa)
        context = gated_residual(context, attn_c, c_gate_msa)
        del attn_x, attn_c

        norm_x = modulated_norm(x, scale_mlp, shift_mlp, self.eps)
        x = gated_residual(x, self.ff(norm_x), gate_mlp)
        del norm_x
        norm_c = modulated_norm(context, c_scale_mlp, c_shift_mlp, self.eps)
        context = gated_residual(context, self.ff_context(norm_c), c_gate_mlp)
        return x, context


class TimestepEmbedding(nn.Module):
    def __init__(self, in_channels: int, dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, dim)
        self.linear_2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_2(torch.nn.functional.silu(self.linear_1(x)))


class PAN2Transformer3DModel(nn.Module):
    def __init__(self, patch_size=(1, 2, 2), in_channels=97, out_channels=48, num_attention_heads=32, attention_head_dim=128,
                 num_layers=44, num_refiner_layers=4, mlp_ratio=8.0, context_mlp_ratio=4.0, refiner_mlp_ratio=4.0,
                 text_embed_dim=4096, rope_axes_dim=(16, 56, 56), rope_theta=256.0, rope_temporal_scale=16 / 24,
                 adaln_curve_grid=None, adaln_curve_dim=None, pdd_steps=1, image_model=None, **kwargs):
        super().__init__()
        self.patch_size = tuple(patch_size)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.rope_axes_dim = tuple(rope_axes_dim)
        self.rope_theta = rope_theta
        self.rope_temporal_scale = rope_temporal_scale
        dim = num_attention_heads * attention_head_dim
        # FastPAN2: a timestep table in place of the time embedder, and one output head per interval of its sigma grid
        self.use_adaln_curves = adaln_curve_grid is not None
        adaln_dim = adaln_curve_dim if self.use_adaln_curves else None
        self.pdd_steps = int(pdd_steps)
        self.pdd_sigmas = pdd_grid(self.pdd_steps) if self.pdd_steps > 1 else None

        self.x_embedder = nn.Conv3d(in_channels, dim, kernel_size=self.patch_size, stride=self.patch_size)
        if self.use_adaln_curves:
            self.register_buffer("adaln_t_table", torch.empty(adaln_curve_grid, adaln_curve_dim, dtype=torch.float32))
        else:
            self.time_embedder = TimestepEmbedding(256, dim)
        self.context_embedder = nn.Sequential(nn.RMSNorm(text_embed_dim, eps=1e-5), nn.Linear(text_embed_dim, dim))
        self.context_refiner = nn.ModuleList([TokenRefinerBlock(dim, num_attention_heads, attention_head_dim, refiner_mlp_ratio, eps=1e-5)
                                              for _ in range(num_refiner_layers)])
        self.context_type_embedding = nn.Parameter(torch.empty(dim))
        self.transformer_blocks = nn.ModuleList([TransformerBlock(dim, num_attention_heads, attention_head_dim, mlp_ratio, context_mlp_ratio,
                                                                  adaln_dim=adaln_dim) for _ in range(num_layers)])
        self.norm_out = AdaLayerNorm(dim, 2, adaln_dim)
        self.proj_out = nn.Linear(dim, self.pdd_steps * math.prod(self.patch_size) * out_channels)
        # the dense attention has no use for the gate of VSA's sparse branch: its weights are dropped on load
        self.register_load_state_dict_pre_hook(_drop_vsa_gates)

    def time_vector(self, timestep: torch.Tensor, device) -> torch.Tensor:
        """silu(time_embedder(t)), the input of every modulation layer, in float32; timestep in [0, 1000]."""
        if self.use_adaln_curves:
            table = cast_to(self.adaln_t_table, dtype=torch.float32, device=device)
            pos = (timestep.reshape(-1).float().to(device) / 1000.0).clamp(0.0, 1.0) * (table.shape[0] - 1)
            i0 = pos.floor().long().clamp(max=table.shape[0] - 2)
            return torch.lerp(table[i0], table[i0 + 1], (pos - i0).unsqueeze(1))
        temb = self.time_embedder(timestep_embedding(timestep.reshape(-1)).to(device))
        return torch.nn.functional.silu(temb)

    def project_out(self, x: torch.Tensor, timestep: torch.Tensor, transformer_options: dict) -> torch.Tensor:
        if self.pdd_sigmas is None:
            return self.proj_out(x)
        sigma = float(timestep.reshape(-1)[0]) / 1000.0
        start, stop, weights = pdd_heads(self.pdd_sigmas, sigma, transformer_options.get("sampling_sigmas"))
        size = math.prod(self.patch_size) * self.out_channels
        w = torch.tensor(weights, dtype=torch.float32, device=x.device)
        out = x.new_empty((*x.shape[:-1], size))
        # the heads' mean, one slice of tokens at a time: all the heads of a long clip at once would be 32 outputs wide
        for a in range(0, x.shape[1], TOKEN_CHUNK):
            heads = self.proj_out(x[:, a:a + TOKEN_CHUNK]).unflatten(-1, (self.pdd_steps, size))[..., start:stop, :]
            out[:, a:a + TOKEN_CHUNK] = torch.einsum("bnhc,h->bnc", heads.float(), w).to(x.dtype)
        return out

    def forward(self, x: torch.Tensor, timestep: torch.Tensor, context: torch.Tensor, transformer_options={}, **kwargs) -> torch.Tensor:
        """x: [B, in_channels, F, H, W] (noisy latent, conditioning latent and mask), timestep in [0, 1000],
        context: the text encoder hidden states [B, S, text_embed_dim]. Returns the velocity [B, out_channels, F, H, W]."""
        batch, _, frames, height, width = x.shape
        p_t, p_h, p_w = self.patch_size
        x = _pad_to_patch(x, self.patch_size)
        t_len, h_len, w_len = x.shape[2] // p_t, x.shape[3] // p_h, x.shape[4] // p_w
        device, dtype = x.device, x.dtype

        temb = self.time_vector(timestep, device)  # the modulation runs in float32

        pe = rope_freqs((t_len, h_len, w_len), self.rope_axes_dim, self.rope_theta, self.rope_temporal_scale, device)
        x = self.x_embedder(x).flatten(2).transpose(1, 2).contiguous()

        context = self.context_embedder(context.to(dtype))
        for block in self.context_refiner:
            context = block(context, transformer_options=transformer_options)
        context = context + cast_to(self.context_type_embedding, dtype=context.dtype, device=device)

        for block in self.transformer_blocks:
            x, context = block(x, context, temb, pe, transformer_options=transformer_options)

        scale, shift = self.norm_out(temb).float().unsqueeze(1).chunk(2, dim=-1)
        x = self.project_out(modulated_norm(x, scale, shift), timestep, transformer_options)
        x = x.reshape(batch, t_len, h_len, w_len, self.out_channels, p_t, p_h, p_w)
        x = x.permute(0, 4, 1, 5, 2, 6, 3, 7).flatten(6, 7).flatten(4, 5).flatten(2, 3)
        return x[:, :, :frames, :height, :width]


def _drop_vsa_gates(module, state_dict, prefix, *args):
    for key in [k for k in state_dict if k.startswith(prefix) and VSA_GATE in k]:
        del state_dict[key]


def _pad_to_patch(x: torch.Tensor, patch_size) -> torch.Tensor:
    # ComfyUI common_dit.pad_to_patch_size, circular padding of the trailing axes
    pad = []
    for size, p in zip(reversed(x.shape[2:]), reversed(patch_size)):
        pad += [0, (p - size % p) % p]
    if any(pad):
        x = torch.nn.functional.pad(x, pad, mode="circular")
    return x
