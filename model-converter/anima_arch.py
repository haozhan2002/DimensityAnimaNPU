"""MediaTek NPU-friendly PyTorch implementation of Anima (Cosmos-Predict2 MiniTrainDIT + LLMAdapter).

Derived from ComfyUI `comfy/ldm/anima/model.py` and `comfy/ldm/cosmos/predict2.py`,
with three structural adaptations specifically for MediaTek Dimensity 9400+ (MT6991 / NPU 890)
and Dimensity 9500 (MT6993 / NPU 990) LiteRT NeuroPilot execution:
  1. FP16SafeRMSNorm: pre-scales activations by 1/16 before squaring to prevent
     MDLA FP16 (>65504 -> +inf/NaN) overflow on diffusion intermediate states.
  2. External precomputed 3D-RoPE (cos, sin) and timestep embeddings: eliminates
     `SIN`/`COS`/`EXP` ops that break full NPU subgraph delegation on MT6991/MT6993.
  3. Block-range slicing (`AnimaDiTSegment`): supports exporting all 28 blocks as
     one monolithic model (16GB+ RAM) or K sequential segments (e.g. 4x7 blocks for 12GB RAM).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class FP16SafeRMSNorm(nn.Module):
    """Drop-in RMSNorm immune to MediaTek MDLA FP16 (>65504) squaring overflow."""

    def __init__(self, dim: int, eps: float = 1e-6, pre_scale: float = 1.0 / 16.0) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.pre_scale = pre_scale
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xs = x * self.pre_scale
        var = torch.mean(xs * xs, dim=-1, keepdim=True)
        inv_rms = torch.rsqrt(var + (self.eps * self.pre_scale * self.pre_scale))
        return (xs * inv_rms) * self.weight


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    # Use `x2 * -1.0` instead of unary `-x2` so TFLite exports MUL instead of NEG (opcode 59),
    # which MediaTek NeuroPilot np8.2.26 compiler plugin does not legalize.
    return torch.cat((x2 * (-1.0), x1), dim=-1)


def apply_split_half_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, S, D], cos/sin: [B, 1, S, D]
    return (x * cos) + (rotate_half(x) * sin)


class AnimaAttention(nn.Module):
    """Cosmos-Predict2 / Anima Multi-Head Attention with FP16-safe QK-Norm."""

    def __init__(
        self,
        query_dim: int,
        context_dim: Optional[int] = None,
        n_heads: int = 16,
        head_dim: int = 128,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.is_selfattn = context_dim is None
        context_dim = query_dim if context_dim is None else context_dim
        inner_dim = n_heads * head_dim
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5

        self.q_proj = nn.Linear(query_dim, inner_dim, bias=False)
        self.k_proj = nn.Linear(context_dim, inner_dim, bias=False)
        self.v_proj = nn.Linear(context_dim, inner_dim, bias=False)
        self.output_proj = nn.Linear(inner_dim, query_dim, bias=False)

        self.q_norm = FP16SafeRMSNorm(head_dim, eps=eps)
        self.k_norm = FP16SafeRMSNorm(head_dim, eps=eps)

    def forward(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, seq_q, _ = x.shape
        kv_in = x if context is None else context
        seq_k = kv_in.shape[1]

        q = self.q_proj(x).reshape(b, seq_q, self.n_heads, self.head_dim)
        k = self.k_proj(kv_in).reshape(b, seq_k, self.n_heads, self.head_dim)
        v = self.v_proj(kv_in).reshape(b, seq_k, self.n_heads, self.head_dim)

        q = self.q_norm(q).transpose(1, 2)  # [B, H, Sq, D]
        k = self.k_norm(k).transpose(1, 2)  # [B, H, Sk, D]
        v = v.transpose(1, 2)

        if self.is_selfattn and rope_cos is not None and rope_sin is not None:
            q = apply_split_half_rope(q, rope_cos, rope_sin)
            k = apply_split_half_rope(k, rope_cos, rope_sin)

        # Explicit matmul+softmax (cleaner LiteRT / NeuroPilot lowering than fused SDPA)
        attn_scores = torch.matmul(q * self.scale, k.transpose(-2, -1))
        attn_probs = F.softmax(attn_scores, dim=-1)
        out = torch.matmul(attn_probs, v)
        out = out.transpose(1, 2).reshape(b, seq_q, self.n_heads * self.head_dim)
        return self.output_proj(out)


class GPT2FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.layer1 = nn.Linear(d_model, d_ff, bias=False)
        self.activation = nn.GELU()
        self.layer2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer2(self.activation(self.layer1(x)))


class AnimaDiTBlock(nn.Module):
    """Single Cosmos-Predict2 / Anima MiniTrainDIT transformer block."""

    def __init__(
        self,
        model_channels: int = 2048,
        crossattn_dim: int = 1024,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        head_dim = model_channels // num_heads
        self.norm1 = FP16SafeRMSNorm(model_channels)
        self.self_attn = AnimaAttention(model_channels, None, n_heads=num_heads, head_dim=head_dim)

        self.norm2 = FP16SafeRMSNorm(model_channels)
        self.cross_attn = AnimaAttention(model_channels, crossattn_dim, n_heads=num_heads, head_dim=head_dim)

        self.norm3 = FP16SafeRMSNorm(model_channels)
        self.mlp = GPT2FeedForward(model_channels, int(model_channels * mlp_ratio))

        # AdaLN modulation per block: (shift, scale, gate) x 3
        self.adaln_modulation_self_attn = nn.Sequential(
            nn.SiLU(),
            nn.Linear(model_channels, 3 * model_channels, bias=False),
        )
        self.adaln_modulation_cross_attn = nn.Sequential(
            nn.SiLU(),
            nn.Linear(model_channels, 3 * model_channels, bias=False),
        )
        self.adaln_modulation_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(model_channels, 3 * model_channels, bias=False),
        )

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        adaln_emb: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> torch.Tensor:
        # adaln_emb: [B, 1, D]
        sh_sa, sc_sa, gt_sa = self.adaln_modulation_self_attn(adaln_emb).chunk(3, dim=-1)
        h1 = self.norm1(x) * (1.0 + sc_sa) + sh_sa
        x = x + gt_sa * self.self_attn(h1, None, rope_cos=rope_cos, rope_sin=rope_sin)

        sh_ca, sc_ca, gt_ca = self.adaln_modulation_cross_attn(adaln_emb).chunk(3, dim=-1)
        h2 = self.norm2(x) * (1.0 + sc_ca) + sh_ca
        x = x + gt_ca * self.cross_attn(h2, context)

        sh_m, sc_m, gt_m = self.adaln_modulation_mlp(adaln_emb).chunk(3, dim=-1)
        h3 = self.norm3(x) * (1.0 + sc_m) + sh_m
        x = x + gt_m * self.mlp(h3)
        return x


class AnimaDiTHead(nn.Module):
    """PatchEmbed + Timestep MLP projecting CPU sinusoidal embedding into AdaLN embedding."""

    def __init__(self, patch_in_dim: int = 64, model_channels: int = 2048) -> None:
        super().__init__()
        self.x_embedder = nn.Linear(patch_in_dim, model_channels, bias=False)
        self.t_embedder = nn.Sequential(
            nn.Linear(model_channels, model_channels, bias=False),
            nn.SiLU(),
            nn.Linear(model_channels, model_channels, bias=False),
        )

    def forward(self, patch_tokens: torch.Tensor, t_sinusoidal: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # patch_tokens: [B, S, 64], t_sinusoidal: [B, D] -> returns (hidden [B, S, D], adaln_emb [B, 1, D])
        hidden = self.x_embedder(patch_tokens)
        adaln_emb = self.t_embedder(t_sinusoidal).unsqueeze(1)
        return hidden, adaln_emb


class AnimaDiTSegment(nn.Module):
    """Contiguous slice of Anima DiT blocks `[start_block, end_block)` for NPU compilation."""

    def __init__(
        self,
        num_blocks: int,
        model_channels: int = 2048,
        crossattn_dim: int = 1024,
        num_heads: int = 16,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                AnimaDiTBlock(
                    model_channels=model_channels,
                    crossattn_dim=crossattn_dim,
                    num_heads=num_heads,
                )
                for _ in range(num_blocks)
            ]
        )

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        adaln_emb: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x, context, adaln_emb, rope_cos, rope_sin)
        return x


class AnimaDiTTail(nn.Module):
    """Final AdaLN norm + linear unpatchify projection `[B, S, D] -> [B, S, 64]`."""

    def __init__(self, model_channels: int = 2048, patch_out_dim: int = 64) -> None:
        super().__init__()
        self.norm_final = FP16SafeRMSNorm(model_channels)
        self.adaln_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(model_channels, 2 * model_channels, bias=False),
        )
        self.linear = nn.Linear(model_channels, patch_out_dim, bias=False)

    def forward(self, x: torch.Tensor, adaln_emb: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaln_modulation(adaln_emb).chunk(2, dim=-1)
        x = self.norm_final(x) * (1.0 + scale) + shift
        return self.linear(x)


class AnimaLLMAdapterExport(nn.Module):
    """Standalone exportable wrapper for Anima's 6-layer LLMAdapter (Qwen3 -> T5-aligned context)."""

    def __init__(
        self,
        vocab_size: int = 32128,
        source_dim: int = 1024,
        model_dim: int = 1024,
        num_layers: int = 6,
        num_heads: int = 16,
    ) -> None:
        super().__init__()
        head_dim = model_dim // num_heads
        self.embed = nn.Embedding(vocab_size, model_dim)
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(
                nn.ModuleDict(
                    {
                        "norm_sa": FP16SafeRMSNorm(model_dim),
                        "sa": AnimaAttention(model_dim, None, n_heads=num_heads, head_dim=head_dim),
                        "norm_ca": FP16SafeRMSNorm(model_dim),
                        "ca": AnimaAttention(model_dim, source_dim, n_heads=num_heads, head_dim=head_dim),
                        "norm_mlp": FP16SafeRMSNorm(model_dim),
                        "mlp": GPT2FeedForward(model_dim, model_dim * 4),
                    }
                )
            )
        self.out_proj = nn.Linear(model_dim, model_dim)
        self.norm = FP16SafeRMSNorm(model_dim)

    def forward(self, qwen_hidden: torch.Tensor, t5_token_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(t5_token_ids)
        for layer in self.layers:
            x = x + layer["sa"](layer["norm_sa"](x))
            x = x + layer["ca"](layer["norm_ca"](x), qwen_hidden)
            x = x + layer["mlp"](layer["norm_mlp"](x))
        return self.norm(self.out_proj(x))


def map_comfy_anima_weights(raw_state_dict: Dict[str, torch.Tensor]) -> Dict[str, Dict[str, torch.Tensor]]:
    """Splits a ComfyUI `circlestone-labs/Anima` safetensors state_dict into modular buckets.

    Handles common key prefixes (`net.`, `model.diffusion_model.`, `llm_adapter.`).
    Returns dict with keys: `'head'`, `'blocks'` (list-indexed dict), `'tail'`, `'llm_adapter'`.
    """
    buckets: Dict[str, Dict[str, torch.Tensor]] = {
        "head": {},
        "blocks": {},
        "tail": {},
        "llm_adapter": {},
    }
    for k, v in raw_state_dict.items():
        clean = k
        for prefix in ("model.diffusion_model.", "net."):
            if clean.startswith(prefix):
                clean = clean[len(prefix) :]
        if clean.startswith("llm_adapter."):
            buckets["llm_adapter"][clean[len("llm_adapter.") :]] = v
        elif clean.startswith("blocks."):
            buckets["blocks"][clean] = v
        elif clean.startswith("final_layer."):
            buckets["tail"][clean[len("final_layer.") :]] = v
        else:
            buckets["head"][clean] = v
    return buckets
