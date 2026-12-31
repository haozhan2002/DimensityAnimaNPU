"""Generate MediaTek Dimensity 9400+ (MT6991) / 9500 (MT6993) LiteRT NPU probe models.

Creates two verified `.tflite` models directly in `android-app/app/src/main/assets/probes/`:
1. `probe_conv_matmul.tflite`
   - Fast sanity probe (Conv2D 3x3 + Residual Add + Conv2D 1x1 + FC).
   - Verifies MediaTek NeuroPilot NPU compilation, dispatch, latency, and accuracy.
2. `anima_dit_1block_probe.tflite`
   - Exact 1-layer Anima (Cosmos-Predict2 MiniTrainDIT) block with:
     * AdaLN shift/scale/gate modulation
     * FP16-safe RMSNorm (pre-scaled before squaring to prevent >65504 MDLA overflow)
     * QK-Norm (per-head FP16-safe RMSNorm)
     * Precomputed split-half 3D-RoPE (zero SIN/COS ops inside NPU graph!)
     * Multi-head Self-Attention + Cross-Attention (Qwen3+LLMAdapter context)
     * GPT2 FeedForward MLP with GELU

Optional `--full-anima-1block` creates a full-scale 1-layer Anima 2B DiT
(D=2048, H=16, head_dim=128, S=1024, ctx=512, ctx_dim=1024) for `adb push`
benchmarking directly on Dimensity 9400+ / 9500.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np

from tflite_builder import Activation, Padding, TensorType, TFLiteGraphBuilder


def add_fp16_safe_rmsnorm(
    gb: TFLiteGraphBuilder,
    x: int,
    dim: int,
    weight: np.ndarray,
    pre_scale: float = 1.0 / 16.0,
    eps: float = 1e-6,
    prefix: str = "rms",
) -> int:
    """FP16-safe RMSNorm tailored for MediaTek MDLA (max FP16 = 65504).

    Standard `x * x` overflows FP16 whenever `|x| > 256` (common in Diffusion
    Transformer activations). Scaling by `s = 1/16` before squaring raises the
    overflow threshold to `|x| > 4096` while mathematically preserving RMSNorm:
        rms_scaled = sqrt(mean((s * x)^2) + (s^2 * eps))
        y = (s * x) * rsqrt(mean((s * x)^2) + (s^2 * eps)) * weight
    """
    s_const = gb.add_const(np.array([pre_scale], dtype=np.float32), f"{prefix}_s")
    xs = gb.mul(x, s_const, name=f"{prefix}_scaled")
    x2 = gb.mul(xs, xs, name=f"{prefix}_sq")
    m2 = gb.mean(x2, axis=-1, keep_dims=True, name=f"{prefix}_mean")
    eps_const = gb.add_const(np.array([eps * pre_scale * pre_scale], dtype=np.float32), f"{prefix}_eps")
    var = gb.add(m2, eps_const, name=f"{prefix}_var")
    inv_rms = gb.rsqrt(var, name=f"{prefix}_rsqrt")
    normed = gb.mul(xs, inv_rms, name=f"{prefix}_norm")
    w_const = gb.add_const(weight.astype(np.float32).reshape([1] * (len(gb.tensor_shape(x)) - 1) + [dim]), f"{prefix}_w")
    return gb.mul(normed, w_const, name=f"{prefix}_out")


def apply_split_half_rope(
    gb: TFLiteGraphBuilder,
    t_bhsd: int,
    cos_b1sd: int,
    sin_b1sd: int,
    prefix: str = "rope",
) -> int:
    """Apply Anima / Cosmos-Predict2 split-half RoPE without SIN/COS or NEG ops.

    Note: MediaTek NeuroPilot LiteRT compiler plugin (np8.2.26 on MT6991) rejects
    TFLite `NEG` (opcode 59), so we compute `-t2` via `MUL(t2, -1.0f)` to keep
    100% of Anima DiT ops inside a single NPU partition.
    """
    t1, t2 = gb.split(t_bhsd, num_splits=2, axis=-1, name=f"{prefix}_split")
    neg_one = gb.add_const(np.array([-1.0], dtype=np.float32), f"{prefix}_neg1")
    neg_t2 = gb.mul(t2, neg_one, name=f"{prefix}_neg")
    rot = gb.concat([neg_t2, t1], axis=-1, name=f"{prefix}_rot")
    a = gb.mul(t_bhsd, cos_b1sd, name=f"{prefix}_cos_mul")
    b = gb.mul(rot, sin_b1sd, name=f"{prefix}_sin_mul")
    return gb.add(a, b, name=f"{prefix}_out")


def add_anima_attention(
    gb: TFLiteGraphBuilder,
    x_bsd: int,
    context_bmd: int,
    n_heads: int,
    head_dim: int,
    rng: np.random.Generator,
    rope_cos: int | None = None,
    rope_sin: int | None = None,
    prefix: str = "attn",
) -> int:
    b, seq_q, d_q = gb.tensor_shape(x_bsd)
    _, seq_k, d_k = gb.tensor_shape(context_bmd)
    inner_dim = n_heads * head_dim
    w_scale = 0.02

    q_lin = gb.fully_connected(x_bsd, rng.normal(0, w_scale, (inner_dim, d_q)), name=f"{prefix}_q")
    k_lin = gb.fully_connected(context_bmd, rng.normal(0, w_scale, (inner_dim, d_k)), name=f"{prefix}_k")
    v_lin = gb.fully_connected(context_bmd, rng.normal(0, w_scale, (inner_dim, d_k)), name=f"{prefix}_v")

    q_bshd = gb.reshape(q_lin, [b, seq_q, n_heads, head_dim], f"{prefix}_q_r")
    k_bshd = gb.reshape(k_lin, [b, seq_k, n_heads, head_dim], f"{prefix}_k_r")
    v_bshd = gb.reshape(v_lin, [b, seq_k, n_heads, head_dim], f"{prefix}_v_r")

    # Anima QK-Norm (RMSNorm over head_dim)
    q_normed = add_fp16_safe_rmsnorm(gb, q_bshd, head_dim, np.ones(head_dim, dtype=np.float32), prefix=f"{prefix}_qn")
    k_normed = add_fp16_safe_rmsnorm(gb, k_bshd, head_dim, np.ones(head_dim, dtype=np.float32), prefix=f"{prefix}_kn")

    # [B, H, S, D]
    q = gb.transpose(q_normed, [0, 2, 1, 3], f"{prefix}_q_t")
    k = gb.transpose(k_normed, [0, 2, 1, 3], f"{prefix}_k_t")
    v = gb.transpose(v_bshd, [0, 2, 1, 3], f"{prefix}_v_t")

    if rope_cos is not None and rope_sin is not None:
        q = apply_split_half_rope(gb, q, rope_cos, rope_sin, prefix=f"{prefix}_q_rope")
        k = apply_split_half_rope(gb, k, rope_cos, rope_sin, prefix=f"{prefix}_k_rope")

    scale_c = gb.add_const(np.array([head_dim ** -0.5], dtype=np.float32), f"{prefix}_scale")
    q_scaled = gb.mul(q, scale_c, name=f"{prefix}_q_scaled")

    # [B, H, Sq, Sk]
    scores = gb.batch_matmul(q_scaled, k, adj_x=False, adj_y=True, name=f"{prefix}_qk")
    probs = gb.softmax(scores, beta=1.0, name=f"{prefix}_sm")
    # [B, H, Sq, D]
    attn_bhsd = gb.batch_matmul(probs, v, adj_x=False, adj_y=False, name=f"{prefix}_av")
    attn_bshd = gb.transpose(attn_bhsd, [0, 2, 1, 3], f"{prefix}_out_t")
    attn_flat = gb.reshape(attn_bshd, [b, seq_q, inner_dim], f"{prefix}_out_r")
    return gb.fully_connected(attn_flat, rng.normal(0, w_scale, (d_q, inner_dim)), name=f"{prefix}_o")


def build_conv_matmul_probe(seed: int = 42) -> bytes:
    rng = np.random.default_rng(seed)
    gb = TFLiteGraphBuilder("Dimensity NPU Conv+MatMul Probe (MT6991/MT6993)")
    x = gb.add_input("input_x", [1, 64, 64, 64], TensorType.FLOAT32)

    c1 = gb.conv2d(x, rng.normal(0, 0.05, (64, 3, 3, 64)), padding=Padding.SAME, activation=Activation.RELU, name="conv3x3")
    r1 = gb.add(x, c1, name="res_add")
    c2 = gb.conv2d(r1, rng.normal(0, 0.05, (64, 1, 1, 64)), padding=Padding.SAME, activation=Activation.NONE, name="conv1x1")
    flat = gb.reshape(c2, [1, 4096, 64], "flatten")
    fc = gb.fully_connected(flat, rng.normal(0, 0.05, (64, 64)), name="proj")
    out = gb.reshape(fc, [1, 64, 64, 64], "output_y")
    gb.mark_output(out, "output_y")
    return gb.serialize()


def build_anima_dit_1block_probe(
    seq_len: int = 256,
    ctx_len: int = 64,
    model_dim: int = 256,
    ctx_dim: int = 256,
    n_heads: int = 4,
    seed: int = 2026,
) -> bytes:
    """Build a single Anima MiniTrainDIT block (AdaLN + SelfAttn + RoPE + CrossAttn + GELU MLP)."""
    assert model_dim % n_heads == 0
    head_dim = model_dim // n_heads
    rng = np.random.default_rng(seed)

    gb = TFLiteGraphBuilder(
        f"Anima MiniTrainDIT 1-Block Probe (S={seq_len}, C={ctx_len}, D={model_dim}, H={n_heads})"
    )

    # Inputs matching real Anima NPU execution contract (zero SIN/COS inside graph!)
    x = gb.add_input("x_tokens", [1, seq_len, model_dim], TensorType.FLOAT32)
    ctx = gb.add_input("context_embeds", [1, ctx_len, ctx_dim], TensorType.FLOAT32)
    adaln = gb.add_input("adaln_params", [1, 9, model_dim], TensorType.FLOAT32)
    rope_cos = gb.add_input("rope_cos", [1, 1, seq_len, head_dim], TensorType.FLOAT32)
    rope_sin = gb.add_input("rope_sin", [1, 1, seq_len, head_dim], TensorType.FLOAT32)

    # Split AdaLN modulation: (shift, scale, gate) x 3 (self-attn, cross-attn, mlp)
    mods = gb.split(adaln, num_splits=9, axis=1, name="adaln_split")
    sh_sa, sc_sa, gt_sa, sh_ca, sc_ca, gt_ca, sh_mlp, sc_mlp, gt_mlp = mods

    one_c = gb.add_const(np.array([1.0], dtype=np.float32), "const_one")

    # 1. Self-Attention with AdaLN + FP16-safe RMSNorm + QK-Norm + 3D-RoPE
    x_norm1 = add_fp16_safe_rmsnorm(gb, x, model_dim, np.ones(model_dim, dtype=np.float32), prefix="norm1")
    x_mod1 = gb.add(gb.mul(x_norm1, gb.add(one_c, sc_sa, name="sc_sa_p1"), name="mod1_m"), sh_sa, name="mod1_a")
    sa_out = add_anima_attention(
        gb,
        x_mod1,
        x_mod1,
        n_heads=n_heads,
        head_dim=head_dim,
        rng=rng,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        prefix="self_attn",
    )
    x = gb.add(x, gb.mul(sa_out, gt_sa, name="sa_gate"), name="res_sa")

    # 2. Cross-Attention with Qwen3+LLMAdapter context
    x_norm2 = add_fp16_safe_rmsnorm(gb, x, model_dim, np.ones(model_dim, dtype=np.float32), prefix="norm2")
    x_mod2 = gb.add(gb.mul(x_norm2, gb.add(one_c, sc_ca, name="sc_ca_p1"), name="mod2_m"), sh_ca, name="mod2_a")
    ca_out = add_anima_attention(
        gb,
        x_mod2,
        ctx,
        n_heads=n_heads,
        head_dim=head_dim,
        rng=rng,
        rope_cos=None,
        rope_sin=None,
        prefix="cross_attn",
    )
    x = gb.add(x, gb.mul(ca_out, gt_ca, name="ca_gate"), name="res_ca")

    # 3. GPT2FeedForward MLP (D -> 4D -> GELU -> D)
    x_norm3 = add_fp16_safe_rmsnorm(gb, x, model_dim, np.ones(model_dim, dtype=np.float32), prefix="norm3")
    x_mod3 = gb.add(gb.mul(x_norm3, gb.add(one_c, sc_mlp, name="sc_mlp_p1"), name="mod3_m"), sh_mlp, name="mod3_a")
    mlp_h = gb.fully_connected(x_mod3, rng.normal(0, 0.02, (model_dim * 4, model_dim)), name="mlp_fc1")
    mlp_act = gb.gelu(mlp_h, approximate=False, name="mlp_gelu")
    mlp_out = gb.fully_connected(mlp_act, rng.normal(0, 0.02, (model_dim, model_dim * 4)), name="mlp_fc2")
    out = gb.add(x, gb.mul(mlp_out, gt_mlp, name="mlp_gate"), name="output_tokens")

    gb.mark_output(out, "output_tokens")
    return gb.serialize()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate MediaTek NPU LiteRT probe models.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "android-app" / "app" / "src" / "main" / "assets" / "probes",
        help="Output directory for bundled probe .tflite files.",
    )
    parser.add_argument(
        "--full-anima-1block",
        action="store_true",
        help="Also generate a true 1:1 Anima-2B 1-block probe (D=2048, H=16, S=1024, ~280MB) in model-converter/out/.",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    conv_bytes = build_conv_matmul_probe()
    conv_path = args.out_dir / "probe_conv_matmul.tflite"
    conv_path.write_bytes(conv_bytes)
    print(f"[OK] {conv_path} ({len(conv_bytes) / 1024:.1f} KB)")

    dit_bytes = build_anima_dit_1block_probe(
        seq_len=256, ctx_len=64, model_dim=256, ctx_dim=256, n_heads=4
    )
    dit_path = args.out_dir / "anima_dit_1block_probe.tflite"
    dit_path.write_bytes(dit_bytes)
    print(f"[OK] {dit_path} ({len(dit_bytes) / (1024 * 1024):.2f} MB)")

    if args.full_anima_1block:
        full_dir = Path(__file__).resolve().parent / "out"
        full_dir.mkdir(parents=True, exist_ok=True)
        full_bytes = build_anima_dit_1block_probe(
            seq_len=1024, ctx_len=512, model_dim=2048, ctx_dim=1024, n_heads=16
        )
        full_path = full_dir / "anima_dit_1block_full2048.tflite"
        full_path.write_bytes(full_bytes)
        print(f"[OK] {full_path} ({len(full_bytes) / (1024 * 1024):.2f} MB)")


if __name__ == "__main__":
    main()
