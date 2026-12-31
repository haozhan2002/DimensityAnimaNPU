"""Empirical benchmark of FP16 vs INT8 weight storage formats on real Dimensity 9400+ (MT6991 / NPU 890).

Builds 1:1 full-scale Anima-2B 1-Block DiT probes (D=2048, H=16, S=1024, ctx=512)
using real Block-0 weights from `anima-turbo-v1.1.safetensors`, pushes each format
to the connected phone, and measures compile time, strict NPU offload, speed, and CosSim.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from safetensors_reader import SafeTensorsReader
from tflite_builder import TensorType, TFLiteGraphBuilder


def add_fp16_safe_layernorm_no_affine(gb: TFLiteGraphBuilder, x: int, pre_scale: float = 1.0 / 16.0, eps: float = 1e-6, prefix: str = "ln") -> int:
    mu = gb.mean(x, axis=-1, keep_dims=True, name=f"{prefix}_mu")
    xc = gb.sub(x, mu, name=f"{prefix}_sub")
    s_c = gb.add_const(np.array([pre_scale], dtype=np.float32), f"{prefix}_s")
    xs = gb.mul(xc, s_c, name=f"{prefix}_xs")
    v = gb.mean(gb.mul(xs, xs, name=f"{prefix}_sq"), axis=-1, keep_dims=True, name=f"{prefix}_var")
    eps_c = gb.add_const(np.array([eps * pre_scale * pre_scale], dtype=np.float32), f"{prefix}_eps")
    inv = gb.rsqrt(gb.add(v, eps_c, name=f"{prefix}_ve"), name=f"{prefix}_rsq")
    return gb.mul(xs, inv, name=f"{prefix}_out")


def add_fp16_safe_rmsnorm(gb: TFLiteGraphBuilder, x: int, dim: int, weight: np.ndarray, pre_scale: float = 1.0 / 16.0, eps: float = 1e-6, prefix: str = "rms") -> int:
    s_c = gb.add_const(np.array([pre_scale], dtype=np.float32), f"{prefix}_s")
    xs = gb.mul(x, s_c, name=f"{prefix}_xs")
    v = gb.mean(gb.mul(xs, xs, name=f"{prefix}_sq"), axis=-1, keep_dims=True, name=f"{prefix}_var")
    eps_c = gb.add_const(np.array([eps * pre_scale * pre_scale], dtype=np.float32), f"{prefix}_eps")
    inv = gb.rsqrt(gb.add(v, eps_c, name=f"{prefix}_ve"), name=f"{prefix}_rsq")
    w_c = gb.add_const(weight.astype(np.float32).reshape([1] * (len(gb.tensor_shape(x)) - 1) + [dim]), f"{prefix}_w")
    return gb.mul(gb.mul(xs, inv, name=f"{prefix}_n"), w_c, name=f"{prefix}_out")


def apply_split_half_rope(gb: TFLiteGraphBuilder, t_bhsd: int, cos_b1sd: int, sin_b1sd: int, prefix: str) -> int:
    t1, t2 = gb.split(t_bhsd, num_splits=2, axis=-1, name=f"{prefix}_sp")
    neg1 = gb.add_const(np.array([-1.0], dtype=np.float32), f"{prefix}_n1")
    rot = gb.concat([gb.mul(t2, neg1, name=f"{prefix}_nt2"), t1], axis=-1, name=f"{prefix}_rot")
    return gb.add(gb.mul(t_bhsd, cos_b1sd, name=f"{prefix}_cm"), gb.mul(rot, sin_b1sd, name=f"{prefix}_sm"), name=f"{prefix}_out")


def build_real_block0(safetensors_path: Path, weight_mode: str) -> bytes:
    with SafeTensorsReader(safetensors_path) as f:
        def load_np(subkey: str) -> np.ndarray:
            return f.get_float32(f"model.diffusion_model.blocks.0.{subkey}")

        sa_q, sa_k, sa_v, sa_o = load_np("self_attn.q_proj.weight"), load_np("self_attn.k_proj.weight"), load_np("self_attn.v_proj.weight"), load_np("self_attn.output_proj.weight")
        sa_qn, sa_kn = load_np("self_attn.q_norm.weight"), load_np("self_attn.k_norm.weight")

        ca_q, ca_k, ca_v, ca_o = load_np("cross_attn.q_proj.weight"), load_np("cross_attn.k_proj.weight"), load_np("cross_attn.v_proj.weight"), load_np("cross_attn.output_proj.weight")
        ca_qn, ca_kn = load_np("cross_attn.q_norm.weight"), load_np("cross_attn.k_norm.weight")

        mlp1, mlp2 = load_np("mlp.layer1.weight"), load_np("mlp.layer2.weight")

    seq_len, ctx_len, model_dim, ctx_dim, n_heads, head_dim = 1024, 512, 2048, 1024, 16, 128
    gb = TFLiteGraphBuilder(f"Real Anima Block0 ({weight_mode})")
    x = gb.add_input("x_tokens", [1, seq_len, model_dim], TensorType.FLOAT32)
    ctx = gb.add_input("context_embeds", [1, ctx_len, ctx_dim], TensorType.FLOAT32)
    adaln = gb.add_input("adaln_params", [1, 9, model_dim], TensorType.FLOAT32)
    rope_cos = gb.add_input("rope_cos", [1, 1, seq_len, head_dim], TensorType.FLOAT32)
    rope_sin = gb.add_input("rope_sin", [1, 1, seq_len, head_dim], TensorType.FLOAT32)

    sh_sa, sc_sa, gt_sa, sh_ca, sc_ca, gt_ca, sh_mlp, sc_mlp, gt_mlp = gb.split(adaln, 9, axis=1, name="adaln_sp")
    one = gb.add_const(np.array([1.0], dtype=np.float32), "one")
    scale_c = gb.add_const(np.array([head_dim ** -0.5], dtype=np.float32), "attn_scale")

    # 1. Self-Attention (exact LayerNorm no-affine + real Block-0 weights)
    h1 = gb.add(gb.mul(add_fp16_safe_layernorm_no_affine(gb, x, prefix="ln1"), gb.add(one, sc_sa)), sh_sa)
    q = gb.transpose(add_fp16_safe_rmsnorm(gb, gb.reshape(gb.fully_connected(h1, sa_q, weight_mode=weight_mode, name="sa_q"), [1, seq_len, n_heads, head_dim]), head_dim, sa_qn, prefix="sa_qn"), [0, 2, 1, 3])
    k = gb.transpose(add_fp16_safe_rmsnorm(gb, gb.reshape(gb.fully_connected(h1, sa_k, weight_mode=weight_mode, name="sa_k"), [1, seq_len, n_heads, head_dim]), head_dim, sa_kn, prefix="sa_kn"), [0, 2, 1, 3])
    v = gb.transpose(gb.reshape(gb.fully_connected(h1, sa_v, weight_mode=weight_mode, name="sa_v"), [1, seq_len, n_heads, head_dim]), [0, 2, 1, 3])
    q = apply_split_half_rope(gb, q, rope_cos, rope_sin, "sa_qr")
    k = apply_split_half_rope(gb, k, rope_cos, rope_sin, "sa_kr")
    sa_av = gb.batch_matmul(gb.softmax(gb.batch_matmul(gb.mul(q, scale_c), k, adj_y=True)), v)
    sa_out = gb.fully_connected(gb.reshape(gb.transpose(sa_av, [0, 2, 1, 3]), [1, seq_len, model_dim]), sa_o, weight_mode=weight_mode, name="sa_o")
    x = gb.add(x, gb.mul(sa_out, gt_sa))

    # 2. Cross-Attention
    h2 = gb.add(gb.mul(add_fp16_safe_layernorm_no_affine(gb, x, prefix="ln2"), gb.add(one, sc_ca)), sh_ca)
    cq = gb.transpose(add_fp16_safe_rmsnorm(gb, gb.reshape(gb.fully_connected(h2, ca_q, weight_mode=weight_mode, name="ca_q"), [1, seq_len, n_heads, head_dim]), head_dim, ca_qn, prefix="ca_qn"), [0, 2, 1, 3])
    ck = gb.transpose(add_fp16_safe_rmsnorm(gb, gb.reshape(gb.fully_connected(ctx, ca_k, weight_mode=weight_mode, name="ca_k"), [1, ctx_len, n_heads, head_dim]), head_dim, ca_kn, prefix="ca_kn"), [0, 2, 1, 3])
    cv = gb.transpose(gb.reshape(gb.fully_connected(ctx, ca_v, weight_mode=weight_mode, name="ca_v"), [1, ctx_len, n_heads, head_dim]), [0, 2, 1, 3])
    ca_av = gb.batch_matmul(gb.softmax(gb.batch_matmul(gb.mul(cq, scale_c), ck, adj_y=True)), cv)
    ca_out = gb.fully_connected(gb.reshape(gb.transpose(ca_av, [0, 2, 1, 3]), [1, seq_len, model_dim]), ca_o, weight_mode=weight_mode, name="ca_o")
    x = gb.add(x, gb.mul(ca_out, gt_ca))

    # 3. MLP (GELU)
    h3 = gb.add(gb.mul(add_fp16_safe_layernorm_no_affine(gb, x, prefix="ln3"), gb.add(one, sc_mlp)), sh_mlp)
    mh = gb.gelu(gb.fully_connected(h3, mlp1, weight_mode=weight_mode, name="mlp1"), approximate=False)
    mo = gb.fully_connected(mh, mlp2, weight_mode=weight_mode, name="mlp2")
    out = gb.add(x, gb.mul(mo, gt_mlp), name="output_tokens")
    gb.mark_output(out, "output_tokens")
    return gb.serialize()


def test_on_device(tflite_path: Path, label: str) -> None:
    adb = r"D:\Android\Sdk\platform-tools\adb.exe"
    dst = "/sdcard/Android/data/com.dimensity.anima/files/models/probes/anima_dit_1block_full2048.tflite"
    subprocess.run([adb, "push", str(tflite_path), dst], check=True, stdout=subprocess.DEVNULL)
    subprocess.run([adb, "shell", "am", "force-stop", "com.dimensity.anima"], check=True)
    subprocess.run([adb, "logcat", "-c"], check=True)
    subprocess.run([adb, "shell", "am", "start", "-n", "com.dimensity.anima/.MainActivity", "--ez", "auto_bench", "true"], check=True, stdout=subprocess.DEVNULL)

    p = subprocess.Popen(
        [adb, "logcat", "-v", "time", "DimensityAnima:I", "DimensityAnima.Bench:I", "litert:E", "tflite:E", "*:S"],
        stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace"
    )
    print(f"\n================ {label} ({tflite_path.stat().st_size / (1024*1024):.1f} MB) ================", flush=True)
    t0 = time.time()
    in_full = False
    for line in p.stdout:
        if "[3/3]" in line or "全尺寸" in line:
            in_full = True
        if in_full or "Unlegalized" in line or "Failed" in line:
            print(line, end="", flush=True)
        if "BENCHMARK_SUITE_FINISHED" in line or (time.time() - t0 > 90):
            break
    p.terminate()


def main() -> None:
    ckpt = Path(r"D:\claude project\clip\ComfyUI_3050\ComfyUI_windows_portable\ComfyUI\models\diffusion_models\anima-turbo-v1.1.safetensors")
    out_dir = Path(r"C:\Users\haozh\.gemini\antigravity\brain\671d0e9e-b2ee-4e6a-9dd1-ae2c1f6c3565\scratch\quant_bench")
    out_dir.mkdir(parents=True, exist_ok=True)

    for mode in ["fp16_dequant", "int8_pc_dequant", "int8_pt_dequant", "int8_direct"]:
        print(f"\n>>> Building real Anima-Turbo Block-0 ({mode})...", flush=True)
        raw = build_real_block0(ckpt, mode)
        p = out_dir / f"real_block0_{mode}.tflite"
        p.write_bytes(raw)
        test_on_device(p, f"REAL ANIMA BLOCK-0 [{mode}]")


if __name__ == "__main__":
    main()
