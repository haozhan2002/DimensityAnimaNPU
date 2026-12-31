"""Export Anima-Turbo (2B DiT) to Google LiteRT `.tflite` and AOT-compile for
MediaTek Dimensity 9400 / 9400+ (MT6991 / NPU 890) and Dimensity 9500 (MT6993 / NPU 990).

Recommended Host Environment:
  Linux x86_64 (Ubuntu 22.04/24.04 via WSL2 or Google Colab) with:
    pip install torch safetensors litert-torch ai-edge-litert ai-edge-litert-sdk-mediatek

Examples:
  # 1. AOT-compile the already-generated 1-block Anima probe for Dimensity 9400+ (MT6991):
  python export_anima_full.py --aot-only ../android-app/app/src/main/assets/probes/anima_dit_1block_probe.tflite --targets MT6991 MT6993

  # 2. Export real Anima-Turbo safetensors split into 4 sequential DiT segments (12GB RAM safe):
  python export_anima_full.py --anima-safetensors Anima-Turbo.safetensors --width 512 --height 512 --num-segments 4 --targets MT6991 MT6993
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional


def run_mediatek_aot(input_tflite: Path, output_tflite: Path, soc_name: str) -> None:
    """Compile a `.tflite` flatbuffer into a MediaTek NeuroPilot AOT binary."""
    from ai_edge_litert.aot.aot_compile import aot_compile
    from ai_edge_litert.aot.vendors.mediatek import target as mtk_target

    soc_enum = getattr(mtk_target.SocModel, soc_name, None)
    if soc_enum is None:
        supported = [a for a in dir(mtk_target.SocModel) if a.startswith("MT")]
        raise ValueError(f"Unknown MediaTek SocModel '{soc_name}'. Available: {supported}")

    target = mtk_target.Target(soc_enum)
    print(f"[AOT] Compiling {input_tflite.name} -> {output_tflite.name} (target={soc_name})...")
    compiled = aot_compile(
        str(input_tflite),
        target=target,
        keep_going=True,
    )
    if isinstance(compiled, (bytes, bytearray)):
        output_tflite.write_bytes(compiled)
    elif hasattr(compiled, "export"):
        compiled.export(str(output_tflite))
    else:
        # Handle LiteRT CompilationResult container variants across 2.x versions
        for attr in ("models", "compiled_model", "model_bytes"):
            if hasattr(compiled, attr):
                payload = getattr(compiled, attr)
                if isinstance(payload, (bytes, bytearray)):
                    output_tflite.write_bytes(payload)
                    break
        else:
            raise RuntimeError(f"Unexpected aot_compile return type: {type(compiled)}")
    print(f"[OK] Saved {output_tflite} ({output_tflite.stat().st_size / (1024 * 1024):.2f} MB)")


def export_anima_modules(
    safetensors_path: Optional[Path],
    out_dir: Path,
    width: int,
    height: int,
    num_segments: int,
    targets: List[str],
    skip_aot: bool,
    quantize: str,
) -> None:
    import torch
    import litert_torch  # type: ignore
    from anima_arch import (
        AnimaDiTHead,
        AnimaDiTSegment,
        AnimaDiTTail,
        AnimaLLMAdapterExport,
        map_comfy_anima_weights,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    lat_h, lat_w = height // 8, width // 8
    patch_h, patch_w = lat_h // 2, lat_w // 2
    seq_len = patch_h * patch_w
    model_dim = 2048
    ctx_len = 512
    ctx_dim = 1024
    head_dim = 128
    total_blocks = 28

    assert total_blocks % num_segments == 0, f"28 blocks must be divisible by num_segments={num_segments}"
    blocks_per_seg = total_blocks // num_segments

    weights = None
    if safetensors_path is not None:
        from safetensors.torch import load_file  # type: ignore
        print(f"[LOAD] Reading Anima checkpoint: {safetensors_path}")
        weights = map_comfy_anima_weights(load_file(str(safetensors_path), device="cpu"))

    def convert_and_save(module: torch.nn.Module, sample_inputs: tuple, filename: str, run_aot: bool = True) -> Path:
        module.eval()
        raw_path = out_dir / filename
        print(f"[EXPORT] Tracing {filename} with litert_torch (quant={quantize})...")
        edge_model = litert_torch.convert(module, sample_inputs)
        edge_model.export(str(raw_path))
        print(f"[OK] Base .tflite exported: {raw_path} ({raw_path.stat().st_size / (1024 * 1024):.2f} MB)")

        if run_aot and not skip_aot:
            for soc in targets:
                soc_dir = out_dir / soc
                soc_dir.mkdir(parents=True, exist_ok=True)
                run_mediatek_aot(raw_path, soc_dir / filename, soc)
        return raw_path

    # 1. LLMAdapter (CPU-friendly 1-shot text bridge)
    adapter = AnimaLLMAdapterExport()
    if weights is not None and weights["llm_adapter"]:
        adapter.load_state_dict(weights["llm_adapter"], strict=False)
    convert_and_save(
        adapter,
        (torch.randn(1, 256, 1024), torch.zeros(1, ctx_len, dtype=torch.int32)),
        "llm_adapter.tflite",
        run_aot=False,
    )

    # 2. DiT Head (PatchEmbed + Timestep MLP)
    head = AnimaDiTHead(patch_in_dim=64, model_channels=model_dim)
    if weights is not None and weights["head"]:
        head.load_state_dict(weights["head"], strict=False)
    convert_and_save(
        head,
        (torch.randn(1, seq_len, 64), torch.randn(1, model_dim)),
        "anima_dit_head.tflite",
        run_aot=True,
    )

    # 3. DiT Segments (28 blocks split across `num_segments`)
    sample_x = torch.randn(1, seq_len, model_dim)
    sample_ctx = torch.randn(1, ctx_len, ctx_dim)
    sample_adaln = torch.randn(1, 1, model_dim)
    sample_cos = torch.ones(1, 1, seq_len, head_dim)
    sample_sin = torch.zeros(1, 1, seq_len, head_dim)

    for seg_idx in range(num_segments):
        seg = AnimaDiTSegment(num_blocks=blocks_per_seg, model_channels=model_dim, crossattn_dim=ctx_dim, num_heads=16)
        if weights is not None and weights["blocks"]:
            start_b = seg_idx * blocks_per_seg
            seg_sd = {}
            for local_b in range(blocks_per_seg):
                src_prefix = f"blocks.{start_b + local_b}."
                dst_prefix = f"blocks.{local_b}."
                for bk, bv in weights["blocks"].items():
                    if bk.startswith(src_prefix):
                        seg_sd[dst_prefix + bk[len(src_prefix) :]] = bv
            seg.load_state_dict(seg_sd, strict=False)

        convert_and_save(
            seg,
            (sample_x, sample_ctx, sample_adaln, sample_cos, sample_sin),
            f"anima_dit_seg_{seg_idx}.tflite",
            run_aot=True,
        )

    # 4. DiT Tail (Final AdaLN + Unpatchify linear)
    tail = AnimaDiTTail(model_channels=model_dim, patch_out_dim=64)
    if weights is not None and weights["tail"]:
        tail.load_state_dict(weights["tail"], strict=False)
    convert_and_save(
        tail,
        (sample_x, sample_adaln),
        "anima_dit_tail.tflite",
        run_aot=True,
    )

    # 5. Write Android model_config.json for each target SoC
    for soc in (targets if not skip_aot else ["GENERIC"]):
        cfg_dir = (out_dir / soc) if not skip_aot else out_dir
        cfg_dir.mkdir(parents=True, exist_ok=True)
        cfg = {
            "model_family": "anima-turbo-2b",
            "target_soc": soc,
            "width": width,
            "height": height,
            "num_dit_segments": num_segments,
            "vae_nchw": False,
            "quantization": quantize,
        }
        (cfg_dir / "model_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        print(f"[OK] Wrote {cfg_dir / 'model_config.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Anima-Turbo MediaTek MT6991 / MT6993 LiteRT Converter")
    parser.add_argument("--aot-only", type=Path, default=None, help="Run MediaTek AOT compile on an existing .tflite file")
    parser.add_argument("--anima-safetensors", type=Path, default=None, help="Path to circlestone-labs Anima-Turbo .safetensors")
    parser.add_argument("--out-dir", type=Path, default=Path("./out/anima_mtk"), help="Output directory")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--num-segments", type=int, default=4, choices=[1, 2, 4, 7, 14], help="DiT block segments (4 recommended for 12GB RAM)")
    parser.add_argument("--targets", nargs="+", default=["MT6991", "MT6993"], help="MediaTek SoC targets (MT6991=D9400/9400+, MT6993=D9500)")
    parser.add_argument("--quantize", default="w8a16", choices=["fp16", "w8a16", "dynamic_int8"])
    parser.add_argument("--skip-aot", action="store_true", help="Export base .tflite only (for on-device NPU JIT compilation)")
    args = parser.parse_args()

    if args.aot_only is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for soc in args.targets:
            out_file = args.out_dir / f"{args.aot_only.stem}_{soc.lower()}_aot.tflite"
            run_mediatek_aot(args.aot_only, out_file, soc)
        return

    export_anima_modules(
        safetensors_path=args.anima_safetensors,
        out_dir=args.out_dir,
        width=args.width,
        height=args.height,
        num_segments=args.num_segments,
        targets=args.targets,
        skip_aot=args.skip_aot,
        quantize=args.quantize,
    )


if __name__ == "__main__":
    main()
