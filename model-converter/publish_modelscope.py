"""Generate manifest.json (with SHA-256) + ModelScope README.md and upload
the Dimensity 9400+ / 9500 LiteRT Anima-Turbo bundle to ModelScope (魔搭社区).

Usage:
    set MODELSCOPE_API_TOKEN=ms-...
    python model-converter/publish_modelscope.py --repo-id caacobe/anima-turbo-v1.1-dimensity-npu
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List


EXPECTED_FILES_ORDER = [
    ("model_config.json", "config"),
    ("qwen3_vocab.json", "tokenizer"),
    ("qwen3_merges.txt", "tokenizer"),
    ("t5xxl_tokenizer.json", "tokenizer"),
    ("anima_dit_tail.tflite", "dit"),
    ("wan21_vae_decoder.tflite", "vae"),
    ("llm_adapter_embed.f16", "text"),
    ("llm_adapter.tflite", "text"),
    ("qwen3_embed.f16", "text"),
    ("qwen3_06b_encoder.tflite", "text"),
    ("anima_dit_head_adaln.tflite", "dit"),
    ("anima_dit_seg_0.tflite", "dit"),
    ("anima_dit_seg_1.tflite", "dit"),
    ("anima_dit_seg_2.tflite", "dit"),
    ("anima_dit_seg_3.tflite", "dit"),
    ("anima_dit_seg_4.tflite", "dit"),
    ("anima_dit_seg_5.tflite", "dit"),
    ("anima_dit_seg_6.tflite", "dit"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def build_manifest(bundle_dir: Path, repo_id: str, version: str = "1.0.0") -> Dict:
    cfg_path = bundle_dir / "model_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    width = int(cfg.get("width", 512))
    height = int(cfg.get("height", 512))

    # Collect expected files first, then any extra files (excluding manifest/README)
    seen = set()
    ordered: List[tuple[Path, str]] = []
    for name, cat in EXPECTED_FILES_ORDER:
        p = bundle_dir / name
        if p.is_file():
            ordered.append((p, cat))
            seen.add(name)
    for p in sorted(bundle_dir.iterdir()):
        if p.is_file() and p.name not in seen and p.name not in ("manifest.json", "README.md"):
            ordered.append((p, "extra"))

    files_entry = []
    total_bytes = 0
    t0 = time.time()
    print(f"[1/3] Computing SHA-256 for {len(ordered)} files in {bundle_dir}...", flush=True)
    for p, cat in ordered:
        size = p.stat().st_size
        total_bytes += size
        digest = sha256_file(p)
        files_entry.append(
            {
                "path": p.name,
                "local_name": p.name,
                "size": size,
                "sha256": digest,
                "category": cat,
            }
        )
        print(f"  - {p.name:30s} {size / (1024*1024):7.2f} MB  sha256={digest[:12]}...", flush=True)

    model_family = cfg.get("model_family", "anima-turbo-v1.2")
    manifest = {
        "schema_version": 1,
        "pack_id": f"{model_family}-{width}x{height}",
        "repo_id": repo_id,
        "display_name": f"{model_family} ({width}x{height} · 天玑全系 NPU 原地多分辨率包)",
        "model_family": model_family,
        "version": version,
        "width": width,
        "height": height,
        "supported_socs": ["MT6991", "MT6993", "MT6989", "MT6899", "MT6897", "MT6985"],
        "min_free_bytes": total_bytes + int(3.8 * 1024 * 1024 * 1024),
        "total_bytes": total_bytes,
        "files": files_entry,
    }
    manifest_path = bundle_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[OK] Wrote {manifest_path.name}: {len(files_entry)} files, "
        f"{total_bytes / (1024*1024*1024):.2f} GB in {time.time() - t0:.1f}s",
        flush=True,
    )
    return manifest


def build_model_card(bundle_dir: Path, repo_id: str, manifest: Dict) -> None:
    total_gb = manifest["total_bytes"] / (1024 * 1024 * 1024)
    family = manifest.get("model_family", "anima-turbo-v1.2")
    card = f"""---
license: other
tasks:
  - text-to-image-synthesis
frameworks:
  - pytorch
tags:
  - mediatek
  - dimensity
  - npu
  - litert
  - anima
  - cosmos-predict2
  - android
---

# {family} for MediaTek Dimensity NPU (LiteRT)

本仓库提供专为 **联发科天玑系列 NPU**（主力支持 **天玑 9400 / 9400+ `MT6991`** 与 **天玑 9500 `MT6993`**，开放测试天玑 9300 / 9400e / 8400 / 8300 / 9200 等）适配的 **{family}** 完整端侧推理权重包（默认 {manifest['width']}×{manifest['height']}，配合 v1.2.0 客户端支持**单包零流量原地多分辨率切换**，共 {len(manifest['files'])} 个文件，总计 {total_gb:.2f} GB）。

## 特性亮点
- **一份权重通吃多机型 & 多分辨率**：基于 Google AI Edge LiteRT 2.5.0 + MediaTek NeuroPilot 端侧 JIT 编译缓存 + 客户端原地 FlatBuffer 维度适配，下载这一份权重即可在手机上切换 `512×512`、`512×768`、`768×512`、`768×1024` 等分辨率。
- **100% NPU 全下沉（`NPU_STRICT` 实测通过）**：全部 28 层 Anima-Turbo DiT（拆分为 7 段 × 4 层 `fp16_dequant`）在天玑 9400+ NPU 890 上实现 100% 硬件单分区下沉。
- **数学等价残差流缩放（`R=1→8→64`）**：彻底解决 Anima 真实权重在 NPU 原生 FP16 下的溢出问题，全 28 层与 FP32 基准余弦相似度 `>0.999`，真机全程 `NaN=0, Inf=0`。
- **完整三阶段管线**：包含 Qwen3-0.6B（`int8_direct` + 外部 FP16 词表）、6 层 Anima LLMAdapter、28 层 {family} DiT、以及 2D 化无损折叠的 Wan 2.1 16 通道 VAE（仅 48.4 MB）。

## 使用方式
1. 在联发科天玑安卓手机上安装 **Dimensity Anima NPU v1.2.0+** App；
2. 打开 App 进入 **「模型管理」** 标签页，点击 **「从魔搭一键下载」**（支持后台前台服务、断点续传与 SHA-256 校验）；
3. 魔搭仓库 ID：`{repo_id}`。

## 致谢与许可声明
本仓库仅提供面向联发科天玑 NPU 的 LiteRT 格式转换与端侧推理适配，原始权重版权与非商用条款归属各自原作者：
- **{family}**：`circlestone-labs/Anima`（CircleStone Labs Non-Commercial License，基于 NVIDIA Cosmos-Predict2）
- **Qwen3-0.6B**：Alibaba Qwen Team（Apache-2.0）
- **Wan 2.1 / Qwen-Image 16ch VAE**：Alibaba Wan Team（Apache-2.0）
- **Google AI Edge LiteRT**：Google（Apache-2.0）
"""
    (bundle_dir / "README.md").write_text(card, encoding="utf-8")
    print("[OK] Wrote README.md (ModelScope Model Card)", flush=True)


def upload_to_modelscope(bundle_dir: Path, repo_id: str, token: str, model_family: str = "anima-turbo-v1.2") -> None:
    from modelscope.hub.api import HubApi
    from modelscope.hub.constants import Licenses, ModelVisibility

    api = HubApi()
    print("[2/3] Logging in to ModelScope Hub...", flush=True)
    api.login(token)

    try:
        api.get_model(repo_id)
        print(f"  [OK] Repo already exists: {repo_id}", flush=True)
    except Exception:
        print(f"  [INFO] Creating public ModelScope repo: {repo_id}...", flush=True)
        api.create_model(
            model_id=repo_id,
            visibility=ModelVisibility.PUBLIC,
            license=Licenses.APACHE_V2,
            chinese_name=f"{model_family} 天玑全系 NPU 端侧权重包",
        )
        print(f"  [OK] Created public repo: https://modelscope.cn/models/{repo_id}", flush=True)

    print(f"[3/3] Uploading folder {bundle_dir} -> {repo_id} (chunked LFS)...", flush=True)
    t0 = time.time()
    api.upload_folder(
        repo_id=repo_id,
        folder_path=str(bundle_dir),
        path_in_repo="",
        commit_message=f"Upload {model_family} FP16-safe LiteRT bundle for MediaTek Dimensity NPU",
        repo_type="model",
    )
    print(f"=== UPLOAD COMPLETE in {time.time() - t0:.1f}s! ===", flush=True)
    print(f"Model URL: https://modelscope.cn/models/{repo_id}", flush=True)
    print(
        f"Manifest URL: https://modelscope.cn/api/v1/models/{repo_id}/repo?Revision=master&FilePath=manifest.json",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Package manifest.json and publish Anima NPU bundle to ModelScope")
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "out" / "anima_bundle_512",
    )
    parser.add_argument("--repo-id", required=True, help="ModelScope repo ID, e.g. caacobe/anima-turbo-v1.1-dimensity-npu")
    parser.add_argument("--version", default="1.0.0")
    parser.add_argument("--token", default=os.environ.get("MODELSCOPE_API_TOKEN", ""))
    parser.add_argument("--skip-upload", action="store_true", help="Only generate manifest.json and README.md")
    args = parser.parse_args()

    manifest = build_manifest(args.bundle_dir, args.repo_id, version=args.version)
    build_model_card(args.bundle_dir, args.repo_id, manifest)

    if not args.skip_upload:
        if not args.token:
            print("ERROR: Provide --token or set MODELSCOPE_API_TOKEN", file=sys.stderr)
            sys.exit(1)
        upload_to_modelscope(args.bundle_dir, args.repo_id, args.token, model_family=manifest.get("model_family", "anima-turbo-v1.2"))


if __name__ == "__main__":
    main()
