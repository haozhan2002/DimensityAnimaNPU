# Dimensity Anima NPU — 联发科天玑全系 NPU 本地 AI 绘图工具

专为 **MediaTek 天玑系列 NPU**（主力支持 **天玑 9400 / 9400+ (`MT6991` / NPU 890)** 与 **天玑 9500 (`MT6993` / NPU 990)**，开放测试 **天玑 9300 / 9300+ / 9400e (`MT6989`)、天玑 8400 (`MT6899`)、天玑 8300 (`MT6897`)、天玑 9200 / 9000** 等全系天玑 SoC）打造的离线本地绘图工具与纯 Python 模型转换套件，完整跑通最新官方 **Anima-Turbo v1.2（2B Cosmos-Predict2 DiT + Qwen3-0.6B + LLMAdapter + Wan 2.1 16 通道 VAE）**（同时向下兼容 `v1.1`），基于 **Google AI Edge LiteRT 2.5.0 + MediaTek NeuroPilot NPU Runtime** 实现 **零 NDA、零云端、零 Google Play Services、单包零流量多分辨率切换** 的真机 NPU 端侧生图。

---

## 真机实测成绩（OnePlus PLC110 / 一加 Ace 5 至尊版 · 天玑 9400+ MT6991 / NPU 890）

- **测试设备**：OnePlus `PLC110`（天玑 9400+ `MT6991` / NPU 890 / Android 16 API 36 / 16 GB RAM）
- **生成配置**：`CFG = 1.0`，`FlowMatch shift = 3.0`，顺序分段加载（峰值内存 ~1 GB，无 OOM），同一套 **4.66 GB** 模型包通过端侧 FlatBuffer 原地改写直接切换分辨率
- **硬件下沉率**：
  - **Anima DiT 全部 28 层（7 段 × 4 层）**：`NPU_STRICT` **100% 联发科 NPU 890 全下沉**（`isNonCpuFullyAccelerated = true`，单段 100% 单分区，禁止 CPU 回退）
  - **LLMAdapter (6 层) & Wan 2.1 16 通道 VAE**：`GPU (LiteRT ML Drift OpenCL)` **100% GPU 全下沉**
  - **Qwen3-0.6B (28 层 `int8_direct`)**：CPU XNNPACK（单次编码 ~1.9–4.8 秒）
- **多分辨率真机实测汇总（全流程 `NaN = 0, Inf = 0`）**：

| 模型版本 | 分辨率 (Tokens) | 步数 | DiT 热缓存单步 | 文本编码 | VAE (GPU) | 总耗时（热缓存 / 首次冷编译） | 真机成图样本 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Anima-Turbo v1.2** | **`768×1024`** (`s3072`) | 6 步 | **`~37.6 s/步`** | `3.90 s` | `2.86 s` | **~232 s** / `349.1 s` | [anima_v12_npu890_768x1024.png](./anima_v12_npu890_768x1024.png) |
| **Anima-Turbo v1.2** | **`512×768`** (`s1536`) | 8 步 | **`~9.65 s/步`** | `4.54 s` | `2.31 s` | **~82 s** / `148.6 s` | [anima_v12_npu890_512x768.png](./anima_v12_npu890_512x768.png) |
| Anima-Turbo v1.1 | `512×512` (`s1024`) | 8 步 | `~7.4 s/步` | `4.84 s` | `1.61 s` | **`90.3 s`** / ~140 s | [anima_npu890_output_512.png](./anima_npu890_output_512.png) · [seed1234](./anima_npu890_seed1234.png) |

- **数值精度**：全 28 层纯 FP16 模拟对比 FP32 基准：**`Anima-Turbo v1.2` `CosSim = 0.999857`**（`v1.1` `CosSim = 0.999632`），真机各分辨率全流程 `NaN = 0, Inf = 0`。

### 攻克的关键天玑 NPU 工程难题
1. **零 NDA 端侧 JIT 编译**：直接使用 `litert:2.5.0` + `litert-npu-runtime-mediatek:2.5.0`，自动绑定手机 `/system_ext/lib64/libneuronusdk_adapter.mtk.so`（Neuron 8.2+），同一套 `.tflite` 模型包同时兼容天玑 9400+ (`MT6991`) 与天玑 9500 (`MT6993`)，无需 WSL2 或联发科 NDA 工具链。
2. **根治 Anima-Turbo 在 NPU 原生 FP16 下的双重溢出**：
   - **分段残差流缩放（Residual Stream Scaling, `R = 1 → 8 → 64`）**：利用 `LayerNorm(x / R) ≡ LayerNorm(x)` 的缩放不变性，把 Anima 真实权重高达 `36,746` 的残差流与 `±3131` 的 AdaLN-LoRA 门控数学等价地压入 `[0.1, 580]` 的 FP16 黄金区间；
   - **归一化 `eps` 下溢防护**：将缩放后的 `eps` 钳位至 `≥ 1e-4`（高于 FP16 最小正规数 `6.1e-5`），避免 Cross-Attention 零填充文本槽位触发 `rsqrt(0) = +Inf`。
3. **规避 MediaTek NPU 编译器算子坑**：将 RoPE 中被 MediaTek 编译器拒绝的 `NEG`（opcode 59）替换为 `MUL(-1.0)`，实现单分区 100% 硬件下沉；将 3D-RoPE 与 Sinusoidal Timestep 移至 CPU 预计算。
4. **Wan 2.1 Causal-3D VAE 静图无损 2D 折叠**：利用 `T = 1` 时所有 `CausalConv3d` 仅依赖时间核末端切片 `weight[:, :, -1, :, :]` 的数学特性，折叠为纯 2D `Conv2D` 图，体积仅 **48.4 MB**，GPU 1.6 秒出图。
5. **外部 FP16 词表按需随机读**：Qwen3（297 MB）与 T5XXL（63 MB）Embedding 表以原始 FP16 二进制落盘，Android 端通过 `RandomAccessFile` 仅读取当前提示词用到的 ≤128 行（<256 KB），避免占用数百 MB 内存。

---

## 目录结构

```text
联发科npu绘图调用/
├── android-app/                   # Android Studio 工程 (AGP 9.1.1 + Gradle 9.4.1 + LiteRT 2.5.0)
│   └── app/src/main/
│       ├── assets/probes/
│       │   ├── probe_conv_matmul.tflite        # 基础 NPU 算子探针 (179 KB)
│       │   └── anima_dit_1block_probe.tflite   # 1层 Anima DiT 完整算子探针 (4.0 MB)
│       └── java/com/dimensity/anima/
│           ├── MainActivity.kt                 # 4 标签 Material 3 UI (Edge-to-Edge 安全区) + ADB 自动化钩子
│           ├── download/
│           │   ├── ModelScopeRepository.kt     # 魔搭公开仓直连、Range 续传、跨模型共享权重免重下与 SHA-256 校验
│           │   └── ModelDownloadService.kt     # 多模型槽位前台通知栏保活下载服务 + 单模型缓存隔离清理
│           ├── models/
│           │   └── ModelLibraryRepository.kt   # 多模型库管理 (files/models/slots/) + 分模型分分辨率编译缓存隔离 (cache/npu_slots/)
│           ├── storage/
│           │   ├── HistoryRepository.kt        # 本地已生成历史画廊 (大图/参数复用/相册保存/分享/删除)
│           │   └── PresetRepository.kt         # 多组自定义参数预设管理
│           ├── tags/
│           │   ├── TagModels.kt                # Tag 分类/热度/Anima 官方格式模型 (画师自动补 @)
│           │   ├── PromptTokenParser.kt        # 光标级局部 Tag 解析与权重括号无损替换
│           │   ├── TagRepository.kt            # 15万全量离线下拉检索引擎 (中英双向) + 自定义 CSV 导入
│           │   ├── TagAutocompleteHelper.kt    # 非抢焦内联联想补全下拉控制器
│           │   └── TagBrowserDialog.kt         # 11 大类中文 Tag 快捷点选与全库检索弹窗
│           ├── npu/
│           │   ├── SoCDetector.kt              # 联发科全系天玑 SoC 识别 + Neuron 驱动库扫描 + RAM 策略
│           │   ├── LiteRtNpuEngine.kt          # LiteRT 2.5.0 CompiledModel (NPU 严格/回退/GPU/CPU)
│           │   └── NpuBenchmarkRunner.kt       # 零流量内置探针压测 (含 HDR 抗 FP16 溢出校验)
│           └── pipeline/
│               ├── AnimaConfig.kt              # Anima 架构常量、多分辨率预设与模型包扫描
│               ├── TfliteResolutionPatcher.kt  # 单包零流量 FlatBuffer 原地多分辨率改写 + 0 字节 symlink 缓存隔离
│               ├── RoPE3DGenerator.kt          # 精确 Cosmos-Predict2 3D-RoPE (extrapolation=4.0)
│               ├── FlowMatchEulerScheduler.kt  # FlowMatch Euler (shift=3.0) + 非对称 Patchify/Unpatchify
│               ├── SimpleTokenizer.kt          # 纯 Kotlin Qwen3 BPE / T5XXL 分词器 + 磁盘 FP16 查表
│               ├── Wan21VaeHelper.kt           # Wan 2.1 16通道精确 mean/std 反归一化 & 出图
│               └── AnimaPipeline.kt            # 三阶段低内存调度 + DiT 7段顺序 NPU 推理
├── model-converter/               # 零 PyTorch 依赖的纯 Python + NumPy 转换工具链
│   ├── safetensors_reader.py      # 纯 Python + NumPy `.safetensors` (BF16/FP16/FP32) 解析器
│   ├── tflite_builder.py          # 标准 TFL3 FlatBuffer 构建器 (支持 fp16_dequant / int8_direct)
│   ├── build_real_anima_bundle.py # 一键将 ComfyUI 真实 Anima (v1.2/v1.1) 权重导出为天玑 NPU 模型包
│   ├── build_tag_dict.py          # 生成离线 15万条 Danbooru+Anima 中英双语词库与分类词典
│   ├── publish_modelscope.py      # 生成 manifest.json (SHA-256) 与 Model Card 并一键发布到魔搭
│   ├── bench_quant_npu.py         # 真机 1:1 单层 DiT 多量化格式 (FP16/INT8) NPU 基准生成器
│   ├── generate_probe_models.py   # 内置探针生成器
│   └── verify_tflite.py           # 独立 TFLite FlatBuffer 二进制结构校验器
├── release/
│   └── DimensityAnimaNPU-v1.4.0-arm64-release.apk  # 已签名可直接分发的正式版 APK (~25 MB)
└── scripts/
    ├── debug_phone.ps1            # 一键 ADB 设备摸底 + 安装 APK + 自动跑压测 + 抓日志
    └── push_anima_models.ps1      # 一键推送转换好的 Anima 模型包到手机
```

---

## 快速上手（分发版 v1.4.0 · 多模型库 + 分分辨率编译管理 + 15万离线中英 Tag 补全）

### 方式 A：终端用户直接使用（推荐）
1. 前往 [GitHub Releases](https://github.com/haozhan2002/DimensityAnimaNPU/releases) 下载正式签名版 APK（`DimensityAnimaNPU-v1.4.0-arm64-release.apk`，约 **25 MB**，`arm64-v8a`，适配 Android 15/16 Edge-to-Edge 状态栏与导航栏安全区），或自行编译。
2. *(非天玑 9400/9500 的天玑机主建议先切到「NPU 压测」点一键验机：零流量内置 4 MB Anima 同架构单层探针，确认 `isNonCpuFullyAccelerated=true` 后再下载大模型！)*
3. 打开 App 进入 **「模型管理」** 标签页（旧版已下载的模型会自动无损零复制迁移为独立模型槽位）：
   - **多模型共存与独立管理**：点「+ 下载魔搭模型」可同时安装 **`Anima-Turbo v1.2`**、**`Anima-Turbo v1.1`** 或任意自定义魔搭仓库（下载第 2 个 Anima 模型时自动复用本地相同的 1.08 GB Qwen3 / LLMAdapter / 分词器，免重复下载！），也可点「+ 本地导入槽位」导入自转换的第三方模型包；
   - **按模型管理多个分辨率编译文件**：每个模型独立隔离存储每个分辨率的 NPU 编译缓存（`cache/npu_slots/<modelId>/s<seqLen>/`），每个模型卡片内均清晰展示已编译的分辨率列表与占用空间，支持 **「+ 预编译分辨率」**、**单删某个分辨率编译文件**、**清空该模型缓存**、重命名、SHA-256 校验及独立删除模型；
4. 切回 **「生图」**：
   - 顶部支持 **一键切换当前模型**，分辨率下拉菜单自动用 **`⚡已编译`** 标出当前模型已预编译热缓存的分辨率；
   - **15 万词离线中英双语 Tag 自动补全 & 分类词典**：正/负向提示词输入框均支持输入一半英文（如 `silv` / `long_h`）、中文（如 `银发` / `水手服` / `初音未来`）或 `@` 画师名实时下拉联想，按 Anima 官方规范自动转空格并为画师补 `@` 前缀，权重括号 `(tag:1.2)` 内局部替换不破坏结构；支持 **11 大类快捷分类词典弹窗** 与 **导入自定义 CSV/TSV/GZ 词库**（合并或替换）；
   - 支持 **单包零流量原地多分辨率切换**（`512×512`、`512×768`、`768×512`、`640×896`、`768×1024`、`1024×768`、`832×1216`、`1024×1024` 及 16 倍数自定义宽高；同面积横竖图共享 DiT 编译文件）；
   - 支持 **参数预设管理**（保存/载入/删除多个自定义预设，内置 3 个常用模板）；
   - 支持 **每次生成自动随机种子开关**；
   - 每次成图自动缓存到 **「已生成」** 历史画廊，支持 **大图预览、一键复用参数（覆盖当前提示词/分辨率/步数/CFG 并锁定原 Seed）、保存系统相册、分享与删除**。

### 方式 B：开发者自行转换模型并发布到魔搭

只需安装 Python 3.10+ 和 `numpy`，直接指向你本地 ComfyUI 根目录（需包含 `models/diffusion_models/anima-turbo-v1.2.safetensors`、`models/text_encoders/qwen_3_06b_base.safetensors`、`models/vae/qwen_image_vae.safetensors`）：

```powershell
# 1) 导出 FP16-safe LiteRT 模型包 (512x512 基准图，端侧可自动原地改写为任意 16 倍数分辨率，约 4.66 GB)
python .\model-converter\build_real_anima_bundle.py `
  --comfy-root "D:\claude project\clip\ComfyUI_3050\ComfyUI_windows_portable\ComfyUI" `
  --dit-file "D:\claude project\clip\ComfyUI_3050\ComfyUI_windows_portable\ComfyUI\models\diffusion_models\anima-turbo-v1.2.safetensors" `
  --out-dir ".\model-converter\out\anima_bundle_v12_512" `
  --width 512 --height 512 `
  --num-segments 7 `
  --dit-mode fp16_dequant

# 2) 生成含 SHA-256 的 manifest.json + Model Card 并上传到魔搭公开仓
$env:MODELSCOPE_API_TOKEN = "你的魔搭SDK令牌"
python .\model-converter\publish_modelscope.py `
  --bundle-dir ".\model-converter\out\anima_bundle_v12_512" `
  --repo-id <你的用户名>/anima-turbo-v1.2-dimensity-npu `
  --model-version "v1.2"
```

### 编译签名版 Release APK

```powershell
cd android-app
$env:JAVA_HOME = "D:\Program Files\Android\Android Studio\jbr"
.\gradlew.bat assembleRelease
```

### ADB 命令行一键自动化生图 / 校验（调试用）

```powershell
adb shell am start -n com.dimensity.anima/.MainActivity `
  --ez auto_generate true --ei steps 8 --ef cfg 1.0 --el seed 42 `
  --ez sequential true --ez strict_npu true
adb pull /sdcard/Android/data/com.dimensity.anima/files/last_output.png .
```

---

## 开源协议与第三方模型声明

- **本项目源码协议**：本仓库中的所有自研代码（Android 客户端、纯 Python 模型转换器与发布脚本等）采用 **[GNU General Public License v3.0 (GPL-3.0)](./LICENSE)** 开源协议。任何基于本项目源码进行的修改、二次开发或重新打包分发（包括但不限于修改名称、界面或集成后分发 APK），均须保留版权声明并在 **GPL-3.0** 协议下公开完整修改后的源代码。
- **第三方依赖库与词库致谢**：本项目使用了 Google AI Edge LiteRT (`Apache-2.0`)、AndroidX / Material Components (`Apache-2.0`)、Kotlin Coroutines (`Apache-2.0`)、NumPy (`BSD-3-Clause`)，以及内置离线 Danbooru 中文标签词库整理自 [xhoxye/BooruTagCart](https://github.com/xhoxye/BooruTagCart) (`GPL-3.0`)，均兼容 GPL-3.0。
- **第三方模型权重**：魔搭（ModelScope）模型仓中托管的权重文件不包含在本源码仓库内，仍各自遵循其原始上游许可协议：
  - **Anima-Turbo (v1.1 / v1.2)**：遵循 [CircleStone Labs Non-Commercial License](https://www.modelscope.cn/models/circlestone-labs/Anima)（个人使用及生成图片商用允许，禁止作为付费云端 API 或商业软件产品打包牟利）。
  - **Qwen3-0.6B** & **Wan 2.1 VAE**：遵循 `Apache-2.0`。
