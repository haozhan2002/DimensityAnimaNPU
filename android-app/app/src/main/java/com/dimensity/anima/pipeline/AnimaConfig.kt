package com.dimensity.anima.pipeline

import android.content.Context
import org.json.JSONObject
import java.io.File

enum class AnimaResolution(val width: Int, val height: Int, val label: String) {
    RES_512_512(512, 512, "512×512 (方图速通 · 1024 tok)"),
    RES_512_768(512, 768, "512×768 (二次元竖图 · 1536 tok)"),
    RES_768_512(768, 512, "768×512 (风景横图 · 1536 tok)"),
    RES_640_896(640, 896, "640×896 (进阶竖图 · 2240 tok)"),
    RES_768_1024(768, 1024, "768×1024 (高清竖图 · 3072 tok)"),
    RES_1024_768(1024, 768, "1024×768 (高清横图 · 3072 tok)"),
    RES_832_1216(832, 1216, "832×1216 (二次元超清 · 3952 tok)"),
    RES_1024_1024(1024, 1024, "1024×1024 (超清方图 · 4096 tok)");

    val latentW: Int get() = width / AnimaConfig.VAE_SPATIAL_STRIDE
    val latentH: Int get() = height / AnimaConfig.VAE_SPATIAL_STRIDE
    val patchW: Int get() = latentW / AnimaConfig.PATCH_SIZE
    val patchH: Int get() = latentH / AnimaConfig.PATCH_SIZE
    val numTokens: Int get() = patchW * patchH
}

object AnimaConfig {
    const val LATENT_CHANNELS = 16
    const val VAE_SPATIAL_STRIDE = 8
    const val PATCH_SIZE = 2
    const val DIT_MODEL_CHANNELS = 2048
    const val DIT_NUM_HEADS = 16
    const val DIT_HEAD_DIM = 128
    const val DIT_NUM_BLOCKS = 28
    const val TEXT_CONTEXT_LEN = 512
    const val TEXT_CONTEXT_DIM = 1024
    const val DEFAULT_FLOWMATCH_SHIFT = 3.0f
    const val DEFAULT_TURBO_STEPS = 8
    const val DEFAULT_TURBO_CFG = 1.0f
}

data class AnimaGenerationParams(
    val prompt: String,
    val negativePrompt: String = "",
    val width: Int = 512,
    val height: Int = 512,
    val steps: Int = AnimaConfig.DEFAULT_TURBO_STEPS,
    val cfgScale: Float = AnimaConfig.DEFAULT_TURBO_CFG,
    val shift: Float = AnimaConfig.DEFAULT_FLOWMATCH_SHIFT,
    val seed: Long = 42L,
    val sequentialDiTLoading: Boolean = true,
    val strictNpuOnly: Boolean = false
)

data class AnimaModelPackage(
    val rootDir: File,
    val modelFamily: String,
    val targetSoc: String,
    val modelWidth: Int,
    val modelHeight: Int,
    val textSeqLen: Int,
    val blocksPerSegment: Int,
    val qwenEncoderFile: File?,
    val qwenEmbedFile: File?,
    val qwenVocabFile: File?,
    val qwenMergesFile: File?,
    val t5TokenizerFile: File?,
    val llmAdapterFile: File?,
    val llmAdapterEmbedFile: File?,
    val ditHeadAdalnFile: File?,
    val ditSegmentFiles: List<File>,
    val ditTailFile: File?,
    val wanVaeDecoderFile: File?,
    val vaeLayoutNchw: Boolean
) {
    val isReadyForGeneration: Boolean
        get() = ditHeadAdalnFile != null && ditSegmentFiles.isNotEmpty() && ditTailFile != null && wanVaeDecoderFile != null

    val missingComponents: List<String>
        get() = buildList {
            if (qwenEncoderFile == null || qwenEmbedFile == null) add("qwen3_06b_encoder.tflite / qwen3_embed.f16")
            if (llmAdapterFile == null || llmAdapterEmbedFile == null) add("llm_adapter.tflite / llm_adapter_embed.f16")
            if (ditHeadAdalnFile == null) add("anima_dit_head_adaln.tflite (必需)")
            if (ditSegmentFiles.isEmpty()) add("anima_dit_seg_0..N.tflite (必需)")
            if (ditTailFile == null) add("anima_dit_tail.tflite (必需)")
            if (wanVaeDecoderFile == null) add("wan21_vae_decoder.tflite (必需)")
        }

    fun summary(): String = buildString {
        appendLine("当前模型: $modelFamily")
        appendLine("模型目录: ${rootDir.absolutePath}")
        appendLine("目标芯片: $targetSoc | 默认基准: ${modelWidth}×${modelHeight} (支持原地切多分辨率)")
        appendLine("Qwen3-0.6B: ${if (qwenEncoderFile != null && qwenEmbedFile != null) "已就绪" else "未安装"}")
        appendLine("LLMAdapter: ${if (llmAdapterFile != null && llmAdapterEmbedFile != null) "已就绪" else "未安装"}")
        appendLine("Anima DiT: ${if (ditSegmentFiles.isNotEmpty()) "Head + ${ditSegmentFiles.size}段(${blocksPerSegment}层/段) + Tail 已就绪" else "未安装"}")
        appendLine("Wan 2.1 VAE: ${if (wanVaeDecoderFile != null) "已就绪" else "未安装"}")
    }
}

object AnimaModelInspector {
    fun defaultModelDir(context: Context): File {
        return File(context.getExternalFilesDir(null), "models/anima").apply { mkdirs() }
    }

    fun inspect(rootDir: File): AnimaModelPackage {
        var modelFamily = "anima-turbo-v1.2"
        var targetSoc = "MT6991_MT6993"
        var width = 512
        var height = 512
        var textSeqLen = 128
        var blocksPerSeg = 4
        var vaeNchw = false

        val configFile = File(rootDir, "model_config.json")
        if (configFile.exists()) {
            runCatching {
                val json = JSONObject(configFile.readText())
                modelFamily = json.optString("model_family", modelFamily)
                targetSoc = json.optString("target_soc", targetSoc)
                width = json.optInt("width", width)
                height = json.optInt("height", height)
                textSeqLen = json.optInt("text_seq_len", textSeqLen)
                blocksPerSeg = json.optInt("blocks_per_segment", blocksPerSeg)
                vaeNchw = json.optBoolean("vae_nchw", false)
            }
        }

        val segments = rootDir.listFiles()
            ?.filter { it.isFile && Regex("""anima_dit_seg_\d+\.tflite""").matches(it.name) }
            ?.sortedBy { Regex("""\d+""").find(it.name)?.value?.toIntOrNull() ?: 0 }
            ?: emptyList()

        return AnimaModelPackage(
            rootDir = rootDir,
            modelFamily = modelFamily,
            targetSoc = targetSoc,
            modelWidth = width,
            modelHeight = height,
            textSeqLen = textSeqLen,
            blocksPerSegment = blocksPerSeg,
            qwenEncoderFile = File(rootDir, "qwen3_06b_encoder.tflite").takeIf { it.exists() },
            qwenEmbedFile = File(rootDir, "qwen3_embed.f16").takeIf { it.exists() },
            qwenVocabFile = File(rootDir, "qwen3_vocab.json").takeIf { it.exists() },
            qwenMergesFile = File(rootDir, "qwen3_merges.txt").takeIf { it.exists() },
            t5TokenizerFile = File(rootDir, "t5xxl_tokenizer.json").takeIf { it.exists() },
            llmAdapterFile = File(rootDir, "llm_adapter.tflite").takeIf { it.exists() },
            llmAdapterEmbedFile = File(rootDir, "llm_adapter_embed.f16").takeIf { it.exists() },
            ditHeadAdalnFile = File(rootDir, "anima_dit_head_adaln.tflite").takeIf { it.exists() },
            ditSegmentFiles = segments,
            ditTailFile = File(rootDir, "anima_dit_tail.tflite").takeIf { it.exists() },
            wanVaeDecoderFile = File(rootDir, "wan21_vae_decoder.tflite").takeIf { it.exists() },
            vaeLayoutNchw = vaeNchw
        )
    }
}
