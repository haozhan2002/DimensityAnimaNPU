package com.dimensity.anima.pipeline

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import android.util.Log
import com.dimensity.anima.download.ModelScopeRepository
import com.dimensity.anima.models.ModelLibraryRepository
import com.dimensity.anima.npu.ExecutionMode
import com.dimensity.anima.npu.LiteRtNpuEngine
import com.dimensity.anima.npu.LoadedModelSession
import kotlinx.coroutines.ensureActive
import java.io.File
import kotlin.coroutines.coroutineContext
import kotlin.math.sqrt

data class PrecompileResult(
    val slotId: String,
    val width: Int,
    val height: Int,
    val seqLen: Int,
    val compiledSegments: Int,
    val totalSegments: Int,
    val allNpuAccelerated: Boolean,
    val totalTimeMs: Long,
    val cacheSizeBytes: Long
)

data class GenerationProgress(
    val stage: String,
    val currentStep: Int,
    val totalSteps: Int,
    val detail: String
)

data class GenerationResult(
    val bitmap: Bitmap,
    val width: Int,
    val height: Int,
    val totalTimeMs: Long,
    val textEncodeMs: Long,
    val ditTotalMs: Long,
    val vaeDecodeMs: Long,
    val ditUsedNpu: Boolean,
    val summaryLog: String
)

/**
 * Full on-device Anima-Turbo (Cosmos-Predict2 MiniTrainDIT + Qwen3-0.6B + LLMAdapter + Wan 2.1 VAE)
 * pipeline aligned 1:1 with ComfyUI math, supporting zero-download multi-resolution switching
 * via in-place TFLite FlatBuffer shape patching + per-token-count NPU cache isolation.
 */
class AnimaPipeline(
    private val context: Context,
    private val engine: LiteRtNpuEngine
) {

    companion object {
        private const val TAG = "DimensityAnima.Pipe"
        private const val MASK_NEG_INF = -1e4f
    }

    /**
     * Pre-compiles all DiT segments for a specific `(slotId, width x height)` into its own
     * isolated NPU cache directory (`cache/npu_slots/<slotId>/s<seqLen>/`) sequentially
     * (~1 GB peak RAM, zero OOM) so subsequent image generation starts warm immediately.
     */
    suspend fun precompileResolution(
        slotId: String,
        pkg: AnimaModelPackage,
        width: Int,
        height: Int,
        strictNpuOnly: Boolean = false,
        onProgress: (currentSeg: Int, totalSegs: Int, detail: String) -> Unit
    ): PrecompileResult {
        require(pkg.isReadyForGeneration) {
            "模型权重不完整，缺少:\n" + pkg.missingComponents.joinToString("\n") { "- $it" }
        }
        val alignedW = TfliteResolutionPatcher.alignDimension(width)
        val alignedH = TfliteResolutionPatcher.alignDimension(height)
        val seqLen = (alignedW / 16) * (alignedH / 16)
        val npuCacheDir = ModelLibraryRepository.npuCacheDirForResolution(context, slotId, seqLen)

        val t0 = SystemClock.elapsedRealtime()
        onProgress(0, pkg.ditSegmentFiles.size, "正在原地适配 ${alignedW}×${alignedH} (s$seqLen)...")
        val patched = TfliteResolutionPatcher.prepareForResolution(context, pkg, alignedW, alignedH, slotId)
        val ditMode = if (strictNpuOnly) ExecutionMode.NPU_STRICT else ExecutionMode.NPU_WITH_FALLBACK
        val totalSegs = patched.ditSegmentPaths.size
        var compiledSegs = 0
        var allNpu = true

        for ((idx, segPath) in patched.ditSegmentPaths.withIndex()) {
            coroutineContext.ensureActive()
            onProgress(idx, totalSegs, "正在 NPU 编译分段 ${idx + 1}/$totalSegs (${alignedW}×${alignedH} · s$seqLen)...")
            engine.loadFromFile(segPath, ditMode, npuCacheDir = npuCacheDir).use { session ->
                if (!session.isNonCpuFullyAccelerated && !session.isFullyAccelerated) {
                    allNpu = false
                }
                compiledSegs++
                ModelLibraryRepository.recordCompiledResolutionMeta(
                    context = context,
                    slotId = slotId,
                    seqLen = seqLen,
                    width = alignedW,
                    height = alignedH,
                    compiledSegments = compiledSegs,
                    totalSegments = totalSegs
                )
                Log.i(
                    TAG,
                    "[Precompile $slotId s$seqLen] seg_${idx + 1}/$totalSegs done in ${session.compileTimeMs}ms | nonCpuFull=${session.isNonCpuFullyAccelerated}"
                )
            }
            System.gc()
        }

        val totalMs = SystemClock.elapsedRealtime() - t0
        val cacheBytes = ModelScopeRepository.getDirectorySizeBytes(npuCacheDir)
        onProgress(totalSegs, totalSegs, "编译完成 (${ModelScopeRepository.formatBytes(cacheBytes)})")
        return PrecompileResult(
            slotId = slotId,
            width = alignedW,
            height = alignedH,
            seqLen = seqLen,
            compiledSegments = compiledSegs,
            totalSegments = totalSegs,
            allNpuAccelerated = allNpu,
            totalTimeMs = totalMs,
            cacheSizeBytes = cacheBytes
        )
    }

    suspend fun generate(
        pkg: AnimaModelPackage,
        params: AnimaGenerationParams,
        slotId: String = pkg.rootDir.name,
        onProgress: (GenerationProgress) -> Unit
    ): GenerationResult {
        require(pkg.isReadyForGeneration) {
            "Anima 模型包不完整，缺少:\n" + pkg.missingComponents.joinToString("\n") { "- $it" }
        }

        val totalStart = SystemClock.elapsedRealtime()
        val width = TfliteResolutionPatcher.alignDimension(params.width)
        val height = TfliteResolutionPatcher.alignDimension(params.height)
        val latW = width / AnimaConfig.VAE_SPATIAL_STRIDE
        val latH = height / AnimaConfig.VAE_SPATIAL_STRIDE
        val patchW = latW / AnimaConfig.PATCH_SIZE
        val patchH = latH / AnimaConfig.PATCH_SIZE
        val seqLen = patchW * patchH

        val logBuf = StringBuilder()
        logBuf.appendLine(
            "=== Anima-Turbo 生成配置: ${width}x${height} (${seqLen} tok), steps=${params.steps}, " +
                "cfg=${params.cfgScale}, shift=${params.shift}, seed=${params.seed}, " +
                "sequential=${params.sequentialDiTLoading}, strictNpu=${params.strictNpuOnly} ==="
        )
        Log.i(TAG, logBuf.toString().trim())

        val npuCacheDir = ModelLibraryRepository.npuCacheDirForResolution(context, slotId, seqLen)
        val gpuCacheDir = ModelLibraryRepository.gpuCacheDirForSlot(context, slotId)

        // ---------------------------------------------------------------------
        // Stage 0: Zero-download in-place FlatBuffer shape adaptation
        // ---------------------------------------------------------------------
        coroutineContext.ensureActive()
        onProgress(GenerationProgress("分辨率适配", 0, params.steps, "原地适配 ${width}×${height} 静态图与独立 NPU 缓存通道 ($slotId)..."))
        val patched = TfliteResolutionPatcher.prepareForResolution(context, pkg, width, height, slotId)
        if (patched.patchedDit || patched.patchedVae) {
            logBuf.appendLine("[Stage 0] 原地切换分辨率至 ${width}x${height} (slot=$slotId, S=$seqLen) 完成")
        }

        // ---------------------------------------------------------------------
        // Stage 1: Qwen3-0.6B Text Encoder + Anima LLMAdapter
        // ---------------------------------------------------------------------
        coroutineContext.ensureActive()
        onProgress(GenerationProgress("文本编码", 0, params.steps, "加载词表并运行 Qwen3-0.6B + LLMAdapter..."))
        val tText0 = SystemClock.elapsedRealtime()
        val qwenTok = SimpleTokenizer.loadQwen3(pkg.qwenVocabFile, pkg.qwenMergesFile)
        val t5Tok = SimpleTokenizer.loadT5Xxl(pkg.t5TokenizerFile)

        val positiveContext = encodePrompt(pkg, qwenTok, t5Tok, params.prompt, "pos", gpuCacheDir, logBuf, onProgress, params.steps)
        val negativeContext = if (params.cfgScale > 1.001f) {
            encodePrompt(pkg, qwenTok, t5Tok, params.negativePrompt, "neg", gpuCacheDir, logBuf, onProgress, params.steps)
        } else null
        val textMs = SystemClock.elapsedRealtime() - tText0
        logBuf.appendLine("[Stage 1] 文本编码 + LLMAdapter 总耗时: ${textMs}ms")
        Log.i(TAG, "[Stage 1] Text encode done in ${textMs}ms | ${tensorStats("posCtx", positiveContext)}")
        System.gc()

        // ---------------------------------------------------------------------
        // Stage 2: FlowMatch Euler Denoising Loop on MediaTek NPU
        // ---------------------------------------------------------------------
        coroutineContext.ensureActive()
        val tDit0 = SystemClock.elapsedRealtime()
        val scheduler = FlowMatchEulerScheduler(numSteps = params.steps, shift = params.shift)
        val latentSize = AnimaConfig.LATENT_CHANNELS * latH * latW
        val latents = FlowMatchEulerScheduler.generateGaussianLatents(latentSize, params.seed)

        // Precompute exact Cosmos-Predict2 3D-RoPE (extrapolation=4.0, T=1) once on CPU
        val (ropeCos, ropeSin) = RoPE3DGenerator.generateSplitHalfRoPE(
            latentH = patchH,
            latentW = patchW,
            headDim = AnimaConfig.DIT_HEAD_DIM,
            hExtrapolationRatio = 4.0,
            wExtrapolationRatio = 4.0,
            tExtrapolationRatio = 1.0
        )

        val ditMode = if (params.strictNpuOnly) ExecutionMode.NPU_STRICT else ExecutionMode.NPU_WITH_FALLBACK
        var ditUsedNpu = false

        val residentSegments = mutableListOf<LoadedModelSession>()
        // Head/AdaLN (mostly S=1 AdaLN-LoRA matvecs) & Tail (515KB) start fast & accurately on CPU
        val headSession = engine.loadFromFile(patched.ditHeadPath, ExecutionMode.CPU, npuCacheDir = npuCacheDir)
        val tailSession = engine.loadFromFile(patched.ditTailPath, ExecutionMode.CPU, npuCacheDir = npuCacheDir)

        try {
            if (!params.sequentialDiTLoading) {
                for ((idx, segPath) in patched.ditSegmentPaths.withIndex()) {
                    coroutineContext.ensureActive()
                    onProgress(
                        GenerationProgress(
                            "编译/加载 NPU",
                            0,
                            params.steps,
                            "加载 DiT 第 ${idx + 1}/${patched.ditSegmentPaths.size} 段 (${width}×${height})..."
                        )
                    )
                    val s = engine.loadFromFile(segPath, ditMode, npuCacheDir = npuCacheDir)
                    ditUsedNpu = ditUsedNpu || s.isNonCpuFullyAccelerated || s.isFullyAccelerated
                    val msg = "  [NPU Load] seg_$idx (S=$seqLen): compile=${s.compileTimeMs}ms | nonCpuFullAcc=${s.isNonCpuFullyAccelerated}"
                    logBuf.appendLine(msg)
                    Log.i(TAG, msg)
                    residentSegments.add(s)
                }
                ModelLibraryRepository.recordCompiledResolutionMeta(
                    context, slotId, seqLen, width, height,
                    patched.ditSegmentPaths.size, patched.ditSegmentPaths.size
                )
            }

            for (step in 0 until params.steps) {
                coroutineContext.ensureActive()
                val stepT0 = SystemClock.elapsedRealtime()
                val tScalar = scheduler.timestepAt(step)
                val tSin = RoPE3DGenerator.generateTimestepEmbedding(tScalar, AnimaConfig.DIT_MODEL_CHANNELS)
                val patchTokens68 = FlowMatchEulerScheduler.patchifyAnima(
                    latentChw = latents,
                    channels = AnimaConfig.LATENT_CHANNELS,
                    latH = latH,
                    latW = latW,
                    includeZeroPaddingMask = true
                )

                onProgress(
                    GenerationProgress(
                        stage = "天玑 NPU 去噪",
                        currentStep = step + 1,
                        totalSteps = params.steps,
                        detail = "Step ${step + 1}/${params.steps} · ${width}×${height} (sigma=%.3f)".format(tScalar)
                    )
                )

                val (predCond, stepNpu) = runDiTForward(
                    pkg = pkg,
                    segPaths = patched.ditSegmentPaths,
                    mode = ditMode,
                    npuCacheDir = npuCacheDir,
                    sequential = params.sequentialDiTLoading,
                    stepIndex = step,
                    totalSteps = params.steps,
                    headSession = headSession,
                    residentSegments = residentSegments,
                    tailSession = tailSession,
                    patchTokens68 = patchTokens68,
                    tSinusoidal = tSin,
                    contextEmbeds = positiveContext,
                    ropeCos = ropeCos,
                    ropeSin = ropeSin,
                    logBuf = logBuf,
                    onProgress = onProgress
                )
                ditUsedNpu = ditUsedNpu || stepNpu
                if (step == 0 && params.sequentialDiTLoading && ditUsedNpu) {
                    ModelLibraryRepository.recordCompiledResolutionMeta(
                        context, slotId, seqLen, width, height,
                        patched.ditSegmentPaths.size, patched.ditSegmentPaths.size
                    )
                }

                val predTokens64 = if (negativeContext != null && params.cfgScale > 1.001f) {
                    val (predUncond, _) = runDiTForward(
                        pkg = pkg,
                        segPaths = patched.ditSegmentPaths,
                        mode = ditMode,
                        npuCacheDir = npuCacheDir,
                        sequential = params.sequentialDiTLoading,
                        stepIndex = step,
                        totalSteps = params.steps,
                        headSession = headSession,
                        residentSegments = residentSegments,
                        tailSession = tailSession,
                        patchTokens68 = patchTokens68,
                        tSinusoidal = tSin,
                        contextEmbeds = negativeContext,
                        ropeCos = ropeCos,
                        ropeSin = ropeSin,
                        logBuf = logBuf,
                        onProgress = onProgress
                    )
                    FloatArray(predCond.size) { i ->
                        predUncond[i] + params.cfgScale * (predCond[i] - predUncond[i])
                    }
                } else {
                    predCond
                }

                val velocityChw = FlowMatchEulerScheduler.unpatchifyAnima(
                    tokens = predTokens64,
                    channels = AnimaConfig.LATENT_CHANNELS,
                    latH = latH,
                    latW = latW
                )
                scheduler.stepInPlace(latents, velocityChw, step)

                val stepMs = SystemClock.elapsedRealtime() - stepT0
                val stepLine = "  Step ${step + 1}/${params.steps} (sigma=%.3f): ${stepMs}ms | %s | %s".format(
                    tScalar,
                    tensorStats("v", velocityChw),
                    tensorStats("lat", latents)
                )
                Log.i(TAG, stepLine)
                logBuf.appendLine(stepLine)
            }
        } finally {
            headSession.close()
            tailSession.close()
            residentSegments.forEach { it.close() }
            residentSegments.clear()
        }

        val ditMs = SystemClock.elapsedRealtime() - tDit0
        logBuf.appendLine("[Stage 2] DiT 总耗时: ${ditMs}ms (NPU全下沉=$ditUsedNpu)")
        Log.i(TAG, "[Stage 2] DiT done in ${ditMs}ms | ditUsedNpu=$ditUsedNpu")
        System.gc()

        // ---------------------------------------------------------------------
        // Stage 3: Wan 2.1 16-Channel 2D VAE Decoder (Dimensity GPU -> CPU fallback)
        // ---------------------------------------------------------------------
        coroutineContext.ensureActive()
        onProgress(GenerationProgress("VAE 解码", params.steps, params.steps, "使用天玑 GPU 解码 ${width}×${height} Wan 2.1 VAE..."))
        val tVae0 = SystemClock.elapsedRealtime()
        val vaeInput = Wan21VaeHelper.prepareVaeInput(latents, latH, latW, outputNchw = pkg.vaeLayoutNchw)
        Log.i(TAG, "[Stage 3] ${tensorStats("vaeIn", vaeInput)}")
        val (vaeOuts, vaeModeUsed, vaeCompileMs, vaeInferMs) = runPreferringGpuOrCpu(
            filePath = patched.vaePath,
            inputs = listOf(vaeInput),
            customCacheKey = "${slotId}_wan21_vae_${width}x${height}",
            gpuCacheDir = gpuCacheDir
        )
        val rgbOut = vaeOuts[0]
        Log.i(
            TAG,
            "[Stage 3] VAE (${width}x${height}) mode=$vaeModeUsed compile=${vaeCompileMs}ms infer=%.1fms | %s".format(
                vaeInferMs,
                tensorStats("rgbOut", rgbOut)
            )
        )
        val bitmap = Wan21VaeHelper.floatsToBitmap(rgbOut, width, height, inputNchw = pkg.vaeLayoutNchw)
        val vaeMs = SystemClock.elapsedRealtime() - tVae0
        val totalMs = SystemClock.elapsedRealtime() - totalStart

        logBuf.appendLine("[Stage 3] Wan 2.1 VAE 解码耗时: ${vaeMs}ms (mode=$vaeModeUsed, compile=${vaeCompileMs}ms)")
        logBuf.appendLine("=== Anima ${width}×${height} 生成完成！总耗时: %.2f 秒 ===".format(totalMs / 1000.0))
        Log.i(TAG, "=== GENERATION_FINISHED res=${width}x${height} totalMs=$totalMs textMs=$textMs ditMs=$ditMs vaeMs=$vaeMs ditUsedNpu=$ditUsedNpu ===")

        return GenerationResult(
            bitmap = bitmap,
            width = width,
            height = height,
            totalTimeMs = totalMs,
            textEncodeMs = textMs,
            ditTotalMs = ditMs,
            vaeDecodeMs = vaeMs,
            ditUsedNpu = ditUsedNpu,
            summaryLog = logBuf.toString()
        )
    }

    private data class RunWithFallbackResult(
        val outputs: List<FloatArray>,
        val mode: ExecutionMode,
        val compileMs: Long,
        val inferMs: Double
    )

    private fun runPreferringGpuOrCpu(
        filePath: String,
        inputs: List<FloatArray>,
        customCacheKey: String? = null,
        gpuCacheDir: File? = null
    ): RunWithFallbackResult {
        return try {
            engine.loadFromFile(filePath, ExecutionMode.GPU, customCacheKey, gpuCacheDir = gpuCacheDir).use { session ->
                val (outs, inferMs) = engine.runFloatInference(session, inputs)
                RunWithFallbackResult(outs, ExecutionMode.GPU, session.compileTimeMs, inferMs)
            }
        } catch (t: Throwable) {
            Log.w(TAG, "GPU failed for $filePath (${t.javaClass.simpleName}: ${t.message}), falling back to CPU")
            engine.loadFromFile(filePath, ExecutionMode.CPU, customCacheKey, gpuCacheDir = gpuCacheDir).use { session ->
                val (outs, inferMs) = engine.runFloatInference(session, inputs)
                RunWithFallbackResult(outs, ExecutionMode.CPU, session.compileTimeMs, inferMs)
            }
        }
    }

    private fun encodePrompt(
        pkg: AnimaModelPackage,
        qwenTok: SimpleTokenizer,
        t5Tok: SimpleTokenizer,
        prompt: String,
        label: String,
        gpuCacheDir: File,
        logBuf: StringBuilder,
        onProgress: (GenerationProgress) -> Unit,
        totalSteps: Int
    ): FloatArray {
        val qwenFile = pkg.qwenEncoderFile
        val qwenEmbed = pkg.qwenEmbedFile
        val seqLen = pkg.textSeqLen

        if (qwenFile == null || qwenEmbed == null) {
            logBuf.appendLine("  [WARN] Qwen3 未就绪，使用零文本条件")
            return FloatArray(AnimaConfig.TEXT_CONTEXT_LEN * AnimaConfig.TEXT_CONTEXT_DIM)
        }

        // 1. Qwen3-0.6B tokenization & disk-backed FP16 embedding lookup
        onProgress(GenerationProgress("文本编码", 0, totalSteps, "运行 Qwen3-0.6B ($label)..."))
        val (qwenIds, qwenValidLen) = qwenTok.encodeWithLength(prompt, maxLength = seqLen)
        Log.i(TAG, "[$label] Qwen3 tokens ($qwenValidLen): ${qwenIds.take(minOf(qwenValidLen, 24)).joinToString(",")}")
        val qwenInEmbeds = SimpleTokenizer.lookupFp16Embeddings(qwenEmbed, qwenIds, dim = 1024)

        // Causal + valid-token mask [1, 1, S, S]
        val causalMask = FloatArray(seqLen * seqLen)
        for (i in 0 until seqLen) {
            for (j in 0 until seqLen) {
                val allowed = (j <= i) && (j < qwenValidLen || i == j)
                causalMask[i * seqLen + j] = if (allowed) 0.0f else MASK_NEG_INF
            }
        }

        val tQ0 = SystemClock.elapsedRealtime()
        val qwenRes = runPreferringGpuOrCpu(qwenFile.absolutePath, listOf(qwenInEmbeds, causalMask), gpuCacheDir = gpuCacheDir)
        val qwenHidden = qwenRes.outputs[0]
        val qLine = "  Qwen3-0.6B [$label] ($qwenValidLen tok, ${qwenRes.mode}, compile=${qwenRes.compileMs}ms): " +
            "${SystemClock.elapsedRealtime() - tQ0}ms | ${tensorStats("qwen", qwenHidden, qwenValidLen * 1024)}"
        logBuf.appendLine(qLine)
        Log.i(TAG, qLine)

        // 2. Anima 6-layer LLMAdapter (maps Qwen3 hidden -> T5XXL-indexed context)
        val adapterFile = pkg.llmAdapterFile
        val adapterEmbed = pkg.llmAdapterEmbedFile
        if (adapterFile == null || adapterEmbed == null) {
            return padContextTo512(qwenHidden, qwenValidLen)
        }

        onProgress(GenerationProgress("文本编码", 0, totalSteps, "运行 Anima LLMAdapter ($label)..."))
        val (t5Ids, t5ValidLen) = t5Tok.encodeWithLength(prompt, maxLength = seqLen)
        Log.i(TAG, "[$label] T5XXL tokens ($t5ValidLen): ${t5Ids.take(minOf(t5ValidLen, 24)).joinToString(",")}")
        val t5Embeds = SimpleTokenizer.lookupFp16Embeddings(adapterEmbed, t5Ids, dim = 1024)

        val srcMask = FloatArray(seqLen) { j -> if (j < qwenValidLen) 0.0f else MASK_NEG_INF }
        val tgtMask = FloatArray(seqLen) { j -> if (j < t5ValidLen) 0.0f else MASK_NEG_INF }

        val tA0 = SystemClock.elapsedRealtime()
        val adRes = runPreferringGpuOrCpu(adapterFile.absolutePath, listOf(qwenHidden, t5Embeds, srcMask, tgtMask), gpuCacheDir = gpuCacheDir)
        val adapted = adRes.outputs[0]
        val aLine = "  LLMAdapter [$label] ($t5ValidLen tok, ${adRes.mode}, compile=${adRes.compileMs}ms): " +
            "${SystemClock.elapsedRealtime() - tA0}ms | ${tensorStats("adapt", adapted, t5ValidLen * 1024)}"
        logBuf.appendLine(aLine)
        Log.i(TAG, aLine)

        // ComfyUI `Anima.preprocess_text_embeds`: zero-pad valid T5 tokens up to 512 tokens
        return padContextTo512(adapted, t5ValidLen)
    }

    private fun padContextTo512(seqHidden: FloatArray, validTokens: Int): FloatArray {
        val dim = AnimaConfig.TEXT_CONTEXT_DIM
        val out = FloatArray(AnimaConfig.TEXT_CONTEXT_LEN * dim)
        val copyElems = minOf(validTokens * dim, seqHidden.size, out.size)
        seqHidden.copyInto(out, destinationOffset = 0, startIndex = 0, endIndex = copyElems)
        return out
    }

    private fun runDiTForward(
        pkg: AnimaModelPackage,
        segPaths: List<String>,
        mode: ExecutionMode,
        npuCacheDir: File,
        sequential: Boolean,
        stepIndex: Int,
        totalSteps: Int,
        headSession: LoadedModelSession,
        residentSegments: List<LoadedModelSession>,
        tailSession: LoadedModelSession,
        patchTokens68: FloatArray,
        tSinusoidal: FloatArray,
        contextEmbeds: FloatArray,
        ropeCos: FloatArray,
        ropeSin: FloatArray,
        logBuf: StringBuilder,
        onProgress: (GenerationProgress) -> Unit
    ): Pair<FloatArray, Boolean> {
        // 1. Head + All 28-block AdaLN-LoRA + FinalLayer AdaLN
        val (headOuts, headMs) = engine.runFloatInference(headSession, listOf(patchTokens68, tSinusoidal))
        var hidden = headOuts[0]        // [1, S, 2048]
        val allBlockAdaln = headOuts[1] // [1, 28*9, 2048]
        val finalAdaln = headOuts[2]    // [1, 2, 2048]
        if (stepIndex == 0) {
            Log.i(
                TAG,
                "  [Head] %.1fms | %s | %s".format(
                    headMs,
                    tensorStats("x0", hidden),
                    tensorStats("adaln", allBlockAdaln)
                )
            )
        }

        val floatsPerSegAdaln = pkg.blocksPerSegment * 9 * AnimaConfig.DIT_MODEL_CHANNELS
        var usedNpu = false

        // 2. Run 7 NPU segments x 4 blocks = 28 blocks
        val numSegs = segPaths.size
        for (segIdx in 0 until numSegs) {
            val offset = segIdx * floatsPerSegAdaln
            val segAdaln = allBlockAdaln.copyOfRange(offset, offset + floatsPerSegAdaln)
            val inputs = listOf(hidden, contextEmbeds, segAdaln, ropeCos, ropeSin)

            if (sequential) {
                onProgress(
                    GenerationProgress(
                        stage = "天玑 NPU 去噪",
                        currentStep = stepIndex + 1,
                        totalSteps = totalSteps,
                        detail = "Step ${stepIndex + 1}/$totalSteps · NPU 分段 ${segIdx + 1}/$numSegs"
                    )
                )
            }

            if (!sequential && segIdx < residentSegments.size) {
                val seg = residentSegments[segIdx]
                usedNpu = usedNpu || seg.isNonCpuFullyAccelerated || seg.isFullyAccelerated
                val (segOuts, inferMs) = engine.runFloatInference(seg, inputs)
                hidden = segOuts[0]
                if (stepIndex == 0) {
                    Log.i(
                        TAG,
                        "  [Seg $segIdx resident] infer=%.1fms fullAcc=${seg.isNonCpuFullyAccelerated} | ${tensorStats("h", hidden)}"
                            .format(inferMs)
                    )
                }
            } else {
                engine.loadFromFile(segPaths[segIdx], mode, npuCacheDir = npuCacheDir).use { seg ->
                    usedNpu = usedNpu || seg.isNonCpuFullyAccelerated || seg.isFullyAccelerated
                    val (segOuts, inferMs) = engine.runFloatInference(seg, inputs)
                    hidden = segOuts[0]
                    if (stepIndex <= 1) {
                        val segLine = "  [Step ${stepIndex + 1} Seg $segIdx] load=${seg.compileTimeMs}ms infer=%.1fms nonCpuFull=${seg.isNonCpuFullyAccelerated} | %s"
                            .format(inferMs, tensorStats("h", hidden))
                        Log.i(TAG, segLine)
                        if (stepIndex == 0) logBuf.appendLine(segLine)
                    }
                }
            }
        }

        // 3. FinalLayer Tail -> [1, S, 64]
        val (tailOuts, tailMs) = engine.runFloatInference(tailSession, listOf(hidden, finalAdaln))
        val patchOut64 = tailOuts[0]
        if (stepIndex == 0) {
            Log.i(TAG, "  [Tail] %.1fms | %s".format(tailMs, tensorStats("patchOut", patchOut64)))
        }
        return patchOut64 to usedNpu
    }

    private fun tensorStats(name: String, arr: FloatArray, limit: Int = arr.size): String {
        val n = minOf(limit, arr.size)
        var minV = Float.POSITIVE_INFINITY
        var maxV = Float.NEGATIVE_INFINITY
        var sumSq = 0.0
        var nanCnt = 0
        var infCnt = 0
        for (i in 0 until n) {
            val v = arr[i]
            when {
                v.isNaN() -> nanCnt++
                v.isInfinite() -> infCnt++
                else -> {
                    if (v < minV) minV = v
                    if (v > maxV) maxV = v
                    sumSq += v.toDouble() * v.toDouble()
                }
            }
        }
        val valid = (n - nanCnt - infCnt).coerceAtLeast(1)
        val rms = sqrt(sumSq / valid)
        return "$name[min=%.2f,max=%.2f,rms=%.2f,nan=$nanCnt,inf=$infCnt]".format(minV, maxV, rms)
    }
}
