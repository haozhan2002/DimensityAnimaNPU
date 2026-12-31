package com.dimensity.anima.npu

import android.content.Context
import android.os.SystemClock
import android.util.Log
import com.dimensity.anima.pipeline.RoPE3DGenerator
import java.io.File
import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.random.Random

data class ProbeModeResult(
    val mode: ExecutionMode,
    val success: Boolean,
    val errorMessage: String? = null,
    val compileTimeMs: Long = 0L,
    val avgInferMs: Double = 0.0,
    val minInferMs: Double = 0.0,
    val isFullyAccelerated: Boolean = false,
    val isNonCpuFullyAccelerated: Boolean = false,
    val nanOrInfCount: Int = 0,
    val cosineSimilarity: Double? = null,
    val maxAbsError: Double? = null
)

data class ProbeSuiteReport(
    val probeName: String,
    val description: String,
    val results: List<ProbeModeResult>,
    val projectedAnima28Block8StepSec: Double? = null
)

/**
 * Runs Phase-0 hardware validation probes on MediaTek Dimensity 9400+ (MT6991) / 9500 (MT6993):
 *  1. Conv+MatMul sanity probe
 *  2. Anima 1-Block MiniTrainDiT probe (AdaLN + FP16-safe RMSNorm + QK-Norm + 3D-RoPE + Self/Cross Attn + GELU MLP)
 *     including High-Dynamic-Range (HDR) activation stress test to verify zero MDLA FP16 (>65504) overflow.
 *  3. Optional external full-scale 1-block Anima-2B probe (`D=2048, H=16, S=1024`) if pushed to device storage.
 */
class NpuBenchmarkRunner(
    private val context: Context,
    private val engine: LiteRtNpuEngine
) {
    companion object {
        private const val TAG = "DimensityAnima.Bench"
        const val ASSET_CONV_PROBE = "probes/probe_conv_matmul.tflite"
        const val ASSET_ANIMA_1BLOCK_PROBE = "probes/anima_dit_1block_probe.tflite"
        const val EXTERNAL_FULL_ANIMA_1BLOCK = "models/probes/anima_dit_1block_full2048.tflite"
    }

    fun runAllProbes(onLog: (String) -> Unit): List<ProbeSuiteReport> {
        val reports = mutableListOf<ProbeSuiteReport>()

        val avail = engine.getAvailableAccelerators()
        onLog("LiteRT 可用硬件加速器: $avail")

        // 1. Conv + MatMul basic NPU sanity probe
        onLog("\n[1/3] 正在运行基础算子探针 (Conv2D + Add + FC)...")
        val convInputs = listOf(randomArray(1 * 64 * 64 * 64, seed = 101, scale = 1.0f))
        val convReport = benchmarkAsset(
            probeName = "基础算子探针 (Conv+MatMul)",
            assetPath = ASSET_CONV_PROBE,
            description = "输入 [1,64,64,64]，验证 MediaTek NeuroPilot 编译、NPU 下沉与精度",
            inputs = convInputs,
            warmupRuns = 2,
            timedRuns = 5,
            onLog = onLog
        )
        reports.add(convReport)

        // 2. Anima 1-Block MiniTrainDiT probe (normal + HDR stress test for FP16 RMSNorm overflow!)
        onLog("\n[2/3] 正在运行 Anima 单层 DiT 核心算子探针 (含 HDR 大数值抗 FP16 溢出压测)...")
        val (cos, sin) = RoPE3DGenerator.generateSplitHalfRoPE(
            latentH = 16,
            latentW = 16,
            headDim = 64
        )
        // Use scale=120f on x_tokens to intentionally stress-test FP16 (120^2=14400, >256^2 overflows 65504 without safe scaling)
        val animaInputs = listOf(
            randomArray(1 * 256 * 256, seed = 202, scale = 120.0f), // x_tokens (HDR stress)
            randomArray(1 * 64 * 256, seed = 203, scale = 2.0f),    // context_embeds
            randomArray(1 * 9 * 256, seed = 204, scale = 0.2f),     // adaln_params
            cos,                                                     // rope_cos [1,1,256,64]
            sin                                                      // rope_sin [1,1,256,64]
        )
        val animaReport = benchmarkAsset(
            probeName = "Anima 1-Block DiT 探针 (D=256, S=256, HDR压测)",
            assetPath = ASSET_ANIMA_1BLOCK_PROBE,
            description = "AdaLN + FP16-Safe RMSNorm + QK-Norm + 固化3D-RoPE + Self/CrossAttn + GELU",
            inputs = animaInputs,
            warmupRuns = 2,
            timedRuns = 5,
            onLog = onLog
        )
        reports.add(animaReport)

        // 3. Optional full-scale 1-block Anima 2B DiT probe (pushed via adb push)
        val fullProbeFile = File(context.getExternalFilesDir(null), EXTERNAL_FULL_ANIMA_1BLOCK)
        if (fullProbeFile.exists()) {
            onLog("\n[3/3] 检测到 1:1 全尺寸 Anima-2B 单层探针 (${fullProbeFile.length() / (1024 * 1024)} MB)，开始真机实测...")
            val (cosFull, sinFull) = RoPE3DGenerator.generateSplitHalfRoPE(
                latentH = 32,
                latentW = 32,
                headDim = 128
            )
            val fullInputs = listOf(
                randomArray(1 * 1024 * 2048, seed = 301, scale = 80.0f),
                randomArray(1 * 512 * 1024, seed = 302, scale = 1.5f),
                randomArray(1 * 9 * 2048, seed = 303, scale = 0.2f),
                cosFull,
                sinFull
            )
            val fullReport = benchmarkFile(
                probeName = "Anima-2B 全尺寸 1-Block 探针 (D=2048, H=16, S=1024)",
                filePath = fullProbeFile.absolutePath,
                description = "真实 512×512 Latent 维度单层 DiT，乘以 28层×8步 即为预估端到端 DiT 耗时",
                inputs = fullInputs,
                warmupRuns = 1,
                timedRuns = 3,
                computeAnimaProjection = true,
                onLog = onLog
            )
            reports.add(fullReport)
        } else {
            onLog("\n[3/3] 未发现可选 1:1 全尺寸探针 (${fullProbeFile.name})，跳过全尺寸压测（后续可 adb push 测试）。")
        }

        return reports
    }

    private fun benchmarkAsset(
        probeName: String,
        assetPath: String,
        description: String,
        inputs: List<FloatArray>,
        warmupRuns: Int,
        timedRuns: Int,
        onLog: (String) -> Unit
    ): ProbeSuiteReport {
        return benchmarkLoader(
            probeName = probeName,
            description = description,
            inputs = inputs,
            warmupRuns = warmupRuns,
            timedRuns = timedRuns,
            computeAnimaProjection = false,
            loader = { mode -> engine.loadFromAsset(assetPath, mode) },
            onLog = onLog
        )
    }

    private fun benchmarkFile(
        probeName: String,
        filePath: String,
        description: String,
        inputs: List<FloatArray>,
        warmupRuns: Int,
        timedRuns: Int,
        computeAnimaProjection: Boolean,
        onLog: (String) -> Unit
    ): ProbeSuiteReport {
        return benchmarkLoader(
            probeName = probeName,
            description = description,
            inputs = inputs,
            warmupRuns = warmupRuns,
            timedRuns = timedRuns,
            computeAnimaProjection = computeAnimaProjection,
            loader = { mode -> engine.loadFromFile(filePath, mode) },
            onLog = onLog
        )
    }

    private fun benchmarkLoader(
        probeName: String,
        description: String,
        inputs: List<FloatArray>,
        warmupRuns: Int,
        timedRuns: Int,
        computeAnimaProjection: Boolean,
        loader: (ExecutionMode) -> LoadedModelSession,
        onLog: (String) -> Unit
    ): ProbeSuiteReport {
        val modes = listOf(
            ExecutionMode.CPU,
            ExecutionMode.NPU_STRICT,
            ExecutionMode.NPU_WITH_FALLBACK,
            ExecutionMode.GPU
        )

        var cpuRef: FloatArray? = null
        val results = mutableListOf<ProbeModeResult>()
        var projectedSec: Double? = null

        for (mode in modes) {
            // Skip NPU_WITH_FALLBACK if NPU_STRICT already succeeded & isNonCpuFullyAccelerated
            if (mode == ExecutionMode.NPU_WITH_FALLBACK) {
                val strict = results.find { it.mode == ExecutionMode.NPU_STRICT }
                if (strict != null && strict.success && strict.isNonCpuFullyAccelerated) {
                    onLog("  - [${mode.name}] 跳过（NPU 严格模式已 100% 全下沉通过）")
                    continue
                }
            }

            onLog("  -> 测试 ${mode.label} ...")
            val res = runSingleMode(mode, inputs, warmupRuns, timedRuns, cpuRef, loader)
            if (mode == ExecutionMode.CPU && res.second != null) {
                cpuRef = res.second
            }
            val metric = res.first
            results.add(metric)

            if (metric.success) {
                val accTag = when {
                    metric.isNonCpuFullyAccelerated -> "100% 硬件全下沉"
                    metric.isFullyAccelerated -> "完全加速"
                    else -> "存在部分 CPU 回退"
                }
                val cosStr = metric.cosineSimilarity?.let { "%.6f".format(it) } ?: "基准"
                val errStr = metric.maxAbsError?.let { "%.4e".format(it) } ?: "0"
                val line = "  [PASS] ${mode.name}: 编译=${metric.compileTimeMs}ms | " +
                    "平均=%.2fms (最快=%.2fms) | %s | NaN/Inf=%d | CosSim=%s | MaxErr=%s".format(
                        metric.avgInferMs, metric.minInferMs, accTag, metric.nanOrInfCount, cosStr, errStr
                    )
                onLog(line)
                Log.i(TAG, "[$probeName] $line")

                if (computeAnimaProjection && (mode == ExecutionMode.NPU_STRICT || mode == ExecutionMode.NPU_WITH_FALLBACK) && projectedSec == null) {
                    // 28 transformer blocks * 8 turbo steps (CFG=1.0)
                    projectedSec = (metric.avgInferMs * 28.0 * 8.0) / 1000.0
                    onLog("  => 推算 Anima-Turbo (28层 × 8步, CFG=1) 纯 DiT 耗时约: %.1f 秒".format(projectedSec))
                }
            } else {
                val line = "  [FAIL] ${mode.name}: ${metric.errorMessage}"
                onLog(line)
                Log.w(TAG, "[$probeName] $line")
            }
        }

        return ProbeSuiteReport(
            probeName = probeName,
            description = description,
            results = results,
            projectedAnima28Block8StepSec = projectedSec
        )
    }

    private fun runSingleMode(
        mode: ExecutionMode,
        inputs: List<FloatArray>,
        warmupRuns: Int,
        timedRuns: Int,
        cpuReference: FloatArray?,
        loader: (ExecutionMode) -> LoadedModelSession
    ): Pair<ProbeModeResult, FloatArray?> {
        return try {
            loader(mode).use { session ->
                val inBufs = session.model.createInputBuffers()
                val outBufs = session.model.createOutputBuffers()
                try {
                    for (i in inputs.indices) {
                        inBufs[i].writeFloat(inputs[i])
                    }
                    repeat(warmupRuns) {
                        session.model.run(inBufs, outBufs)
                        if (mode == ExecutionMode.GPU) {
                            // Force OpenCL command-queue sync so GPU warmup actually executes
                            outBufs[0].readFloat()
                        }
                    }
                    val timesMs = DoubleArray(timedRuns)
                    var lastOutput: FloatArray? = null
                    for (r in 0 until timedRuns) {
                        val t0 = SystemClock.elapsedRealtimeNanos()
                        session.model.run(inBufs, outBufs)
                        if (mode == ExecutionMode.GPU) {
                            // LITERT_CL run() is async enqueue; readFloat() synchronizes execution
                            lastOutput = outBufs[0].readFloat()
                            val wallNs = SystemClock.elapsedRealtimeNanos() - t0
                            timesMs[r] = wallNs / 1_000_000.0
                        } else {
                            val wallNs = SystemClock.elapsedRealtimeNanos() - t0
                            val nativeNs = session.model.lastNativeInferenceDurationNanoseconds
                            timesMs[r] = (if (nativeNs > 0L) nativeNs else wallNs) / 1_000_000.0
                        }
                    }

                    val output = lastOutput ?: outBufs[0].readFloat()
                    var nanInf = 0
                    for (v in output) {
                        if (v.isNaN() || v.isInfinite()) nanInf++
                    }

                    val cosSim = if (cpuReference != null && nanInf == 0) {
                        cosineSimilarity(cpuReference, output)
                    } else null

                    val maxErr = if (cpuReference != null && nanInf == 0) {
                        maxAbsDiff(cpuReference, output)
                    } else null

                    val avgMs = timesMs.average()
                    val minMs = timesMs.minOrNull() ?: avgMs

                    ProbeModeResult(
                        mode = mode,
                        success = true,
                        compileTimeMs = session.compileTimeMs,
                        avgInferMs = avgMs,
                        minInferMs = minMs,
                        isFullyAccelerated = session.isFullyAccelerated,
                        isNonCpuFullyAccelerated = session.isNonCpuFullyAccelerated,
                        nanOrInfCount = nanInf,
                        cosineSimilarity = cosSim,
                        maxAbsError = maxErr
                    ) to output
                } finally {
                    inBufs.forEach { runCatching { it.close() } }
                    outBufs.forEach { runCatching { it.close() } }
                }
            }
        } catch (t: Throwable) {
            ProbeModeResult(
                mode = mode,
                success = false,
                errorMessage = "${t.javaClass.simpleName}: ${t.message}"
            ) to null
        }
    }

    private fun randomArray(size: Int, seed: Int, scale: Float): FloatArray {
        val rng = Random(seed)
        return FloatArray(size) { ((rng.nextFloat() * 2f) - 1f) * scale }
    }

    private fun cosineSimilarity(a: FloatArray, b: FloatArray): Double {
        val n = minOf(a.size, b.size)
        var dot = 0.0
        var na = 0.0
        var nb = 0.0
        for (i in 0 until n) {
            val av = a[i].toDouble()
            val bv = b[i].toDouble()
            dot += av * bv
            na += av * av
            nb += bv * bv
        }
        val denom = sqrt(na) * sqrt(nb)
        return if (denom > 1e-12) dot / denom else 0.0
    }

    private fun maxAbsDiff(a: FloatArray, b: FloatArray): Double {
        val n = minOf(a.size, b.size)
        var m = 0.0
        for (i in 0 until n) {
            val d = abs(a[i].toDouble() - b[i].toDouble())
            if (d > m) m = d
        }
        return m
    }
}
