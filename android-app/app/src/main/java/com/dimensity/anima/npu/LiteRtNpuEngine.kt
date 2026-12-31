package com.dimensity.anima.npu

import android.content.Context
import android.os.SystemClock
import android.util.Log
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.BuiltinNpuAcceleratorProvider
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import com.google.ai.edge.litert.NpuCompatibilityChecker
import com.google.ai.edge.litert.TensorBuffer
import java.io.File

enum class ExecutionMode(val label: String) {
    NPU_STRICT("天玑 NPU (严格模式，禁止回退 CPU)"),
    NPU_WITH_FALLBACK("天玑 NPU (优先 NPU，允许 GPU/CPU 回退)"),
    GPU("天玑 GPU (LiteRT ML Drift)"),
    CPU("CPU (FP32 基准)")
}

data class LoadedModelSession(
    val model: CompiledModel,
    val mode: ExecutionMode,
    val compileTimeMs: Long,
    val isFullyAccelerated: Boolean,
    val isNonCpuFullyAccelerated: Boolean
) : AutoCloseable {
    override fun close() {
        runCatching { model.close() }
    }
}

/**
 * Manages the Google AI Edge LiteRT 2.5.0 Environment and MediaTek NeuroPilot
 * NPU runtime (`libLiteRtCompilerPlugin_MediaTek.so` + `libLiteRtDispatch_MediaTek.so`).
 */
class LiteRtNpuEngine(private val context: Context) : AutoCloseable {

    companion object {
        private const val TAG = "DimensityAnima.NPU"
    }

    private var environment: Environment? = null
    private val gpuCacheDir: File = File(context.noBackupFilesDir, "litert_gpu_cache").apply { mkdirs() }

    @Synchronized
    fun getOrCreateEnvironment(): Environment {
        environment?.let { return it }

        val nativeDir = context.applicationInfo.nativeLibraryDir
        val options = mapOf(
            Environment.Option.CompilerPluginLibraryDir to nativeDir,
            Environment.Option.DispatchLibraryDir to nativeDir
        )

        val env = try {
            val provider = BuiltinNpuAcceleratorProvider(context, NpuCompatibilityChecker.Mediatek)
            Log.i(
                TAG,
                "Creating LiteRT Environment with BuiltinNpuAcceleratorProvider(Mediatek): " +
                    "supported=${provider.isDeviceSupported()}, libraryReady=${provider.isLibraryReady()}, nativeDir=$nativeDir"
            )
            Environment.create(context, provider, options)
        } catch (t: Throwable) {
            Log.w(TAG, "Fallback to plain Environment.create(context, options): ${t.message}", t)
            Environment.create(context, options)
        }

        val avail = runCatching { env.getAvailableAccelerators() }.getOrElse { emptySet() }
        Log.i(TAG, "LiteRT Environment initialized. Available accelerators: $avail")
        environment = env
        return env
    }

    fun getAvailableAccelerators(): Set<Accelerator> {
        return runCatching { getOrCreateEnvironment().getAvailableAccelerators() }.getOrElse { emptySet() }
    }

    fun loadFromAsset(assetPath: String, mode: ExecutionMode): LoadedModelSession {
        val env = getOrCreateEnvironment()
        val opts = buildOptions(mode, cacheKey = assetPath.replace('/', '_'))
        val t0 = SystemClock.elapsedRealtime()
        val compiled = CompiledModel.create(context.assets, assetPath, opts, env)
        val dt = SystemClock.elapsedRealtime() - t0
        return wrapSession(compiled, mode, dt, assetPath)
    }

    fun loadFromFile(
        filePath: String,
        mode: ExecutionMode,
        customCacheKey: String? = null
    ): LoadedModelSession {
        val file = File(filePath)
        require(file.exists()) { "模型文件不存在: $filePath" }
        val env = getOrCreateEnvironment()
        val key = customCacheKey ?: "${file.name}_${file.length()}"
        val opts = buildOptions(mode, cacheKey = key)
        val t0 = SystemClock.elapsedRealtime()
        val compiled = CompiledModel.create(file.absolutePath, opts, env)
        val dt = SystemClock.elapsedRealtime() - t0
        return wrapSession(compiled, mode, dt, file.name)
    }

    private fun buildOptions(mode: ExecutionMode, cacheKey: String): CompiledModel.Options {
        return when (mode) {
            ExecutionMode.NPU_STRICT -> CompiledModel.Options(Accelerator.NPU).apply {
                disableAutoFallbackToCpu()
            }
            // Note: In LiteRT 2.5.0, mixing Accelerator.NPU + Accelerator.GPU in one Options
            // causes LITERT_CL to reject NPU DISPATCH_OP custom nodes. Use NPU + CPU here,
            // and fall back to standalone GPU only if NPU compilation fails.
            ExecutionMode.NPU_WITH_FALLBACK -> CompiledModel.Options(
                Accelerator.NPU,
                Accelerator.CPU
            )
            ExecutionMode.GPU -> CompiledModel.Options(Accelerator.GPU).apply {
                gpuOptions = buildGpuOptions(cacheKey)
            }
            ExecutionMode.CPU -> CompiledModel.Options(Accelerator.CPU)
        }
    }

    private fun buildGpuOptions(cacheKey: String): CompiledModel.GpuOptions {
        return CompiledModel.GpuOptions(
            constantTensorSharing = true,
            infiniteFloatCapping = true,
            allowSrcQuantizedFcConvOps = true,
            precision = CompiledModel.GpuOptions.Precision.FP16,
            serializationDir = gpuCacheDir.absolutePath,
            modelCacheKey = cacheKey,
            serializeProgramCache = true
        )
    }

    private fun wrapSession(
        compiled: CompiledModel,
        mode: ExecutionMode,
        compileMs: Long,
        label: String
    ): LoadedModelSession {
        val fullAcc = runCatching { compiled.isFullyAccelerated() }.getOrDefault(false)
        val nonCpuFullAcc = runCatching { compiled.isNonCpuFullyAccelerated() }.getOrDefault(false)
        Log.i(
            TAG,
            "Loaded [$label] mode=$mode in ${compileMs}ms | isFullyAccelerated=$fullAcc | isNonCpuFullyAccelerated=$nonCpuFullAcc"
        )
        return LoadedModelSession(
            model = compiled,
            mode = mode,
            compileTimeMs = compileMs,
            isFullyAccelerated = fullAcc,
            isNonCpuFullyAccelerated = nonCpuFullAcc
        )
    }

    /**
     * Convenience helper that allocates buffers, writes float inputs, executes once,
     * returns float outputs and native inference duration in milliseconds, and releases buffers.
     */
    fun runFloatInference(
        session: LoadedModelSession,
        inputs: List<FloatArray>
    ): Pair<List<FloatArray>, Double> {
        val inBufs: List<TensorBuffer> = session.model.createInputBuffers()
        val outBufs: List<TensorBuffer> = session.model.createOutputBuffers()
        try {
            require(inBufs.size == inputs.size) {
                "输入张量数量不匹配: model=${inBufs.size}, provided=${inputs.size}"
            }
            for (i in inputs.indices) {
                inBufs[i].writeFloat(inputs[i])
            }
            val t0 = SystemClock.elapsedRealtimeNanos()
            session.model.run(inBufs, outBufs)
            val wallNs = SystemClock.elapsedRealtimeNanos() - t0
            val nativeNs = session.model.lastNativeInferenceDurationNanoseconds
            val effectiveMs = (if (nativeNs > 0L) nativeNs else wallNs) / 1_000_000.0
            val outputs = outBufs.map { it.readFloat() }
            return outputs to effectiveMs
        } finally {
            inBufs.forEach { runCatching { it.close() } }
            outBufs.forEach { runCatching { it.close() } }
        }
    }

    override fun close() {
        runCatching { environment?.close() }
        environment = null
    }
}
