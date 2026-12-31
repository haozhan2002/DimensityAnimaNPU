package com.dimensity.anima.pipeline

import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.pow
import kotlin.math.sin

/**
 * Exact Cosmos-Predict2 / Anima 3D Rotary Position Embeddings (T=1 for images)
 * matching ComfyUI `comfy/ldm/cosmos/position_embedding.py` (`VideoRopePosition3DEmb`)
 * and `comfy/model_detection.py` (`rope_h_extrapolation_ratio = 4.0`, `rope_w_extrapolation_ratio = 4.0`).
 *
 * Precomputed on CPU so the MediaTek NPU (MT6991/MT6993) DiT graph contains ZERO `SIN`/`COS` ops.
 */
object RoPE3DGenerator {

    /**
     * Generates split-half `(cos, sin)` arrays of shape `[1, 1, latentH * latentW, headDim]`.
     * Note: `latentH` and `latentW` are post-patchify token grid dims (`patchH = H/16`, `patchW = W/16`).
     */
    fun generateSplitHalfRoPE(
        latentH: Int,
        latentW: Int,
        headDim: Int,
        hExtrapolationRatio: Double = 4.0,
        wExtrapolationRatio: Double = 4.0,
        tExtrapolationRatio: Double = 1.0,
        baseTheta: Double = 10000.0
    ): Pair<FloatArray, FloatArray> {
        require(headDim % 4 == 0) { "headDim must be divisible by 4, got $headDim" }

        // Exact Cosmos-Predict2 axis split:
        // For headDim=128: dimH = (128/6)*2 = 42, dimW = 42, dimT = 44 (half pairs: 22, 21, 21)
        val dimH = (headDim / 6) * 2
        val dimW = dimH
        val dimT = headDim - 2 * dimH

        val hPairs = dimH / 2
        val wPairs = dimW / 2
        val tPairs = dimT / 2
        val halfDim = headDim / 2

        val hNtk = if (dimH > 2) hExtrapolationRatio.pow(dimH.toDouble() / (dimH - 2).toDouble()) else 1.0
        val wNtk = if (dimW > 2) wExtrapolationRatio.pow(dimW.toDouble() / (dimW - 2).toDouble()) else 1.0
        val tNtk = if (dimT > 2) tExtrapolationRatio.pow(dimT.toDouble() / (dimT - 2).toDouble()) else 1.0

        val hTheta = baseTheta * hNtk
        val wTheta = baseTheta * wNtk
        val tTheta = baseTheta * tNtk

        val invFreqT = DoubleArray(tPairs) { i -> 1.0 / tTheta.pow((2.0 * i) / dimT.toDouble()) }
        val invFreqH = DoubleArray(hPairs) { i -> 1.0 / hTheta.pow((2.0 * i) / dimH.toDouble()) }
        val invFreqW = DoubleArray(wPairs) { i -> 1.0 / wTheta.pow((2.0 * i) / dimW.toDouble()) }

        val seqLen = latentH * latentW
        val cosOut = FloatArray(seqLen * headDim)
        val sinOut = FloatArray(seqLen * headDim)

        var tokenIdx = 0
        for (y in 0 until latentH) {
            for (x in 0 until latentW) {
                val base = tokenIdx * headDim
                var halfPos = 0

                // Temporal axis (T = 0 -> cos=1, sin=0)
                for (i in 0 until tPairs) {
                    val angle = 0.0 * invFreqT[i]
                    val c = cos(angle).toFloat()
                    val s = sin(angle).toFloat()
                    cosOut[base + halfPos] = c
                    cosOut[base + halfDim + halfPos] = c
                    sinOut[base + halfPos] = s
                    sinOut[base + halfDim + halfPos] = s
                    halfPos++
                }

                // Height axis
                for (i in 0 until hPairs) {
                    val angle = y.toDouble() * invFreqH[i]
                    val c = cos(angle).toFloat()
                    val s = sin(angle).toFloat()
                    cosOut[base + halfPos] = c
                    cosOut[base + halfDim + halfPos] = c
                    sinOut[base + halfPos] = s
                    sinOut[base + halfDim + halfPos] = s
                    halfPos++
                }

                // Width axis
                for (i in 0 until wPairs) {
                    val angle = x.toDouble() * invFreqW[i]
                    val c = cos(angle).toFloat()
                    val s = sin(angle).toFloat()
                    cosOut[base + halfPos] = c
                    cosOut[base + halfDim + halfPos] = c
                    sinOut[base + halfPos] = s
                    sinOut[base + halfDim + halfPos] = s
                    halfPos++
                }

                tokenIdx++
            }
        }

        return cosOut to sinOut
    }

    /**
     * Exact Cosmos-Predict2 `Timesteps(channels)` sinusoidal embedding (`[cos_emb, sin_emb]`)
     * computed on CPU so `EXP`/`SIN`/`COS` never enter the MediaTek NPU graph.
     */
    fun generateTimestepEmbedding(timestep: Float, channels: Int): FloatArray {
        val half = channels / 2
        val out = FloatArray(channels)
        val logBase = -ln(10000.0)
        for (i in 0 until half) {
            val freq = exp(logBase * i.toDouble() / half.toDouble())
            val angle = timestep.toDouble() * freq
            out[i] = cos(angle).toFloat()
            out[half + i] = sin(angle).toFloat()
        }
        return out
    }
}
