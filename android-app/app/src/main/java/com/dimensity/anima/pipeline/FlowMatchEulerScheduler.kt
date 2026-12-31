package com.dimensity.anima.pipeline

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.sqrt
import kotlin.random.Random

/**
 * Exact Rectified Flow / FlowMatch Euler Discrete Scheduler matching ComfyUI
 * `ModelSamplingDiscreteFlow(shift=3.0, multiplier=1.0)` + `CONST` for Anima-Turbo.
 *
 * Also implements exact Cosmos-Predict2 asymmetric patchify / unpatchify layouts:
 *  - PatchEmbed (`predict2.py:299`):  channel-first `(c, m, n)` with 17th zero mask channel -> 68 dims
 *  - Unpatchify (`predict2.py:842`):  spatial-first `(p1, p2, c)` with 16 output channels -> 64 dims
 */
class FlowMatchEulerScheduler(
    val numSteps: Int,
    val shift: Float = AnimaConfig.DEFAULT_FLOWMATCH_SHIFT
) {
    val sigmas: FloatArray

    init {
        require(numSteps >= 1) { "numSteps must be >= 1" }
        sigmas = FloatArray(numSteps + 1)
        for (i in 0 until numSteps) {
            val t = 1.0f - (i.toFloat() / numSteps.toFloat())
            sigmas[i] = if (shift == 1.0f) {
                t
            } else {
                (shift * t) / (1.0f + (shift - 1.0f) * t)
            }
        }
        sigmas[numSteps] = 0.0f
    }

    /** Anima uses multiplier=1.0, so model timestep == sigma. */
    fun timestepAt(stepIndex: Int): Float = sigmas[stepIndex]

    /** Performs one in-place Euler step on `sample` using predicted flow velocity. */
    fun stepInPlace(sample: FloatArray, velocityPred: FloatArray, stepIndex: Int) {
        val dt = sigmas[stepIndex + 1] - sigmas[stepIndex]
        val n = sample.size
        for (k in 0 until n) {
            sample[k] += dt * velocityPred[k]
        }
    }

    companion object {
        /** Deterministic Box-Muller standard Gaussian noise N(0, 1). */
        fun generateGaussianLatents(size: Int, seed: Long): FloatArray {
            val rng = Random(seed)
            val out = FloatArray(size)
            var i = 0
            while (i < size) {
                val u1 = rng.nextDouble().coerceAtLeast(1e-7)
                val u2 = rng.nextDouble()
                val mag = sqrt(-2.0 * ln(u1))
                val z0 = (mag * cos(2.0 * PI * u2)).toFloat()
                val z1 = (mag * kotlin.math.sin(2.0 * PI * u2)).toFloat()
                out[i++] = z0
                if (i < size) out[i++] = z1
            }
            return out
        }

        /**
         * Exact Cosmos-Predict2 `PatchEmbed`:
         * `"b c (t r) (h m) (w n) -> b t h w (c r m n)"`
         * Concatenates the 17th zero `padding_mask` channel (`concat_padding_mask=True`),
         * producing `[patchH * patchW, 17 * 2 * 2 = 68]` tokens.
         */
        fun patchifyAnima(
            latentChw: FloatArray,
            channels: Int = AnimaConfig.LATENT_CHANNELS,
            latH: Int,
            latW: Int,
            patchSize: Int = 2,
            includeZeroPaddingMask: Boolean = true
        ): FloatArray {
            val pH = latH / patchSize
            val pW = latW / patchSize
            val totalCh = if (includeZeroPaddingMask) channels + 1 else channels
            val patchDim = totalCh * patchSize * patchSize
            val tokens = FloatArray(pH * pW * patchDim)
            val hw = latH * latW

            var tokIdx = 0
            for (py in 0 until pH) {
                for (px in 0 until pW) {
                    val base = tokIdx * patchDim
                    var d = 0
                    for (c in 0 until channels) {
                        val cOff = c * hw
                        for (dy in 0 until patchSize) {
                            val rowOff = cOff + (py * patchSize + dy) * latW
                            for (dx in 0 until patchSize) {
                                tokens[base + d++] = latentChw[rowOff + (px * patchSize + dx)]
                            }
                        }
                    }
                    // Channel 16 (padding_mask) remains 0.0f for T2I
                    tokIdx++
                }
            }
            return tokens
        }

        /**
         * Exact Cosmos-Predict2 `unpatchify` (`predict2.py:842`):
         * `"B T H W (p1 p2 t C) -> B C (T t) (H p1) (W p2)"` (SPATIAL-FIRST!).
         */
        fun unpatchifyAnima(
            tokens: FloatArray,
            channels: Int = AnimaConfig.LATENT_CHANNELS,
            latH: Int,
            latW: Int,
            patchSize: Int = 2
        ): FloatArray {
            val pH = latH / patchSize
            val pW = latW / patchSize
            val patchDim = patchSize * patchSize * channels
            val latentChw = FloatArray(channels * latH * latW)
            val hw = latH * latW

            var tokIdx = 0
            for (py in 0 until pH) {
                for (px in 0 until pW) {
                    val base = tokIdx * patchDim
                    var d = 0
                    for (dy in 0 until patchSize) {
                        for (dx in 0 until patchSize) {
                            val y = py * patchSize + dy
                            val x = px * patchSize + dx
                            val spatialOff = y * latW + x
                            for (c in 0 until channels) {
                                latentChw[c * hw + spatialOff] = tokens[base + d++]
                            }
                        }
                    }
                    tokIdx++
                }
            }
            return latentChw
        }
    }
}
