package com.dimensity.anima

import com.dimensity.anima.pipeline.AnimaConfig
import com.dimensity.anima.pipeline.FlowMatchEulerScheduler
import com.dimensity.anima.pipeline.RoPE3DGenerator
import com.dimensity.anima.pipeline.SimpleTokenizer
import com.dimensity.anima.pipeline.TfliteResolutionPatcher
import com.dimensity.anima.pipeline.Wan21VaeHelper
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.security.MessageDigest
import kotlin.math.abs

class AnimaPipelineMathTest {

    @Test
    fun rope3D_isUnitNormAndSplitHalfSymmetric() {
        val h = 16
        val w = 16
        val headDim = 128
        val (cos, sin) = RoPE3DGenerator.generateSplitHalfRoPE(h, w, headDim)
        assertEquals(h * w * headDim, cos.size)
        assertEquals(h * w * headDim, sin.size)

        val half = headDim / 2
        for (tok in 0 until h * w) {
            val base = tok * headDim
            for (d in 0 until half) {
                val c0 = cos[base + d]
                val c1 = cos[base + half + d]
                val s0 = sin[base + d]
                val s1 = sin[base + half + d]
                assertEquals(c0, c1, 1e-6f)
                assertEquals(s0, s1, 1e-6f)
                assertEquals(1.0f, c0 * c0 + s0 * s0, 1e-5f)
            }
        }
    }

    @Test
    fun flowMatchScheduler_sigmasDescendAndAnimaPatchifyUnpatchifyExact() {
        val sched = FlowMatchEulerScheduler(numSteps = 8, shift = 3.0f)
        assertEquals(9, sched.sigmas.size)
        assertEquals(1.0f, sched.sigmas[0], 1e-5f)
        assertEquals(0.0f, sched.sigmas[8], 1e-5f)
        for (i in 0 until 8) {
            assertTrue("sigma must strictly decrease", sched.sigmas[i] > sched.sigmas[i + 1])
        }

        val c = AnimaConfig.LATENT_CHANNELS
        val latH = 16
        val latW = 16
        val latentsA = FlowMatchEulerScheduler.generateGaussianLatents(c * latH * latW, seed = 1234L)
        val latentsB = FlowMatchEulerScheduler.generateGaussianLatents(c * latH * latW, seed = 1234L)
        assertArrayEquals(latentsA, latentsB, 0.0f)

        // Patchify produces 68 dims (16 latent + 1 zero padding_mask) * 2 * 2
        val tokens68 = FlowMatchEulerScheduler.patchifyAnima(latentsA, c, latH, latW, patchSize = 2, includeZeroPaddingMask = true)
        assertEquals((latH / 2) * (latW / 2) * 68, tokens68.size)
        // Verify channel 16 (last 4 floats of every 68-dim token) is 0.0f
        for (tok in 0 until (latH / 2) * (latW / 2)) {
            for (k in 64 until 68) {
                assertEquals(0.0f, tokens68[tok * 68 + k], 0.0f)
            }
        }

        // Unpatchify spatial-first (p1, p2, C): verify pixel (dy, dx, ch) lands at exact CHW index
        val tokens64 = FloatArray((latH / 2) * (latW / 2) * 64) { idx -> idx.toFloat() }
        val unpatched = FlowMatchEulerScheduler.unpatchifyAnima(tokens64, c, latH, latW, patchSize = 2)
        // Token 0, dy=0, dx=1, ch=3 -> d = (0*2 + 1)*16 + 3 = 19 -> lands at ch=3, y=0, x=1
        assertEquals(19.0f, unpatched[3 * (latH * latW) + 0 * latW + 1], 1e-6f)
    }

    @Test
    fun halfToFloat_andWan21VaeUnnorm_exact() {
        assertEquals(1.0f, SimpleTokenizer.halfToFloat(0x3C00), 1e-6f)
        assertEquals(-2.0f, SimpleTokenizer.halfToFloat(0xC000), 1e-6f)
        assertEquals(0.0f, SimpleTokenizer.halfToFloat(0x0000), 1e-6f)

        val latH = 2
        val latW = 2
        val hw = latH * latW
        val zeros = FloatArray(AnimaConfig.LATENT_CHANNELS * hw) { 0.0f }
        val ones = FloatArray(AnimaConfig.LATENT_CHANNELS * hw) { 1.0f }

        val outZeroNchw = Wan21VaeHelper.prepareVaeInput(zeros, latH, latW, outputNchw = true)
        val outOneNhwc = Wan21VaeHelper.prepareVaeInput(ones, latH, latW, outputNchw = false)

        for (ch in 0 until AnimaConfig.LATENT_CHANNELS) {
            assertEquals(Wan21VaeHelper.LATENTS_MEAN[ch], outZeroNchw[ch * hw], 1e-6f)
            val expected = Wan21VaeHelper.LATENTS_MEAN[ch] + Wan21VaeHelper.LATENTS_STD[ch]
            assertTrue(abs(expected - outOneNhwc[ch]) < 1e-5f)
        }
    }

    @Test
    fun resolutionPatcher_roundTripBitExact() {
        assertEquals(512, TfliteResolutionPatcher.alignDimension(400))
        assertEquals(768, TfliteResolutionPatcher.alignDimension(770))
        assertEquals(1216, TfliteResolutionPatcher.alignDimension(1400))

        // If local exported bundle exists on PC, verify bit-exact round-trip across 512x768, 512x1024 (S=2048!), 768x1024 -> 512x512
        val bundleDir = File("d:\\claude project\\联发科npu绘图调用\\model-converter\\out\\anima_bundle_512")
        if (!bundleDir.isDirectory) return

        fun sha256(f: File): String = MessageDigest.getInstance("SHA-256").digest(f.readBytes())
            .joinToString("") { "%02x".format(it) }

        val srcHead = File(bundleDir, "anima_dit_head_adaln.tflite")
        val srcSeg0 = File(bundleDir, "anima_dit_seg_0.tflite")
        val srcTail = File(bundleDir, "anima_dit_tail.tflite")
        val srcVae = File(bundleDir, "wan21_vae_decoder.tflite")
        for (srcDit in listOf(srcHead, srcSeg0, srcTail)) {
            if (!srcDit.isFile) continue
            val tmp = File.createTempFile("dit_test_${srcDit.nameWithoutExtension}_", ".tflite")
            try {
                srcDit.copyTo(tmp, overwrite = true)
                val origHash = sha256(tmp)
                assertTrue(TfliteResolutionPatcher.patchDitFile(tmp, 1536)) // 512x768
                assertTrue(TfliteResolutionPatcher.patchDitFile(tmp, 2048)) // 512x1024 (tests S==2048!)
                assertTrue(TfliteResolutionPatcher.patchDitFile(tmp, 3072)) // 768x1024
                assertTrue(TfliteResolutionPatcher.patchDitFile(tmp, 1024)) // back to 512x512
                assertEquals("Bit-exact round-trip mismatch on ${srcDit.name}", origHash, sha256(tmp))
            } finally {
                tmp.delete()
            }
        }
        if (srcVae.isFile) {
            val tmp = File.createTempFile("vae_test_", ".tflite")
            try {
                srcVae.copyTo(tmp, overwrite = true)
                val origHash = sha256(tmp)
                assertTrue(TfliteResolutionPatcher.patchVaeFile(tmp, 512, 768))
                assertTrue(TfliteResolutionPatcher.patchVaeFile(tmp, 768, 512))
                assertTrue(TfliteResolutionPatcher.patchVaeFile(tmp, 768, 1024))
                assertTrue(TfliteResolutionPatcher.patchVaeFile(tmp, 512, 512))
                assertEquals(origHash, sha256(tmp))
            } finally {
                tmp.delete()
            }
        }
    }
}
