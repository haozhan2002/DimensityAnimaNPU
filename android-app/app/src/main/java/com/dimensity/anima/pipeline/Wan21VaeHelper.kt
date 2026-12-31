package com.dimensity.anima.pipeline

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import android.net.Uri
import android.os.Environment
import android.provider.MediaStore
import java.io.OutputStream

/**
 * Wan 2.1 / Qwen-Image 16-channel Causal-3D VAE helper (T=1 for images).
 *
 * Uses exact official 16-channel `latents_mean` and `latents_std` statistics from
 * `AutoencoderKLWan` / `qwen_image_vae.safetensors`.
 */
object Wan21VaeHelper {

    val LATENTS_MEAN = floatArrayOf(
        -0.7571f, -0.7089f, -0.9113f,  0.1075f,
        -0.1745f,  0.9653f, -0.1517f,  1.5508f,
         0.4134f, -0.0715f,  0.5517f, -0.3632f,
        -0.1922f, -0.9497f,  0.2503f, -0.2921f
    )

    val LATENTS_STD = floatArrayOf(
         2.8184f,  1.4541f,  2.3275f,  2.6558f,
         1.2196f,  1.7708f,  2.6052f,  2.0743f,
         3.2687f,  2.1526f,  2.8652f,  1.5579f,
         1.6382f,  1.1253f,  2.8251f,  1.9160f
    )

    /**
     * Un-normalizes diffusion latents from N(0,1) back to raw Wan2.1 VAE space:
     *   z_raw = z * std + mean
     * Input is CHW `[16, latH, latW]`; output can be CHW or NHWC (`[latH, latW, 16]`)
     * depending on how the `.tflite` VAE decoder was exported.
     */
    fun prepareVaeInput(latentChw: FloatArray, latH: Int, latW: Int, outputNchw: Boolean): FloatArray {
        val c = AnimaConfig.LATENT_CHANNELS
        val hw = latH * latW
        require(latentChw.size == c * hw) { "Expected ${c * hw} latent values, got ${latentChw.size}" }

        if (outputNchw) {
            val out = FloatArray(c * hw)
            for (ch in 0 until c) {
                val mean = LATENTS_MEAN[ch]
                val std = LATENTS_STD[ch]
                val off = ch * hw
                for (i in 0 until hw) {
                    out[off + i] = latentChw[off + i] * std + mean
                }
            }
            return out
        } else {
            // Convert CHW -> NHWC [1, latH, latW, 16] (standard TFLite / LiteRT layout)
            val out = FloatArray(hw * c)
            for (y in 0 until latH) {
                for (x in 0 until latW) {
                    val spatial = y * latW + x
                    val dstBase = spatial * c
                    for (ch in 0 until c) {
                        out[dstBase + ch] = latentChw[ch * hw + spatial] * LATENTS_STD[ch] + LATENTS_MEAN[ch]
                    }
                }
            }
            return out
        }
    }

    /**
     * Converts VAE decoder output (`[-1, 1]` floats) to an Android ARGB_8888 [Bitmap].
     */
    fun floatsToBitmap(rgbFloats: FloatArray, width: Int, height: Int, inputNchw: Boolean): Bitmap {
        val pixels = IntArray(width * height)
        val hw = width * height
        if (inputNchw) {
            for (i in 0 until hw) {
                val r = toByteChannel(rgbFloats[i])
                val g = toByteChannel(rgbFloats[hw + i])
                val b = toByteChannel(rgbFloats[2 * hw + i])
                pixels[i] = Color.rgb(r, g, b)
            }
        } else {
            for (i in 0 until hw) {
                val base = i * 3
                val r = toByteChannel(rgbFloats[base])
                val g = toByteChannel(rgbFloats[base + 1])
                val b = toByteChannel(rgbFloats[base + 2])
                pixels[i] = Color.rgb(r, g, b)
            }
        }
        return Bitmap.createBitmap(pixels, width, height, Bitmap.Config.ARGB_8888)
    }

    private fun toByteChannel(v: Float): Int {
        if (v.isNaN() || v.isInfinite()) return 0
        val norm = ((v + 1.0f) * 0.5f).coerceIn(0.0f, 1.0f)
        return (norm * 255.0f + 0.5f).toInt().coerceIn(0, 255)
    }

    fun saveBitmapToGallery(context: Context, bitmap: Bitmap, filenamePrefix: String = "Anima_MTK"): Uri? {
        val name = "${filenamePrefix}_${System.currentTimeMillis()}.png"
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, name)
            put(MediaStore.Images.Media.MIME_TYPE, "image/png")
            put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/DimensityAnima")
        }
        val resolver = context.contentResolver
        val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values) ?: return null
        resolver.openOutputStream(uri)?.use { out: OutputStream ->
            bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)
        }
        return uri
    }
}
