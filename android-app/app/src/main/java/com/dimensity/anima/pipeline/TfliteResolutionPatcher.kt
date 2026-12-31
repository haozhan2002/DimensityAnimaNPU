package com.dimensity.anima.pipeline

import android.content.Context
import android.system.Os
import android.util.Log
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder

data class PatchedModelPaths(
    val ditHeadPath: String,
    val ditSegmentPaths: List<String>,
    val ditTailPath: String,
    val vaePath: String,
    val seqLen: Int,
    val width: Int,
    val height: Int,
    val patchedDit: Boolean,
    val patchedVae: Boolean
)

/**
 * Zero-download, zero-extra-storage in-place TFLite FlatBuffer shape patcher for Anima-Turbo.
 *
 * Because all 4.66 GB of FP16/INT8 weights in our Anima DiT & Wan 2.1 VAE `.tflite` graphs
 * are bit-for-bit identical across resolutions, switching between 512x512, 512x768, 768x512,
 * 768x1024, 1024x768, etc. only requires updating the FlatBuffer tensor shapes, small INT32
 * reshape/resize constant buffers, and ReshapeOptions.new_shape in-place (< 20 ms total!).
 *
 * To prevent MediaTek LiteRT NPU cache eviction when switching back and forth between
 * resolutions, each DiT segment is exposed via a 0-byte POSIX symlink whose filename embeds
 * the token count (`_s1024`, `_s1536`, `_s3072`), giving each token-count its own persistent
 * NPU compilation cache (and letting portrait/landscape pairs like 512x768 & 768x512 share
 * the exact same compiled DiT NPU binary with zero recompile!).
 */
object TfliteResolutionPatcher {

    private const val TAG = "DimensityAnima.Patch"
    private const val TENSOR_TYPE_INT32 = 2
    private const val BUILTIN_OPTIONS_RESHAPE = 17

    /**
     * Snaps an arbitrary dimension to a valid multiple of 16 within [512, 1216].
     */
    fun alignDimension(v: Int): Int {
        val clamped = v.coerceIn(512, 1216)
        return ((clamped + 8) / 16) * 16
    }

    /**
     * Prepares the DiT and VAE `.tflite` files in-place for [width] x [height] and returns
     * per-resolution symlink paths for isolated MediaTek NPU compilation caching.
     */
    @Synchronized
    fun prepareForResolution(
        context: Context,
        pkg: AnimaModelPackage,
        width: Int,
        height: Int,
        slotId: String = pkg.rootDir.name
    ): PatchedModelPaths {
        require(width % 16 == 0 && height % 16 == 0) {
            "宽高必须是 16 的倍数，当前为 ${width}x${height}"
        }
        val seqLen = (width / 16) * (height / 16)
        require(seqLen >= 1024) {
            "分辨率过小 (tokens=$seqLen < 1024)，最小支持 512x512"
        }

        val t0 = System.currentTimeMillis()
        var patchedDit = false
        val headFile = pkg.ditHeadAdalnFile!!
        val tailFile = pkg.ditTailFile!!
        val vaeFile = pkg.wanVaeDecoderFile!!

        if (patchDitFile(headFile, seqLen)) patchedDit = true
        for (segFile in pkg.ditSegmentFiles) {
            if (patchDitFile(segFile, seqLen)) patchedDit = true
        }
        if (patchDitFile(tailFile, seqLen)) patchedDit = true

        val patchedVae = patchVaeFile(vaeFile, width, height)

        // Create 0-byte per-slot, per-token-count symlinks so LiteRT MediaTek NPU cache keys
        // are uniquely isolated per (slotId, seqLen)
        val cleanSlot = slotId.lowercase().replace(Regex("[^a-z0-9_\\-]+"), "_").ifBlank { "default" }
        val linkDir = File(context.filesDir, "npu_res_links/$cleanSlot").apply { mkdirs() }
        val segPaths = pkg.ditSegmentFiles.mapIndexed { idx, segFile ->
            ensureSymlinkOrFallback(
                target = segFile,
                linkFile = File(linkDir, "m_${cleanSlot}__anima_dit_seg_${idx}_s${seqLen}.tflite")
            )
        }

        val dt = System.currentTimeMillis() - t0
        logI(
            "Prepared bundle for ${width}x${height} (S=$seqLen) in ${dt}ms | " +
                "patchedDit=$patchedDit patchedVae=$patchedVae"
        )
        return PatchedModelPaths(
            ditHeadPath = headFile.absolutePath,
            ditSegmentPaths = segPaths,
            ditTailPath = tailFile.absolutePath,
            vaePath = vaeFile.absolutePath,
            seqLen = seqLen,
            width = width,
            height = height,
            patchedDit = patchedDit,
            patchedVae = patchedVae
        )
    }

    /**
     * Restores the bundle back to its original 512x512 FlatBuffer headers bit-for-bit
     * so SHA-256 verification against the ModelScope manifest matches 100%.
     */
    @Synchronized
    fun restoreDefault512(pkg: AnimaModelPackage) {
        pkg.ditHeadAdalnFile?.let { patchDitFile(it, 1024) }
        pkg.ditSegmentFiles.forEach { patchDitFile(it, 1024) }
        pkg.ditTailFile?.let { patchDitFile(it, 1024) }
        pkg.wanVaeDecoderFile?.let { patchVaeFile(it, 512, 512) }
    }

    private fun ensureSymlinkOrFallback(target: File, linkFile: File): String {
        return try {
            val targetPath = target.absolutePath
            val existing = runCatching { Os.readlink(linkFile.absolutePath) }.getOrNull()
            if (existing != targetPath) {
                linkFile.delete()
                Os.symlink(targetPath, linkFile.absolutePath)
            }
            if (linkFile.exists()) linkFile.absolutePath else targetPath
        } catch (t: Throwable) {
            logW("Symlink unavailable (${t.message}), using direct path ${target.name}")
            target.absolutePath
        }
    }

    private fun logD(msg: String) { runCatching { Log.d(TAG, msg) } }
    private fun logI(msg: String) { runCatching { Log.i(TAG, msg) } }
    private fun logW(msg: String) { runCatching { Log.w(TAG, msg) } }

    /**
     * Patches a DiT `.tflite` file (`head_adaln`, `seg_0..6`, or `tail`) in-place from its
     * current sequence length to [newSeqLen]. Returns true if any bytes were modified.
     */
    fun patchDitFile(file: File, newSeqLen: Int): Boolean {
        RandomAccessFile(file, "rw").use { raf ->
            val fb = FbReader(raf)
            val root = fb.u32(0)
            val buffers = readBufferMeta(fb, root)
            val sg = firstSubgraph(fb, root)

            val (tCount, tArr) = fb.vecMeta(fb.tableField(sg, 0))
            val (inCount, inArr) = fb.vecMeta(fb.tableField(sg, 1))
            require(inCount > 0) { "Invalid TFLite subgraph inputs in ${file.name}" }

            // Detect current sequence length from input 0 (`patch_tokens` or `x_tokens`: [1, S, C])
            val input0Idx = fb.i32(inArr)
            val input0Table = fb.indirectTable(tArr + input0Idx.toLong() * 4L)
            val input0Shape = fb.readInt32Vec(fb.tableField(input0Table, 0))
            require(input0Shape.size == 3 && input0Shape[0] == 1) {
                "Unexpected DiT input0 shape ${input0Shape.contentToString()} in ${file.name}"
            }
            val oldSeqLen = input0Shape[1]
            if (oldSeqLen == newSeqLen) return false

            var writes = 0

            // 1. Patch activation tensor shapes (strict axis-aware rules; never touches weights or context_embeds)
            for (i in 0 until tCount) {
                val tt = fb.indirectTable(tArr + i.toLong() * 4L)
                val bIdxField = fb.tableField(tt, 2)
                val bIdx = if (bIdxField != 0L) fb.u32(bIdxField).toInt() else 0
                val bufMeta = buffers[bIdx]

                val typeField = fb.tableField(tt, 1)
                val tType = if (typeField != 0L) fb.u8(typeField) else 0

                if (bufMeta.size == 0) {
                    val nameField = fb.tableField(tt, 3)
                    val name = if (nameField != 0L) fb.readString(nameField) else ""
                    if (name == "context_embeds") continue

                    val shapeField = fb.tableField(tt, 0)
                    if (shapeField == 0L) continue
                    val (sn, sa) = fb.vecMeta(shapeField)
                    if (sn < 3) continue // Skip rank-2 DEQUANTIZE weight outputs like [2048, 1024]

                    val d0 = fb.i32(sa)
                    if (d0 != 1) continue

                    if (sn == 3) {
                        val d1 = fb.i32(sa + 4L)
                        if (d1 == oldSeqLen) {
                            fb.writeI32(sa + 4L, newSeqLen)
                            writes++
                        }
                    } else if (sn == 4) {
                        val d1 = fb.i32(sa + 4L)
                        val d2 = fb.i32(sa + 8L)
                        val d3 = fb.i32(sa + 12L)
                        if (d2 == 16 && (d3 == 128 || d3 == 1)) {
                            // [1, S, 16, 128] or [1, S, 16, 1]
                            if (d1 == oldSeqLen) {
                                fb.writeI32(sa + 4L, newSeqLen)
                                writes++
                            }
                        } else if (d1 == 16 || d1 == 1) {
                            // [1, 16, S, 128], [1, 16, S, 64], [1, 16, S, 512], [1, 16, S, S], [1, 1, S, 128]
                            if (d2 == oldSeqLen) {
                                fb.writeI32(sa + 8L, newSeqLen)
                                writes++
                                if (d1 == 16 && d3 == oldSeqLen) {
                                    fb.writeI32(sa + 12L, newSeqLen)
                                    writes++
                                }
                            }
                        }
                    }
                } else if (tType == TENSOR_TYPE_INT32 && bufMeta.size in listOf(12, 16)) {
                    // 2. Patch small INT32 RESHAPE shape constant buffers: [1, S, 16, 128] or [1, S, 2048]
                    if (patchDitReshapeVec(fb, bufMeta.dataOffset, bufMeta.size / 4, oldSeqLen, newSeqLen)) {
                        writes++
                    }
                }
            }

            // 3. Patch ReshapeOptions.new_shape inside Operator.builtin_options
            val opField = fb.tableField(sg, 3)
            if (opField != 0L) {
                val (opCount, opArr) = fb.vecMeta(opField)
                for (i in 0 until opCount) {
                    val opT = fb.indirectTable(opArr + i.toLong() * 4L)
                    val optTypeField = fb.tableField(opT, 3)
                    val optType = if (optTypeField != 0L) fb.u8(optTypeField) else 0
                    if (optType != BUILTIN_OPTIONS_RESHAPE) continue
                    val optField = fb.tableField(opT, 4)
                    if (optField == 0L) continue
                    val optTable = fb.indirectTable(optField)
                    val nsField = fb.tableField(optTable, 0)
                    if (nsField == 0L) continue
                    val (nsLen, nsArr) = fb.vecMeta(nsField)
                    if (patchDitReshapeVec(fb, nsArr, nsLen, oldSeqLen, newSeqLen)) {
                        writes++
                    }
                }
            }

            logD("Patched DiT ${file.name}: S $oldSeqLen -> $newSeqLen ($writes int32 slots)")
            return true
        }
    }

    private fun patchDitReshapeVec(
        fb: FbReader,
        arrOffset: Long,
        count: Int,
        oldSeqLen: Int,
        newSeqLen: Int
    ): Boolean {
        if (count == 4) {
            val v0 = fb.i32(arrOffset)
            val v1 = fb.i32(arrOffset + 4L)
            val v2 = fb.i32(arrOffset + 8L)
            val v3 = fb.i32(arrOffset + 12L)
            if (v0 == 1 && v1 == oldSeqLen && v2 == 16 && v3 == 128) {
                fb.writeI32(arrOffset + 4L, newSeqLen)
                return true
            }
        } else if (count == 3) {
            val v0 = fb.i32(arrOffset)
            val v1 = fb.i32(arrOffset + 4L)
            val v2 = fb.i32(arrOffset + 8L)
            if (v0 == 1 && v1 == oldSeqLen && v2 == 2048) {
                fb.writeI32(arrOffset + 4L, newSeqLen)
                return true
            }
        }
        return false
    }

    /**
     * Patches `wan21_vae_decoder.tflite` in-place from its current `(oldLatH, oldLatW)` to
     * `(newHeight/8, newWidth/8)`. Returns true if any bytes were modified.
     */
    fun patchVaeFile(file: File, newWidth: Int, newHeight: Int): Boolean {
        val newLatH = newHeight / 8
        val newLatW = newWidth / 8
        val newS = newLatH * newLatW

        RandomAccessFile(file, "rw").use { raf ->
            val fb = FbReader(raf)
            val root = fb.u32(0)
            val buffers = readBufferMeta(fb, root)
            val sg = firstSubgraph(fb, root)

            val (tCount, tArr) = fb.vecMeta(fb.tableField(sg, 0))
            val (_, inArr) = fb.vecMeta(fb.tableField(sg, 1))
            val input0Idx = fb.i32(inArr)
            val input0Table = fb.indirectTable(tArr + input0Idx.toLong() * 4L)
            val input0Shape = fb.readInt32Vec(fb.tableField(input0Table, 0))
            require(input0Shape.size == 4 && input0Shape[0] == 1 && input0Shape[3] == 16) {
                "Unexpected VAE input shape ${input0Shape.contentToString()}"
            }
            val oldLatH = input0Shape[1]
            val oldLatW = input0Shape[2]
            if (oldLatH == newLatH && oldLatW == newLatW) return false
            val oldS = oldLatH * oldLatW

            var writes = 0
            val scales = intArrayOf(1, 2, 4, 8)

            // 1. Patch activation tensor shapes & small INT32 constants
            for (i in 0 until tCount) {
                val tt = fb.indirectTable(tArr + i.toLong() * 4L)
                val bIdxField = fb.tableField(tt, 2)
                val bIdx = if (bIdxField != 0L) fb.u32(bIdxField).toInt() else 0
                val bufMeta = buffers[bIdx]
                val typeField = fb.tableField(tt, 1)
                val tType = if (typeField != 0L) fb.u8(typeField) else 0

                if (bufMeta.size == 0) {
                    val shapeField = fb.tableField(tt, 0)
                    if (shapeField == 0L) continue
                    val (sn, sa) = fb.vecMeta(shapeField)
                    if (sn == 4) {
                        val d0 = fb.i32(sa)
                        if (d0 != 1) continue // Skip Conv2D dequantized weights [O, kH, kW, I]
                        val d1 = fb.i32(sa + 4L)
                        val d2 = fb.i32(sa + 8L)
                        for (k in scales) {
                            if (d1 == k * oldLatH && d2 == k * oldLatW) {
                                fb.writeI32(sa + 4L, k * newLatH)
                                fb.writeI32(sa + 8L, k * newLatW)
                                writes += 2
                                break
                            }
                        }
                    } else if (sn == 3) {
                        val d0 = fb.i32(sa)
                        val d1 = fb.i32(sa + 4L)
                        val d2 = fb.i32(sa + 8L)
                        if (d0 == 1 && d1 == oldS) {
                            fb.writeI32(sa + 4L, newS)
                            writes++
                            if (d2 == oldS) {
                                fb.writeI32(sa + 8L, newS)
                                writes++
                            }
                        }
                    }
                } else if (tType == TENSOR_TYPE_INT32 && bufMeta.size in listOf(8, 12, 16)) {
                    writes += patchVaeInt32Vec(
                        fb, bufMeta.dataOffset, bufMeta.size / 4,
                        oldLatH, oldLatW, oldS, newLatH, newLatW, newS
                    )
                }
            }

            // 2. Patch ReshapeOptions.new_shape inside Operator.builtin_options
            val opField = fb.tableField(sg, 3)
            if (opField != 0L) {
                val (opCount, opArr) = fb.vecMeta(opField)
                for (i in 0 until opCount) {
                    val opT = fb.indirectTable(opArr + i.toLong() * 4L)
                    val optTypeField = fb.tableField(opT, 3)
                    val optType = if (optTypeField != 0L) fb.u8(optTypeField) else 0
                    if (optType != BUILTIN_OPTIONS_RESHAPE) continue
                    val optField = fb.tableField(opT, 4)
                    if (optField == 0L) continue
                    val optTable = fb.indirectTable(optField)
                    val nsField = fb.tableField(optTable, 0)
                    if (nsField == 0L) continue
                    val (nsLen, nsArr) = fb.vecMeta(nsField)
                    writes += patchVaeInt32Vec(
                        fb, nsArr, nsLen,
                        oldLatH, oldLatW, oldS, newLatH, newLatW, newS
                    )
                }
            }

            logD(
                "Patched VAE ${file.name}: ${oldLatW * 8}x${oldLatH * 8} -> ${newWidth}x${newHeight} ($writes int32 slots)"
            )
            return true
        }
    }

    private fun patchVaeInt32Vec(
        fb: FbReader,
        arrOffset: Long,
        count: Int,
        oldLatH: Int,
        oldLatW: Int,
        oldS: Int,
        newLatH: Int,
        newLatW: Int,
        newS: Int
    ): Int {
        if (count == 4) {
            val v0 = fb.i32(arrOffset)
            val v1 = fb.i32(arrOffset + 4L)
            val v2 = fb.i32(arrOffset + 8L)
            val v3 = fb.i32(arrOffset + 12L)
            if (v0 == 1 && v1 == oldLatH && v2 == oldLatW && v3 == 384) {
                fb.writeI32(arrOffset + 4L, newLatH)
                fb.writeI32(arrOffset + 8L, newLatW)
                return 2
            }
        } else if (count == 3) {
            val v0 = fb.i32(arrOffset)
            val v1 = fb.i32(arrOffset + 4L)
            val v2 = fb.i32(arrOffset + 8L)
            if (v0 == 1 && v1 == oldS && v2 == 1152) {
                fb.writeI32(arrOffset + 4L, newS)
                return 1
            }
        } else if (count == 2) {
            val v0 = fb.i32(arrOffset)
            val v1 = fb.i32(arrOffset + 4L)
            for (k in intArrayOf(2, 4, 8)) {
                if (v0 == k * oldLatH && v1 == k * oldLatW) {
                    fb.writeI32(arrOffset, k * newLatH)
                    fb.writeI32(arrOffset + 4L, k * newLatW)
                    return 2
                }
            }
        }
        return 0
    }

    private data class BufMeta(val size: Int, val dataOffset: Long)

    private fun readBufferMeta(fb: FbReader, root: Long): Array<BufMeta> {
        val (bufCount, bufArr) = fb.vecMeta(fb.tableField(root, 4))
        return Array(bufCount) { i ->
            val bt = fb.indirectTable(bufArr + i.toLong() * 4L)
            val dataField = fb.tableField(bt, 0)
            if (dataField != 0L) {
                val (sz, off) = fb.vecMeta(dataField)
                BufMeta(sz, off)
            } else {
                BufMeta(0, 0L)
            }
        }
    }

    private fun firstSubgraph(fb: FbReader, root: Long): Long {
        val (_, sgArr) = fb.vecMeta(fb.tableField(root, 2))
        return fb.indirectTable(sgArr)
    }

    private class FbReader(private val raf: RandomAccessFile) {
        private val tmp4 = ByteArray(4)
        private val bb4 = ByteBuffer.wrap(tmp4).order(ByteOrder.LITTLE_ENDIAN)

        fun u8(pos: Long): Int {
            raf.seek(pos)
            return raf.readUnsignedByte()
        }

        fun u16(pos: Long): Int {
            raf.seek(pos)
            raf.readFully(tmp4, 0, 2)
            return bb4.getShort(0).toInt() and 0xFFFF
        }

        fun i32(pos: Long): Int {
            raf.seek(pos)
            raf.readFully(tmp4, 0, 4)
            return bb4.getInt(0)
        }

        fun u32(pos: Long): Long = i32(pos).toLong() and 0xFFFFFFFFL

        fun writeI32(pos: Long, value: Int) {
            bb4.putInt(0, value)
            raf.seek(pos)
            raf.write(tmp4, 0, 4)
        }

        fun indirectTable(pos: Long): Long = pos + u32(pos)

        fun tableField(tablePos: Long, fieldIndex: Int): Long {
            val vtablePos = tablePos - i32(tablePos).toLong()
            val vtableLen = u16(vtablePos)
            val slot = 4 + fieldIndex * 2
            if (slot >= vtableLen) return 0L
            val rel = u16(vtablePos + slot.toLong())
            return if (rel == 0) 0L else tablePos + rel.toLong()
        }

        fun vecMeta(fieldPos: Long): Pair<Int, Long> {
            val vecPos = fieldPos + u32(fieldPos)
            val len = u32(vecPos).toInt()
            return len to (vecPos + 4L)
        }

        fun readInt32Vec(fieldPos: Long): IntArray {
            if (fieldPos == 0L) return IntArray(0)
            val (n, arr) = vecMeta(fieldPos)
            return IntArray(n) { i -> i32(arr + i.toLong() * 4L) }
        }

        fun readString(fieldPos: Long): String {
            val strPos = fieldPos + u32(fieldPos)
            val len = u32(strPos).toInt()
            val bytes = ByteArray(len)
            raf.seek(strPos + 4L)
            raf.readFully(bytes)
            return String(bytes, Charsets.UTF_8)
        }
    }
}
