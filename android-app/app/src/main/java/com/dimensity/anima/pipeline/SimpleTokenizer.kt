package com.dimensity.anima.pipeline

import org.json.JSONObject
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Pure-Kotlin tokenizer supporting:
 *  1. Qwen3 / Qwen2.5 BPE (`qwen3_vocab.json` + `qwen3_merges.txt`, pad_token=151643)
 *  2. T5XXL SentencePiece/Unigram (`t5xxl_tokenizer.json`, eos=1, pad=0)
 *
 * Also includes a zero-RAM-bloat external FP16 embedding table lookup via [RandomAccessFile]
 * (reads only <=128 token rows = 256KB from disk instead of mapping 311MB into Java/native RAM).
 */
class SimpleTokenizer private constructor(
    private val vocab: Map<String, Int>,
    private val merges: Map<Pair<String, String>, Int>,
    val eosTokenId: Int,
    val padTokenId: Int,
    val unkTokenId: Int,
    private val isSentencePieceStyle: Boolean,
    private val appendEos: Boolean
) {

    /** Returns Pair(paddedIds[maxLength], validTokenCount). */
    fun encodeWithLength(text: String, maxLength: Int): Pair<IntArray, Int> {
        val ids = IntArray(maxLength) { padTokenId }
        val tokens = if (text.isBlank()) {
            emptyList()
        } else if (isSentencePieceStyle) {
            encodeGreedyPiece(text)
        } else {
            encodeBpe(text)
        }

        val maxTok = if (appendEos) maxLength - 1 else maxLength
        val count = minOf(tokens.size, maxTok)
        for (i in 0 until count) {
            ids[i] = tokens[i]
        }
        val validLen = if (appendEos) {
            ids[count] = eosTokenId
            count + 1
        } else {
            maxOf(1, count)
        }
        return ids to validLen
    }

    private fun encodeBpe(text: String): List<Int> {
        val out = mutableListOf<Int>()
        val pieces = Regex("""\s*\S+|\s+""").findAll(text).map { it.value }.toList()
        for (piece in pieces) {
            val normalized = encodeBytesToGpt2Unicode(piece.toByteArray(Charsets.UTF_8))
            val direct = vocab[normalized]
            if (direct != null) {
                out.add(direct)
                continue
            }
            val symbols = normalized.map { it.toString() }.toMutableList()
            while (symbols.size >= 2 && merges.isNotEmpty()) {
                var bestIdx = -1
                var bestRank = Int.MAX_VALUE
                for (i in 0 until symbols.size - 1) {
                    val rank = merges[symbols[i] to symbols[i + 1]]
                    if (rank != null && rank < bestRank) {
                        bestRank = rank
                        bestIdx = i
                    }
                }
                if (bestIdx == -1) break
                symbols[bestIdx] = symbols[bestIdx] + symbols[bestIdx + 1]
                symbols.removeAt(bestIdx + 1)
            }
            for (sym in symbols) {
                out.add(vocab[sym] ?: unkTokenId)
            }
        }
        return out
    }

    private fun encodeGreedyPiece(text: String): List<Int> {
        val normalized = "▁" + text.trim().replace(Regex("""\s+"""), "▁")
        val out = mutableListOf<Int>()
        var i = 0
        while (i < normalized.length) {
            var matchedId: Int? = null
            var matchedLen = 1
            val maxTry = minOf(24, normalized.length - i)
            for (len in maxTry downTo 1) {
                val sub = normalized.substring(i, i + len)
                val id = vocab[sub]
                if (id != null) {
                    matchedId = id
                    matchedLen = len
                    break
                }
            }
            out.add(matchedId ?: unkTokenId)
            i += matchedLen
        }
        return out
    }

    companion object {
        // Exact GPT-2 / Qwen byte-to-unicode mapping table
        private val byteToUnicode: CharArray by lazy {
            val bs = mutableListOf<Int>()
            for (b in 33..126) bs.add(b)
            for (b in 161..172) bs.add(b)
            for (b in 174..255) bs.add(b)
            val cs = bs.toMutableList()
            var n = 0
            for (b in 0..255) {
                if (b !in bs) {
                    bs.add(b)
                    cs.add(256 + n)
                    n++
                }
            }
            val map = CharArray(256)
            for (i in bs.indices) {
                map[bs[i]] = cs[i].toChar()
            }
            map
        }

        private fun encodeBytesToGpt2Unicode(bytes: ByteArray): String {
            val tbl = byteToUnicode
            val sb = StringBuilder(bytes.size)
            for (b in bytes) {
                sb.append(tbl[b.toInt() and 0xFF])
            }
            return sb.toString()
        }

        /** Loads Qwen3/Qwen2.5 BPE tokenizer from ComfyUI `vocab.json` + `merges.txt`. */
        fun loadQwen3(vocabFile: File?, mergesFile: File?): SimpleTokenizer {
            if (vocabFile == null || !vocabFile.exists()) return fallback(false)
            return runCatching {
                val vocabObj = JSONObject(vocabFile.readText())
                val vocabMap = HashMap<String, Int>(160000)
                val keys = vocabObj.keys()
                while (keys.hasNext()) {
                    val k = keys.next()
                    vocabMap[k] = vocabObj.getInt(k)
                }
                val mergeMap = HashMap<Pair<String, String>, Int>(160000)
                if (mergesFile != null && mergesFile.exists()) {
                    var rank = 0
                    mergesFile.forEachLine { line ->
                        if (line.isNotEmpty() && !line.startsWith("#")) {
                            val sp = line.indexOf(' ')
                            if (sp > 0) {
                                mergeMap[line.substring(0, sp) to line.substring(sp + 1)] = rank++
                            }
                        }
                    }
                }
                // ComfyUI Anima Qwen3Tokenizer: has_start_token=False, has_end_token=False, pad=151643
                SimpleTokenizer(
                    vocab = vocabMap,
                    merges = mergeMap,
                    eosTokenId = 151643,
                    padTokenId = 151643,
                    unkTokenId = 151643,
                    isSentencePieceStyle = false,
                    appendEos = false
                )
            }.getOrElse { fallback(false) }
        }

        /** Loads T5XXL Unigram tokenizer from ComfyUI `t5_tokenizer/tokenizer.json`. */
        fun loadT5Xxl(tokenizerJsonFile: File?): SimpleTokenizer {
            if (tokenizerJsonFile == null || !tokenizerJsonFile.exists()) return fallback(true)
            return runCatching {
                val root = JSONObject(tokenizerJsonFile.readText())
                val model = root.optJSONObject("model") ?: return fallback(true)
                val vocabMap = HashMap<String, Int>(36000)
                val vocabArr = model.optJSONArray("vocab")
                if (vocabArr != null) {
                    for (i in 0 until vocabArr.length()) {
                        val pair = vocabArr.optJSONArray(i) ?: continue
                        vocabMap[pair.optString(0)] = i
                    }
                }
                SimpleTokenizer(
                    vocab = vocabMap,
                    merges = emptyMap(),
                    eosTokenId = 1,
                    padTokenId = 0,
                    unkTokenId = 2,
                    isSentencePieceStyle = true,
                    appendEos = true
                )
            }.getOrElse { fallback(true) }
        }

        /**
         * Reads token embeddings from a raw little-endian FP16 `[vocabSize, dim]` binary file
         * using random seek, keeping RAM footprint near zero.
         */
        fun lookupFp16Embeddings(embedFile: File, tokenIds: IntArray, dim: Int): FloatArray {
            val out = FloatArray(tokenIds.size * dim)
            val rowBytes = ByteArray(dim * 2)
            val bb = ByteBuffer.wrap(rowBytes).order(ByteOrder.LITTLE_ENDIAN)
            val maxRow = (embedFile.length() / (dim * 2L)).toInt()

            RandomAccessFile(embedFile, "r").use { raf ->
                for (pos in tokenIds.indices) {
                    val tid = tokenIds[pos].coerceIn(0, maxRow - 1)
                    raf.seek(tid.toLong() * dim * 2L)
                    raf.readFully(rowBytes)
                    val dstBase = pos * dim
                    for (d in 0 until dim) {
                        out[dstBase + d] = halfToFloat(bb.getShort(d * 2).toInt() and 0xFFFF)
                    }
                }
            }
            return out
        }

        /** IEEE-754 binary16 -> float32 conversion. */
        fun halfToFloat(h: Int): Float {
            val sign = (h ushr 15) and 0x1
            val exp = (h ushr 10) and 0x1F
            val mant = h and 0x3FF
            val bits = when (exp) {
                0 -> {
                    if (mant == 0) {
                        sign shl 31
                    } else {
                        var m = mant
                        var e = 127 - 14
                        while ((m and 0x400) == 0) {
                            m = m shl 1
                            e--
                        }
                        m = m and 0x3FF
                        (sign shl 31) or (e shl 23) or (m shl 13)
                    }
                }
                31 -> (sign shl 31) or (0xFF shl 23) or (mant shl 13)
                else -> (sign shl 31) or ((exp + 112) shl 23) or (mant shl 13)
            }
            return java.lang.Float.intBitsToFloat(bits)
        }

        private fun fallback(sentencePiece: Boolean): SimpleTokenizer {
            val vocab = (32..126).associate { it.toChar().toString() to (it - 28) }
            return SimpleTokenizer(vocab, emptyMap(), 1, 0, 2, sentencePiece, sentencePiece)
        }
    }
}
