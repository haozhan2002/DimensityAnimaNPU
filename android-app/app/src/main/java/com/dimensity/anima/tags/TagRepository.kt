package com.dimensity.anima.tags

import android.content.Context
import android.net.Uri
import android.util.Log
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import java.io.BufferedInputStream
import java.io.BufferedReader
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.InputStream
import java.io.InputStreamReader
import java.io.OutputStreamWriter
import java.util.zip.GZIPInputStream
import java.util.zip.GZIPOutputStream

/**
 * High-performance compact in-memory tag index supporting ~150k+ Danbooru/Anima tags.
 *
 * Uses parallel primitive/String arrays instead of 150k boxed objects to keep RAM footprint small
 * and deliver <10ms bilingual search (English prefix/word/alias + Simplified Chinese search).
 */
class TagIndex(
    private val tags: Array<String>,
    private val cats: ByteArray,
    private val counts: IntArray,
    private val zhs: Array<String>,
    private val aliases: Array<String>,
    val zhCount: Int,
    val sourceLabel: String,
    val isCustom: Boolean
) {
    val size: Int get() = tags.size

    fun status(): TagDictStatus = TagDictStatus(
        totalCount = size,
        zhCount = zhCount,
        sourceLabel = sourceLabel,
        isCustom = isCustom
    )

    /**
     * Searches tags matching [rawQuery].
     *
     * Supports:
     *  - Leading `@` to filter specifically to Artist tags (`cat == 1`, e.g. `@wl` -> `@wlop`)
     *  - Underscore/space equivalence (`long_h` == `long h`)
     *  - Multi-word partial prefix matching (`silv h` -> `silver hair`)
     *  - English alias / shorthand matching (`/lh` -> `long hair`, `blond` -> `blonde hair`)
     *  - Direct Simplified Chinese search (`银发` -> `silver hair`, `水手服` -> `serafuku`)
     *
     * Entries are already sorted by Danbooru post_count descending, so results within each
     * relevance tier are naturally ordered by real-world popularity.
     */
    fun search(rawQuery: String, limit: Int = 24): List<TagEntry> {
        val trimmed = rawQuery.trim()
        if (trimmed.isEmpty() || size == 0) return emptyList()

        val artistOnly = trimmed.startsWith("@")
        val body = (if (artistOnly) trimmed.substring(1) else trimmed).trim()
        if (body.isEmpty()) {
            // User just typed "@": show top popular artists immediately!
            if (!artistOnly) return emptyList()
            val topArtists = ArrayList<TagEntry>(limit)
            for (i in 0 until size) {
                if (cats[i].toInt() == TagEntry.CAT_ARTIST) {
                    topArtists.add(entryAt(i))
                    if (topArtists.size >= limit) break
                }
            }
            return topArtists
        }

        val hasCjk = containsCjk(body)
        return if (hasCjk) {
            searchChinese(body, artistOnly, limit)
        } else {
            searchLatin(body, artistOnly, limit)
        }
    }

    private fun searchChinese(query: String, artistOnly: Boolean, limit: Int): List<TagEntry> {
        val qLower = query.lowercase()
        val exact = ArrayList<Int>(8)
        val prefix = ArrayList<Int>(limit)
        val contains = ArrayList<Int>(limit)

        for (i in 0 until size) {
            if (artistOnly && cats[i].toInt() != TagEntry.CAT_ARTIST) continue
            val zh = zhs[i]
            if (zh.isEmpty()) continue
            val idx = zh.indexOf(qLower, ignoreCase = true)
            if (idx < 0) continue

            // Check if exact segment or start of a '|'-delimited Chinese translation
            val atSegStart = idx == 0 || zh[idx - 1] == '|' || zh[idx - 1] == '，' ||
                zh[idx - 1] == '（' || zh[idx - 1] == '(' || zh[idx - 1] == ' '
            val endIdx = idx + qLower.length
            val atSegEnd = endIdx == zh.length || zh[endIdx] == '|' || zh[endIdx] == '，' ||
                zh[endIdx] == '）' || zh[endIdx] == ')' || zh[endIdx] == ' '

            when {
                atSegStart && atSegEnd -> if (exact.size < limit) exact.add(i)
                atSegStart -> if (prefix.size < limit) prefix.add(i)
                else -> if (contains.size < limit) contains.add(i)
            }

            if (exact.size >= limit) break
        }

        return mergeBuckets(limit, exact, prefix, contains)
    }

    private fun searchLatin(query: String, artistOnly: Boolean, limit: Int): List<TagEntry> {
        val qRaw = query.lowercase()
        val qSpace = qRaw.replace('_', ' ').replace(Regex("\\s+"), " ").trim()
        val words = if (qSpace.contains(' ')) qSpace.split(' ') else emptyList()

        val exact = ArrayList<Int>(4)
        val prefix = ArrayList<Int>(limit)
        val wordMatch = ArrayList<Int>(limit)
        val containsOrAlias = ArrayList<Int>(limit)

        for (i in 0 until size) {
            if (artistOnly && cats[i].toInt() != TagEntry.CAT_ARTIST) continue
            val tag = tags[i]

            if (tag == qSpace || tag == qRaw) {
                exact.add(i)
                continue
            }

            if (tag.startsWith(qSpace) || (qRaw != qSpace && tag.startsWith(qRaw))) {
                if (prefix.size < limit) prefix.add(i)
                continue
            }

            // Multi-word partial prefix: e.g. "silv h" -> "silver hair"
            if (words.isNotEmpty()) {
                if (matchesMultiWordPrefix(tag, words)) {
                    if (wordMatch.size < limit) wordMatch.add(i)
                    continue
                }
            } else {
                // Single token word-boundary match: e.g. "hair" -> "long hair"
                val spacePos = tag.indexOf(" $qSpace")
                if (spacePos >= 0) {
                    if (wordMatch.size < limit) wordMatch.add(i)
                    continue
                }
            }

            if (containsOrAlias.size < limit) {
                if (tag.contains(qSpace)) {
                    containsOrAlias.add(i)
                } else {
                    val al = aliases[i]
                    if (al.isNotEmpty() && (al.contains(qRaw) || (qSpace != qRaw && al.contains(qSpace)))) {
                        containsOrAlias.add(i)
                    }
                }
            }
        }

        return mergeBuckets(limit, exact, prefix, wordMatch, containsOrAlias)
    }

    private fun matchesMultiWordPrefix(tag: String, words: List<String>): Boolean {
        var searchFrom = 0
        for (w in words) {
            val found = tag.indexOf(w, startIndex = searchFrom)
            if (found < 0) return false
            // Require match at start of string or start of a word
            if (found > 0 && tag[found - 1] != ' ' && tag[found - 1] != '_' && tag[found - 1] != '(') {
                // Try finding next word-boundary occurrence
                val boundary = tag.indexOf(" $w", startIndex = searchFrom)
                if (boundary < 0) return false
                searchFrom = boundary + 1 + w.length
            } else {
                searchFrom = found + w.length
            }
        }
        return true
    }

    private fun mergeBuckets(limit: Int, vararg buckets: List<Int>): List<TagEntry> {
        val out = ArrayList<TagEntry>(limit)
        for (b in buckets) {
            for (idx in b) {
                out.add(entryAt(idx))
                if (out.size >= limit) return out
            }
        }
        return out
    }

    private fun entryAt(i: Int) = TagEntry(
        tag = tags[i],
        category = cats[i].toInt(),
        postCount = counts[i],
        zh = zhs[i],
        aliases = aliases[i]
    )

    companion object {
        private val WORD_UNDERSCORE_RE = Regex("(?<=[a-z0-9)\\]])_(?=[a-z0-9(\\[])")
        private val SCORE_TAG_RE = Regex("^score_\\d")
        private val KAOMOJI_RE = Regex("[^a-z0-9]*[a-z]?_[a-z]?[^a-z0-9]*")

        fun containsCjk(s: String): Boolean {
            for (ch in s) {
                val code = ch.code
                if (code in 0x4E00..0x9FFF || code in 0x3400..0x4DBF || code in 0x3040..0x30FF) {
                    return true
                }
            }
            return false
        }

        /** Normalizes Danbooru underscore tags to Anima space format, preserving `score_N` and kaomoji. */
        fun normalizeAnimaTag(raw: String): String {
            val tag = raw.trim().lowercase()
            if (tag.isEmpty()) return ""
            if (SCORE_TAG_RE.containsMatchIn(tag)) return tag
            if (tag.length <= 5 && KAOMOJI_RE.matches(tag)) return tag
            return if (tag.any { it.isLetterOrDigit() } && tag.length > 3) {
                WORD_UNDERSCORE_RE.replace(tag, " ").replace('_', ' ')
            } else {
                tag
            }
        }

        /** Fast parser for our built-in/cached 5-column TSV format: `tag\tcat\tcount\tzh\taliases`. */
        fun parseTsv(
            stream: InputStream,
            sourceLabel: String,
            isCustom: Boolean,
            expectedCapacity: Int = 152_000
        ): TagIndex {
            val tagList = ArrayList<String>(expectedCapacity)
            val catList = ArrayList<Byte>(expectedCapacity)
            val countList = ArrayList<Int>(expectedCapacity)
            val zhList = ArrayList<String>(expectedCapacity)
            val aliasList = ArrayList<String>(expectedCapacity)
            var zhCount = 0

            BufferedReader(InputStreamReader(stream, Charsets.UTF_8), 65536).use { reader ->
                while (true) {
                    val line = reader.readLine() ?: break
                    if (line.isEmpty()) continue
                    val t1 = line.indexOf('\t')
                    if (t1 <= 0) continue
                    val tag = line.substring(0, t1)
                    val t2 = line.indexOf('\t', t1 + 1)
                    if (t2 < 0) continue
                    val cat = line.substring(t1 + 1, t2).toIntOrNull()?.toByte() ?: 0
                    val t3 = line.indexOf('\t', t2 + 1)
                    if (t3 < 0) continue
                    val count = line.substring(t2 + 1, t3).toIntOrNull() ?: 0
                    val t4 = line.indexOf('\t', t3 + 1)
                    val zh: String
                    val al: String
                    if (t4 < 0) {
                        zh = line.substring(t3 + 1)
                        al = ""
                    } else {
                        zh = line.substring(t3 + 1, t4)
                        al = line.substring(t4 + 1)
                    }
                    tagList.add(tag)
                    catList.add(cat)
                    countList.add(count)
                    val cleanZh = if (zh.isEmpty()) "" else zh
                    if (cleanZh.isNotEmpty()) zhCount++
                    zhList.add(cleanZh)
                    aliasList.add(if (al.isEmpty()) "" else al.lowercase())
                }
            }

            val n = tagList.size
            val catsArr = ByteArray(n) { catList[it] }
            val countsArr = IntArray(n) { countList[it] }
            return TagIndex(
                tags = tagList.toTypedArray(),
                cats = catsArr,
                counts = countsArr,
                zhs = zhList.toTypedArray(),
                aliases = aliasList.toTypedArray(),
                zhCount = zhCount,
                sourceLabel = sourceLabel,
                isCustom = isCustom
            )
        }

        /**
         * Parses user-supplied Danbooru/SD-WebUI/ComfyUI CSV or TSV into normalized TagEntry records.
         *
         * Automatically supports:
         *  - 2-col `tag,zh` (translation tables)
         *  - 4-col `tag,cat,count,aliases` (A1111 `danbooru.csv` / `e621.csv`)
         *  - 5+-col `tag,cat,count,aliases,zh,...` (`BooruTagCart` / extended CSV)
         *  - 5-col TSV `tag\tcat\tcount\tzh\taliases`
         */
        fun parseFlexibleCsvOrTsv(stream: InputStream): List<TagEntry> {
            val out = ArrayList<TagEntry>(16_384)
            BufferedReader(InputStreamReader(stream, Charsets.UTF_8), 65536).use { reader ->
                var firstLine = true
                while (true) {
                    var line = reader.readLine() ?: break
                    if (firstLine) {
                        firstLine = false
                        if (line.startsWith("\uFEFF")) line = line.substring(1)
                    }
                    if (line.isBlank() || line.trimStart().startsWith("#")) continue

                    val cols = if (line.contains('\t')) {
                        line.split('\t')
                    } else {
                        parseCsvLine(line)
                    }
                    if (cols.isEmpty()) continue
                    val rawTag = cols[0].trim()
                    if (rawTag.isEmpty() || rawTag.equals("tag", ignoreCase = true) || rawTag.equals("name", ignoreCase = true)) {
                        continue
                    }
                    val normTag = normalizeAnimaTag(rawTag)
                    if (normTag.isEmpty()) continue

                    if (cols.size == 1) {
                        out.add(TagEntry(normTag, 0, 1000, "", ""))
                    } else if (cols.size == 2) {
                        val c1 = cols[1].trim()
                        val asInt = c1.toIntOrNull()
                        if (asInt != null) {
                            out.add(TagEntry(normTag, 0, asInt, "", ""))
                        } else {
                            out.add(TagEntry(normTag, 0, 1000, sanitizeField(c1), ""))
                        }
                    } else {
                        val col1Int = cols[1].trim().toIntOrNull()
                        val col2Int = cols[2].trim().toIntOrNull()
                        if (col1Int != null && col2Int != null) {
                            // Standard Danbooru CSV (4+ cols) or our 5-col TSV
                            if (line.contains('\t') && cols.size >= 5) {
                                val zh = sanitizeField(cols[3])
                                val al = sanitizeField(cols[4]).lowercase()
                                out.add(TagEntry(normTag, col1Int, col2Int, zh, al))
                            } else {
                                val al = if (cols.size >= 4) sanitizeField(cols[3]).lowercase() else ""
                                val zh = if (cols.size >= 5) sanitizeField(cols[4]) else ""
                                out.add(TagEntry(normTag, col1Int, col2Int, zh, al))
                            }
                        } else {
                            // Fallback: col0=tag, col1=zh
                            val zh = sanitizeField(cols[1])
                            out.add(TagEntry(normTag, 0, 1000, zh, ""))
                        }
                    }
                }
            }
            return out
        }

        private fun sanitizeField(s: String): String {
            val cleaned = s.replace('\t', ' ').replace('\r', ' ').replace('\n', ' ').trim()
            return if (cleaned == "\"\"") "" else cleaned
        }

        /** RFC-4180 minimal CSV line splitter handling quoted commas and escaped double quotes. */
        fun parseCsvLine(line: String): List<String> {
            val fields = ArrayList<String>(6)
            val sb = StringBuilder(32)
            var inQuotes = false
            var i = 0
            while (i < line.length) {
                val ch = line[i]
                if (inQuotes) {
                    if (ch == '"') {
                        if (i + 1 < line.length && line[i + 1] == '"') {
                            sb.append('"')
                            i++
                        } else {
                            inQuotes = false
                        }
                    } else {
                        sb.append(ch)
                    }
                } else {
                    when (ch) {
                        '"' -> inQuotes = true
                        ',' -> {
                            fields.add(sb.toString())
                            sb.setLength(0)
                        }
                        else -> sb.append(ch)
                    }
                }
                i++
            }
            fields.add(sb.toString())
            return fields
        }

        fun empty(): TagIndex = TagIndex(
            tags = emptyArray(),
            cats = ByteArray(0),
            counts = IntArray(0),
            zhs = emptyArray(),
            aliases = emptyArray(),
            zhCount = 0,
            sourceLabel = "未加载",
            isCustom = false
        )
    }
}

/**
 * Manages loading the built-in 150k bilingual Danbooru+Anima tag dictionary, curated quick-browse
 * categories, and optional user-imported custom CSV dictionaries.
 */
object TagRepository {
    private const val TAG = "DimensityAnima.Tags"
    private const val ASSET_DICT_BIN = "tags/anima_danbooru_zh.bin"
    private const val ASSET_CATEGORIES_JSON = "tags/anima_tag_categories.json"
    private const val CUSTOM_DIR = "custom_tags"
    private const val CUSTOM_FILE = "active_custom.tsv.gz"
    private const val PREFS_NAME = "dimensity_anima_tags"
    private const val KEY_CUSTOM_LABEL = "custom_dict_label"

    @Volatile
    private var cachedIndex: TagIndex? = null

    @Volatile
    private var cachedCategories: List<TagCategoryGroup>? = null

    fun currentIndexOrNull(): TagIndex? = cachedIndex

    suspend fun getOrLoadIndex(context: Context): TagIndex = withContext(Dispatchers.IO) {
        cachedIndex?.let { return@withContext it }
        val appCtx = context.applicationContext
        val t0 = System.currentTimeMillis()
        val customFile = customDictFile(appCtx)
        val loaded = if (customFile.isFile && customFile.length() > 64L) {
            val label = appCtx.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                .getString(KEY_CUSTOM_LABEL, "自定义词库") ?: "自定义词库"
            runCatching {
                GZIPInputStream(BufferedInputStream(FileInputStream(customFile), 65536)).use { gz ->
                    TagIndex.parseTsv(gz, sourceLabel = label, isCustom = true)
                }
            }.getOrElse { err ->
                Log.w(TAG, "Failed to load custom tag dict, falling back to built-in: ${err.message}")
                loadBuiltInIndex(appCtx)
            }
        } else {
            loadBuiltInIndex(appCtx)
        }
        cachedIndex = loaded
        val dt = System.currentTimeMillis() - t0
        runCatching {
            Log.i(TAG, "Loaded tag index (${loaded.sourceLabel}): ${loaded.size} tags (${loaded.zhCount} zh) in ${dt}ms")
        }
        loaded
    }

    private fun openBuiltInAssetStream(context: Context): InputStream {
        val buf = BufferedInputStream(context.assets.open(ASSET_DICT_BIN), 65536)
        buf.mark(4)
        val b0 = buf.read()
        val b1 = buf.read()
        buf.reset()
        return if (b0 == 0x1f && b1 == 0x8b) GZIPInputStream(buf) else buf
    }

    private fun loadBuiltInIndex(context: Context): TagIndex {
        return openBuiltInAssetStream(context).use { stream ->
            TagIndex.parseTsv(stream, sourceLabel = "内置 Anima+Danbooru 全量中英库", isCustom = false)
        }
    }

    suspend fun getOrLoadCategories(context: Context): List<TagCategoryGroup> = withContext(Dispatchers.IO) {
        cachedCategories?.let { return@withContext it }
        val jsonStr = context.applicationContext.assets.open(ASSET_CATEGORIES_JSON)
            .bufferedReader(Charsets.UTF_8).use { it.readText() }
        val arr = JSONArray(jsonStr)
        val groups = ArrayList<TagCategoryGroup>(arr.length())
        for (i in 0 until arr.length()) {
            val obj = arr.getJSONObject(i)
            val tagsArr = obj.getJSONArray("tags")
            val items = ArrayList<TagCategoryItem>(tagsArr.length())
            for (j in 0 until tagsArr.length()) {
                val t = tagsArr.getJSONArray(j)
                items.add(
                    TagCategoryItem(
                        tag = t.getString(0),
                        zh = t.optString(1, ""),
                        category = t.optInt(2, 0)
                    )
                )
            }
            groups.add(
                TagCategoryGroup(
                    name = obj.getString("name"),
                    icon = obj.optString("icon", "•"),
                    tags = items
                )
            )
        }
        cachedCategories = groups
        groups
    }

    /**
     * Imports a user-selected CSV/TSV/GZ file from SAF [uri].
     *
     * @param mergeWithBuiltIn true = merge custom entries on top of the 150k built-in dictionary;
     *                         false = replace the active dictionary with only the imported CSV.
     */
    suspend fun importCustomCsv(
        context: Context,
        uri: Uri,
        displayName: String,
        mergeWithBuiltIn: Boolean
    ): TagDictStatus = withContext(Dispatchers.IO) {
        val appCtx = context.applicationContext
        val importedEntries = appCtx.contentResolver.openInputStream(uri)?.use { raw ->
            val buf = BufferedInputStream(raw, 65536)
            buf.mark(4)
            val b0 = buf.read()
            val b1 = buf.read()
            buf.reset()
            val stream: InputStream = if (b0 == 0x1f && b1 == 0x8b) GZIPInputStream(buf) else buf
            TagIndex.parseFlexibleCsvOrTsv(stream)
        } ?: throw IllegalStateException("无法读取所选文件")

        if (importedEntries.isEmpty()) {
            throw IllegalArgumentException("未在文件中解析到有效 Tag（支持 CSV / TSV / GZ 格式）")
        }

        // Build merged map: tag -> mutable record
        class MutRec(var cat: Int, var count: Int, var zh: String, var aliases: String)
        val merged = LinkedHashMap<String, MutRec>(if (mergeWithBuiltIn) 160_000 else importedEntries.size + 1024)

        if (mergeWithBuiltIn) {
            openBuiltInAssetStream(appCtx).use { stream ->
                BufferedReader(InputStreamReader(stream, Charsets.UTF_8), 65536).use { r ->
                    while (true) {
                        val line = r.readLine() ?: break
                        val parts = line.split('\t')
                        if (parts.size < 3) continue
                        val tag = parts[0]
                        val cat = parts[1].toIntOrNull() ?: 0
                        val cnt = parts[2].toIntOrNull() ?: 0
                        val zh = parts.getOrNull(3) ?: ""
                        val al = parts.getOrNull(4) ?: ""
                        merged[tag] = MutRec(cat, cnt, zh, al)
                    }
                }
            }
        }

        for (e in importedEntries) {
            val prev = merged[e.tag]
            if (prev == null) {
                merged[e.tag] = MutRec(e.category, e.postCount, e.zh, e.aliases)
            } else {
                // Custom CSV overrides zh translation and updates category/count when provided
                if (e.zh.isNotEmpty()) prev.zh = e.zh
                if (e.aliases.isNotEmpty()) prev.aliases = e.aliases
                if (e.postCount > prev.count) prev.count = e.postCount
                if (e.category != 0) prev.cat = e.category
            }
        }

        val sorted = merged.entries.sortedByDescending { it.value.count }
        val outFile = customDictFile(appCtx)
        outFile.parentFile?.mkdirs()
        val tmpFile = File(outFile.parentFile, "$CUSTOM_FILE.tmp")
        GZIPOutputStream(FileOutputStream(tmpFile)).use { gz ->
            OutputStreamWriter(gz, Charsets.UTF_8).use { w ->
                for ((tag, rec) in sorted) {
                    w.write(tag)
                    w.write('\t'.code)
                    w.write(rec.cat.toString())
                    w.write('\t'.code)
                    w.write(rec.count.toString())
                    w.write('\t'.code)
                    w.write(rec.zh)
                    w.write('\t'.code)
                    w.write(rec.aliases)
                    w.write('\n'.code)
                }
            }
        }
        if (outFile.exists()) outFile.delete()
        check(tmpFile.renameTo(outFile)) { "保存自定义词库缓存失败" }

        val label = if (mergeWithBuiltIn) "自定义合并 · $displayName" else "自定义独立 · $displayName"
        appCtx.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .edit()
            .putString(KEY_CUSTOM_LABEL, label)
            .apply()

        cachedIndex = null
        val reloaded = getOrLoadIndex(appCtx)
        reloaded.status()
    }

    suspend fun resetToBuiltIn(context: Context): TagDictStatus = withContext(Dispatchers.IO) {
        val appCtx = context.applicationContext
        customDictFile(appCtx).delete()
        appCtx.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .edit()
            .remove(KEY_CUSTOM_LABEL)
            .apply()
        cachedIndex = null
        getOrLoadIndex(appCtx).status()
    }

    private fun customDictFile(context: Context): File =
        File(File(context.filesDir, CUSTOM_DIR), CUSTOM_FILE)
}
