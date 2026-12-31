package com.dimensity.anima.storage

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import com.dimensity.anima.pipeline.AnimaGenerationParams
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.util.UUID

data class GeneratedImageRecord(
    val id: String,
    val fileName: String,
    val createdAtMs: Long,
    val prompt: String,
    val negativePrompt: String,
    val steps: Int,
    val cfgScale: Float,
    val shift: Float,
    val seed: Long,
    val width: Int,
    val height: Int,
    val totalTimeMs: Long,
    val ditUsedNpu: Boolean,
    val modelName: String = ""
)

/**
 * Stores generated images and their exact generation parameters inside the app's
 * private external files directory (`history/`), allowing users to browse, save to
 * system gallery, delete, or one-tap reuse parameters.
 */
object HistoryRepository {

    private const val TAG = "DimensityAnima.History"
    private const val DIR_NAME = "history"
    private const val INDEX_FILE = "history_index.json"

    fun historyDir(context: Context): File {
        return File(context.getExternalFilesDir(null), DIR_NAME).apply { mkdirs() }
    }

    fun getImageFile(context: Context, record: GeneratedImageRecord): File {
        return File(historyDir(context), record.fileName)
    }

    @Synchronized
    fun saveGeneratedImage(
        context: Context,
        bitmap: Bitmap,
        params: AnimaGenerationParams,
        width: Int,
        height: Int,
        totalTimeMs: Long,
        ditUsedNpu: Boolean,
        modelName: String = ""
    ): GeneratedImageRecord {
        val dir = historyDir(context)
        val now = System.currentTimeMillis()
        val id = UUID.randomUUID().toString().substring(0, 8)
        val fileName = "anima_${now}_${params.seed}_$id.png"
        val outFile = File(dir, fileName)

        FileOutputStream(outFile).use { fos ->
            bitmap.compress(Bitmap.CompressFormat.PNG, 100, fos)
        }

        val record = GeneratedImageRecord(
            id = id,
            fileName = fileName,
            createdAtMs = now,
            prompt = params.prompt,
            negativePrompt = params.negativePrompt,
            steps = params.steps,
            cfgScale = params.cfgScale,
            shift = params.shift,
            seed = params.seed,
            width = width,
            height = height,
            totalTimeMs = totalTimeMs,
            ditUsedNpu = ditUsedNpu,
            modelName = modelName
        )

        val current = listRecords(context).toMutableList()
        current.add(0, record)
        writeIndex(dir, current)
        return record
    }

    @Synchronized
    fun listRecords(context: Context): List<GeneratedImageRecord> {
        val dir = historyDir(context)
        val indexFile = File(dir, INDEX_FILE)
        if (!indexFile.isFile) return emptyList()

        return runCatching {
            val arr = JSONArray(indexFile.readText(Charsets.UTF_8))
            val list = ArrayList<GeneratedImageRecord>(arr.length())
            var needsRewrite = false
            for (i in 0 until arr.length()) {
                val o = arr.getJSONObject(i)
                val fileName = o.optString("fileName", "")
                if (fileName.isBlank() || !File(dir, fileName).isFile) {
                    needsRewrite = true
                    continue
                }
                list.add(
                    GeneratedImageRecord(
                        id = o.optString("id", i.toString()),
                        fileName = fileName,
                        createdAtMs = o.optLong("createdAtMs", 0L),
                        prompt = o.optString("prompt", ""),
                        negativePrompt = o.optString("negativePrompt", ""),
                        steps = o.optInt("steps", 8),
                        cfgScale = o.optDouble("cfgScale", 1.0).toFloat(),
                        shift = o.optDouble("shift", 3.0).toFloat(),
                        seed = o.optLong("seed", 42L),
                        width = o.optInt("width", 512),
                        height = o.optInt("height", 512),
                        totalTimeMs = o.optLong("totalTimeMs", 0L),
                        ditUsedNpu = o.optBoolean("ditUsedNpu", true),
                        modelName = o.optString("modelName", "")
                    )
                )
            }
            if (needsRewrite) writeIndex(dir, list)
            list.sortedByDescending { it.createdAtMs }
        }.getOrElse { e ->
            Log.w(TAG, "Failed reading history index: ${e.message}")
            emptyList()
        }
    }

    @Synchronized
    fun deleteRecord(context: Context, recordId: String): List<GeneratedImageRecord> {
        val dir = historyDir(context)
        val current = listRecords(context).toMutableList()
        val target = current.find { it.id == recordId }
        if (target != null) {
            File(dir, target.fileName).delete()
            current.removeAll { it.id == recordId }
            writeIndex(dir, current)
        }
        return current
    }

    @Synchronized
    fun clearAll(context: Context): Int {
        val dir = historyDir(context)
        val count = listRecords(context).size
        dir.listFiles()?.forEach { it.delete() }
        writeIndex(dir, emptyList())
        return count
    }

    fun getTotalHistoryBytes(context: Context): Long {
        val dir = historyDir(context)
        return dir.listFiles()?.filter { it.isFile }?.sumOf { it.length() } ?: 0L
    }

    private fun writeIndex(dir: File, records: List<GeneratedImageRecord>) {
        val arr = JSONArray()
        for (r in records) {
            arr.put(
                JSONObject().apply {
                    put("id", r.id)
                    put("fileName", r.fileName)
                    put("createdAtMs", r.createdAtMs)
                    put("prompt", r.prompt)
                    put("negativePrompt", r.negativePrompt)
                    put("steps", r.steps)
                    put("cfgScale", r.cfgScale.toDouble())
                    put("shift", r.shift.toDouble())
                    put("seed", r.seed)
                    put("width", r.width)
                    put("height", r.height)
                    put("totalTimeMs", r.totalTimeMs)
                    put("ditUsedNpu", r.ditUsedNpu)
                    put("modelName", r.modelName)
                }
            )
        }
        File(dir, INDEX_FILE).writeText(arr.toString(2), Charsets.UTF_8)
    }
}
