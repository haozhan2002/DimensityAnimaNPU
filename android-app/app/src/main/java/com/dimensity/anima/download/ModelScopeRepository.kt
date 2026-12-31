package com.dimensity.anima.download

import android.content.Context
import android.os.StatFs
import android.util.Log
import com.dimensity.anima.pipeline.AnimaModelInspector
import org.json.JSONObject
import java.io.BufferedInputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLEncoder
import java.security.MessageDigest

data class RemoteModelFile(
    val path: String,
    val localName: String,
    val size: Long,
    val sha256: String,
    val category: String
)

data class RemoteModelManifest(
    val packId: String,
    val repoId: String,
    val displayName: String,
    val version: String,
    val width: Int,
    val height: Int,
    val supportedSocs: List<String>,
    val minFreeBytes: Long,
    val totalBytes: Long,
    val files: List<RemoteModelFile>
)

/**
 * Handles ModelScope (魔搭社区) manifest fetching, HTTP Range resumable downloads
 * across 302 Aliyun OSS redirects, SHA-256 integrity checks, and local storage cleanup.
 */
object ModelScopeRepository {

    private const val TAG = "DimensityAnima.DL"
    private const val PREFS_NAME = "dimensity_anima_prefs"
    private const val KEY_REPO_ID = "modelscope_repo_id"
    private const val USER_AGENT = "DimensityAnimaNPU/1.0 (Android)"
    private const val MAX_REDIRECTS = 6
    private const val BUFFER_BYTES = 256 * 1024

    const val REPO_ANIMA_TURBO_V12 = "caacobe/anima-turbo-v1.2-dimensity-npu"
    const val REPO_ANIMA_TURBO_V11 = "caacobe/anima-turbo-v1.1-dimensity-npu"
    const val DEFAULT_REPO_ID = REPO_ANIMA_TURBO_V12

    fun getSavedRepoId(context: Context): String {
        val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        return prefs.getString(KEY_REPO_ID, DEFAULT_REPO_ID)?.trim().takeIf { !it.isNullOrBlank() }
            ?: DEFAULT_REPO_ID
    }

    fun saveRepoId(context: Context, repoId: String) {
        val clean = repoId.trim().ifBlank { DEFAULT_REPO_ID }
        context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .edit()
            .putString(KEY_REPO_ID, clean)
            .apply()
    }

    fun buildFileUrl(repoId: String, remotePath: String): String {
        val cleanRepo = repoId.trim().trim('/')
        val encodedPath = URLEncoder.encode(remotePath.trimStart('/'), "UTF-8")
            .replace("%2F", "/")
        return "https://modelscope.cn/api/v1/models/$cleanRepo/repo?Revision=master&FilePath=$encodedPath"
    }

    fun fetchManifest(repoId: String): RemoteModelManifest {
        val url = buildFileUrl(repoId, "manifest.json")
        Log.i(TAG, "Fetching manifest from $url")
        val conn = openFollowingRedirects(url, rangeStart = null)
        try {
            val code = conn.responseCode
            if (code !in 200..299) {
                throw IOException("获取魔搭模型清单失败 (HTTP $code)，请检查仓库名 $repoId 是否公开且包含 manifest.json")
            }
            val body = conn.inputStream.bufferedReader(Charsets.UTF_8).use { it.readText() }
            val json = JSONObject(body)
            val filesArr = json.getJSONArray("files")
            val files = ArrayList<RemoteModelFile>(filesArr.length())
            for (i in 0 until filesArr.length()) {
                val obj = filesArr.getJSONObject(i)
                files.add(
                    RemoteModelFile(
                        path = obj.getString("path"),
                        localName = obj.optString("local_name", obj.getString("path").substringAfterLast('/')),
                        size = obj.getLong("size"),
                        sha256 = obj.optString("sha256", ""),
                        category = obj.optString("category", "model")
                    )
                )
            }
            val socsArr = json.optJSONArray("supported_socs")
            val socs = mutableListOf<String>()
            if (socsArr != null) {
                for (i in 0 until socsArr.length()) socs.add(socsArr.getString(i))
            }
            return RemoteModelManifest(
                packId = json.optString("pack_id", "anima-turbo-v1.1"),
                repoId = repoId.trim(),
                displayName = json.optString("display_name", "Anima-Turbo v1.1"),
                version = json.optString("version", "1.0.0"),
                width = json.optInt("width", 512),
                height = json.optInt("height", 512),
                supportedSocs = socs,
                minFreeBytes = json.optLong("min_free_bytes", 9_000_000_000L),
                totalBytes = json.optLong("total_bytes", files.sumOf { it.size }),
                files = files
            )
        } finally {
            conn.disconnect()
        }
    }

    /**
     * Checks how many bytes are already present locally (completed files + resumable .part files).
     */
    fun computeExistingBytes(destDir: File, manifest: RemoteModelManifest): Long {
        var total = 0L
        for (spec in manifest.files) {
            val finalFile = File(destDir, spec.localName)
            val partFile = File(destDir, "${spec.localName}.part")
            total += when {
                finalFile.isFile && finalFile.length() == spec.size -> spec.size
                partFile.isFile && partFile.length() < spec.size -> partFile.length()
                else -> 0L
            }
        }
        return total
    }

    /**
     * Downloads a single model file with HTTP Range resume, redirect handling, retries,
     * and SHA-256 verification before atomic rename into [destDir].
     */
    fun downloadFileWithResume(
        repoId: String,
        spec: RemoteModelFile,
        destDir: File,
        isCancelled: () -> Boolean,
        onStatusVerifying: () -> Unit,
        onFileProgress: (fileBytesDone: Long) -> Unit,
        localReuseResolver: ((localName: String, expectedSize: Long, expectedSha256: String) -> File?)? = null
    ): Boolean {
        destDir.mkdirs()
        val finalFile = File(destDir, spec.localName)
        val partFile = File(destDir, "${spec.localName}.part")

        // 1. If final file already exists with exact size, verify hash and skip
        if (finalFile.isFile && finalFile.length() == spec.size) {
            if (spec.sha256.isBlank()) {
                onFileProgress(spec.size)
                return false
            }
            onStatusVerifying()
            val actual = computeSha256(finalFile, isCancelled)
            if (actual.equals(spec.sha256, ignoreCase = true)) {
                onFileProgress(spec.size)
                return false
            } else {
                Log.w(TAG, "Existing ${spec.localName} failed SHA-256 check, redownloading.")
                finalFile.delete()
            }
        }

        // 1b. Reuse identical shared file (e.g. Qwen3-0.6B / LLMAdapter / Tokenizers) from another installed slot
        if (localReuseResolver != null && spec.sha256.isNotBlank()) {
            onStatusVerifying()
            val reusable = localReuseResolver(spec.localName, spec.size, spec.sha256)
            if (reusable != null && reusable.isFile && reusable.length() == spec.size) {
                Log.i(TAG, "Reusing identical local file ${spec.localName} from ${reusable.parentFile?.name} (0 network bytes)")
                var copied = 0L
                val buf = ByteArray(BUFFER_BYTES)
                FileInputStream(reusable).use { input ->
                    FileOutputStream(partFile, false).use { output ->
                        while (true) {
                            if (isCancelled()) throw DownloadCancelledException()
                            val n = input.read(buf)
                            if (n == -1) break
                            output.write(buf, 0, n)
                            copied += n
                            onFileProgress(copied)
                        }
                        output.flush()
                    }
                }
                if (finalFile.exists()) finalFile.delete()
                if (partFile.renameTo(finalFile)) {
                    onFileProgress(spec.size)
                    return true
                }
            }
        }

        // Clean oversized stale .part file
        if (partFile.isFile && partFile.length() > spec.size) {
            partFile.delete()
        }

        val url = buildFileUrl(repoId, spec.path)
        var lastError: Throwable? = null
        val maxAttempts = 4

        for (attempt in 1..maxAttempts) {
            if (isCancelled()) throw DownloadCancelledException()
            val existingLen = if (partFile.isFile) partFile.length() else 0L
            if (existingLen == spec.size) break

            try {
                val rangeStart = if (existingLen > 0L) existingLen else null
                val conn = openFollowingRedirects(url, rangeStart = rangeStart)
                try {
                    val code = conn.responseCode
                    val appendMode = (code == HttpURLConnection.HTTP_PARTIAL && existingLen > 0L)
                    if (code != HttpURLConnection.HTTP_OK && !appendMode) {
                        throw IOException("下载 ${spec.localName} 失败: HTTP $code")
                    }

                    var written = if (appendMode) existingLen else 0L
                    onFileProgress(written)

                    BufferedInputStream(conn.inputStream, BUFFER_BYTES).use { input ->
                        FileOutputStream(partFile, appendMode).use { output ->
                            val buf = ByteArray(BUFFER_BYTES)
                            while (true) {
                                if (isCancelled()) throw DownloadCancelledException()
                                val n = input.read(buf)
                                if (n == -1) break
                                output.write(buf, 0, n)
                                written += n
                                onFileProgress(written)
                            }
                            output.flush()
                        }
                    }

                    if (partFile.length() != spec.size) {
                        throw IOException(
                            "文件 ${spec.localName} 大小不匹配: got=${partFile.length()}, expected=${spec.size}"
                        )
                    }
                    lastError = null
                    break
                } finally {
                    conn.disconnect()
                }
            } catch (c: DownloadCancelledException) {
                throw c
            } catch (t: Throwable) {
                lastError = t
                Log.w(TAG, "Attempt $attempt/$maxAttempts failed for ${spec.localName}: ${t.message}")
                if (attempt < maxAttempts) {
                    Thread.sleep(1500L * attempt)
                }
            }
        }

        if (lastError != null) throw lastError

        // 2. Verify SHA-256 integrity before committing final file
        if (spec.sha256.isNotBlank()) {
            onStatusVerifying()
            val actualHash = computeSha256(partFile, isCancelled)
            if (!actualHash.equals(spec.sha256, ignoreCase = true)) {
                partFile.delete()
                throw IOException(
                    "文件 ${spec.localName} SHA-256 校验失败（文件可能损坏），已清除临时文件请重试"
                )
            }
        }

        if (finalFile.exists()) finalFile.delete()
        if (!partFile.renameTo(finalFile)) {
            throw IOException("重命名 ${partFile.name} -> ${finalFile.name} 失败")
        }
        onFileProgress(spec.size)
        return true
    }

    private fun openFollowingRedirects(urlStr: String, rangeStart: Long?): HttpURLConnection {
        var currentUrl = urlStr
        for (hop in 0..MAX_REDIRECTS) {
            val conn = (URL(currentUrl).openConnection() as HttpURLConnection).apply {
                instanceFollowRedirects = false
                connectTimeout = 20_000
                readTimeout = 30_000
                requestMethod = "GET"
                setRequestProperty("User-Agent", USER_AGENT)
                setRequestProperty("Accept", "*/*")
                if (rangeStart != null && rangeStart > 0L) {
                    setRequestProperty("Range", "bytes=$rangeStart-")
                }
            }
            val code = conn.responseCode
            if (code in listOf(301, 302, 303, 307, 308)) {
                val loc = conn.getHeaderField("Location")
                conn.disconnect()
                if (loc.isNullOrBlank()) {
                    throw IOException("重定向响应缺少 Location (HTTP $code)")
                }
                currentUrl = URL(URL(currentUrl), loc).toString()
                continue
            }
            return conn
        }
        throw IOException("重定向次数过多 ($urlStr)")
    }

    fun computeSha256(file: File, isCancelled: () -> Boolean = { false }): String {
        val md = MessageDigest.getInstance("SHA-256")
        val buf = ByteArray(BUFFER_BYTES)
        FileInputStream(file).use { fis ->
            while (true) {
                if (isCancelled()) throw DownloadCancelledException()
                val n = fis.read(buf)
                if (n == -1) break
                md.update(buf, 0, n)
            }
        }
        return md.digest().joinToString("") { "%02x".format(it) }
    }

    fun getAvailableStorageBytes(context: Context): Long {
        val dir = AnimaModelInspector.defaultModelDir(context)
        return runCatching { StatFs(dir.absolutePath).availableBytes }.getOrDefault(0L)
    }

    fun getDirectorySizeBytes(dir: File): Long {
        if (!dir.exists()) return 0L
        if (dir.isFile) return dir.length()
        return dir.walkTopDown().filter { it.isFile }.sumOf { it.length() }
    }

    fun getNpuAndGpuCacheBytes(context: Context): Long {
        val npuCache = getDirectorySizeBytes(context.cacheDir)
        val gpuCache = getDirectorySizeBytes(File(context.noBackupFilesDir, "litert_gpu_cache"))
        return npuCache + gpuCache
    }

    fun clearNpuAndGpuCaches(context: Context): Long {
        val before = getNpuAndGpuCacheBytes(context)
        context.cacheDir.listFiles()?.forEach { it.deleteRecursively() }
        File(context.noBackupFilesDir, "litert_gpu_cache").listFiles()?.forEach { it.deleteRecursively() }
        return before
    }

    fun deleteDownloadedModels(context: Context): Long {
        val dir = AnimaModelInspector.defaultModelDir(context)
        val before = getDirectorySizeBytes(dir)
        dir.listFiles()?.forEach { it.deleteRecursively() }
        return before
    }

    fun formatBytes(bytes: Long): String {
        return when {
            bytes >= 1024L * 1024L * 1024L -> "%.2f GB".format(bytes / (1024.0 * 1024.0 * 1024.0))
            bytes >= 1024L * 1024L -> "%.1f MB".format(bytes / (1024.0 * 1024.0))
            bytes >= 1024L -> "%.1f KB".format(bytes / 1024.0)
            else -> "$bytes B"
        }
    }
}

class DownloadCancelledException : IOException("下载已暂停或取消")
