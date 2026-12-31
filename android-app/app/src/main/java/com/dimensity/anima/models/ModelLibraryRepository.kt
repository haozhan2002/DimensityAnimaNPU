package com.dimensity.anima.models

import android.content.Context
import android.util.Log
import com.dimensity.anima.download.ModelScopeRepository
import com.dimensity.anima.pipeline.AnimaModelInspector
import com.dimensity.anima.pipeline.AnimaModelPackage
import com.dimensity.anima.pipeline.AnimaResolution
import org.json.JSONObject
import java.io.File

/**
 * Metadata for one installed or downloading model slot under `files/models/slots/<slotId>/`.
 */
data class ModelSlotMeta(
    val slotId: String,
    val displayName: String,
    val repoId: String,
    val createdAtMs: Long
)

/**
 * Represents one compiled NPU resolution cache bucket under `cache/npu_slots/<slotId>/s<seqLen>/`.
 */
data class CompiledResolutionCache(
    val slotId: String,
    val seqLen: Int,
    val cacheDir: File,
    val sizeBytes: Long,
    val compiledSegments: Int,
    val totalSegments: Int,
    val lastCompiledAtMs: Long,
    val customResHint: String = ""
) {
    /** Human-readable resolutions sharing this token count (e.g. `512×768 / 768×512`). */
    fun resolutionLabel(): String {
        val known = AnimaResolution.entries
            .filter { it.numTokens == seqLen }
            .map { "${it.width}×${it.height}" }
        return when {
            known.isNotEmpty() -> known.joinToString(" / ")
            customResHint.isNotBlank() -> customResHint
            else -> "自定义 ($seqLen tok)"
        }
    }

    val isComplete: Boolean
        get() = sizeBytes > 0L && (totalSegments <= 0 || compiledSegments >= totalSegments)
}

/**
 * Full runtime snapshot of a model slot: metadata, inspected weights, disk size,
 * and every compiled NPU resolution cache owned by this model.
 */
data class ModelSlotInfo(
    val meta: ModelSlotMeta,
    val rootDir: File,
    val pkg: AnimaModelPackage,
    val weightsSizeBytes: Long,
    val compiledCaches: List<CompiledResolutionCache>,
    val gpuCacheBytes: Long,
    val isActive: Boolean
) {
    val totalNpuCacheBytes: Long get() = compiledCaches.sumOf { it.sizeBytes }
    val totalCacheBytes: Long get() = totalNpuCacheBytes + gpuCacheBytes
    val compiledSeqLens: Set<Int> get() = compiledCaches.filter { it.isComplete }.map { it.seqLen }.toSet()
}

/**
 * Manages multiple coexisting Anima model slots (`files/models/slots/<slotId>/`) and
 * physically isolated per-model, per-resolution NPU compilation caches
 * (`cache/npu_slots/<slotId>/s<seqLen>/`).
 */
object ModelLibraryRepository {

    private const val TAG = "DimensityAnima.Models"
    private const val PREFS_NAME = "dimensity_anima_models"
    private const val KEY_ACTIVE_SLOT = "active_slot_id"
    private const val SLOTS_REL_DIR = "models/slots"
    private const val LEGACY_REL_DIR = "models/anima"
    private const val NPU_CACHE_ROOT = "npu_slots"
    private const val GPU_CACHE_ROOT = "litert_gpu_cache"
    private const val META_FILE = "slot_meta.json"
    private const val RES_META_FILE = "res_meta.json"

    private val SEQ_DIR_RE = Regex("""^s(\d+)$""")

    fun slotsRootDir(context: Context): File =
        File(context.getExternalFilesDir(null), SLOTS_REL_DIR).apply { mkdirs() }

    fun slotDir(context: Context, slotId: String): File =
        File(slotsRootDir(context), sanitizeSlotId(slotId))

    fun npuCacheRootDir(context: Context): File =
        File(context.cacheDir, NPU_CACHE_ROOT).apply { mkdirs() }

    fun npuCacheDirForSlot(context: Context, slotId: String): File =
        File(npuCacheRootDir(context), sanitizeSlotId(slotId))

    fun npuCacheDirForResolution(context: Context, slotId: String, seqLen: Int): File =
        File(npuCacheDirForSlot(context, slotId), "s$seqLen").apply { mkdirs() }

    fun gpuCacheDirForSlot(context: Context, slotId: String): File =
        File(File(context.noBackupFilesDir, GPU_CACHE_ROOT), sanitizeSlotId(slotId)).apply { mkdirs() }

    fun sanitizeSlotId(raw: String): String {
        val cleaned = raw.trim()
            .lowercase()
            .replace(Regex("[^a-z0-9_\\-]+"), "_")
            .trim('_')
        return cleaned.ifBlank { "model_${System.currentTimeMillis() % 100000}" }.take(48)
    }

    fun deriveSlotIdFromRepo(repoId: String): String {
        val clean = repoId.trim().trim('/')
        return when {
            clean.equals(ModelScopeRepository.REPO_ANIMA_TURBO_V12, ignoreCase = true) -> "anima_turbo_v1_2"
            clean.equals(ModelScopeRepository.REPO_ANIMA_TURBO_V11, ignoreCase = true) -> "anima_turbo_v1_1"
            else -> sanitizeSlotId(clean.substringAfterLast('/').ifBlank { clean })
        }
    }

    fun defaultDisplayNameForRepo(repoId: String): String {
        val clean = repoId.trim().trim('/')
        return when {
            clean.equals(ModelScopeRepository.REPO_ANIMA_TURBO_V12, ignoreCase = true) -> "Anima-Turbo v1.2"
            clean.equals(ModelScopeRepository.REPO_ANIMA_TURBO_V11, ignoreCase = true) -> "Anima-Turbo v1.1"
            else -> clean.substringAfterLast('/').ifBlank { clean }
        }
    }

    /**
     * Atomically migrates a legacy v1.0-v1.3 single-model directory (`files/models/anima/`)
     * into `files/models/slots/<slotId>/` with zero copying or re-downloading.
     */
    @Synchronized
    fun migrateLegacySingleModelIfNeeded(context: Context) {
        val legacyDir = File(context.getExternalFilesDir(null), LEGACY_REL_DIR)
        if (!legacyDir.isDirectory) return
        val hasFiles = legacyDir.listFiles()?.any { it.isFile && it.length() > 0L } == true
        if (!hasFiles) return

        val savedRepo = ModelScopeRepository.getSavedRepoId(context)
        val pkg = AnimaModelInspector.inspect(legacyDir)
        val slotId = when {
            pkg.modelFamily.contains("1.2") || savedRepo.contains("v1.2", ignoreCase = true) -> "anima_turbo_v1_2"
            pkg.modelFamily.contains("1.1") || savedRepo.contains("v1.1", ignoreCase = true) -> "anima_turbo_v1_1"
            else -> deriveSlotIdFromRepo(savedRepo)
        }
        val displayName = when (slotId) {
            "anima_turbo_v1_2" -> "Anima-Turbo v1.2"
            "anima_turbo_v1_1" -> "Anima-Turbo v1.1"
            else -> pkg.modelFamily.ifBlank { defaultDisplayNameForRepo(savedRepo) }
        }

        val targetDir = slotDir(context, slotId)
        if (targetDir.exists() && (targetDir.listFiles()?.isNotEmpty() == true)) {
            return
        }
        targetDir.parentFile?.mkdirs()
        val moved = legacyDir.renameTo(targetDir)
        if (!moved) {
            // Fallback: move file-by-file if renameTo across directories is rejected
            targetDir.mkdirs()
            legacyDir.listFiles()?.forEach { f ->
                val dst = File(targetDir, f.name)
                if (!f.renameTo(dst)) {
                    f.copyTo(dst, overwrite = true)
                    f.delete()
                }
            }
        }
        writeSlotMeta(
            targetDir,
            ModelSlotMeta(
                slotId = slotId,
                displayName = displayName,
                repoId = savedRepo,
                createdAtMs = System.currentTimeMillis()
            )
        )
        setActiveSlotId(context, slotId)
        runCatching { Log.i(TAG, "Migrated legacy model into slot '$slotId' ($displayName)") }
    }

    fun getActiveSlotId(context: Context): String? {
        return context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .getString(KEY_ACTIVE_SLOT, null)
            ?.takeIf { it.isNotBlank() }
    }

    fun setActiveSlotId(context: Context, slotId: String) {
        context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .edit()
            .putString(KEY_ACTIVE_SLOT, sanitizeSlotId(slotId))
            .apply()
    }

    /**
     * Creates or updates a model slot directory & metadata, returning the slot metadata.
     */
    @Synchronized
    fun ensureSlot(
        context: Context,
        slotId: String,
        displayName: String,
        repoId: String
    ): ModelSlotMeta {
        val cleanId = sanitizeSlotId(slotId)
        val dir = slotDir(context, cleanId).apply { mkdirs() }
        val existing = readSlotMeta(dir, cleanId)
        val meta = ModelSlotMeta(
            slotId = cleanId,
            displayName = displayName.trim().ifBlank { existing?.displayName ?: cleanId },
            repoId = repoId.trim().ifBlank { existing?.repoId ?: "" },
            createdAtMs = existing?.createdAtMs ?: System.currentTimeMillis()
        )
        writeSlotMeta(dir, meta)
        if (getActiveSlotId(context) == null) {
            setActiveSlotId(context, cleanId)
        }
        return meta
    }

    @Synchronized
    fun renameSlot(context: Context, slotId: String, newDisplayName: String): Boolean {
        val cleanId = sanitizeSlotId(slotId)
        val dir = slotDir(context, cleanId)
        if (!dir.isDirectory) return false
        val existing = readSlotMeta(dir, cleanId) ?: ModelSlotMeta(cleanId, cleanId, "", System.currentTimeMillis())
        writeSlotMeta(dir, existing.copy(displayName = newDisplayName.trim().ifBlank { existing.displayName }))
        return true
    }

    /**
     * Lists all model slots currently present on disk, with full inspection of weights and
     * per-resolution NPU compilation caches. Automatically ensures an active slot is selected.
     */
    fun listSlots(context: Context): List<ModelSlotInfo> {
        migrateLegacySingleModelIfNeeded(context)
        val root = slotsRootDir(context)
        val dirs = root.listFiles()?.filter { it.isDirectory }?.sortedBy { it.name } ?: emptyList()

        var activeId = getActiveSlotId(context)
        if (activeId == null || dirs.none { it.name == activeId }) {
            // Prefer first ready slot, else first existing slot
            val readyDir = dirs.firstOrNull { AnimaModelInspector.inspect(it).isReadyForGeneration }
            activeId = (readyDir ?: dirs.firstOrNull())?.name
            if (activeId != null) setActiveSlotId(context, activeId)
        }

        return dirs.map { dir ->
            val slotId = dir.name
            val pkg = AnimaModelInspector.inspect(dir)
            val meta = readSlotMeta(dir, slotId) ?: ModelSlotMeta(
                slotId = slotId,
                displayName = pkg.modelFamily.ifBlank { slotId },
                repoId = "",
                createdAtMs = dir.lastModified()
            )
            val weightBytes = ModelScopeRepository.getDirectorySizeBytes(dir)
            val caches = listCompiledCachesForSlot(context, slotId, pkg.ditSegmentFiles.size)
            val gpuBytes = ModelScopeRepository.getDirectorySizeBytes(gpuCacheDirForSlot(context, slotId))
            ModelSlotInfo(
                meta = meta,
                rootDir = dir,
                pkg = pkg,
                weightsSizeBytes = weightBytes,
                compiledCaches = caches,
                gpuCacheBytes = gpuBytes,
                isActive = (slotId == activeId)
            )
        }.sortedWith(
            compareByDescending<ModelSlotInfo> { it.isActive }
                .thenByDescending { it.pkg.isReadyForGeneration }
                .thenBy { it.meta.displayName.lowercase() }
        )
    }

    fun getActiveSlot(context: Context): ModelSlotInfo? {
        val all = listSlots(context)
        return all.firstOrNull { it.isActive } ?: all.firstOrNull()
    }

    fun getSlot(context: Context, slotId: String): ModelSlotInfo? {
        val cleanId = sanitizeSlotId(slotId)
        return listSlots(context).firstOrNull { it.meta.slotId == cleanId }
    }

    /**
     * Scans `cache/npu_slots/<slotId>/s<seqLen>/` to enumerate every compiled resolution cache
     * belonging to [slotId].
     */
    fun listCompiledCachesForSlot(
        context: Context,
        slotId: String,
        expectedSegments: Int = 7
    ): List<CompiledResolutionCache> {
        val slotCacheRoot = npuCacheDirForSlot(context, slotId)
        if (!slotCacheRoot.isDirectory) return emptyList()

        val list = ArrayList<CompiledResolutionCache>()
        slotCacheRoot.listFiles()?.forEach { sub ->
            if (!sub.isDirectory) return@forEach
            val m = SEQ_DIR_RE.matchEntire(sub.name) ?: return@forEach
            val seqLen = m.groupValues[1].toIntOrNull() ?: return@forEach
            val size = ModelScopeRepository.getDirectorySizeBytes(sub)
            // Ignore empty directories with no compiled bytecode
            val nonMetaFiles = sub.walkTopDown().filter { it.isFile && it.name != RES_META_FILE }.toList()
            if (nonMetaFiles.isEmpty() || size <= 4096L) return@forEach

            var compiledSegs = expectedSegments
            var totalSegs = expectedSegments
            var compiledAt = sub.lastModified()
            var customHint = ""
            val metaFile = File(sub, RES_META_FILE)
            if (metaFile.isFile) {
                runCatching {
                    val j = JSONObject(metaFile.readText())
                    compiledSegs = j.optInt("compiled_segments", expectedSegments)
                    totalSegs = j.optInt("total_segments", expectedSegments)
                    compiledAt = j.optLong("compiled_at_ms", compiledAt)
                    customHint = j.optString("res_hint", "")
                }
            }
            list.add(
                CompiledResolutionCache(
                    slotId = sanitizeSlotId(slotId),
                    seqLen = seqLen,
                    cacheDir = sub,
                    sizeBytes = size,
                    compiledSegments = compiledSegs,
                    totalSegments = totalSegs,
                    lastCompiledAtMs = compiledAt,
                    customResHint = customHint
                )
            )
        }
        return list.sortedBy { it.seqLen }
    }

    /**
     * Records metadata after compiling a resolution bucket so the UI can show exact segment status
     * and custom resolution label (e.g. `640×896`).
     */
    fun recordCompiledResolutionMeta(
        context: Context,
        slotId: String,
        seqLen: Int,
        width: Int,
        height: Int,
        compiledSegments: Int,
        totalSegments: Int
    ) {
        val dir = npuCacheDirForResolution(context, slotId, seqLen)
        val metaFile = File(dir, RES_META_FILE)
        runCatching {
            val j = JSONObject().apply {
                put("slot_id", sanitizeSlotId(slotId))
                put("seq_len", seqLen)
                put("res_hint", "${width}×${height}")
                put("compiled_segments", compiledSegments)
                put("total_segments", totalSegments)
                put("compiled_at_ms", System.currentTimeMillis())
            }
            metaFile.writeText(j.toString())
        }
    }

    /** Deletes ONLY one compiled resolution cache bucket (`s<seqLen>`) for a specific model slot. */
    fun deleteCompiledResolutionCache(context: Context, slotId: String, seqLen: Int): Long {
        val cleanId = sanitizeSlotId(slotId)
        val dir = File(npuCacheDirForSlot(context, cleanId), "s$seqLen")
        val before = ModelScopeRepository.getDirectorySizeBytes(dir)
        dir.deleteRecursively()
        // Also remove symlinks for that (slot, seqLen)
        val linkDir = File(context.filesDir, "npu_res_links/$cleanId")
        linkDir.listFiles()?.filter { it.name.contains("_s${seqLen}.") }?.forEach { it.delete() }
        return before
    }

    /** Deletes all compiled NPU + GPU caches for a single model slot without touching other models. */
    fun clearAllCachesForSlot(context: Context, slotId: String): Long {
        val cleanId = sanitizeSlotId(slotId)
        val npuDir = npuCacheDirForSlot(context, cleanId)
        val gpuDir = gpuCacheDirForSlot(context, cleanId)
        val before = ModelScopeRepository.getDirectorySizeBytes(npuDir) +
            ModelScopeRepository.getDirectorySizeBytes(gpuDir)
        npuDir.deleteRecursively()
        gpuDir.deleteRecursively()
        File(context.filesDir, "npu_res_links/$cleanId").deleteRecursively()
        return before
    }

    /** Deletes a model slot completely (weights + all its compiled NPU/GPU caches + symlinks). */
    fun deleteSlotCompletely(context: Context, slotId: String): Long {
        val cleanId = sanitizeSlotId(slotId)
        val weightsDir = slotDir(context, cleanId)
        val weightsBytes = ModelScopeRepository.getDirectorySizeBytes(weightsDir)
        val cacheBytes = clearAllCachesForSlot(context, cleanId)
        weightsDir.deleteRecursively()
        if (getActiveSlotId(context) == cleanId) {
            val remaining = slotsRootDir(context).listFiles()?.firstOrNull { it.isDirectory }
            if (remaining != null) {
                setActiveSlotId(context, remaining.name)
            } else {
                context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                    .edit().remove(KEY_ACTIVE_SLOT).apply()
            }
        }
        return weightsBytes + cacheBytes
    }

    /**
     * Computes bytes occupied by legacy unscoped caches directly under `context.cacheDir`
     * (from v1.0–v1.3.1 before per-model `npu_slots/` isolation).
     */
    fun getLegacyUnscopedCacheBytes(context: Context): Long {
        val npuLegacy = context.cacheDir.listFiles()
            ?.filter { it.name != NPU_CACHE_ROOT }
            ?.sumOf { ModelScopeRepository.getDirectorySizeBytes(it) } ?: 0L
        val gpuRoot = File(context.noBackupFilesDir, GPU_CACHE_ROOT)
        val gpuLegacy = gpuRoot.listFiles()
            ?.filter { it.isFile }
            ?.sumOf { it.length() } ?: 0L
        return npuLegacy + gpuLegacy
    }

    /** Clears legacy unscoped caches left over from v1.0–v1.3.1 without touching new per-model caches. */
    fun clearLegacyUnscopedCaches(context: Context): Long {
        val before = getLegacyUnscopedCacheBytes(context)
        context.cacheDir.listFiles()
            ?.filter { it.name != NPU_CACHE_ROOT }
            ?.forEach { it.deleteRecursively() }
        File(context.noBackupFilesDir, GPU_CACHE_ROOT).listFiles()
            ?.filter { it.isFile }
            ?.forEach { it.delete() }
        File(context.filesDir, "npu_res_links").listFiles()
            ?.filter { it.isFile }
            ?.forEach { it.delete() }
        return before
    }

    /**
     * Looks across other installed slots for an identical file (matching filename, size, and SHA-256)
     * so downloading a 2nd Anima model avoids re-downloading 1.08 GB of identical Qwen3 / VAE files.
     */
    fun findReusableLocalFile(
        context: Context,
        excludeSlotId: String,
        localName: String,
        expectedSize: Long,
        expectedSha256: String,
        isCancelled: () -> Boolean
    ): File? {
        if (expectedSha256.isBlank()) return null
        val excludeClean = sanitizeSlotId(excludeSlotId)
        val root = slotsRootDir(context)
        val otherDirs = root.listFiles()?.filter { it.isDirectory && it.name != excludeClean } ?: return null
        for (dir in otherDirs) {
            if (isCancelled()) return null
            val candidate = File(dir, localName)
            if (!candidate.isFile || candidate.length() != expectedSize) continue
            val actual = runCatching { ModelScopeRepository.computeSha256(candidate, isCancelled) }.getOrNull()
            if (actual != null && actual.equals(expectedSha256, ignoreCase = true)) {
                return candidate
            }
        }
        return null
    }

    private fun readSlotMeta(dir: File, fallbackSlotId: String): ModelSlotMeta? {
        val f = File(dir, META_FILE)
        if (!f.isFile) return null
        return runCatching {
            val j = JSONObject(f.readText())
            ModelSlotMeta(
                slotId = j.optString("slot_id", fallbackSlotId).ifBlank { fallbackSlotId },
                displayName = j.optString("display_name", fallbackSlotId).ifBlank { fallbackSlotId },
                repoId = j.optString("repo_id", ""),
                createdAtMs = j.optLong("created_at_ms", dir.lastModified())
            )
        }.getOrNull()
    }

    private fun writeSlotMeta(dir: File, meta: ModelSlotMeta) {
        dir.mkdirs()
        val j = JSONObject().apply {
            put("slot_id", meta.slotId)
            put("display_name", meta.displayName)
            put("repo_id", meta.repoId)
            put("created_at_ms", meta.createdAtMs)
        }
        File(dir, META_FILE).writeText(j.toString(2))
    }
}
