package com.dimensity.anima.download

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import android.os.SystemClock
import android.util.Log
import androidx.core.app.NotificationCompat
import com.dimensity.anima.MainActivity
import com.dimensity.anima.R
import com.dimensity.anima.models.ModelLibraryRepository
import com.dimensity.anima.pipeline.AnimaModelInspector
import com.dimensity.anima.pipeline.TfliteResolutionPatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import java.util.concurrent.atomic.AtomicBoolean

sealed class ModelDownloadState {
    object Idle : ModelDownloadState()
    data class FetchingManifest(
        val slotId: String,
        val displayName: String,
        val repoId: String
    ) : ModelDownloadState()
    data class Downloading(
        val slotId: String,
        val displayName: String,
        val repoId: String,
        val currentFileName: String,
        val fileIndex: Int,
        val totalFiles: Int,
        val downloadedBytes: Long,
        val totalBytes: Long,
        val speedBytesPerSec: Long
    ) : ModelDownloadState()
    data class Verifying(
        val slotId: String,
        val displayName: String,
        val repoId: String,
        val currentFileName: String,
        val fileIndex: Int,
        val totalFiles: Int,
        val downloadedBytes: Long,
        val totalBytes: Long
    ) : ModelDownloadState()
    data class Paused(
        val slotId: String,
        val displayName: String,
        val downloadedBytes: Long,
        val totalBytes: Long
    ) : ModelDownloadState()
    data class Completed(
        val slotId: String,
        val displayName: String,
        val repoId: String,
        val totalBytes: Long
    ) : ModelDownloadState()
    data class Failed(
        val slotId: String,
        val displayName: String,
        val message: String
    ) : ModelDownloadState()
}

/**
 * Foreground service that downloads an Anima-Turbo bundle from ModelScope into an isolated
 * model slot (`files/models/slots/<slotId>/`), automatically reusing identical Qwen3 / LLMAdapter /
 * tokenizer files from other installed slots to save >1 GB of bandwidth, with live notification
 * progress, HTTP Range resume, and SHA-256 verification.
 */
class ModelDownloadService : Service() {

    companion object {
        private const val TAG = "DimensityAnima.DLService"
        private const val CHANNEL_ID = "anima_model_download"
        private const val NOTIF_ID = 2001

        const val ACTION_START = "com.dimensity.anima.action.START_DOWNLOAD"
        const val ACTION_PAUSE = "com.dimensity.anima.action.PAUSE_DOWNLOAD"
        const val EXTRA_REPO_ID = "extra_repo_id"
        const val EXTRA_SLOT_ID = "extra_slot_id"
        const val EXTRA_DISPLAY_NAME = "extra_display_name"

        private val _state = MutableStateFlow<ModelDownloadState>(ModelDownloadState.Idle)
        val state: StateFlow<ModelDownloadState> = _state.asStateFlow()

        fun startDownload(
            context: Context,
            repoId: String,
            slotId: String = ModelLibraryRepository.deriveSlotIdFromRepo(repoId),
            displayName: String = ModelLibraryRepository.defaultDisplayNameForRepo(repoId)
        ) {
            val intent = Intent(context, ModelDownloadService::class.java).apply {
                action = ACTION_START
                putExtra(EXTRA_REPO_ID, repoId)
                putExtra(EXTRA_SLOT_ID, ModelLibraryRepository.sanitizeSlotId(slotId))
                putExtra(EXTRA_DISPLAY_NAME, displayName)
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                context.startForegroundService(intent)
            } else {
                context.startService(intent)
            }
        }

        fun pauseDownload(context: Context) {
            val intent = Intent(context, ModelDownloadService::class.java).apply {
                action = ACTION_PAUSE
            }
            context.startService(intent)
        }
    }

    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private var downloadJob: Job? = null
    private val cancelRequested = AtomicBoolean(false)
    private var wakeLock: PowerManager.WakeLock? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        ensureNotificationChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_PAUSE -> {
                cancelRequested.set(true)
                downloadJob?.cancel()
                return START_NOT_STICKY
            }
            ACTION_START -> {
                val repoId = intent.getStringExtra(EXTRA_REPO_ID)
                    ?: ModelScopeRepository.getSavedRepoId(applicationContext)
                val slotId = intent.getStringExtra(EXTRA_SLOT_ID)
                    ?: ModelLibraryRepository.deriveSlotIdFromRepo(repoId)
                val displayName = intent.getStringExtra(EXTRA_DISPLAY_NAME)
                    ?: ModelLibraryRepository.defaultDisplayNameForRepo(repoId)

                if (downloadJob?.isActive == true) return START_NOT_STICKY
                cancelRequested.set(false)
                beginForegroundNotification("正在连接魔搭社区 ($displayName)...", 0, true)
                downloadJob = serviceScope.launch { runDownload(slotId, displayName, repoId) }
            }
        }
        return START_NOT_STICKY
    }

    private fun runDownload(slotId: String, displayName: String, repoId: String) {
        acquireWakeLock()
        var lastKnownTotal = 0L
        var lastKnownDone = 0L
        try {
            ModelLibraryRepository.migrateLegacySingleModelIfNeeded(applicationContext)
            val meta = ModelLibraryRepository.ensureSlot(applicationContext, slotId, displayName, repoId)
            val destDir = ModelLibraryRepository.slotDir(applicationContext, meta.slotId)

            _state.value = ModelDownloadState.FetchingManifest(meta.slotId, meta.displayName, repoId)
            val manifest = ModelScopeRepository.fetchManifest(repoId)
            lastKnownTotal = manifest.totalBytes

            // Restore any resolution-patched local models in THIS slot back to canonical 512x512 before hash checks
            runCatching {
                TfliteResolutionPatcher.restoreDefault512(AnimaModelInspector.inspect(destDir))
            }

            val existingBytes = ModelScopeRepository.computeExistingBytes(destDir, manifest)
            val remainingNeeded = (manifest.totalBytes - existingBytes).coerceAtLeast(0L) + 1_500_000_000L
            val freeBytes = ModelScopeRepository.getAvailableStorageBytes(applicationContext)
            if (freeBytes < remainingNeeded) {
                val msg = "手机可用空间不足！当前剩余 ${ModelScopeRepository.formatBytes(freeBytes)}，" +
                    "还需约 ${ModelScopeRepository.formatBytes(remainingNeeded)}（含缓冲空间）"
                _state.value = ModelDownloadState.Failed(meta.slotId, meta.displayName, msg)
                updateNotification("模型下载空间不足", 0, false)
                stopSelfCleanly()
                return
            }

            var completedPriorBytes = 0L
            val totalFiles = manifest.files.size
            var lastUiTickMs = 0L
            var lastSpeedBytes = existingBytes
            var lastSpeedTimeMs = SystemClock.elapsedRealtime()
            var smoothedSpeed = 0L
            var updatedAnyFile = false

            for ((index, spec) in manifest.files.withIndex()) {
                if (cancelRequested.get()) throw DownloadCancelledException()
                val baseBytesBeforeThisFile = completedPriorBytes

                val didUpdate = ModelScopeRepository.downloadFileWithResume(
                    repoId = repoId,
                    spec = spec,
                    destDir = destDir,
                    isCancelled = { cancelRequested.get() },
                    onStatusVerifying = {
                        lastKnownDone = baseBytesBeforeThisFile + spec.size
                        _state.value = ModelDownloadState.Verifying(
                            slotId = meta.slotId,
                            displayName = meta.displayName,
                            repoId = repoId,
                            currentFileName = spec.localName,
                            fileIndex = index + 1,
                            totalFiles = totalFiles,
                            downloadedBytes = lastKnownDone,
                            totalBytes = manifest.totalBytes
                        )
                        val pct = ((lastKnownDone * 100L) / manifest.totalBytes.coerceAtLeast(1L)).toInt()
                        updateNotification("校验/复用 (${index + 1}/$totalFiles): ${spec.localName}", pct, false)
                    },
                    onFileProgress = { fileDone ->
                        val globalDone = baseBytesBeforeThisFile + fileDone
                        lastKnownDone = globalDone
                        val now = SystemClock.elapsedRealtime()
                        if (now - lastUiTickMs >= 350L || fileDone == spec.size) {
                            val dtMs = (now - lastSpeedTimeMs).coerceAtLeast(1L)
                            if (dtMs >= 800L) {
                                val deltaBytes = (globalDone - lastSpeedBytes).coerceAtLeast(0L)
                                val instSpeed = (deltaBytes * 1000L) / dtMs
                                smoothedSpeed = if (smoothedSpeed == 0L) instSpeed
                                else (smoothedSpeed * 6 + instSpeed * 4) / 10
                                lastSpeedBytes = globalDone
                                lastSpeedTimeMs = now
                            }
                            lastUiTickMs = now
                            _state.value = ModelDownloadState.Downloading(
                                slotId = meta.slotId,
                                displayName = meta.displayName,
                                repoId = repoId,
                                currentFileName = spec.localName,
                                fileIndex = index + 1,
                                totalFiles = totalFiles,
                                downloadedBytes = globalDone,
                                totalBytes = manifest.totalBytes,
                                speedBytesPerSec = smoothedSpeed
                            )
                            val pct = ((globalDone * 100L) / manifest.totalBytes.coerceAtLeast(1L)).toInt()
                            val speedStr = ModelScopeRepository.formatBytes(smoothedSpeed) + "/s"
                            updateNotification(
                                "[${meta.displayName}] (${index + 1}/$totalFiles) ${spec.localName} · $speedStr",
                                pct,
                                false
                            )
                        }
                    },
                    localReuseResolver = { localName, expectedSize, expectedSha256 ->
                        ModelLibraryRepository.findReusableLocalFile(
                            context = applicationContext,
                            excludeSlotId = meta.slotId,
                            localName = localName,
                            expectedSize = expectedSize,
                            expectedSha256 = expectedSha256,
                            isCancelled = { cancelRequested.get() }
                        )
                    }
                )
                if (didUpdate) updatedAnyFile = true
                completedPriorBytes += spec.size
            }

            if (updatedAnyFile) {
                // Only invalidate compiled caches for THIS specific model slot (never touches other models!)
                Log.i(TAG, "Slot '${meta.slotId}' updated; clearing compiled caches for this slot only.")
                ModelLibraryRepository.clearAllCachesForSlot(applicationContext, meta.slotId)
            }

            // If no ready active model existed before, auto-activate this newly completed slot
            val active = ModelLibraryRepository.getActiveSlot(applicationContext)
            if (active == null || !active.pkg.isReadyForGeneration) {
                ModelLibraryRepository.setActiveSlotId(applicationContext, meta.slotId)
            }

            _state.value = ModelDownloadState.Completed(meta.slotId, meta.displayName, repoId, manifest.totalBytes)
            showCompletionNotification("模型「${meta.displayName}」已就绪，可切换使用或预编译分辨率！")
            Log.i(TAG, "ModelScope download completed cleanly for slot=${meta.slotId}: $repoId")
        } catch (c: DownloadCancelledException) {
            Log.i(TAG, "Download paused by user at $lastKnownDone / $lastKnownTotal")
            _state.value = ModelDownloadState.Paused(slotId, displayName, lastKnownDone, lastKnownTotal)
        } catch (t: Throwable) {
            Log.e(TAG, "ModelScope download failed for slot=$slotId", t)
            _state.value = ModelDownloadState.Failed(slotId, displayName, "${t.javaClass.simpleName}: ${t.message}")
            showCompletionNotification("模型「$displayName」下载中断: ${t.message}")
        } finally {
            releaseWakeLock()
            stopSelfCleanly()
        }
    }

    private fun acquireWakeLock() {
        runCatching {
            val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
            wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "DimensityAnima:ModelDownload").apply {
                acquire(60 * 60 * 1000L)
            }
        }
    }

    private fun releaseWakeLock() {
        runCatching {
            if (wakeLock?.isHeld == true) wakeLock?.release()
            wakeLock = null
        }
    }

    private fun ensureNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val nm = getSystemService(NotificationManager::class.java)
            val channel = NotificationChannel(
                CHANNEL_ID,
                "Anima 模型下载进度",
                NotificationManager.IMPORTANCE_LOW
            )
            nm.createNotificationChannel(channel)
        }
    }

    private fun buildNotification(text: String, progress: Int, indeterminate: Boolean): Notification {
        val openIntent = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java).apply {
                flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
            },
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(R.mipmap.ic_launcher)
            .setContentTitle("Dimensity Anima NPU · 模型下载")
            .setContentText(text)
            .setContentIntent(openIntent)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setProgress(100, progress.coerceIn(0, 100), indeterminate)
            .build()
    }

    private fun beginForegroundNotification(text: String, progress: Int, indeterminate: Boolean) {
        val notif = buildNotification(text, progress, indeterminate)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(NOTIF_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
        } else {
            startForeground(NOTIF_ID, notif)
        }
    }

    private fun updateNotification(text: String, progress: Int, indeterminate: Boolean) {
        val nm = getSystemService(NotificationManager::class.java)
        nm.notify(NOTIF_ID, buildNotification(text, progress, indeterminate))
    }

    private fun showCompletionNotification(text: String) {
        val nm = getSystemService(NotificationManager::class.java)
        val openIntent = PendingIntent.getActivity(
            this,
            1,
            Intent(this, MainActivity::class.java).apply {
                flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
            },
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        val notif = NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(R.mipmap.ic_launcher)
            .setContentTitle("Dimensity Anima NPU")
            .setContentText(text)
            .setContentIntent(openIntent)
            .setAutoCancel(true)
            .build()
        nm.notify(NOTIF_ID + 1, notif)
    }

    private fun stopSelfCleanly() {
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    override fun onDestroy() {
        cancelRequested.set(true)
        releaseWakeLock()
        serviceScope.cancel()
        super.onDestroy()
    }
}
