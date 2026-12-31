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
import com.dimensity.anima.pipeline.AnimaModelInspector
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean

sealed class ModelDownloadState {
    object Idle : ModelDownloadState()
    data class FetchingManifest(val repoId: String) : ModelDownloadState()
    data class Downloading(
        val repoId: String,
        val currentFileName: String,
        val fileIndex: Int,
        val totalFiles: Int,
        val downloadedBytes: Long,
        val totalBytes: Long,
        val speedBytesPerSec: Long
    ) : ModelDownloadState()
    data class Verifying(
        val repoId: String,
        val currentFileName: String,
        val fileIndex: Int,
        val totalFiles: Int,
        val downloadedBytes: Long,
        val totalBytes: Long
    ) : ModelDownloadState()
    data class Paused(val downloadedBytes: Long, val totalBytes: Long) : ModelDownloadState()
    data class Completed(val repoId: String, val totalBytes: Long) : ModelDownloadState()
    data class Failed(val message: String) : ModelDownloadState()
}

/**
 * Foreground service that downloads the 4.66 GB Anima-Turbo bundle from ModelScope
 * reliably even when the screen turns off, with live notification progress,
 * HTTP Range resume, and SHA-256 verification.
 */
class ModelDownloadService : Service() {

    companion object {
        private const val TAG = "DimensityAnima.DLService"
        private const val CHANNEL_ID = "anima_model_download"
        private const val NOTIF_ID = 2001

        const val ACTION_START = "com.dimensity.anima.action.START_DOWNLOAD"
        const val ACTION_PAUSE = "com.dimensity.anima.action.PAUSE_DOWNLOAD"
        const val EXTRA_REPO_ID = "extra_repo_id"

        private val _state = MutableStateFlow<ModelDownloadState>(ModelDownloadState.Idle)
        val state: StateFlow<ModelDownloadState> = _state.asStateFlow()

        fun startDownload(context: Context, repoId: String) {
            val intent = Intent(context, ModelDownloadService::class.java).apply {
                action = ACTION_START
                putExtra(EXTRA_REPO_ID, repoId)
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
                if (downloadJob?.isActive == true) return START_NOT_STICKY
                cancelRequested.set(false)
                beginForegroundNotification("正在连接魔搭社区 ($repoId)...", 0, true)
                downloadJob = serviceScope.launch { runDownload(repoId) }
            }
        }
        return START_NOT_STICKY
    }

    private fun runDownload(repoId: String) {
        acquireWakeLock()
        var lastKnownTotal = 0L
        var lastKnownDone = 0L
        try {
            _state.value = ModelDownloadState.FetchingManifest(repoId)
            val manifest = ModelScopeRepository.fetchManifest(repoId)
            lastKnownTotal = manifest.totalBytes

            val destDir = AnimaModelInspector.defaultModelDir(applicationContext)
            // Restore any resolution-patched local models back to canonical 512x512 before hash/resume checks
            runCatching {
                com.dimensity.anima.pipeline.TfliteResolutionPatcher.restoreDefault512(
                    AnimaModelInspector.inspect(destDir)
                )
            }
            val existingBytes = ModelScopeRepository.computeExistingBytes(destDir, manifest)
            val remainingNeeded = (manifest.totalBytes - existingBytes).coerceAtLeast(0L) +
                (3_500_000_000L) // Reserve ~3.5 GB for on-device NPU compiled cache
            val freeBytes = ModelScopeRepository.getAvailableStorageBytes(applicationContext)
            if (freeBytes < remainingNeeded) {
                val msg = "手机可用空间不足！当前剩余 ${ModelScopeRepository.formatBytes(freeBytes)}，" +
                    "还需约 ${ModelScopeRepository.formatBytes(remainingNeeded)}（含 NPU 编译缓存）"
                _state.value = ModelDownloadState.Failed(msg)
                updateNotification("模型下载空间不足", 0, false)
                stopSelfCleanly()
                return
            }

            var completedPriorBytes = 0L
            // Pre-sum sizes for deterministic global progress bar
            val totalFiles = manifest.files.size
            var lastUiTickMs = 0L
            var lastSpeedBytes = existingBytes
            var lastSpeedTimeMs = SystemClock.elapsedRealtime()
            var smoothedSpeed = 0L

            // Save manifest.json locally too so offline verification knows exact hashes
            var updatedAnyFile = false
            for ((index, spec) in manifest.files.withIndex()) {
                if (cancelRequested.get()) throw DownloadCancelledException()
                val baseBytesBeforeThisFile = completedPriorBytes

                val didDownload = ModelScopeRepository.downloadFileWithResume(
                    repoId = repoId,
                    spec = spec,
                    destDir = destDir,
                    isCancelled = { cancelRequested.get() },
                    onStatusVerifying = {
                        lastKnownDone = baseBytesBeforeThisFile + spec.size
                        _state.value = ModelDownloadState.Verifying(
                            repoId = repoId,
                            currentFileName = spec.localName,
                            fileIndex = index + 1,
                            totalFiles = totalFiles,
                            downloadedBytes = lastKnownDone,
                            totalBytes = manifest.totalBytes
                        )
                        val pct = ((lastKnownDone * 100L) / manifest.totalBytes.coerceAtLeast(1L)).toInt()
                        updateNotification("正在校验 SHA-256 (${index + 1}/$totalFiles): ${spec.localName}", pct, false)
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
                                "(${index + 1}/$totalFiles) ${spec.localName} · $speedStr",
                                pct,
                                false
                            )
                        }
                    }
                )
                if (didDownload) updatedAnyFile = true
                completedPriorBytes += spec.size
            }

            if (updatedAnyFile) {
                // Invalidate stale NPU/GPU compiled bytecode whenever model weights are updated (e.g. v1.1 -> v1.2)
                Log.i(TAG, "Model weights updated; clearing old NPU/GPU compiled cache.")
                ModelScopeRepository.clearNpuAndGpuCaches(applicationContext)
            }

            _state.value = ModelDownloadState.Completed(repoId, manifest.totalBytes)
            showCompletionNotification("Anima-Turbo 模型包下载完成，可开始天玑 NPU 本地生图！")
            Log.i(TAG, "ModelScope download completed cleanly: $repoId")
        } catch (c: DownloadCancelledException) {
            Log.i(TAG, "Download paused by user at $lastKnownDone / $lastKnownTotal")
            _state.value = ModelDownloadState.Paused(lastKnownDone, lastKnownTotal)
        } catch (t: Throwable) {
            Log.e(TAG, "ModelScope download failed", t)
            _state.value = ModelDownloadState.Failed("${t.javaClass.simpleName}: ${t.message}")
            showCompletionNotification("模型下载中断: ${t.message}")
        } finally {
            releaseWakeLock()
            stopSelfCleanly()
        }
    }

    private fun acquireWakeLock() {
        runCatching {
            val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
            wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "DimensityAnima:ModelDownload").apply {
                acquire(60 * 60 * 1000L) // max 1 hour safety timeout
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
            Intent(this, MainActivity::class.java),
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
