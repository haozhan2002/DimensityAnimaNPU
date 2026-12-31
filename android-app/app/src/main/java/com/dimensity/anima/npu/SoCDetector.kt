package com.dimensity.anima.npu

import android.app.ActivityManager
import android.content.Context
import android.os.Build
import com.google.ai.edge.litert.NpuCompatibilityChecker
import java.io.File

enum class DimensityTier(
    val displayName: String,
    val socTag: String,
    val npuName: String,
    val supportLevel: String,
    val isInLiteRtMtkCompilerList: Boolean
) {
    DIMENSITY_9500(
        "天玑 9500 (MT6993)", "MT6993", "MediaTek NPU 990",
        "主力支持", true
    ),
    DIMENSITY_9400_SERIES(
        "天玑 9400 / 9400+ (MT6991)", "MT6991", "MediaTek NPU 890",
        "已真机验证", true
    ),
    DIMENSITY_9300_SERIES(
        "天玑 9300 / 9300+ / 9400e (MT6989)", "MT6989", "MediaTek NPU 790",
        "开放测试 (推荐先跑 NPU 压测)", true
    ),
    DIMENSITY_8400_SERIES(
        "天玑 8400 (MT6899)", "MT6899", "MediaTek NPU 880",
        "开放测试 (NPU 8系架构)", true
    ),
    DIMENSITY_8300_SERIES(
        "天玑 8300 / 8350 (MT6897)", "MT6897", "MediaTek APU 780",
        "开放测试 (建议 12GB+ 内存)", true
    ),
    DIMENSITY_9200_SERIES(
        "天玑 9200 / 9200+ (MT6985)", "MT6985", "MediaTek APU 690",
        "实验性支持 (依赖系统 Neuron 驱动)", true
    ),
    DIMENSITY_9000_SERIES(
        "天玑 9000 / 9000+ (MT6983)", "MT6983", "MediaTek APU 590",
        "实验性支持 (依赖系统 Neuron 驱动)", true
    ),
    DIMENSITY_8200_7300_SERIES(
        "天玑 8200 / 8100 / 7300 / 7200 系列", "MT68XX", "MediaTek APU",
        "实验性支持 (请先跑 NPU 压测确认)", true
    ),
    OTHER_MEDIATEK(
        "其他联发科天玑平台", "MTK_GENERIC", "MediaTek APU/NPU",
        "实验性支持 (请先跑 NPU 压测确认)", false
    ),
    NON_MEDIATEK(
        "非联发科平台", "NON_MTK", "无联发科 NPU (GPU/CPU)",
        "仅限回退测试", false
    )
}

data class DeviceNpuInfo(
    val brand: String,
    val model: String,
    val androidVersion: String,
    val apiLevel: Int,
    val socManufacturer: String,
    val socModel: String,
    val boardPlatform: String,
    val hardware: String,
    val tier: DimensityTier,
    val totalRamGb: Double,
    val availRamGb: Double,
    val recommendSequentialDiT: Boolean,
    val liteRtMediatekSupported: Boolean,
    val bundledPlugins: List<String>,
    val vendorNeuronLibs: List<String>
) {
    fun toDiagnosticReport(): String = buildString {
        appendLine("=== 设备与天玑 NPU 硬件画像 ===")
        appendLine("设备型号: $brand $model (Android $androidVersion / API $apiLevel)")
        appendLine("芯片识别: ${tier.displayName} | ${tier.npuName}")
        appendLine("支持分级: ${tier.supportLevel}")
        appendLine("SoC 属性: manufacturer=$socManufacturer, socModel=$socModel, platform=$boardPlatform, hw=$hardware")
        appendLine(
            "内存状态: 可用 %.2f GB / 总计 %.2f GB (建议顺序分段加载 DiT: %s)".format(
                availRamGb,
                totalRamGb,
                if (recommendSequentialDiT) "是 (可用内存安全防 OOM)" else "否 (大可用内存可整图常驻)"
            )
        )
        appendLine("LiteRT NpuCompatibilityChecker.Mediatek: $liteRtMediatekSupported")
        appendLine("APK 内置 LiteRT MediaTek 插件 (${bundledPlugins.size}):")
        if (bundledPlugins.isEmpty()) {
            appendLine("  [警告] 未在 nativeLibraryDir 发现 libLiteRt*_MediaTek.so")
        } else {
            bundledPlugins.forEach { appendLine("  - $it") }
        }
        appendLine("系统分区联发科 Neuron/APU 驱动库 (${vendorNeuronLibs.size}):")
        if (vendorNeuronLibs.isEmpty()) {
            appendLine("  (受应用沙箱或 SELinux 限制不可列出目录，仍可由系统链接器加载)")
        } else {
            vendorNeuronLibs.take(16).forEach { appendLine("  - $it") }
            if (vendorNeuronLibs.size > 16) {
                appendLine("  ... 共 ${vendorNeuronLibs.size} 个库")
            }
        }
    }
}

object SoCDetector {

    fun detect(context: Context): DeviceNpuInfo {
        val socManuf = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) Build.SOC_MANUFACTURER else ""
        val socModel = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) Build.SOC_MODEL else ""
        val roSocModel = getSystemProperty("ro.soc.model")
        val roBoardPlatform = getSystemProperty("ro.board.platform")
        val roHardware = getSystemProperty("ro.hardware")
        val roMtkPlatform = getSystemProperty("ro.mediatek.platform")

        val effectiveSoc = listOf(socModel, roSocModel, roBoardPlatform, roMtkPlatform, Build.HARDWARE)
            .firstOrNull { it.isNotBlank() && it != "unknown" }
            ?: Build.HARDWARE

        val fingerprint = listOf(
            socManuf, socModel, roSocModel, roBoardPlatform, roHardware, roMtkPlatform, Build.HARDWARE, Build.BOARD
        ).joinToString(" ").uppercase()

        val tier = when {
            fingerprint.contains("MT6993") || fingerprint.contains("9500") ->
                DimensityTier.DIMENSITY_9500
            fingerprint.contains("MT6991") || (fingerprint.contains("9400") && !fingerprint.contains("9400E")) ->
                DimensityTier.DIMENSITY_9400_SERIES
            fingerprint.contains("MT6989") || fingerprint.contains("9300") || fingerprint.contains("9400E") ->
                DimensityTier.DIMENSITY_9300_SERIES
            fingerprint.contains("MT6899") || fingerprint.contains("8400") ->
                DimensityTier.DIMENSITY_8400_SERIES
            fingerprint.contains("MT6897") || fingerprint.contains("8300") || fingerprint.contains("8350") ->
                DimensityTier.DIMENSITY_8300_SERIES
            fingerprint.contains("MT6985") || fingerprint.contains("9200") ->
                DimensityTier.DIMENSITY_9200_SERIES
            fingerprint.contains("MT6983") || fingerprint.contains("9000") ->
                DimensityTier.DIMENSITY_9000_SERIES
            listOf("MT6895", "MT6893", "MT6886", "MT6879", "MT6878", "MT6877", "MT8188", "MT8189").any {
                fingerprint.contains(it)
            } -> DimensityTier.DIMENSITY_8200_7300_SERIES
            fingerprint.contains("MEDIATEK") || fingerprint.contains("MT68") || fingerprint.contains("MT69") || fingerprint.contains("MT8") ->
                DimensityTier.OTHER_MEDIATEK
            else -> DimensityTier.NON_MEDIATEK
        }

        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val memInfo = ActivityManager.MemoryInfo()
        am.getMemoryInfo(memInfo)
        val totalRamGb = memInfo.totalMem.toDouble() / (1024.0 * 1024.0 * 1024.0)
        val availRamGb = memInfo.availMem.toDouble() / (1024.0 * 1024.0 * 1024.0)

        val liteRtSupported = runCatching {
            NpuCompatibilityChecker.Mediatek.isDeviceSupported()
        }.getOrDefault(false)

        val nativeLibDir = File(context.applicationInfo.nativeLibraryDir)
        val bundledPlugins = nativeLibDir.listFiles()
            ?.map { it.name }
            ?.filter { it.contains("LiteRt", ignoreCase = true) || it.contains("MediaTek", ignoreCase = true) }
            ?.sorted()
            ?: emptyList()

        val vendorNeuronLibs = scanVendorNeuronLibs()

        return DeviceNpuInfo(
            brand = Build.BRAND,
            model = Build.MODEL,
            androidVersion = Build.VERSION.RELEASE,
            apiLevel = Build.VERSION.SDK_INT,
            socManufacturer = socManuf.ifBlank { "unknown" },
            socModel = effectiveSoc,
            boardPlatform = roBoardPlatform.ifBlank { Build.BOARD },
            hardware = roHardware.ifBlank { Build.HARDWARE },
            tier = tier,
            totalRamGb = totalRamGb,
            availRamGb = availRamGb,
            recommendSequentialDiT = totalRamGb < 18.0 || availRamGb < 7.0,
            liteRtMediatekSupported = liteRtSupported,
            bundledPlugins = bundledPlugins,
            vendorNeuronLibs = vendorNeuronLibs
        )
    }

    private fun scanVendorNeuronLibs(): List<String> {
        val searchDirs = listOf(
            "/system_ext/lib64",
            "/vendor/lib64",
            "/odm/lib64",
            "/system/lib64"
        )
        val found = mutableListOf<String>()
        for (dirPath in searchDirs) {
            val dir = File(dirPath)
            val entries = runCatching { dir.list() }.getOrNull() ?: continue
            for (name in entries) {
                val lower = name.lowercase()
                if (lower.contains("neuron") || lower.contains("apuware") || lower.contains("mvpu")) {
                    found.add("$dirPath/$name")
                }
            }
        }
        return found.sorted()
    }

    private fun getSystemProperty(key: String): String {
        return runCatching {
            val cls = Class.forName("android.os.SystemProperties")
            val method = cls.getMethod("get", String::class.java, String::class.java)
            (method.invoke(null, key, "") as? String).orEmpty()
        }.getOrDefault("")
    }
}
