package com.dimensity.anima

import android.Manifest
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.OpenableColumns
import android.util.Log
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.view.WindowManager
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import androidx.recyclerview.widget.LinearLayoutManager
import com.dimensity.anima.databinding.ActivityMainBinding
import com.dimensity.anima.download.ModelDownloadService
import com.dimensity.anima.download.ModelDownloadState
import com.dimensity.anima.download.ModelScopeRepository
import com.dimensity.anima.models.CompiledResolutionCache
import com.dimensity.anima.models.ModelLibraryRepository
import com.dimensity.anima.models.ModelSlotInfo
import com.dimensity.anima.npu.DeviceNpuInfo
import com.dimensity.anima.npu.DimensityTier
import com.dimensity.anima.npu.LiteRtNpuEngine
import com.dimensity.anima.npu.NpuBenchmarkRunner
import com.dimensity.anima.npu.SoCDetector
import com.dimensity.anima.pipeline.AnimaGenerationParams
import com.dimensity.anima.pipeline.AnimaModelInspector
import com.dimensity.anima.pipeline.AnimaModelPackage
import com.dimensity.anima.pipeline.AnimaPipeline
import com.dimensity.anima.pipeline.AnimaResolution
import com.dimensity.anima.pipeline.TfliteResolutionPatcher
import com.dimensity.anima.pipeline.Wan21VaeHelper
import com.dimensity.anima.storage.GeneratedImageRecord
import com.dimensity.anima.storage.GenerationPreset
import com.dimensity.anima.storage.HistoryAdapter
import com.dimensity.anima.storage.HistoryRepository
import com.dimensity.anima.storage.PresetRepository
import com.dimensity.anima.tags.PromptTokenParser
import com.dimensity.anima.tags.TagAutocompleteHelper
import com.dimensity.anima.tags.TagBrowserDialog
import com.dimensity.anima.tags.TagRepository
import com.google.android.material.button.MaterialButton
import com.google.android.material.card.MaterialCardView
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.google.android.material.tabs.TabLayout
import com.google.android.material.textfield.TextInputEditText
import com.google.android.material.textfield.TextInputLayout
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import kotlin.random.Random

class MainActivity : AppCompatActivity() {

    companion object {
        private const val TAG = "DimensityAnima"
        private const val PREFS_UI = "dimensity_anima_ui"
        private const val KEY_RANDOM_SEED = "random_seed_enabled"
        private const val KEY_SELECTED_W = "selected_width"
        private const val KEY_SELECTED_H = "selected_height"

        private const val TAB_GEN = 0
        private const val TAB_HISTORY = 1
        private const val TAB_MODELS = 2
        private const val TAB_BENCH = 3
    }

    private lateinit var binding: ActivityMainBinding
    private lateinit var npuEngine: LiteRtNpuEngine
    private lateinit var deviceInfo: DeviceNpuInfo
    private lateinit var historyAdapter: HistoryAdapter
    private lateinit var promptAutoHelper: TagAutocompleteHelper
    private lateinit var negAutoHelper: TagAutocompleteHelper
    private var allModelSlots: List<ModelSlotInfo> = emptyList()
    private var activeModelSlot: ModelSlotInfo? = null
    private var currentModelPkg: AnimaModelPackage? = null
    private var lastGeneratedBitmap: Bitmap? = null
    private var activeJob: Job? = null
    private var precompileJob: Job? = null
    private var pendingDownloadRequest: Triple<String, String, String>? = null
    private var pendingCsvMergeMode: Boolean = true
    private var selectedWidth: Int = 512
    private var selectedHeight: Int = 512

    private val pickTagCsvLauncher = registerForActivityResult(
        ActivityResultContracts.OpenDocument()
    ) { uri: Uri? ->
        if (uri != null) {
            importCustomTagCsv(uri, pendingCsvMergeMode)
        }
    }

    private val requestNotifPerm = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { _ ->
        val req = pendingDownloadRequest ?: return@registerForActivityResult
        pendingDownloadRequest = null
        launchModelDownload(req.first, req.second, req.third)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setupEdgeToEdge()

        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)
        applySystemBarInsets()

        npuEngine = LiteRtNpuEngine(applicationContext)
        deviceInfo = SoCDetector.detect(applicationContext)

        setupTabs()
        setupDeviceHeader()
        setupAnimaPanel()
        setupHistoryPanel()
        setupModelManagerPanel()
        setupBenchPanel()
        observeDownloadState()
        refreshModelPackage()
        refreshHistoryList()

        // Allow automated ADB launch for headless debugging:
        //   `--ez auto_bench true` or `--ez auto_generate true` or `--ez auto_verify_manifest true`
        when {
            intent?.getBooleanExtra("auto_bench", false) == true -> {
                binding.tabLayout.getTabAt(TAB_BENCH)?.select()
                runNpuBenchmarks()
            }
            intent?.getBooleanExtra("auto_generate", false) == true -> {
                intent.getStringExtra("prompt")?.let { promptAutoHelper.setTextSilently(it) }
                intent.getStringExtra("neg_prompt")?.let { negAutoHelper.setTextSilently(it) }
                if (intent.hasExtra("width") && intent.hasExtra("height")) {
                    setSelectedResolution(
                        intent.getIntExtra("width", 512),
                        intent.getIntExtra("height", 512),
                        persist = false
                    )
                }
                if (intent.hasExtra("steps")) binding.etSteps.setText(intent.getIntExtra("steps", 8).toString())
                if (intent.hasExtra("cfg")) binding.etCfg.setText(intent.getFloatExtra("cfg", 1.0f).toString())
                val explicitSeed = intent.hasExtra("seed")
                if (explicitSeed) {
                    binding.etSeed.setText(intent.getLongExtra("seed", 42L).toString())
                }
                if (intent.hasExtra("sequential")) binding.swSequentialDit.isChecked = intent.getBooleanExtra("sequential", true)
                if (intent.hasExtra("strict_npu")) binding.swStrictNpu.isChecked = intent.getBooleanExtra("strict_npu", false)
                binding.tabLayout.getTabAt(TAB_GEN)?.select()
                startAnimaGeneration(forceFixedSeed = explicitSeed)
            }
            intent?.getBooleanExtra("auto_verify_manifest", false) == true -> {
                binding.tabLayout.getTabAt(TAB_MODELS)?.select()
                activeModelSlot?.let { verifySlotAgainstManifest(it) }
            }
        }
    }

    private fun setupEdgeToEdge() {
        WindowCompat.setDecorFitsSystemWindows(window, false)
        val controller = WindowInsetsControllerCompat(window, window.decorView)
        controller.isAppearanceLightStatusBars = false
        controller.isAppearanceLightNavigationBars = false
    }

    private fun applySystemBarInsets() {
        val headerBaseTop = binding.headerContainer.paddingTop
        val headerBaseLeft = binding.headerContainer.paddingLeft
        val headerBaseRight = binding.headerContainer.paddingRight
        val headerBaseBottom = binding.headerContainer.paddingBottom

        ViewCompat.setOnApplyWindowInsetsListener(binding.rootContainer) { _, windowInsets ->
            val sysBars = windowInsets.getInsets(
                WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout()
            )
            val ime = windowInsets.getInsets(WindowInsetsCompat.Type.ime())
            binding.headerContainer.setPadding(
                headerBaseLeft + sysBars.left,
                headerBaseTop + sysBars.top,
                headerBaseRight + sysBars.right,
                headerBaseBottom
            )
            binding.contentContainer.setPadding(
                sysBars.left,
                0,
                sysBars.right,
                maxOf(sysBars.bottom, ime.bottom)
            )
            windowInsets
        }
        ViewCompat.requestApplyInsets(binding.rootContainer)
    }

    private fun setupTabs() {
        binding.tabLayout.addTab(binding.tabLayout.newTab().setText(R.string.tab_anima_gen))
        binding.tabLayout.addTab(binding.tabLayout.newTab().setText(R.string.tab_history))
        binding.tabLayout.addTab(binding.tabLayout.newTab().setText(R.string.tab_model_mgr))
        binding.tabLayout.addTab(binding.tabLayout.newTab().setText(R.string.tab_npu_bench))
        binding.tabLayout.addOnTabSelectedListener(object : TabLayout.OnTabSelectedListener {
            override fun onTabSelected(tab: TabLayout.Tab) {
                binding.panelAnimaGen.visibility = if (tab.position == TAB_GEN) View.VISIBLE else View.GONE
                binding.panelHistory.visibility = if (tab.position == TAB_HISTORY) View.VISIBLE else View.GONE
                binding.panelModelManager.visibility = if (tab.position == TAB_MODELS) View.VISIBLE else View.GONE
                binding.panelNpuBench.visibility = if (tab.position == TAB_BENCH) View.VISIBLE else View.GONE
                when (tab.position) {
                    TAB_HISTORY -> refreshHistoryList()
                    TAB_MODELS -> refreshModelPackage()
                }
            }
            override fun onTabUnselected(tab: TabLayout.Tab) = Unit
            override fun onTabReselected(tab: TabLayout.Tab) = Unit
        })
    }

    private fun setupDeviceHeader() {
        binding.tvSocBadge.text = "${deviceInfo.tier.displayName} · ${deviceInfo.tier.npuName} · " +
            "%.1f GB RAM".format(deviceInfo.totalRamGb)
        binding.swSequentialDit.isChecked = deviceInfo.recommendSequentialDiT
        val report = deviceInfo.toDiagnosticReport()
        binding.tvBenchLog.text = report
        Log.i(TAG, report)

        binding.btnAbout.setOnClickListener { showAboutDialog() }
    }

    private fun setupAnimaPanel() {
        val uiPrefs = getSharedPreferences(PREFS_UI, Context.MODE_PRIVATE)
        binding.swRandomSeed.isChecked = uiPrefs.getBoolean(KEY_RANDOM_SEED, true)
        binding.swRandomSeed.setOnCheckedChangeListener { _, isChecked ->
            uiPrefs.edit().putBoolean(KEY_RANDOM_SEED, isChecked).apply()
        }

        binding.btnSelectActiveModel.setOnClickListener { showActiveModelPickerDialog() }
        setSelectedResolution(
            uiPrefs.getInt(KEY_SELECTED_W, 512),
            uiPrefs.getInt(KEY_SELECTED_H, 512),
            persist = false
        )
        binding.btnSelectResolution.setOnClickListener { showResolutionPickerDialog() }

        binding.btnGoDownloadModels.setOnClickListener {
            binding.tabLayout.getTabAt(TAB_MODELS)?.select()
        }

        // Parameter Presets
        binding.btnLoadPreset.setOnClickListener { showLoadPresetDialog() }
        binding.btnSavePreset.setOnClickListener { showSavePresetDialog() }
        binding.btnManagePresets.setOnClickListener { showManagePresetsDialog() }

        // Offline Bilingual Tag Autocomplete (150k+ Danbooru + Anima) & Category Browser
        setupTagAutocomplete()

        binding.btnPreset6.setOnClickListener { binding.etSteps.setText("6") }
        binding.btnPreset8.setOnClickListener { binding.etSteps.setText("8") }
        binding.btnPreset12.setOnClickListener { binding.etSteps.setText("12") }
        binding.btnRandomSeed.setOnClickListener {
            binding.etSeed.setText(Random.nextLong(1L, 999_999_999L).toString())
        }

        binding.btnGenerate.setOnClickListener {
            if (activeJob?.isActive == true) {
                activeJob?.cancel()
                binding.btnGenerate.text = "开始天玑 NPU 生图"
                return@setOnClickListener
            }
            startAnimaGeneration(forceFixedSeed = false)
        }

        binding.btnSaveImage.setOnClickListener {
            val bmp = lastGeneratedBitmap ?: return@setOnClickListener
            saveBitmapToSystemGallery(bmp)
        }

        binding.btnShareImage.setOnClickListener {
            val bmp = lastGeneratedBitmap ?: return@setOnClickListener
            lifecycleScope.launch(Dispatchers.IO) {
                val outFile = File(getExternalFilesDir(null), "last_output.png")
                FileOutputStream(outFile).use { fos ->
                    bmp.compress(Bitmap.CompressFormat.PNG, 100, fos)
                }
                withContext(Dispatchers.Main) { shareImageFile(outFile) }
            }
        }
    }

    private fun updateActiveModelButton() {
        val slot = activeModelSlot
        binding.btnSelectActiveModel.text = if (slot == null) {
            "未安装模型（点击前往下载） ▾"
        } else {
            val statusSuffix = if (slot.pkg.isReadyForGeneration) {
                val cnt = slot.compiledCaches.count { it.isComplete }
                if (cnt > 0) " (${cnt}个已编译分辨率)" else " (已就绪)"
            } else {
                " (未完整)"
            }
            "${slot.meta.displayName}$statusSuffix ▾"
        }
        setSelectedResolution(selectedWidth, selectedHeight, persist = false)
    }

    private fun showActiveModelPickerDialog() {
        val slots = allModelSlots
        if (slots.isEmpty()) {
            binding.tabLayout.getTabAt(TAB_MODELS)?.select()
            Toast.makeText(this, "尚未安装模型，请先在「模型管理」添加或下载", Toast.LENGTH_SHORT).show()
            return
        }
        val labels = (slots.map { s ->
            val mark = if (s.isActive) "✓ " else ""
            val state = if (s.pkg.isReadyForGeneration) {
                "已编译 ${s.compiledCaches.count { it.isComplete }} 个分辨率"
            } else {
                "权重未完整"
            }
            "$mark${s.meta.displayName}  ($state)"
        } + listOf("+ 前往「模型管理」添加或管理更多模型")).toTypedArray()

        MaterialAlertDialogBuilder(this)
            .setTitle("切换当前生图模型 (${slots.size} 个)")
            .setItems(labels) { _, which ->
                if (which < slots.size) {
                    val chosen = slots[which]
                    ModelLibraryRepository.setActiveSlotId(applicationContext, chosen.meta.slotId)
                    refreshModelPackage()
                    Toast.makeText(this, "已切换当前模型：${chosen.meta.displayName}", Toast.LENGTH_SHORT).show()
                } else {
                    binding.tabLayout.getTabAt(TAB_MODELS)?.select()
                }
            }
            .setNegativeButton("取消", null)
            .show()
    }

    private fun setSelectedResolution(w: Int, h: Int, persist: Boolean = true) {
        selectedWidth = TfliteResolutionPatcher.alignDimension(w)
        selectedHeight = TfliteResolutionPatcher.alignDimension(h)
        if (persist) {
            getSharedPreferences(PREFS_UI, Context.MODE_PRIVATE).edit()
                .putInt(KEY_SELECTED_W, selectedWidth)
                .putInt(KEY_SELECTED_H, selectedHeight)
                .apply()
        }
        val matched = AnimaResolution.entries.find { it.width == selectedWidth && it.height == selectedHeight }
        val tokens = (selectedWidth / 16) * (selectedHeight / 16)
        val compiledMark = if (activeModelSlot?.compiledSeqLens?.contains(tokens) == true) "⚡ " else ""
        binding.btnSelectResolution.text = if (matched != null) {
            "$compiledMark${matched.label} ▾"
        } else {
            "$compiledMark${selectedWidth}×${selectedHeight} (自定义 · $tokens tok) ▾"
        }
    }

    private fun showResolutionPickerDialog() {
        val presets = AnimaResolution.entries
        val compiledSet = activeModelSlot?.compiledSeqLens ?: emptySet()
        val labels = (presets.map { r ->
            val tag = if (r.numTokens in compiledSet) " ⚡已编译" else ""
            "${r.label}$tag"
        } + listOf("自定义宽高 (16的倍数 · 512~1216)")).toTypedArray()
        MaterialAlertDialogBuilder(this)
            .setTitle("选择分辨率（⚡ 表示当前模型已有编译缓存）")
            .setItems(labels) { _, which ->
                if (which < presets.size) {
                    val r = presets[which]
                    setSelectedResolution(r.width, r.height)
                    val tip = if (r.numTokens in compiledSet) {
                        "已切换至 ${r.width}×${r.height}（⚡ 命中当前模型编译缓存，直接热启动）"
                    } else {
                        "已切换至 ${r.width}×${r.height}（首次使用该像素量会自动 NPU 编译并缓存，之后秒切）"
                    }
                    Toast.makeText(this, tip, Toast.LENGTH_LONG).show()
                } else {
                    showCustomResolutionDialog()
                }
            }
            .setNegativeButton("取消", null)
            .show()
    }

    private fun showCustomResolutionDialog() {
        val density = resources.displayMetrics.density
        val pad = (18 * density).toInt()
        val container = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, pad / 2, pad, 0)
        }
        val wLayout = TextInputLayout(this).apply { hint = "宽度 Width (512~1216，自动对齐16倍数)" }
        val etW = TextInputEditText(this).apply {
            inputType = android.text.InputType.TYPE_CLASS_NUMBER
            setText(selectedWidth.toString())
        }
        wLayout.addView(etW)

        val hLayout = TextInputLayout(this).apply {
            hint = "高度 Height (512~1216，自动对齐16倍数)"
            setPadding(0, (8 * density).toInt(), 0, 0)
        }
        val etH = TextInputEditText(this).apply {
            inputType = android.text.InputType.TYPE_CLASS_NUMBER
            setText(selectedHeight.toString())
        }
        hLayout.addView(etH)

        container.addView(wLayout)
        container.addView(hLayout)

        MaterialAlertDialogBuilder(this)
            .setTitle("自定义生成分辨率")
            .setMessage("提示：同总像素数（如 512×768 与 768×512）完全共享 DiT NPU 编译缓存；每个不同像素数首次运行会自动编一次缓存（约占 3.4GB）。")
            .setView(container)
            .setNegativeButton("取消", null)
            .setPositiveButton("确定") { _, _ ->
                val rawW = etW.text?.toString()?.toIntOrNull() ?: selectedWidth
                val rawH = etH.text?.toString()?.toIntOrNull() ?: selectedHeight
                setSelectedResolution(rawW, rawH)
                Toast.makeText(this, "已设为 ${selectedWidth}×${selectedHeight}", Toast.LENGTH_SHORT).show()
            }
            .show()
    }

    // -------------------------------------------------------------------------
    // Parameter Presets (Save / Load / Delete)
    // -------------------------------------------------------------------------
    private fun showLoadPresetDialog() {
        val presets = PresetRepository.listPresets(applicationContext)
        if (presets.isEmpty()) {
            Toast.makeText(this, "暂无保存的预设，请先点击「存为预设」", Toast.LENGTH_SHORT).show()
            return
        }
        val labels = presets.map { p ->
            val seedDesc = if (p.randomSeed) "每次随机" else "固定Seed ${p.seed}"
            "${p.name}\n${p.width}×${p.height} · ${p.steps}步 · CFG ${p.cfgScale} · $seedDesc"
        }.toTypedArray()

        MaterialAlertDialogBuilder(this)
            .setTitle("选择参数预设 (${presets.size})")
            .setItems(labels) { _, which ->
                applyPreset(presets[which])
            }
            .setNegativeButton("取消", null)
            .show()
    }

    private fun setupTagAutocomplete() {
        promptAutoHelper = TagAutocompleteHelper(
            editText = binding.etPrompt,
            panelView = binding.cardPromptSuggestions,
            recyclerView = binding.rvPromptSuggestions,
            headerView = binding.tvPromptSugHeader,
            closeButton = binding.btnClosePromptSug,
            scope = lifecycleScope,
            getIndex = { TagRepository.getOrLoadIndex(applicationContext) }
        )
        negAutoHelper = TagAutocompleteHelper(
            editText = binding.etNegativePrompt,
            panelView = binding.cardNegSuggestions,
            recyclerView = binding.rvNegSuggestions,
            headerView = binding.tvNegSugHeader,
            closeButton = binding.btnCloseNegSug,
            scope = lifecycleScope,
            getIndex = { TagRepository.getOrLoadIndex(applicationContext) }
        )

        // Preload 150k tag index asynchronously on startup so first keystroke has zero wait
        lifecycleScope.launch {
            runCatching {
                val idx = TagRepository.getOrLoadIndex(applicationContext)
                updateTagToolbarLabel(idx.size, idx.isCustom)
            }.onFailure { err ->
                Log.w(TAG, "Failed to preload tag dictionary: ${err.message}")
            }
        }

        binding.btnOpenTagBrowser.setOnClickListener {
            promptAutoHelper.hidePanel()
            negAutoHelper.hidePanel()
            lifecycleScope.launch {
                val groups = TagRepository.getOrLoadCategories(applicationContext)
                val idx = TagRepository.getOrLoadIndex(applicationContext)
                TagBrowserDialog.show(
                    context = this@MainActivity,
                    scope = lifecycleScope,
                    groups = groups,
                    index = idx,
                    onAppendPositive = { formatted ->
                        val cur = binding.etPrompt.text?.toString().orEmpty()
                        val updated = PromptTokenParser.appendTagCleanly(cur, formatted)
                        promptAutoHelper.setTextSilently(updated)
                        binding.etPrompt.setSelection(updated.length)
                    },
                    onAppendNegative = { formatted ->
                        val cur = binding.etNegativePrompt.text?.toString().orEmpty()
                        val updated = PromptTokenParser.appendTagCleanly(cur, formatted)
                        negAutoHelper.setTextSilently(updated)
                        binding.etNegativePrompt.setSelection(updated.length)
                    }
                )
            }
        }

        binding.btnManageTagDict.setOnClickListener { showTagDictionaryManagerDialog() }

        binding.btnCleanupPrompt.setOnClickListener {
            val cleanedPos = PromptTokenParser.cleanupPrompt(binding.etPrompt.text?.toString().orEmpty())
            val cleanedNeg = PromptTokenParser.cleanupPrompt(binding.etNegativePrompt.text?.toString().orEmpty())
            promptAutoHelper.setTextSilently(cleanedPos)
            negAutoHelper.setTextSilently(cleanedNeg)
            Toast.makeText(this, "已规整中英文逗号与多余空格", Toast.LENGTH_SHORT).show()
        }
    }

    private fun updateTagToolbarLabel(totalCount: Int, isCustom: Boolean) {
        val countStr = if (totalCount >= 1000) "${totalCount / 1000}k词" else "${totalCount}词"
        binding.btnOpenTagBrowser.text = if (isCustom) "分类词典 ($countStr*)" else "分类词典 ($countStr)"
    }

    private fun showTagDictionaryManagerDialog() {
        lifecycleScope.launch {
            val idx = TagRepository.getOrLoadIndex(applicationContext)
            val st = idx.status()
            val msg = buildString {
                appendLine("当前词库：${st.sourceLabel}")
                appendLine("词条总数：${"%,d".format(st.totalCount)} 条（含中文翻译 ${"%,d".format(st.zhCount)} 条）")
                appendLine()
                appendLine("支持功能：")
                appendLine("• 输英文前缀/词片段/缩写自动联想（空格与下划线互通）")
                appendLine("• 直接输中文（如 银发、水手服、初音）搜英文 Tag 并原地替换")
                appendLine("• 按 Anima 官方规范自动转空格，画师自动补 @ 前缀（直接输入 @ 可检索 6.3 万画师）")
                appendLine()
                appendLine("导入自定义 CSV 说明：")
                appendLine("兼容 A1111 / ComfyUI / BooruTagCart 等主流格式（tag,zh；tag,cat,count,aliases；tag,cat,count,aliases,zh；支持 .csv/.tsv/.gz）。")
            }

            val builder = MaterialAlertDialogBuilder(this@MainActivity)
                .setTitle("离线 Tag 词库管理")
                .setMessage(msg)
                .setPositiveButton("导入 CSV (合并)") { _, _ ->
                    pendingCsvMergeMode = true
                    pickTagCsvLauncher.launch(arrayOf("*/*"))
                }
                .setNegativeButton("导入 CSV (独立替换)") { _, _ ->
                    pendingCsvMergeMode = false
                    pickTagCsvLauncher.launch(arrayOf("*/*"))
                }

            if (st.isCustom) {
                builder.setNeutralButton("恢复内置 15万库") { _, _ ->
                    lifecycleScope.launch {
                        val restored = TagRepository.resetToBuiltIn(applicationContext)
                        updateTagToolbarLabel(restored.totalCount, restored.isCustom)
                        Toast.makeText(
                            this@MainActivity,
                            "已恢复内置全量词库（${"%,d".format(restored.totalCount)} 条）",
                            Toast.LENGTH_LONG
                        ).show()
                    }
                }
            } else {
                builder.setNeutralButton("关闭", null)
            }
            builder.show()
        }
    }

    private fun importCustomTagCsv(uri: Uri, mergeWithBuiltIn: Boolean) {
        val displayName = resolveDisplayName(uri)
        Toast.makeText(this, "正在解析并建立离线索引：$displayName ...", Toast.LENGTH_SHORT).show()
        lifecycleScope.launch {
            runCatching {
                TagRepository.importCustomCsv(applicationContext, uri, displayName, mergeWithBuiltIn)
            }.onSuccess { status ->
                updateTagToolbarLabel(status.totalCount, status.isCustom)
                Toast.makeText(
                    this@MainActivity,
                    "导入成功！当前 ${"%,d".format(status.totalCount)} 条词条（${"%,d".format(status.zhCount)} 条中文）",
                    Toast.LENGTH_LONG
                ).show()
            }.onFailure { err ->
                Toast.makeText(
                    this@MainActivity,
                    "词库导入失败：${err.message}",
                    Toast.LENGTH_LONG
                ).show()
            }
        }
    }

    private fun resolveDisplayName(uri: Uri): String {
        contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) {
                val name = c.getString(0)
                if (!name.isNullOrBlank()) return name
            }
        }
        return uri.lastPathSegment?.substringAfterLast('/') ?: "custom.csv"
    }

    private fun applyPreset(preset: GenerationPreset) {
        promptAutoHelper.setTextSilently(preset.prompt)
        negAutoHelper.setTextSilently(preset.negativePrompt)
        setSelectedResolution(preset.width, preset.height)
        binding.etSteps.setText(preset.steps.toString())
        binding.etCfg.setText(preset.cfgScale.toString())
        binding.etSeed.setText(preset.seed.toString())
        binding.swRandomSeed.isChecked = preset.randomSeed
        Toast.makeText(this, "已应用预设：${preset.name}", Toast.LENGTH_SHORT).show()
    }

    private fun showSavePresetDialog() {
        val inputLayout = TextInputLayout(this).apply {
            hint = "输入预设名称（同名将自动覆盖）"
            val pad = (20 * resources.displayMetrics.density).toInt()
            setPadding(pad, pad / 2, pad, 0)
        }
        val editText = TextInputEditText(this).apply {
            isSingleLine = true
            setText("自定义预设 ${PresetRepository.listPresets(applicationContext).size + 1}")
            selectAll()
        }
        inputLayout.addView(editText)

        MaterialAlertDialogBuilder(this)
            .setTitle("保存当前参数为预设")
            .setView(inputLayout)
            .setNegativeButton("取消", null)
            .setPositiveButton("保存") { _, _ ->
                val name = editText.text?.toString()?.trim().orEmpty()
                if (name.isBlank()) {
                    Toast.makeText(this, "预设名称不能为空", Toast.LENGTH_SHORT).show()
                    return@setPositiveButton
                }
                val preset = GenerationPreset(
                    id = "",
                    name = name,
                    prompt = binding.etPrompt.text?.toString().orEmpty(),
                    negativePrompt = binding.etNegativePrompt.text?.toString().orEmpty(),
                    width = selectedWidth,
                    height = selectedHeight,
                    steps = binding.etSteps.text?.toString()?.toIntOrNull()?.coerceIn(1, 50) ?: 8,
                    cfgScale = binding.etCfg.text?.toString()?.toFloatOrNull()?.coerceIn(1.0f, 12.0f) ?: 1.0f,
                    seed = binding.etSeed.text?.toString()?.toLongOrNull() ?: 42L,
                    randomSeed = binding.swRandomSeed.isChecked
                )
                PresetRepository.savePreset(applicationContext, preset)
                Toast.makeText(this, "已保存预设：$name", Toast.LENGTH_SHORT).show()
            }
            .show()
    }

    private fun showManagePresetsDialog() {
        val presets = PresetRepository.listPresets(applicationContext)
        if (presets.isEmpty()) {
            Toast.makeText(this, "暂无已保存的预设", Toast.LENGTH_SHORT).show()
            return
        }
        val labels = presets.map { "${it.name}（点击删除）" }.toTypedArray()
        MaterialAlertDialogBuilder(this)
            .setTitle("管理参数预设（点击某项删除）")
            .setItems(labels) { _, which ->
                val target = presets[which]
                MaterialAlertDialogBuilder(this)
                    .setTitle("删除预设")
                    .setMessage("确定要删除预设「${target.name}」吗？")
                    .setNegativeButton("取消", null)
                    .setPositiveButton("删除") { _, _ ->
                        PresetRepository.deletePreset(applicationContext, target.id)
                        Toast.makeText(this, "已删除预设：${target.name}", Toast.LENGTH_SHORT).show()
                    }
                    .show()
            }
            .setPositiveButton("关闭", null)
            .show()
    }

    // -------------------------------------------------------------------------
    // Generated Image History Gallery Panel
    // -------------------------------------------------------------------------
    private fun setupHistoryPanel() {
        historyAdapter = HistoryAdapter(
            context = applicationContext,
            onPreviewClick = { record -> showHistoryPreviewDialog(record) },
            onReuseParamsClick = { record -> reuseHistoryParams(record) },
            onSaveToGalleryClick = { record -> saveHistoryRecordToGallery(record) },
            onShareClick = { record ->
                val file = HistoryRepository.getImageFile(applicationContext, record)
                if (file.isFile) shareImageFile(file)
            },
            onDeleteClick = { record -> confirmDeleteHistoryRecord(record) }
        )
        binding.rvHistory.layoutManager = LinearLayoutManager(this)
        binding.rvHistory.adapter = historyAdapter

        binding.btnClearHistory.setOnClickListener {
            val count = HistoryRepository.listRecords(applicationContext).size
            if (count == 0) {
                Toast.makeText(this, "历史画廊已经为空", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            MaterialAlertDialogBuilder(this)
                .setTitle("清空全部已生成图片")
                .setMessage("确定删除应用内缓存的全部 $count 张已生成图片吗？（已保存到系统相册的图片不受影响）")
                .setNegativeButton("取消", null)
                .setPositiveButton("确认清空") { _, _ ->
                    lifecycleScope.launch(Dispatchers.IO) {
                        val removed = HistoryRepository.clearAll(applicationContext)
                        withContext(Dispatchers.Main) {
                            refreshHistoryList()
                            Toast.makeText(this@MainActivity, "已清空 $removed 张历史图片", Toast.LENGTH_SHORT).show()
                        }
                    }
                }
                .show()
        }
    }

    private fun refreshHistoryList() {
        lifecycleScope.launch(Dispatchers.IO) {
            val records = HistoryRepository.listRecords(applicationContext)
            val totalBytes = HistoryRepository.getTotalHistoryBytes(applicationContext)
            withContext(Dispatchers.Main) {
                historyAdapter.submitList(records)
                binding.tvHistoryEmpty.visibility = if (records.isEmpty()) View.VISIBLE else View.GONE
                binding.rvHistory.visibility = if (records.isEmpty()) View.GONE else View.VISIBLE
                binding.tvHistorySummary.text =
                    "已生成图片 (${records.size}) · 占用 ${ModelScopeRepository.formatBytes(totalBytes)}"
                binding.tabLayout.getTabAt(TAB_HISTORY)?.text =
                    if (records.isEmpty()) getString(R.string.tab_history) else "已生成(${records.size})"
            }
        }
    }

    private fun showHistoryPreviewDialog(record: GeneratedImageRecord) {
        val file = HistoryRepository.getImageFile(applicationContext, record)
        val bmp = runCatching { BitmapFactory.decodeFile(file.absolutePath) }.getOrNull() ?: return

        val density = resources.displayMetrics.density
        val pad = (16 * density).toInt()
        val scroll = ScrollView(this)
        val container = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, pad, pad, pad / 2)
        }
        val iv = ImageView(this).apply {
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                (340 * density).toInt()
            )
            scaleType = ImageView.ScaleType.FIT_CENTER
            setImageBitmap(bmp)
        }
        val info = TextView(this).apply {
            setPadding(0, (12 * density).toInt(), 0, 0)
            textSize = 12f
            setTextColor(ContextCompat.getColor(context, R.color.text_primary))
            setTextIsSelectable(true)
            text = buildString {
                if (record.modelName.isNotBlank()) {
                    appendLine("模型: ${record.modelName}")
                }
                appendLine("分辨率: ${record.width}×${record.height} | 步数: ${record.steps} | CFG: ${record.cfgScale} | Seed: ${record.seed}")
                appendLine("耗时: %.2f 秒 | 加速: %s".format(record.totalTimeMs / 1000.0, if (record.ditUsedNpu) "天玑 NPU" else "CPU"))
                appendLine("\n正向提示词:\n${record.prompt}")
                if (record.negativePrompt.isNotBlank()) {
                    appendLine("\n负向提示词:\n${record.negativePrompt}")
                }
            }
        }
        container.addView(iv)
        container.addView(info)
        scroll.addView(container)

        MaterialAlertDialogBuilder(this)
            .setTitle("成图详情")
            .setView(scroll)
            .setNeutralButton("存相册") { _, _ -> saveBitmapToSystemGallery(bmp) }
            .setNegativeButton("复用参数") { _, _ -> reuseHistoryParams(record) }
            .setPositiveButton("关闭", null)
            .show()
    }

    private fun reuseHistoryParams(record: GeneratedImageRecord) {
        promptAutoHelper.setTextSilently(record.prompt)
        negAutoHelper.setTextSilently(record.negativePrompt)
        setSelectedResolution(record.width, record.height)
        binding.etSteps.setText(record.steps.toString())
        binding.etCfg.setText(record.cfgScale.toString())
        binding.etSeed.setText(record.seed.toString())
        // Lock the exact seed from the selected image so the user can reproduce or fine-tune it
        binding.swRandomSeed.isChecked = false
        binding.tabLayout.getTabAt(TAB_GEN)?.select()
        Toast.makeText(
            this,
            "已复用该图全部参数（${record.width}×${record.height} · Seed 已锁定为 ${record.seed}）",
            Toast.LENGTH_LONG
        ).show()
    }

    private fun saveHistoryRecordToGallery(record: GeneratedImageRecord) {
        lifecycleScope.launch(Dispatchers.IO) {
            val file = HistoryRepository.getImageFile(applicationContext, record)
            val bmp = runCatching { BitmapFactory.decodeFile(file.absolutePath) }.getOrNull()
            val uri = if (bmp != null) {
                Wan21VaeHelper.saveBitmapToGallery(applicationContext, bmp, "Anima_Seed${record.seed}")
            } else null
            withContext(Dispatchers.Main) {
                val msg = if (uri != null) "已保存到系统相册 Pictures/DimensityAnima" else "保存失败"
                Toast.makeText(this@MainActivity, msg, Toast.LENGTH_SHORT).show()
            }
        }
    }

    private fun confirmDeleteHistoryRecord(record: GeneratedImageRecord) {
        MaterialAlertDialogBuilder(this)
            .setTitle("删除该张历史图片")
            .setMessage("确定从应用缓存中删除 Seed=${record.seed} 的这张图片吗？")
            .setNegativeButton("取消", null)
            .setPositiveButton("删除") { _, _ ->
                lifecycleScope.launch(Dispatchers.IO) {
                    HistoryRepository.deleteRecord(applicationContext, record.id)
                    withContext(Dispatchers.Main) {
                        refreshHistoryList()
                        Toast.makeText(this@MainActivity, "已删除", Toast.LENGTH_SHORT).show()
                    }
                }
            }
            .show()
    }

    private fun saveBitmapToSystemGallery(bmp: Bitmap) {
        lifecycleScope.launch(Dispatchers.IO) {
            val uri = Wan21VaeHelper.saveBitmapToGallery(applicationContext, bmp)
            withContext(Dispatchers.Main) {
                val msg = if (uri != null) "已保存到相册 Pictures/DimensityAnima" else "保存失败"
                Toast.makeText(this@MainActivity, msg, Toast.LENGTH_SHORT).show()
            }
        }
    }

    private fun shareImageFile(file: File) {
        val uri = FileProvider.getUriForFile(
            applicationContext,
            "${BuildConfig.APPLICATION_ID}.fileprovider",
            file
        )
        val shareIntent = Intent(Intent.ACTION_SEND).apply {
            type = "image/png"
            putExtra(Intent.EXTRA_STREAM, uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        startActivity(Intent.createChooser(shareIntent, "分享 Anima NPU 生成图像"))
    }

    // -------------------------------------------------------------------------
    // Multi-Model Library & Per-Model Resolution Compilation Manager Panel
    // -------------------------------------------------------------------------
    private fun setupModelManagerPanel() {
        binding.btnRescanModels.setOnClickListener {
            refreshModelPackage()
            Toast.makeText(this, "已重新扫描全部模型与编译缓存", Toast.LENGTH_SHORT).show()
        }

        binding.btnAddModelScope.setOnClickListener { showAddModelScopeDialog() }
        binding.btnAddLocalSlot.setOnClickListener { showCreateLocalSlotDialog() }

        binding.btnClearLegacyCache.setOnClickListener {
            MaterialAlertDialogBuilder(this)
                .setTitle("清理旧版未分组缓存")
                .setMessage("这将清理 v1.0–v1.3 遗留的旧版未分组编译缓存，不会影响当前多模型独立缓存与模型权重。")
                .setNegativeButton("取消", null)
                .setPositiveButton("确认清理") { _, _ ->
                    lifecycleScope.launch(Dispatchers.IO) {
                        val freed = ModelLibraryRepository.clearLegacyUnscopedCaches(applicationContext)
                        withContext(Dispatchers.Main) {
                            refreshModelPackage()
                            Toast.makeText(
                                this@MainActivity,
                                "已释放旧版缓存 ${ModelScopeRepository.formatBytes(freed)}",
                                Toast.LENGTH_SHORT
                            ).show()
                        }
                    }
                }
                .show()
        }

        binding.btnCancelModelTask.setOnClickListener {
            when {
                precompileJob?.isActive == true -> {
                    precompileJob?.cancel()
                    Toast.makeText(this, "已取消分辨率预编译", Toast.LENGTH_SHORT).show()
                }
                ModelDownloadService.state.value is ModelDownloadState.Downloading ||
                    ModelDownloadService.state.value is ModelDownloadState.FetchingManifest ||
                    ModelDownloadService.state.value is ModelDownloadState.Verifying -> {
                    ModelDownloadService.pauseDownload(applicationContext)
                }
                else -> {
                    binding.cardModelTaskProgress.visibility = View.GONE
                }
            }
        }
    }

    private fun showAddModelScopeDialog() {
        val options = arrayOf(
            "Anima-Turbo v1.2（最新官方推荐）\n${ModelScopeRepository.REPO_ANIMA_TURBO_V12}",
            "Anima-Turbo v1.1（经典版 · 与 v1.2 共存，自动复用 1GB 文本/VAE）\n${ModelScopeRepository.REPO_ANIMA_TURBO_V11}",
            "自定义魔搭仓库（输入任意 owner/repo 与显示名称）"
        )
        MaterialAlertDialogBuilder(this)
            .setTitle("添加 / 下载魔搭模型（多模型独立共存）")
            .setItems(options) { _, which ->
                when (which) {
                    0 -> confirmDeviceThenDownload(
                        slotId = "anima_turbo_v1_2",
                        displayName = "Anima-Turbo v1.2",
                        repoId = ModelScopeRepository.REPO_ANIMA_TURBO_V12
                    )
                    1 -> confirmDeviceThenDownload(
                        slotId = "anima_turbo_v1_1",
                        displayName = "Anima-Turbo v1.1",
                        repoId = ModelScopeRepository.REPO_ANIMA_TURBO_V11
                    )
                    else -> showCustomModelScopeInputDialog()
                }
            }
            .setNegativeButton("取消", null)
            .show()
    }

    private fun showCustomModelScopeInputDialog() {
        val density = resources.displayMetrics.density
        val pad = (18 * density).toInt()
        val container = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, pad / 2, pad, 0)
        }
        val nameLayout = TextInputLayout(this).apply { hint = "模型显示名称（如：Anima 自定义微调版）" }
        val etName = TextInputEditText(this).apply { isSingleLine = true }
        nameLayout.addView(etName)

        val repoLayout = TextInputLayout(this).apply {
            hint = "魔搭仓库 ID（owner/repo，须含 manifest.json）"
            setPadding(0, (10 * density).toInt(), 0, 0)
        }
        val etRepo = TextInputEditText(this).apply {
            isSingleLine = true
            setText(ModelScopeRepository.DEFAULT_REPO_ID)
        }
        repoLayout.addView(etRepo)

        container.addView(nameLayout)
        container.addView(repoLayout)

        MaterialAlertDialogBuilder(this)
            .setTitle("添加自定义魔搭模型")
            .setMessage("系统将为该模型创建独立存储目录与独立 NPU 编译缓存，不会覆盖已有模型。")
            .setView(container)
            .setNegativeButton("取消", null)
            .setPositiveButton("开始下载") { _, _ ->
                val repoId = etRepo.text?.toString()?.trim().orEmpty()
                if (repoId.isBlank() || !repoId.contains('/')) {
                    Toast.makeText(this, "请输入有效的魔搭仓库 ID (owner/repo)", Toast.LENGTH_SHORT).show()
                    return@setPositiveButton
                }
                val name = etName.text?.toString()?.trim().orEmpty()
                    .ifBlank { ModelLibraryRepository.defaultDisplayNameForRepo(repoId) }
                val slotId = ModelLibraryRepository.deriveSlotIdFromRepo(repoId)
                confirmDeviceThenDownload(slotId, name, repoId)
            }
            .show()
    }

    private fun showCreateLocalSlotDialog() {
        val density = resources.displayMetrics.density
        val pad = (18 * density).toInt()
        val til = TextInputLayout(this).apply {
            hint = "输入本地模型名称（如：Anima-自训模型）"
            setPadding(pad, pad / 2, pad, 0)
        }
        val et = TextInputEditText(this).apply { isSingleLine = true }
        til.addView(et)

        MaterialAlertDialogBuilder(this)
            .setTitle("新建本地导入模型槽位")
            .setMessage("将创建一个独立模型文件夹并自动复制路径，你可通过 USB 或文件管理器把自转换的 .tflite 权重包拷入该目录，然后点「刷新」即可使用与独立预编译多分辨率。")
            .setView(til)
            .setNegativeButton("取消", null)
            .setPositiveButton("创建并复制路径") { _, _ ->
                val name = et.text?.toString()?.trim().orEmpty().ifBlank { "本地模型 ${allModelSlots.size + 1}" }
                val slotId = ModelLibraryRepository.sanitizeSlotId("local_${name}_${System.currentTimeMillis() % 10000}")
                val meta = ModelLibraryRepository.ensureSlot(applicationContext, slotId, name, "")
                val dirPath = ModelLibraryRepository.slotDir(applicationContext, meta.slotId).absolutePath
                val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                cm.setPrimaryClip(ClipData.newPlainText("AnimaSlotDir", dirPath))
                refreshModelPackage()
                Toast.makeText(this, "已创建槽位「$name」并复制路径：\n$dirPath", Toast.LENGTH_LONG).show()
            }
            .show()
    }

    private fun confirmDeviceThenDownload(slotId: String, displayName: String, repoId: String) {
        ModelScopeRepository.saveRepoId(applicationContext, repoId)
        when (deviceInfo.tier) {
            DimensityTier.DIMENSITY_9500, DimensityTier.DIMENSITY_9400_SERIES -> {
                requestNotifThenDownload(slotId, displayName, repoId)
            }
            DimensityTier.NON_MEDIATEK -> {
                MaterialAlertDialogBuilder(this)
                    .setTitle("非联发科平台提醒")
                    .setMessage(
                        "当前设备识别为：${deviceInfo.brand} ${deviceInfo.model} (${deviceInfo.socModel})。\n\n" +
                            "本软件专为联发科天玑 NPU 优化，非天玑芯片无法启用联发科 NPU 加速（将回退到 CPU，速度极慢）。是否仍要下载模型「$displayName」？"
                    )
                    .setNegativeButton("取消", null)
                    .setPositiveButton("仍然下载") { _, _ -> requestNotifThenDownload(slotId, displayName, repoId) }
                    .show()
            }
            else -> {
                MaterialAlertDialogBuilder(this)
                    .setTitle("天玑全系开放测试提醒")
                    .setMessage(
                        "当前芯片：${deviceInfo.tier.displayName} (${deviceInfo.tier.npuName})\n" +
                            "支持状态：${deviceInfo.tier.supportLevel}\n\n" +
                            "建议先点击「零流量 NPU 压测」（仅跑内置 4MB 探针）确认 isNonCpuFullyAccelerated=true 后再下载大模型！"
                    )
                    .setNeutralButton("取消", null)
                    .setNegativeButton("去跑 NPU 压测") { _, _ ->
                        binding.tabLayout.getTabAt(TAB_BENCH)?.select()
                        runNpuBenchmarks()
                    }
                    .setPositiveButton("直接下载") { _, _ -> requestNotifThenDownload(slotId, displayName, repoId) }
                    .show()
            }
        }
    }

    private fun requestNotifThenDownload(slotId: String, displayName: String, repoId: String) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            val granted = ContextCompat.checkSelfPermission(
                this,
                Manifest.permission.POST_NOTIFICATIONS
            ) == PackageManager.PERMISSION_GRANTED
            if (!granted) {
                pendingDownloadRequest = Triple(slotId, displayName, repoId)
                requestNotifPerm.launch(Manifest.permission.POST_NOTIFICATIONS)
                return
            }
        }
        launchModelDownload(slotId, displayName, repoId)
    }

    private fun launchModelDownload(slotId: String, displayName: String, repoId: String) {
        ModelDownloadService.startDownload(applicationContext, repoId, slotId, displayName)
    }

    private fun observeDownloadState() {
        lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) {
                ModelDownloadService.state.collect { state ->
                    renderDownloadState(state)
                }
            }
        }
    }

    private fun renderDownloadState(state: ModelDownloadState) {
        if (precompileJob?.isActive == true && state is ModelDownloadState.Idle) return
        when (state) {
            is ModelDownloadState.Idle -> {
                binding.cardModelTaskProgress.visibility = View.GONE
            }
            is ModelDownloadState.FetchingManifest -> {
                binding.cardModelTaskProgress.visibility = View.VISIBLE
                binding.btnCancelModelTask.text = "取消"
                binding.btnCancelModelTask.isEnabled = true
                binding.tvTaskTitle.text = "正在连接魔搭 · ${state.displayName}"
                binding.progressDownload.isIndeterminate = true
                binding.tvDownloadStatus.text = "拉取 manifest.json (${state.repoId})..."
            }
            is ModelDownloadState.Downloading -> {
                binding.cardModelTaskProgress.visibility = View.VISIBLE
                binding.btnCancelModelTask.text = "暂停"
                binding.btnCancelModelTask.isEnabled = true
                val pct = ((state.downloadedBytes * 100L) / state.totalBytes.coerceAtLeast(1L)).toInt()
                binding.tvTaskTitle.text = "正在下载：${state.displayName} ($pct%)"
                binding.progressDownload.isIndeterminate = false
                binding.progressDownload.progress = pct
                binding.tvDownloadStatus.text = buildString {
                    appendLine("速率 ${ModelScopeRepository.formatBytes(state.speedBytesPerSec)}/s · ${ModelScopeRepository.formatBytes(state.downloadedBytes)} / ${ModelScopeRepository.formatBytes(state.totalBytes)}")
                    append("当前 (${state.fileIndex}/${state.totalFiles}): ${state.currentFileName}")
                }
            }
            is ModelDownloadState.Verifying -> {
                binding.cardModelTaskProgress.visibility = View.VISIBLE
                binding.btnCancelModelTask.text = "暂停"
                binding.btnCancelModelTask.isEnabled = true
                val pct = ((state.downloadedBytes * 100L) / state.totalBytes.coerceAtLeast(1L)).toInt()
                binding.tvTaskTitle.text = "校验 / 复用本地共享文件：${state.displayName}"
                binding.progressDownload.isIndeterminate = false
                binding.progressDownload.progress = pct
                binding.tvDownloadStatus.text =
                    "(${state.fileIndex}/${state.totalFiles}) ${state.currentFileName}（跨模型相同文件自动免重下）..."
            }
            is ModelDownloadState.Paused -> {
                binding.cardModelTaskProgress.visibility = View.VISIBLE
                binding.btnCancelModelTask.text = "已暂停"
                binding.btnCancelModelTask.isEnabled = false
                val pct = if (state.totalBytes > 0L) ((state.downloadedBytes * 100L) / state.totalBytes).toInt() else 0
                binding.tvTaskTitle.text = "已暂停下载：${state.displayName}"
                binding.progressDownload.isIndeterminate = false
                binding.progressDownload.progress = pct
                binding.tvDownloadStatus.text =
                    "已保留断点 ${ModelScopeRepository.formatBytes(state.downloadedBytes)} / ${ModelScopeRepository.formatBytes(state.totalBytes)}，可在对应模型卡片点「校验/续传」继续。"
                refreshModelPackage()
            }
            is ModelDownloadState.Completed -> {
                binding.cardModelTaskProgress.visibility = View.VISIBLE
                binding.btnCancelModelTask.text = "完成"
                binding.btnCancelModelTask.isEnabled = false
                binding.tvTaskTitle.text = "下载完成：${state.displayName}"
                binding.progressDownload.isIndeterminate = false
                binding.progressDownload.progress = 100
                binding.tvDownloadStatus.text =
                    "全部权重 (${ModelScopeRepository.formatBytes(state.totalBytes)}) 已就绪，可切换使用或为该模型预编译多个分辨率！"
                refreshModelPackage()
            }
            is ModelDownloadState.Failed -> {
                binding.cardModelTaskProgress.visibility = View.VISIBLE
                binding.btnCancelModelTask.text = "关闭"
                binding.btnCancelModelTask.isEnabled = true
                binding.tvTaskTitle.text = "下载中断：${state.displayName}"
                binding.progressDownload.isIndeterminate = false
                binding.progressDownload.progress = 0
                binding.tvDownloadStatus.text = "失败原因: ${state.message}"
                refreshModelPackage()
            }
        }
    }

    private fun showPrecompileResolutionPicker(slot: ModelSlotInfo) {
        if (!slot.pkg.isReadyForGeneration) {
            Toast.makeText(this, "该模型权重尚未完整，请先完成下载", Toast.LENGTH_SHORT).show()
            return
        }
        if (activeJob?.isActive == true || precompileJob?.isActive == true) {
            Toast.makeText(this, "当前已有生图或编译任务正在运行，请等待完成后再试", Toast.LENGTH_SHORT).show()
            return
        }
        val presets = AnimaResolution.entries
        val compiledSet = slot.compiledSeqLens
        val labels = (presets.map { r ->
            val mark = if (r.numTokens in compiledSet) " ⚡已编译(重编)" else " · 需编译(~3.4GB)"
            "${r.label}$mark"
        } + listOf("自定义分辨率 (16的倍数 · 512~1216)")).toTypedArray()

        MaterialAlertDialogBuilder(this)
            .setTitle("为「${slot.meta.displayName}」预编译 NPU 分辨率")
            .setItems(labels) { _, which ->
                if (which < presets.size) {
                    val r = presets[which]
                    startPrecompileResolution(slot, r.width, r.height)
                } else {
                    showCustomPrecompileDialog(slot)
                }
            }
            .setNegativeButton("取消", null)
            .show()
    }

    private fun showCustomPrecompileDialog(slot: ModelSlotInfo) {
        val density = resources.displayMetrics.density
        val pad = (18 * density).toInt()
        val container = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, pad / 2, pad, 0)
        }
        val wLayout = TextInputLayout(this).apply { hint = "宽度 Width (512~1216，16倍数)" }
        val etW = TextInputEditText(this).apply {
            inputType = android.text.InputType.TYPE_CLASS_NUMBER
            setText("640")
        }
        wLayout.addView(etW)

        val hLayout = TextInputLayout(this).apply {
            hint = "高度 Height (512~1216，16倍数)"
            setPadding(0, (8 * density).toInt(), 0, 0)
        }
        val etH = TextInputEditText(this).apply {
            inputType = android.text.InputType.TYPE_CLASS_NUMBER
            setText("896")
        }
        hLayout.addView(etH)
        container.addView(wLayout)
        container.addView(hLayout)

        MaterialAlertDialogBuilder(this)
            .setTitle("自定义预编译分辨率 · ${slot.meta.displayName}")
            .setView(container)
            .setNegativeButton("取消", null)
            .setPositiveButton("开始 NPU 预编译") { _, _ ->
                val w = TfliteResolutionPatcher.alignDimension(etW.text?.toString()?.toIntOrNull() ?: 640)
                val h = TfliteResolutionPatcher.alignDimension(etH.text?.toString()?.toIntOrNull() ?: 896)
                startPrecompileResolution(slot, w, h)
            }
            .show()
    }

    private fun startPrecompileResolution(slot: ModelSlotInfo, width: Int, height: Int) {
        binding.cardModelTaskProgress.visibility = View.VISIBLE
        binding.tvTaskTitle.text = "NPU 预编译：${slot.meta.displayName} (${width}×${height})"
        binding.btnCancelModelTask.text = "取消编译"
        binding.btnCancelModelTask.isEnabled = true
        binding.progressDownload.isIndeterminate = false
        binding.progressDownload.progress = 0
        binding.tvDownloadStatus.text = "准备逐段在天玑 NPU 上编译并落盘（顺序低内存模式，防闪退）..."
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        precompileJob = lifecycleScope.launch {
            try {
                val pipeline = AnimaPipeline(applicationContext, npuEngine)
                val res = withContext(Dispatchers.Default) {
                    pipeline.precompileResolution(
                        slotId = slot.meta.slotId,
                        pkg = slot.pkg,
                        width = width,
                        height = height,
                        strictNpuOnly = binding.swStrictNpu.isChecked
                    ) { cur, total, detail ->
                        val pct = if (total > 0) (cur * 100) / total else 0
                        runOnUiThread {
                            binding.progressDownload.progress = pct
                            binding.tvDownloadStatus.text = detail
                        }
                    }
                }
                binding.tvTaskTitle.text = "预编译完成：${slot.meta.displayName} (${res.width}×${res.height})"
                binding.progressDownload.progress = 100
                binding.btnCancelModelTask.isEnabled = false
                binding.tvDownloadStatus.text =
                    "已完成 ${res.compiledSegments}/${res.totalSegments} 段 NPU 预编译（耗时 %.1f 秒，占用 %s，NPU全下沉=%s）"
                        .format(res.totalTimeMs / 1000.0, ModelScopeRepository.formatBytes(res.cacheSizeBytes), res.allNpuAccelerated)
                refreshModelPackage()
            } catch (t: Throwable) {
                binding.tvTaskTitle.text = "预编译中断：${slot.meta.displayName}"
                binding.tvDownloadStatus.text = "${t.javaClass.simpleName}: ${t.message}"
                refreshModelPackage()
            } finally {
                window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                precompileJob = null
            }
        }
    }

    private fun verifySlotAgainstManifest(slot: ModelSlotInfo) {
        val repoId = slot.meta.repoId
        if (repoId.isBlank()) {
            MaterialAlertDialogBuilder(this)
                .setTitle("本地模型组件详情 · ${slot.meta.displayName}")
                .setMessage(slot.pkg.summary())
                .setPositiveButton("知道了", null)
                .show()
            return
        }
        binding.cardModelTaskProgress.visibility = View.VISIBLE
        binding.tvTaskTitle.text = "SHA-256 完整性校验：${slot.meta.displayName}"
        binding.btnCancelModelTask.isEnabled = false
        binding.progressDownload.isIndeterminate = true
        binding.tvDownloadStatus.text = "正在恢复默认 512×512 头部并拉取魔搭 manifest.json..."

        lifecycleScope.launch {
            val report = withContext(Dispatchers.IO) {
                runCatching {
                    runCatching { TfliteResolutionPatcher.restoreDefault512(slot.pkg) }
                    val manifest = ModelScopeRepository.fetchManifest(repoId)
                    var okCount = 0
                    val badList = mutableListOf<String>()
                    for ((idx, spec) in manifest.files.withIndex()) {
                        val pct = ((idx + 1) * 100) / manifest.files.size.coerceAtLeast(1)
                        withContext(Dispatchers.Main) {
                            binding.progressDownload.isIndeterminate = false
                            binding.progressDownload.progress = pct
                            binding.tvDownloadStatus.text =
                                "校验中 (${idx + 1}/${manifest.files.size}): ${spec.localName}..."
                        }
                        val f = File(slot.rootDir, spec.localName)
                        if (!f.isFile || f.length() != spec.size) {
                            badList.add("${spec.localName} (缺失或大小不符)")
                            continue
                        }
                        val hash = ModelScopeRepository.computeSha256(f)
                        if (spec.sha256.isBlank() || hash.equals(spec.sha256, ignoreCase = true)) {
                            okCount++
                        } else {
                            badList.add("${spec.localName} (SHA-256 不匹配)")
                        }
                    }
                    if (badList.isEmpty()) {
                        "校验通过！全部 $okCount/${manifest.files.size} 个模型文件 SHA-256 100% 匹配魔搭仓库。"
                    } else {
                        "校验发现 ${badList.size} 个异常文件（$okCount/${manifest.files.size} 正常）：\n" +
                            badList.joinToString("\n") { "  - $it" }
                    }
                }.getOrElse { e ->
                    "校验失败: ${e.javaClass.simpleName}: ${e.message}"
                }
            }
            binding.progressDownload.isIndeterminate = false
            binding.tvDownloadStatus.text = report
            Log.i(TAG, "=== AUTO_VERIFY_FINISHED === $report")
        }
    }

    private fun showSlotMoreMenu(slot: ModelSlotInfo) {
        val actions = arrayOf(
            "重命名模型",
            "复制该模型权重目录路径",
            "从魔搭续传 / 更新权重",
            "查看详细组件清单",
            "删除该模型及全部编译缓存"
        )
        MaterialAlertDialogBuilder(this)
            .setTitle("${slot.meta.displayName} · 更多操作")
            .setItems(actions) { _, which ->
                when (which) {
                    0 -> showRenameSlotDialog(slot)
                    1 -> {
                        val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                        cm.setPrimaryClip(ClipData.newPlainText("AnimaSlotDir", slot.rootDir.absolutePath))
                        Toast.makeText(this, "已复制目录：${slot.rootDir.absolutePath}", Toast.LENGTH_SHORT).show()
                    }
                    2 -> {
                        val repo = slot.meta.repoId.ifBlank { ModelScopeRepository.DEFAULT_REPO_ID }
                        confirmDeviceThenDownload(slot.meta.slotId, slot.meta.displayName, repo)
                    }
                    3 -> {
                        val detail = buildString {
                            append(slot.pkg.summary())
                            if (!slot.pkg.isReadyForGeneration) {
                                appendLine("\n缺少核心文件:")
                                slot.pkg.missingComponents.forEach { appendLine("  - $it") }
                            }
                        }
                        MaterialAlertDialogBuilder(this)
                            .setTitle("组件详情 · ${slot.meta.displayName}")
                            .setMessage(detail)
                            .setPositiveButton("关闭", null)
                            .show()
                    }
                    4 -> confirmDeleteSlot(slot)
                }
            }
            .setNegativeButton("取消", null)
            .show()
    }

    private fun showRenameSlotDialog(slot: ModelSlotInfo) {
        val pad = (18 * resources.displayMetrics.density).toInt()
        val til = TextInputLayout(this).apply {
            hint = "新的模型显示名称"
            setPadding(pad, pad / 2, pad, 0)
        }
        val et = TextInputEditText(this).apply {
            isSingleLine = true
            setText(slot.meta.displayName)
            selectAll()
        }
        til.addView(et)
        MaterialAlertDialogBuilder(this)
            .setTitle("重命名模型")
            .setView(til)
            .setNegativeButton("取消", null)
            .setPositiveButton("保存") { _, _ ->
                val newName = et.text?.toString()?.trim().orEmpty()
                if (newName.isNotBlank()) {
                    ModelLibraryRepository.renameSlot(applicationContext, slot.meta.slotId, newName)
                    refreshModelPackage()
                }
            }
            .show()
    }

    private fun confirmDeleteCompiledResolution(slot: ModelSlotInfo, cache: CompiledResolutionCache) {
        MaterialAlertDialogBuilder(this)
            .setTitle("删除该分辨率编译文件")
            .setMessage(
                "确定删除「${slot.meta.displayName}」的 ${cache.resolutionLabel()} (s${cache.seqLen}) NPU 编译文件吗？\n\n" +
                    "将释放 ${ModelScopeRepository.formatBytes(cache.sizeBytes)} 空间，模型权重和其他分辨率编译文件不受影响。"
            )
            .setNegativeButton("取消", null)
            .setPositiveButton("确认删除") { _, _ ->
                lifecycleScope.launch(Dispatchers.IO) {
                    val freed = ModelLibraryRepository.deleteCompiledResolutionCache(
                        applicationContext,
                        slot.meta.slotId,
                        cache.seqLen
                    )
                    withContext(Dispatchers.Main) {
                        refreshModelPackage()
                        Toast.makeText(
                            this@MainActivity,
                            "已删除 ${cache.resolutionLabel()} 编译文件，释放 ${ModelScopeRepository.formatBytes(freed)}",
                            Toast.LENGTH_SHORT
                        ).show()
                    }
                }
            }
            .show()
    }

    private fun confirmClearSlotCaches(slot: ModelSlotInfo) {
        if (slot.totalCacheBytes <= 0L) {
            Toast.makeText(this, "该模型当前没有可清理的编译缓存", Toast.LENGTH_SHORT).show()
            return
        }
        MaterialAlertDialogBuilder(this)
            .setTitle("清空「${slot.meta.displayName}」编译缓存")
            .setMessage(
                "确定清理该模型名下全部 ${slot.compiledCaches.size} 个分辨率的 NPU/GPU 编译文件（共 ${ModelScopeRepository.formatBytes(slot.totalCacheBytes)}）吗？\n" +
                    "模型权重本身和其他模型的编译文件不会被删除。"
            )
            .setNegativeButton("取消", null)
            .setPositiveButton("确认清空") { _, _ ->
                lifecycleScope.launch(Dispatchers.IO) {
                    val freed = ModelLibraryRepository.clearAllCachesForSlot(applicationContext, slot.meta.slotId)
                    withContext(Dispatchers.Main) {
                        refreshModelPackage()
                        Toast.makeText(
                            this@MainActivity,
                            "已释放 ${ModelScopeRepository.formatBytes(freed)}",
                            Toast.LENGTH_SHORT
                        ).show()
                    }
                }
            }
            .show()
    }

    private fun confirmDeleteSlot(slot: ModelSlotInfo) {
        val total = slot.weightsSizeBytes + slot.totalCacheBytes
        MaterialAlertDialogBuilder(this)
            .setTitle("删除模型「${slot.meta.displayName}」")
            .setMessage(
                "确定彻底删除该模型的全部权重文件（${ModelScopeRepository.formatBytes(slot.weightsSizeBytes)}）及其全部 ${slot.compiledCaches.size} 个分辨率编译缓存（${ModelScopeRepository.formatBytes(slot.totalCacheBytes)}）吗？\n\n" +
                    "共释放 ${ModelScopeRepository.formatBytes(total)}，其他已安装模型不受影响。"
            )
            .setNegativeButton("取消", null)
            .setPositiveButton("彻底删除") { _, _ ->
                lifecycleScope.launch(Dispatchers.IO) {
                    val freed = ModelLibraryRepository.deleteSlotCompletely(applicationContext, slot.meta.slotId)
                    withContext(Dispatchers.Main) {
                        refreshModelPackage()
                        Toast.makeText(
                            this@MainActivity,
                            "已删除「${slot.meta.displayName}」，释放 ${ModelScopeRepository.formatBytes(freed)}",
                            Toast.LENGTH_LONG
                        ).show()
                    }
                }
            }
            .show()
    }

    private fun setupBenchPanel() {
        binding.btnRunNpuBench.setOnClickListener { runNpuBenchmarks() }
        binding.btnCopyReport.setOnClickListener {
            val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
            cm.setPrimaryClip(ClipData.newPlainText("DimensityAnimaNpuReport", binding.tvBenchLog.text))
            Toast.makeText(this, "诊断报告已复制到剪贴板", Toast.LENGTH_SHORT).show()
        }
    }

    private fun refreshModelPackage() {
        lifecycleScope.launch(Dispatchers.IO) {
            val slots = ModelLibraryRepository.listSlots(applicationContext)
            val active = slots.firstOrNull { it.isActive } ?: slots.firstOrNull()
            val legacyBytes = ModelLibraryRepository.getLegacyUnscopedCacheBytes(applicationContext)
            val freeBytes = ModelScopeRepository.getAvailableStorageBytes(applicationContext)

            withContext(Dispatchers.Main) {
                allModelSlots = slots
                activeModelSlot = active
                currentModelPkg = active?.pkg

                val anyReady = active?.pkg?.isReadyForGeneration == true
                binding.cardMissingModel.visibility = if (anyReady) View.GONE else View.VISIBLE
                updateActiveModelButton()

                val totalWeights = slots.sumOf { it.weightsSizeBytes }
                val totalCaches = slots.sumOf { it.totalCacheBytes }
                val totalCompiledCount = slots.sumOf { it.compiledCaches.size }
                binding.tvStorageSummary.text =
                    "已管理 ${slots.size} 个模型 · 权重 ${ModelScopeRepository.formatBytes(totalWeights)} · " +
                        "编译文件($totalCompiledCount 个) ${ModelScopeRepository.formatBytes(totalCaches)} · " +
                        "手机剩余 ${ModelScopeRepository.formatBytes(freeBytes)}"

                binding.tabLayout.getTabAt(TAB_MODELS)?.text =
                    if (slots.isEmpty()) getString(R.string.tab_model_mgr) else "模型(${slots.size})"

                if (legacyBytes > 1024L * 1024L) {
                    binding.llLegacyCacheBanner.visibility = View.VISIBLE
                    binding.tvLegacyCacheInfo.text =
                        "检测到旧版未分组 NPU 缓存：${ModelScopeRepository.formatBytes(legacyBytes)}"
                } else {
                    binding.llLegacyCacheBanner.visibility = View.GONE
                }

                renderModelSlotsList(slots)
            }
        }
    }

    private fun renderModelSlotsList(slots: List<ModelSlotInfo>) {
        val container = binding.llModelSlotsContainer
        container.removeAllViews()
        binding.tvNoModelsHint.visibility = if (slots.isEmpty()) View.VISIBLE else View.GONE

        val inflater = LayoutInflater.from(this)
        val density = resources.displayMetrics.density

        for (slot in slots) {
            val cardView = inflater.inflate(R.layout.item_model_slot, container, false)
            val card = cardView.findViewById<MaterialCardView>(R.id.cardModelSlot)
            val tvName = cardView.findViewById<TextView>(R.id.tvSlotName)
            val tvBadge = cardView.findViewById<TextView>(R.id.tvSlotBadge)
            val tvMeta = cardView.findViewById<TextView>(R.id.tvSlotMeta)
            val btnSelect = cardView.findViewById<MaterialButton>(R.id.btnSelectSlot)
            val tvCacheHeader = cardView.findViewById<TextView>(R.id.tvSlotCacheHeader)
            val btnPrecompile = cardView.findViewById<MaterialButton>(R.id.btnPrecompileRes)
            val llResList = cardView.findViewById<LinearLayout>(R.id.llCompiledResList)
            val tvNoRes = cardView.findViewById<TextView>(R.id.tvNoCompiledRes)
            val btnDlOrVerify = cardView.findViewById<MaterialButton>(R.id.btnSlotDownloadOrVerify)
            val btnClearCache = cardView.findViewById<MaterialButton>(R.id.btnSlotClearCache)
            val btnMore = cardView.findViewById<MaterialButton>(R.id.btnSlotMore)

            tvName.text = slot.meta.displayName
            card.strokeColor = ContextCompat.getColor(
                this,
                if (slot.isActive) R.color.accent_cyan else R.color.stroke_subtle
            )

            val (badgeText, badgeColor) = when {
                slot.isActive && slot.pkg.isReadyForGeneration -> "使用中" to R.color.accent_cyan
                slot.pkg.isReadyForGeneration -> "已就绪" to R.color.accent_green
                else -> "未完整" to R.color.accent_amber
            }
            tvBadge.text = badgeText
            tvBadge.background = GradientDrawable().apply {
                cornerRadius = density * 5f
                setColor(ContextCompat.getColor(this@MainActivity, badgeColor))
            }

            val repoDesc = slot.meta.repoId.ifBlank { "本地导入模型 (${slot.meta.slotId})" }
            tvMeta.text = "$repoDesc\n权重 ${ModelScopeRepository.formatBytes(slot.weightsSizeBytes)} · " +
                "DiT ${slot.pkg.ditSegmentFiles.size}段 · 缓存 ${ModelScopeRepository.formatBytes(slot.totalCacheBytes)}"

            if (slot.isActive) {
                btnSelect.text = "✓ 当前模型"
                btnSelect.isEnabled = false
            } else {
                btnSelect.text = "设为当前"
                btnSelect.isEnabled = true
                btnSelect.setOnClickListener {
                    ModelLibraryRepository.setActiveSlotId(applicationContext, slot.meta.slotId)
                    refreshModelPackage()
                    Toast.makeText(this, "已切换当前模型：${slot.meta.displayName}", Toast.LENGTH_SHORT).show()
                }
            }

            // Render per-resolution compiled files inside this model card
            val caches = slot.compiledCaches
            tvCacheHeader.text = "NPU 分辨率编译文件 (${caches.size} 个 · ${ModelScopeRepository.formatBytes(slot.totalNpuCacheBytes)})"
            btnPrecompile.isEnabled = slot.pkg.isReadyForGeneration
            btnPrecompile.setOnClickListener { showPrecompileResolutionPicker(slot) }

            llResList.removeAllViews()
            tvNoRes.visibility = if (caches.isEmpty()) View.VISIBLE else View.GONE
            for (c in caches) {
                val row = inflater.inflate(R.layout.item_compiled_res_row, llResList, false)
                val tvTitle = row.findViewById<TextView>(R.id.tvResTitle)
                val tvSub = row.findViewById<TextView>(R.id.tvResSub)
                val btnDel = row.findViewById<MaterialButton>(R.id.btnDeleteResCache)

                val icon = if (c.isComplete) "⚡" else "⚠"
                tvTitle.text = "$icon ${c.resolutionLabel()} (s${c.seqLen})"
                val statusStr = if (c.isComplete) "${c.compiledSegments}/${c.totalSegments} 段已编译" else "编译未完整 (${c.compiledSegments}/${c.totalSegments})"
                tvSub.text = "$statusStr · 占用 ${ModelScopeRepository.formatBytes(c.sizeBytes)}"
                btnDel.setOnClickListener { confirmDeleteCompiledResolution(slot, c) }
                llResList.addView(row)
            }

            if (!slot.pkg.isReadyForGeneration && slot.meta.repoId.isNotBlank()) {
                btnDlOrVerify.text = "继续下载"
                btnDlOrVerify.setOnClickListener {
                    confirmDeviceThenDownload(slot.meta.slotId, slot.meta.displayName, slot.meta.repoId)
                }
            } else {
                btnDlOrVerify.text = if (slot.meta.repoId.isNotBlank()) "校验 SHA-256" else "组件详情"
                btnDlOrVerify.setOnClickListener { verifySlotAgainstManifest(slot) }
            }

            btnClearCache.setOnClickListener { confirmClearSlotCaches(slot) }
            btnMore.setOnClickListener { showSlotMoreMenu(slot) }

            container.addView(cardView)
        }
    }

    private fun showAboutDialog() {
        val repoId = ModelScopeRepository.getSavedRepoId(applicationContext)
        MaterialAlertDialogBuilder(this)
            .setTitle("关于 Dimensity Anima NPU v${BuildConfig.VERSION_NAME}")
            .setMessage(
                "专为联发科天玑系列 NPU（主力支持天玑 9400 / 9400+ / 9500，开放测试天玑 9300 / 9400e / 8400 / 8300 / 9200 等）" +
                    "打造的完全离线本地 AI 绘图客户端。\n\n" +
                    "• 推理引擎：Google AI Edge LiteRT 2.5.0 + MediaTek NeuroPilot\n" +
                    "• 端侧模型包：魔搭社区 $repoId（单包原地切换多分辨率）\n" +
                    "• 支持架构：Anima-Turbo v1.2 / v1.1 (2B DiT) + Qwen3-0.6B + LLMAdapter + Wan 2.1 16ch VAE\n" +
                    "• 离线词库：内置 15 万条 Danbooru+Anima 中英双语联想补全与自定义 CSV 导入\n\n" +
                    "开源协议与致谢：\n" +
                    "- 本应用源码：GNU GPL-3.0\n" +
                    "- 离线标签翻译词库：xhoxye/BooruTagCart (GPL-3.0)\n" +
                    "- circlestone-labs/Anima (Non-Commercial License)\n" +
                    "- Alibaba Qwen3-0.6B & Wan 2.1 VAE (Apache-2.0)\n" +
                    "- Google AI Edge LiteRT (Apache-2.0)"
            )
            .setPositiveButton("知道了", null)
            .show()
    }

    private fun runNpuBenchmarks() {
        if (activeJob?.isActive == true) return
        binding.btnRunNpuBench.isEnabled = false
        binding.progressBench.visibility = View.VISIBLE

        val logBuilder = StringBuilder(deviceInfo.toDiagnosticReport()).appendLine()
        binding.tvBenchLog.text = logBuilder.toString()

        activeJob = lifecycleScope.launch {
            try {
                val runner = NpuBenchmarkRunner(applicationContext, npuEngine)
                withContext(Dispatchers.Default) {
                    runner.runAllProbes { line ->
                        logBuilder.appendLine(line)
                        Log.i(TAG, line)
                        runOnUiThread { binding.tvBenchLog.text = logBuilder.toString() }
                    }
                }
                logBuilder.appendLine("\n=== NPU 压测完成 ===")
                binding.tvBenchLog.text = logBuilder.toString()
                Log.i(TAG, "=== BENCHMARK_SUITE_FINISHED ===")
            } catch (t: Throwable) {
                val err = "\n[ERROR] 压测异常: ${t.javaClass.simpleName}: ${t.message}"
                logBuilder.appendLine(err)
                binding.tvBenchLog.text = logBuilder.toString()
                Log.e(TAG, err, t)
            } finally {
                binding.btnRunNpuBench.isEnabled = true
                binding.progressBench.visibility = View.GONE
            }
        }
    }

    private fun startAnimaGeneration(forceFixedSeed: Boolean = false) {
        val slot = activeModelSlot ?: ModelLibraryRepository.getActiveSlot(applicationContext)
        val pkg = slot?.pkg
        if (slot == null || pkg == null || !pkg.isReadyForGeneration) {
            MaterialAlertDialogBuilder(this)
                .setTitle("未检测到已就绪模型")
                .setMessage("请先前往「模型管理」下载或切换到一个已就绪的 Anima 模型包。")
                .setNegativeButton("取消", null)
                .setPositiveButton("前往模型管理") { _, _ -> binding.tabLayout.getTabAt(TAB_MODELS)?.select() }
                .show()
            return
        }
        if (precompileJob?.isActive == true) {
            Toast.makeText(this, "当前正在预编译分辨率缓存，请等待完成或先取消", Toast.LENGTH_SHORT).show()
            return
        }

        val steps = binding.etSteps.text?.toString()?.toIntOrNull()?.coerceIn(1, 50) ?: 8
        val cfg = binding.etCfg.text?.toString()?.toFloatOrNull()?.coerceIn(1.0f, 12.0f) ?: 1.0f
        val seed = if (!forceFixedSeed && binding.swRandomSeed.isChecked) {
            val fresh = Random.nextLong(1L, 999_999_999L)
            binding.etSeed.setText(fresh.toString())
            fresh
        } else {
            binding.etSeed.text?.toString()?.toLongOrNull() ?: 42L
        }

        val params = AnimaGenerationParams(
            prompt = binding.etPrompt.text?.toString().orEmpty(),
            negativePrompt = binding.etNegativePrompt.text?.toString().orEmpty(),
            width = selectedWidth,
            height = selectedHeight,
            steps = steps,
            cfgScale = cfg,
            seed = seed,
            sequentialDiTLoading = binding.swSequentialDit.isChecked,
            strictNpuOnly = binding.swStrictNpu.isChecked
        )

        binding.btnGenerate.text = "取消生成"
        binding.btnSaveImage.isEnabled = false
        binding.btnShareImage.isEnabled = false
        binding.progressGen.visibility = View.VISIBLE
        binding.progressGen.progress = 0
        binding.tvGenLog.text =
            "正在启动「${slot.meta.displayName}」天玑 NPU 管线 (${selectedWidth}×${selectedHeight} · Seed=$seed)..."
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        activeJob = lifecycleScope.launch {
            try {
                val pipeline = AnimaPipeline(applicationContext, npuEngine)
                val result = withContext(Dispatchers.Default) {
                    pipeline.generate(pkg, params, slotId = slot.meta.slotId) { prog ->
                        val pct = if (prog.totalSteps > 0) (prog.currentStep * 100) / prog.totalSteps else 0
                        runOnUiThread {
                            binding.progressGen.progress = pct
                            binding.tvGenLog.text = "[${prog.stage}] ${prog.detail}"
                        }
                    }
                }
                lastGeneratedBitmap = result.bitmap
                binding.ivPreview.setImageBitmap(result.bitmap)
                binding.tvPreviewHint.visibility = View.GONE
                binding.btnSaveImage.isEnabled = true
                binding.btnShareImage.isEnabled = true
                binding.tvGenLog.text = result.summaryLog

                // Save automatically to persistent app history gallery + last_output.png
                val outPng = File(getExternalFilesDir(null), "last_output.png")
                withContext(Dispatchers.IO) {
                    FileOutputStream(outPng).use { fos ->
                        result.bitmap.compress(Bitmap.CompressFormat.PNG, 100, fos)
                    }
                    HistoryRepository.saveGeneratedImage(
                        context = applicationContext,
                        bitmap = result.bitmap,
                        params = params.copy(width = result.width, height = result.height),
                        width = result.width,
                        height = result.height,
                        totalTimeMs = result.totalTimeMs,
                        ditUsedNpu = result.ditUsedNpu,
                        modelName = slot.meta.displayName
                    )
                }
                refreshHistoryList()
                refreshModelPackage()
                Log.i(TAG, "=== AUTO_GENERATE_FINISHED path=${outPng.absolutePath} totalMs=${result.totalTimeMs} ===")
            } catch (t: Throwable) {
                val msg = "生成中断或失败: ${t.javaClass.simpleName}: ${t.message}"
                binding.tvGenLog.text = msg
                Log.e(TAG, msg, t)
                Log.e(TAG, "=== AUTO_GENERATE_FAILED ===")
            } finally {
                window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                binding.btnGenerate.text = "开始天玑 NPU 生图"
                binding.progressGen.visibility = View.GONE
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        activeJob?.cancel()
        precompileJob?.cancel()
        npuEngine.close()
    }
}
