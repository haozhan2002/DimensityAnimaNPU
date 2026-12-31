package com.dimensity.anima.tags

import android.content.Context
import android.content.res.ColorStateList
import android.graphics.Typeface
import android.text.Editable
import android.text.TextWatcher
import android.view.View
import android.view.ViewGroup
import android.widget.HorizontalScrollView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.core.content.ContextCompat
import com.dimensity.anima.R
import com.google.android.material.button.MaterialButton
import com.google.android.material.button.MaterialButtonToggleGroup
import com.google.android.material.chip.Chip
import com.google.android.material.chip.ChipGroup
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.google.android.material.textfield.TextInputEditText
import com.google.android.material.textfield.TextInputLayout
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Interactive categorized Tag Browser + full-dictionary search dialog (inspired by tag-select.nai4.top),
 * allowing users to tap-browse Anima quality/hair/eyes/clothing/scene/character/@artist tags
 * or search all 150k+ bilingual tags and append directly to Positive or Negative prompt.
 */
object TagBrowserDialog {

    fun show(
        context: Context,
        scope: CoroutineScope,
        groups: List<TagCategoryGroup>,
        index: TagIndex,
        onAppendPositive: (String) -> Unit,
        onAppendNegative: (String) -> Unit
    ) {
        val dm = context.resources.displayMetrics
        val dp = { v: Int -> (v * dm.density).toInt() }

        var targetNegative = false
        var selectedGroupIdx = 0
        var searchJob: Job? = null

        val root = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(14), dp(10), dp(14), dp(6))
        }

        // Target selector: Positive vs Negative
        val targetRow = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            )
        }
        val btnToPos = MaterialButton(context, null, com.google.android.material.R.attr.materialButtonOutlinedStyle).apply {
            id = View.generateViewId()
            text = "追加到正向提示词"
            textSize = 11f
            layoutParams = LinearLayout.LayoutParams(0, dp(36), 1f)
            insetTop = 0; insetBottom = 0
        }
        val btnToNeg = MaterialButton(context, null, com.google.android.material.R.attr.materialButtonOutlinedStyle).apply {
            id = View.generateViewId()
            text = "追加到负向提示词"
            textSize = 11f
            layoutParams = LinearLayout.LayoutParams(0, dp(36), 1f)
            insetTop = 0; insetBottom = 0
        }
        val toggleGroup = MaterialButtonToggleGroup(context).apply {
            isSingleSelection = true
            isSelectionRequired = true
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            )
            addView(btnToPos)
            addView(btnToNeg)
            check(btnToPos.id)
            addOnButtonCheckedListener { _, checkedId, isChecked ->
                if (isChecked) targetNegative = (checkedId == btnToNeg.id)
            }
        }
        targetRow.addView(toggleGroup)
        root.addView(targetRow)

        // Full-dictionary instant search input
        val tilSearch = TextInputLayout(context).apply {
            hint = "搜索全库 ${index.size / 1000}k 词（输中文/英文/@画师）"
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            ).apply { topMargin = dp(8) }
        }
        val etSearch = TextInputEditText(tilSearch.context).apply {
            textSize = 13f
            isSingleLine = true
        }
        tilSearch.addView(etSearch)
        root.addView(tilSearch)

        // Category horizontal tab strip
        val catScroll = HorizontalScrollView(context).apply {
            isHorizontalScrollBarEnabled = false
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            ).apply { topMargin = dp(8) }
        }
        val catStrip = ChipGroup(context).apply {
            isSingleLine = true
            isSingleSelection = true
            isSelectionRequired = true
        }
        catScroll.addView(catStrip)
        root.addView(catScroll)

        // Status / feedback line
        val tvStatus = TextView(context).apply {
            text = "点击任意词条即可追加（画师自动补 @，多词自动转空格）"
            textSize = 11f
            setTextColor(ContextCompat.getColor(context, R.color.accent_cyan))
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            ).apply { topMargin = dp(6); bottomMargin = dp(4) }
        }
        root.addView(tvStatus)

        // Scrollable Tag Chip Grid
        val tagScroll = ScrollView(context).apply {
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                dp(310)
            )
        }
        val tagChipGroup = ChipGroup(context).apply {
            chipSpacingHorizontal = dp(6)
            chipSpacingVertical = dp(4)
            setPadding(0, dp(4), 0, dp(8))
        }
        tagScroll.addView(tagChipGroup)
        root.addView(tagScroll)

        fun colorForCategory(cat: Int): Int {
            val res = when (cat) {
                TagEntry.CAT_ARTIST -> R.color.accent_amber
                TagEntry.CAT_COPYRIGHT -> R.color.accent_green
                TagEntry.CAT_CHARACTER -> R.color.accent_purple
                TagEntry.CAT_META -> R.color.accent_blue
                else -> R.color.accent_cyan
            }
            return ContextCompat.getColor(context, res)
        }

        fun renderTagChips(entries: List<Triple<String, String, Int>>) {
            tagChipGroup.removeAllViews()
            val surfaceColor = ContextCompat.getColor(context, R.color.surface_elevated)
            val textPrimary = ContextCompat.getColor(context, R.color.text_primary)
            for ((formatted, zh, cat) in entries) {
                val label = if (zh.isNotEmpty()) "$formatted · $zh" else formatted
                val chip = Chip(context).apply {
                    text = label
                    textSize = 11.5f
                    isCheckable = false
                    chipBackgroundColor = ColorStateList.valueOf(surfaceColor)
                    chipStrokeColor = ColorStateList.valueOf(colorForCategory(cat))
                    chipStrokeWidth = dm.density * 1f
                    setTextColor(textPrimary)
                    chipMinHeight = dm.density * 32f
                    setEnsureMinTouchTargetSize(false)
                    setOnClickListener {
                        if (targetNegative) {
                            onAppendNegative(formatted)
                            tvStatus.text = "已追加到负向：$formatted"
                        } else {
                            onAppendPositive(formatted)
                            tvStatus.text = "已追加到正向：$formatted"
                        }
                    }
                }
                tagChipGroup.addView(chip)
            }
            tagScroll.scrollTo(0, 0)
        }

        fun showCategory(idx: Int) {
            selectedGroupIdx = idx.coerceIn(0, groups.lastIndex.coerceAtLeast(0))
            val grp = groups.getOrNull(selectedGroupIdx) ?: return
            // Auto-switch target to Negative when tapping the Negative Classics category
            if (grp.name.contains("负向")) {
                toggleGroup.check(btnToNeg.id)
            }
            renderTagChips(grp.tags.map { Triple(it.formatForAnima(), it.zh, it.category) })
        }

        // Populate category chips
        val surfaceDark = ContextCompat.getColor(context, R.color.surface_dark)
        val strokeColor = ContextCompat.getColor(context, R.color.stroke_subtle)
        val accentCyan = ContextCompat.getColor(context, R.color.accent_cyan)
        val textPrimary = ContextCompat.getColor(context, R.color.text_primary)

        groups.forEachIndexed { idx, grp ->
            val chip = Chip(context).apply {
                id = View.generateViewId()
                text = "${grp.icon} ${grp.name}"
                textSize = 11.5f
                isCheckable = true
                isChecked = (idx == 0)
                setTypeface(null, if (idx == 0) Typeface.BOLD else Typeface.NORMAL)
                chipBackgroundColor = ColorStateList(
                    arrayOf(intArrayOf(android.R.attr.state_checked), intArrayOf()),
                    intArrayOf(accentCyan, surfaceDark)
                )
                setTextColor(
                    ColorStateList(
                        arrayOf(intArrayOf(android.R.attr.state_checked), intArrayOf()),
                        intArrayOf(ContextCompat.getColor(context, R.color.bg_dark), textPrimary)
                    )
                )
                chipStrokeColor = ColorStateList.valueOf(strokeColor)
                chipStrokeWidth = dm.density * 1f
                setEnsureMinTouchTargetSize(false)
                setOnClickListener {
                    etSearch.setText("")
                    showCategory(idx)
                }
            }
            catStrip.addView(chip)
        }

        if (groups.isNotEmpty()) showCategory(0)

        etSearch.addTextChangedListener(object : TextWatcher {
            override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) = Unit
            override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) = Unit
            override fun afterTextChanged(s: Editable?) {
                val q = s?.toString()?.trim() ?: ""
                searchJob?.cancel()
                if (q.isEmpty()) {
                    catScroll.visibility = View.VISIBLE
                    showCategory(selectedGroupIdx)
                    return
                }
                catScroll.visibility = View.GONE
                searchJob = scope.launch {
                    delay(70L)
                    val hits = withContext(Dispatchers.Default) { index.search(q, limit = 60) }
                    if (hits.isEmpty()) {
                        tvStatus.text = "未找到与 “$q” 匹配的词条"
                        tagChipGroup.removeAllViews()
                    } else {
                        tvStatus.text = "全库命中 ${hits.size} 条（按 Danbooru 热度排序 · 点击追加）"
                        renderTagChips(hits.map { Triple(it.formatForAnima(), it.zh, it.category) })
                    }
                }
            }
        })

        MaterialAlertDialogBuilder(context)
            .setTitle("🏷 分类 Tag 词典 (${index.size / 1000}k 全量中英)")
            .setView(root)
            .setPositiveButton("完成", null)
            .show()
    }
}
