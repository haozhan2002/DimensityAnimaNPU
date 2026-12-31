package com.dimensity.anima.tags

import android.text.Editable
import android.text.TextWatcher
import android.view.View
import android.widget.EditText
import android.widget.TextView
import androidx.recyclerview.widget.DividerItemDecoration
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Attaches real-time offline bilingual tag autocompletion to a multi-tag [EditText],
 * rendering suggestions in an inline non-focus-stealing panel directly underneath the input
 * (works smoothly with Chinese Pinyin IMEs and Android Edge-to-Edge ScrollViews).
 */
class TagAutocompleteHelper(
    private val editText: EditText,
    private val panelView: View,
    private val recyclerView: RecyclerView,
    private val headerView: TextView,
    closeButton: View,
    private val scope: CoroutineScope,
    private val getIndex: suspend () -> TagIndex
) {
    private var suppressWatcher = false
    private var activeToken: PromptTokenParser.ActiveToken? = null
    private var searchJob: Job? = null

    private val adapter = TagSuggestionAdapter { entry ->
        applySelection(entry)
    }

    init {
        recyclerView.layoutManager = LinearLayoutManager(editText.context)
        recyclerView.adapter = adapter
        recyclerView.itemAnimator = null
        recyclerView.addItemDecoration(
            DividerItemDecoration(editText.context, DividerItemDecoration.VERTICAL)
        )

        closeButton.setOnClickListener { hidePanel() }

        editText.addTextChangedListener(object : TextWatcher {
            override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) = Unit
            override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) = Unit
            override fun afterTextChanged(s: Editable?) {
                if (suppressWatcher || !editText.hasFocus()) return
                scheduleSearch(s?.toString() ?: "", editText.selectionStart)
            }
        })

        editText.setOnFocusChangeListener { _, hasFocus ->
            if (!hasFocus) {
                // Slight delay so tapping a suggestion item completes before hiding
                panelView.postDelayed({
                    if (!editText.hasFocus()) hidePanel()
                }, 160L)
            }
        }
    }

    /** Programmatically sets text without triggering an unwanted suggestion popup. */
    fun setTextSilently(text: String) {
        suppressWatcher = true
        try {
            editText.setText(text)
        } finally {
            suppressWatcher = false
        }
        hidePanel()
    }

    fun hidePanel() {
        searchJob?.cancel()
        activeToken = null
        panelView.visibility = View.GONE
    }

    private fun scheduleSearch(fullText: String, cursorPos: Int) {
        searchJob?.cancel()
        val token = PromptTokenParser.extractActiveToken(fullText, cursorPos)
        if (token == null) {
            hidePanel()
            return
        }

        val q = token.query
        val shouldTrigger = q.startsWith("@") ||
            TagIndex.containsCjk(q) ||
            q.length >= 2
        if (!shouldTrigger) {
            hidePanel()
            return
        }

        activeToken = token
        searchJob = scope.launch {
            delay(55L)
            val results = runCatching {
                val index = getIndex()
                withContext(Dispatchers.Default) {
                    index.search(q, limit = 24)
                }
            }.getOrElse { emptyList() }
            if (!editText.hasFocus()) return@launch
            if (results.isEmpty()) {
                panelView.visibility = View.GONE
            } else {
                val hintPrefix = if (q.startsWith("@")) "画师联想（自动补 @）" else "Tag 联想补全"
                headerView.text = "$hintPrefix · “$q” (${results.size} 条 · 点选插入)"
                adapter.submitList(results)
                recyclerView.scrollToPosition(0)
                panelView.visibility = View.VISIBLE
            }
        }
    }

    private fun applySelection(entry: TagEntry) {
        val currentText = editText.text?.toString() ?: ""
        val token = PromptTokenParser.extractActiveToken(currentText, editText.selectionStart)
            ?: activeToken
            ?: return

        val res = PromptTokenParser.applyCompletion(currentText, token, entry.formatForAnima())
        suppressWatcher = true
        try {
            editText.setText(res.newText)
            editText.setSelection(res.newCursor.coerceIn(0, res.newText.length))
        } finally {
            suppressWatcher = false
        }
        hidePanel()
    }
}
