package com.dimensity.anima.storage

import android.content.Context
import android.graphics.BitmapFactory
import android.view.LayoutInflater
import android.view.ViewGroup
import androidx.recyclerview.widget.RecyclerView
import com.dimensity.anima.databinding.ItemHistoryCardBinding
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

class HistoryAdapter(
    private val context: Context,
    private val onPreviewClick: (GeneratedImageRecord) -> Unit,
    private val onReuseParamsClick: (GeneratedImageRecord) -> Unit,
    private val onSaveToGalleryClick: (GeneratedImageRecord) -> Unit,
    private val onShareClick: (GeneratedImageRecord) -> Unit,
    private val onDeleteClick: (GeneratedImageRecord) -> Unit
) : RecyclerView.Adapter<HistoryAdapter.HistoryViewHolder>() {

    private val items = mutableListOf<GeneratedImageRecord>()
    private val dateFormat = SimpleDateFormat("MM-dd HH:mm:ss", Locale.getDefault())

    fun submitList(records: List<GeneratedImageRecord>) {
        items.clear()
        items.addAll(records)
        notifyDataSetChanged()
    }

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): HistoryViewHolder {
        val binding = ItemHistoryCardBinding.inflate(LayoutInflater.from(parent.context), parent, false)
        return HistoryViewHolder(binding)
    }

    override fun onBindViewHolder(holder: HistoryViewHolder, position: Int) {
        holder.bind(items[position])
    }

    override fun getItemCount(): Int = items.size

    inner class HistoryViewHolder(
        private val binding: ItemHistoryCardBinding
    ) : RecyclerView.ViewHolder(binding.root) {

        fun bind(record: GeneratedImageRecord) {
            val file = HistoryRepository.getImageFile(context, record)
            val opts = BitmapFactory.Options().apply { inSampleSize = 2 }
            val thumb = runCatching { BitmapFactory.decodeFile(file.absolutePath, opts) }.getOrNull()
            binding.ivHistoryThumb.setImageBitmap(thumb)

            val timeStr = dateFormat.format(Date(record.createdAtMs))
            val secStr = "%.1fs".format(record.totalTimeMs / 1000.0)
            val accTag = if (record.ditUsedNpu) "NPU" else "CPU"
            binding.tvHistoryMeta.text = "$timeStr · $secStr · $accTag"
            binding.tvHistoryParams.text =
                "${record.width}×${record.height} · ${record.steps}步 · CFG ${record.cfgScale} · Seed ${record.seed}"
            binding.tvHistoryPrompt.text = record.prompt.ifBlank { "(空提示词)" }

            binding.ivHistoryThumb.setOnClickListener { onPreviewClick(record) }
            binding.btnHistoryReuse.setOnClickListener { onReuseParamsClick(record) }
            binding.btnHistorySave.setOnClickListener { onSaveToGalleryClick(record) }
            binding.btnHistoryShare.setOnClickListener { onShareClick(record) }
            binding.btnHistoryDelete.setOnClickListener { onDeleteClick(record) }
        }
    }
}
