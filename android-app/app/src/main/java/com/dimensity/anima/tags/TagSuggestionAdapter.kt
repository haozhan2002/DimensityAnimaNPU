package com.dimensity.anima.tags

import android.graphics.drawable.GradientDrawable
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.TextView
import androidx.core.content.ContextCompat
import androidx.recyclerview.widget.RecyclerView
import com.dimensity.anima.R

class TagSuggestionAdapter(
    private val onTagClicked: (TagEntry) -> Unit
) : RecyclerView.Adapter<TagSuggestionAdapter.VH>() {

    private var items: List<TagEntry> = emptyList()

    fun submitList(newItems: List<TagEntry>) {
        items = newItems
        notifyDataSetChanged()
    }

    override fun getItemCount(): Int = items.size

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): VH {
        val view = LayoutInflater.from(parent.context)
            .inflate(R.layout.item_tag_suggestion, parent, false)
        return VH(view)
    }

    override fun onBindViewHolder(holder: VH, position: Int) {
        val entry = items[position]
        val ctx = holder.itemView.context

        holder.tvEnglish.text = entry.formatForAnima()
        if (entry.zh.isNotEmpty()) {
            holder.tvChinese.visibility = View.VISIBLE
            holder.tvChinese.text = entry.zh
        } else {
            holder.tvChinese.visibility = View.GONE
        }
        holder.tvCount.text = entry.formattedCount()

        val colorRes = when (entry.category) {
            TagEntry.CAT_ARTIST -> R.color.accent_amber
            TagEntry.CAT_COPYRIGHT -> R.color.accent_green
            TagEntry.CAT_CHARACTER -> R.color.accent_purple
            TagEntry.CAT_META -> R.color.accent_blue
            else -> R.color.accent_cyan
        }
        val bg = GradientDrawable().apply {
            cornerRadius = ctx.resources.displayMetrics.density * 5f
            setColor(ContextCompat.getColor(ctx, colorRes))
        }
        holder.tvCategory.background = bg
        holder.tvCategory.text = entry.categoryLabel()

        holder.itemView.setOnClickListener { onTagClicked(entry) }
    }

    class VH(itemView: View) : RecyclerView.ViewHolder(itemView) {
        val tvCategory: TextView = itemView.findViewById(R.id.tvTagCategory)
        val tvEnglish: TextView = itemView.findViewById(R.id.tvTagEnglish)
        val tvChinese: TextView = itemView.findViewById(R.id.tvTagChinese)
        val tvCount: TextView = itemView.findViewById(R.id.tvTagCount)
    }
}
