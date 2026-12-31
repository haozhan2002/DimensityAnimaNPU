package com.dimensity.anima.tags

/**
 * Single Danbooru / Anima tag entry with category, popularity count, Chinese translation,
 * and optional English aliases.
 *
 * Danbooru category codes:
 *   0 = General (通用)
 *   1 = Artist (画师 -> auto-prefixed with '@' for Anima)
 *   3 = Copyright / Series (作品)
 *   4 = Character (角色)
 *   5 = Meta / Quality / Era / Safety (画质/元标签)
 */
data class TagEntry(
    val tag: String,
    val category: Int,
    val postCount: Int,
    val zh: String,
    val aliases: String = ""
) {
    /** Official Anima prompt insertion format: spaces for multi-word tags, '@' prefix for artists. */
    fun formatForAnima(): String {
        return if (category == CAT_ARTIST && !tag.startsWith("@")) {
            "@$tag"
        } else {
            tag
        }
    }

    fun categoryLabel(): String = when (category) {
        CAT_ARTIST -> "画师@"
        CAT_COPYRIGHT -> "作品"
        CAT_CHARACTER -> "角色"
        CAT_META -> "画质"
        else -> "通用"
    }

    fun formattedCount(): String = when {
        postCount >= 1_000_000 -> "%.1fM".format(postCount / 1_000_000.0)
        postCount >= 1_000 -> "%.1fk".format(postCount / 1_000.0)
        postCount > 0 -> postCount.toString()
        else -> ""
    }

    companion object {
        const val CAT_GENERAL = 0
        const val CAT_ARTIST = 1
        const val CAT_COPYRIGHT = 3
        const val CAT_CHARACTER = 4
        const val CAT_META = 5
    }
}

data class TagCategoryItem(
    val tag: String,
    val zh: String,
    val category: Int
) {
    fun formatForAnima(): String =
        if (category == TagEntry.CAT_ARTIST && !tag.startsWith("@")) "@$tag" else tag
}

data class TagCategoryGroup(
    val name: String,
    val icon: String,
    val tags: List<TagCategoryItem>
)

data class TagDictStatus(
    val totalCount: Int,
    val zhCount: Int,
    val sourceLabel: String,
    val isCustom: Boolean
)
