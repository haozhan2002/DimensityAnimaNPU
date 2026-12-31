package com.dimensity.anima.tags

/**
 * Cursor-aware partial-tag parser and replacer for comma-separated prompt editors.
 *
 * Handles:
 *  - English `,`, Chinese `，`, and newline `\n` delimiters
 *  - Preserves surrounding weight/grouping syntax such as `(silver ha:1.2)` -> `(silver hair:1.2)`
 *  - Preserves leading `@` artist query (`@wl` -> `@wlop`)
 *  - Automatically appends `, ` when completing at the end of a prompt or before plain text,
 *    without duplicating an existing comma or breaking closing weight brackets.
 */
object PromptTokenParser {

    data class ActiveToken(
        /** Character start index in original text of the editable tag substring (excluding leading spaces/brackets). */
        val start: Int,
        /** Character end index in original text of the editable tag substring (excluding trailing `:weight)` or delimiter). */
        val end: Int,
        /** The user's typed query up to the cursor (trimmed). Empty if cursor is on whitespace/punctuation. */
        val query: String,
        /** Whether this token sits inside weight syntax like `(tag:1.2)` where no trailing comma should be inserted inside. */
        val insideWeightWrapper: Boolean
    )

    data class ReplacementResult(
        val newText: String,
        val newCursor: Int
    )

    private fun isDelimiter(c: Char): Boolean = c == ',' || c == '，' || c == '\n'

    private fun isOpeningWrapper(c: Char): Boolean = c == '(' || c == '[' || c == '{'

    private fun isClosingWrapper(c: Char): Boolean = c == ')' || c == ']' || c == '}'

    /**
     * Extracts the active tag fragment around [cursorPos] in [text].
     * Returns null if there is no non-blank query before the cursor.
     */
    fun extractActiveToken(text: String, cursorPos: Int): ActiveToken? {
        if (text.isEmpty()) return null
        val cursor = cursorPos.coerceIn(0, text.length)

        // Find enclosing comma/newline segment [segStart, segEnd)
        var segStart = cursor
        while (segStart > 0 && !isDelimiter(text[segStart - 1])) {
            segStart--
        }
        var segEnd = cursor
        while (segEnd < text.length && !isDelimiter(text[segEnd])) {
            segEnd++
        }

        // Advance tokenStart past leading whitespace and opening weight brackets like '(' / '[' / '{'
        var tokenStart = segStart
        var openedWrapper = false
        while (tokenStart < cursor) {
            val ch = text[tokenStart]
            if (ch.isWhitespace()) {
                tokenStart++
            } else if (isOpeningWrapper(ch)) {
                openedWrapper = true
                tokenStart++
            } else {
                break
            }
        }

        // Trim tokenEnd backward past trailing whitespace, closing brackets, and optional `:1.2` weight suffix
        var tokenEnd = segEnd
        var closedWrapper = false
        while (tokenEnd > cursor) {
            val ch = text[tokenEnd - 1]
            if (ch.isWhitespace()) {
                tokenEnd--
            } else if (isClosingWrapper(ch)) {
                closedWrapper = true
                tokenEnd--
            } else {
                break
            }
        }

        // If inside wrapper and there's a weight colon like `:1.2` after cursor, stop tokenEnd before ':'
        if (openedWrapper || closedWrapper) {
            val colonIdx = text.indexOf(':', startIndex = cursor)
            if (colonIdx in cursor until tokenEnd) {
                val afterColon = text.substring(colonIdx + 1, tokenEnd).trim()
                if (afterColon.isEmpty() || afterColon.all { it.isDigit() || it == '.' || it == '-' }) {
                    tokenEnd = colonIdx
                }
            }
        }

        // Trim whitespace immediately before tokenEnd
        while (tokenEnd > cursor && text[tokenEnd - 1].isWhitespace()) {
            tokenEnd--
        }

        if (cursor <= tokenStart) return null
        val rawQuery = text.substring(tokenStart, cursor).trim()
        if (rawQuery.isEmpty()) return null
        // Avoid triggering autocomplete when cursor is typing a numeric weight right after ':'
        if (rawQuery.contains(':')) {
            val afterColon = rawQuery.substringAfterLast(':')
            if (afterColon.isEmpty() || afterColon.all { it.isDigit() || it == '.' }) {
                return null
            }
        }

        return ActiveToken(
            start = tokenStart,
            end = tokenEnd.coerceAtLeast(cursor),
            query = rawQuery,
            insideWeightWrapper = openedWrapper || closedWrapper
        )
    }

    /**
     * Replaces the [token] range in [text] with [formattedTag], handling trailing `, ` cleanly.
     */
    fun applyCompletion(
        text: String,
        token: ActiveToken,
        formattedTag: String
    ): ReplacementResult {
        val before = text.substring(0, token.start)
        val after = text.substring(token.end)
        val trimmedAfter = after.trimStart()

        val shouldAppendComma = !token.insideWeightWrapper &&
            (trimmedAfter.isEmpty() || !isDelimiter(trimmedAfter[0]))

        val inserted = if (shouldAppendComma) "$formattedTag, " else formattedTag
        val newText = before + inserted + after
        val newCursor = before.length + inserted.length
        return ReplacementResult(newText, newCursor)
    }

    /**
     * Appends [formattedTag] to the end of [existing] (used by the Category Quick-Pick Browser),
     * avoiding duplicate consecutive commas or inserting a duplicate tag if already present.
     */
    fun appendTagCleanly(existing: String, formattedTag: String): String {
        val trimmed = existing.trim()
        if (trimmed.isEmpty()) return "$formattedTag, "

        // Check if tag already exists as an exact comma-separated entry
        val parts = trimmed.split(',', '，', '\n').map { it.trim().lowercase() }
        if (formattedTag.lowercase() in parts) {
            return existing
        }

        val cleanBase = trimmed.trimEnd(',', '，', ' ', '\t')
        return if (cleanBase.isEmpty()) "$formattedTag, " else "$cleanBase, $formattedTag, "
    }

    /**
     * Normalizes Chinese commas, redundant spaces, and duplicate commas in a prompt.
     */
    fun cleanupPrompt(raw: String): String {
        return raw.replace('，', ',')
            .split(',')
            .map { it.trim().replace(Regex("\\s+"), " ") }
            .filter { it.isNotEmpty() }
            .joinToString(", ")
    }
}
