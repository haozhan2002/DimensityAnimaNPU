package com.dimensity.anima

import com.dimensity.anima.tags.PromptTokenParser
import com.dimensity.anima.tags.TagEntry
import com.dimensity.anima.tags.TagIndex
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.File
import java.io.FileInputStream
import java.util.zip.GZIPInputStream

class TagAutocompleteTest {

    @Test
    fun promptTokenParser_handlesCommasChineseWeightsAndArtists() {
        // 1. Standard English prefix at end
        val t1 = PromptTokenParser.extractActiveToken("1girl, silv", 11)
        assertNotNull(t1)
        assertEquals("silv", t1!!.query)
        val r1 = PromptTokenParser.applyCompletion("1girl, silv", t1, "silver hair")
        assertEquals("1girl, silver hair, ", r1.newText)
        assertEquals(r1.newText.length, r1.newCursor)

        // 2. Chinese query at end
        val text2 = "masterpiece, 银发"
        val t2 = PromptTokenParser.extractActiveToken(text2, text2.length)
        assertNotNull(t2)
        assertEquals("银发", t2!!.query)
        val r2 = PromptTokenParser.applyCompletion(text2, t2, "silver hair")
        assertEquals("masterpiece, silver hair, ", r2.newText)

        // 3. Inside weight parentheses: (silv:1.2) -> (silver hair:1.2) without breaking parens
        val text3 = "1girl, (silv:1.2), smile"
        val cursor3 = text3.indexOf(':')
        val t3 = PromptTokenParser.extractActiveToken(text3, cursor3)
        assertNotNull(t3)
        assertEquals("silv", t3!!.query)
        assertTrue(t3.insideWeightWrapper)
        val r3 = PromptTokenParser.applyCompletion(text3, t3, "silver hair")
        assertEquals("1girl, (silver hair:1.2), smile", r3.newText)

        // 4. Editing middle tag before existing comma -> must NOT double comma
        val text4 = "1girl, silv, blue eyes"
        val cursor4 = text4.indexOf(", blue")
        val t4 = PromptTokenParser.extractActiveToken(text4, cursor4)
        assertNotNull(t4)
        val r4 = PromptTokenParser.applyCompletion(text4, t4!!, "silver hair")
        assertEquals("1girl, silver hair, blue eyes", r4.newText)

        // 5. Artist @ query
        val text5 = "1girl, @wl"
        val t5 = PromptTokenParser.extractActiveToken(text5, text5.length)
        assertNotNull(t5)
        assertEquals("@wl", t5!!.query)
        val r5 = PromptTokenParser.applyCompletion(text5, t5, "@wlop")
        assertEquals("1girl, @wlop, ", r5.newText)

        // 6. Typing numeric weight after ':' should NOT trigger tag popup
        val text6 = "1girl, (silver hair:1.2"
        assertNull(PromptTokenParser.extractActiveToken(text6, text6.length))

        // 7. Cleanup & append
        assertEquals(
            "1girl, silver hair, blue eyes",
            PromptTokenParser.cleanupPrompt("1girl，  silver hair ,,  blue eyes ")
        )
        assertEquals(
            "1girl, silver hair, ",
            PromptTokenParser.appendTagCleanly("1girl", "silver hair")
        )
        // Duplicate append is a no-op
        assertEquals(
            "1girl, silver hair",
            PromptTokenParser.appendTagCleanly("1girl, silver hair", "silver hair")
        )
    }

    @Test
    fun flexibleCsvParser_supports2Col4ColAnd5ColFormats() {
        val csv = """
            # header
            tag,cat,count,aliases,zh
            1girl,0,6421189,"1girls,sole_female",1个女孩
            wlop,1,15000,"",WLOP画师
            score_9,5,9000000,"score9",最高审美评分
            silver_hair,银发
            hatsune_miku,4,113003,"/hm"
        """.trimIndent()

        val entries = TagIndex.parseFlexibleCsvOrTsv(ByteArrayInputStream(csv.toByteArray(Charsets.UTF_8)))
        assertEquals(5, entries.size)
        assertEquals("1girl", entries[0].tag)
        assertEquals("1个女孩", entries[0].zh)
        assertEquals("@wlop", entries[1].formatForAnima())
        assertEquals("score_9", entries[2].formatForAnima()) // score_9 keeps underscore!
        assertEquals("silver hair", entries[3].tag) // underscore normalized to space
        assertEquals("银发", entries[3].zh)
        assertEquals("hatsune miku", entries[4].tag)
        assertEquals(TagEntry.CAT_CHARACTER, entries[4].category)
    }

    @Test
    fun builtIn150kDictionary_loadsFastAndSearchesEnglishChineseAndArtists() {
        val assetFile = File("src/main/assets/tags/anima_danbooru_zh.tsv.gz")
        if (!assetFile.isFile) return

        val t0 = System.nanoTime()
        val index = GZIPInputStream(FileInputStream(assetFile)).use { gz ->
            TagIndex.parseTsv(gz, sourceLabel = "test", isCustom = false)
        }
        val loadMs = (System.nanoTime() - t0) / 1_000_000.0
        assertTrue("Expected >140k tags, got ${index.size}", index.size > 140_000)
        assertTrue("Expected >90k zh tags, got ${index.zhCount}", index.zhCount > 90_000)

        // 1. English prefix
        val qStart = System.nanoTime()
        val hitsSilv = index.search("silv", 15)
        val searchMs = (System.nanoTime() - qStart) / 1_000_000.0
        assertTrue("silver hair must appear for 'silv'", hitsSilv.any { it.tag == "silver hair" })

        // 2. Underscore/space equivalence
        val hitsLong = index.search("long_h", 10)
        assertEquals("long hair", hitsLong.first().tag)

        // 3. Direct Chinese query -> English tag
        val hitsZhHair = index.search("银发", 15)
        assertTrue("Expected 'silver hair' for '银发', got ${hitsZhHair.take(5).map { it.tag }}", hitsZhHair.any { it.tag == "silver hair" })

        val hitsMiku = index.search("初音未来", 10)
        assertTrue("Expected 'hatsune miku' for '初音未来'", hitsMiku.any { it.tag == "hatsune miku" })

        // 4. Anima artist @ search
        val hitsArtist = index.search("@wlop", 10)
        assertTrue("Expected @wlop in artist search", hitsArtist.any { it.formatForAnima() == "@wlop" })
        assertTrue("All '@' results must be Artist category", hitsArtist.all { it.category == TagEntry.CAT_ARTIST })

        val hitsBareAt = index.search("@", 10)
        assertEquals(10, hitsBareAt.size)
        assertTrue(hitsBareAt.all { it.category == TagEntry.CAT_ARTIST })

        // 5. Anima official score tag
        val hitsScore = index.search("score_9", 5)
        assertEquals("score_9", hitsScore.first().formatForAnima())

        println("Built-in TagIndex verified: ${index.size} tags (${index.zhCount} zh), load=${"%.1f".format(loadMs)}ms, search=${"%.2f".format(searchMs)}ms")
    }
}
