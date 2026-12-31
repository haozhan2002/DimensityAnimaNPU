package com.dimensity.anima

import com.dimensity.anima.download.ModelScopeRepository
import com.dimensity.anima.models.CompiledResolutionCache
import com.dimensity.anima.models.ModelLibraryRepository
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class ModelLibraryTest {

    @Test
    fun slotIdSanitizationAndRepoMapping_isDeterministicAndSafe() {
        assertEquals("anima_turbo_v1_2", ModelLibraryRepository.deriveSlotIdFromRepo(ModelScopeRepository.REPO_ANIMA_TURBO_V12))
        assertEquals("anima_turbo_v1_1", ModelLibraryRepository.deriveSlotIdFromRepo(ModelScopeRepository.REPO_ANIMA_TURBO_V11))
        assertEquals("my_custom_anima_fp16", ModelLibraryRepository.deriveSlotIdFromRepo("alice/My Custom Anima FP16"))
        assertEquals("local_test_01", ModelLibraryRepository.sanitizeSlotId("  Local/Test:01!! "))
    }

    @Test
    fun compiledResolutionCache_formatsPairedPortraitLandscapeAndCompleteness() {
        val c1024 = CompiledResolutionCache(
            slotId = "anima_turbo_v1_2",
            seqLen = 1024,
            cacheDir = File("/tmp/s1024"),
            sizeBytes = 3_400_000_000L,
            compiledSegments = 7,
            totalSegments = 7,
            lastCompiledAtMs = 1L
        )
        assertEquals("512×512", c1024.resolutionLabel())
        assertTrue(c1024.isComplete)

        val c1536 = c1024.copy(seqLen = 1536)
        assertEquals("512×768 / 768×512", c1536.resolutionLabel())

        val c3072 = c1024.copy(seqLen = 3072, compiledSegments = 4)
        assertEquals("768×1024 / 1024×768", c3072.resolutionLabel())
        assertFalse(c3072.isComplete)

        val cCustom = c1024.copy(seqLen = 1920, customResHint = "640×768")
        assertEquals("640×768", cCustom.resolutionLabel())
    }
}
