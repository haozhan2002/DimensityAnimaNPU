package com.dimensity.anima.storage

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.util.UUID

data class GenerationPreset(
    val id: String,
    val name: String,
    val prompt: String,
    val negativePrompt: String,
    val width: Int = 512,
    val height: Int = 512,
    val steps: Int,
    val cfgScale: Float,
    val seed: Long,
    val randomSeed: Boolean
)

/**
 * Manages named user generation parameter presets persisted in SharedPreferences.
 */
object PresetRepository {

    private const val PREFS_NAME = "dimensity_anima_presets"
    private const val KEY_PRESETS_JSON = "presets_json"
    private const val KEY_SEEDED = "presets_seeded_v1"

    private fun defaultPresets(): List<GenerationPreset> = listOf(
        GenerationPreset(
            id = "preset_cyber_girl",
            name = "赛博银发少女 (默认 8步)",
            prompt = "masterpiece, best quality, 1girl, silver hair, glowing cyan eyes, cyberpunk night city rooftop, cinematic lighting, anime illustration",
            negativePrompt = "lowres, bad anatomy, blurry, worst quality",
            steps = 8,
            cfgScale = 1.0f,
            seed = 42L,
            randomSeed = true
        ),
        GenerationPreset(
            id = "preset_sakura_sunset",
            name = "樱花日落竖图 (512×768 · 8步)",
            prompt = "masterpiece, best quality, 1girl, long black hair, school uniform, standing under cherry blossom trees, golden sunset sky, floating petals, warm rim light, detailed anime art",
            negativePrompt = "lowres, bad hands, blurry, worst quality",
            width = 512,
            height = 768,
            steps = 8,
            cfgScale = 1.0f,
            seed = 1024L,
            randomSeed = true
        ),
        GenerationPreset(
            id = "preset_fast_sketch",
            name = "极速出图测试 (6步)",
            prompt = "masterpiece, best quality, 1girl, white hair, blue eyes, mage cloak, glowing crystal staff, fantasy forest, anime style",
            negativePrompt = "lowres, blurry, worst quality",
            steps = 6,
            cfgScale = 1.0f,
            seed = 8888L,
            randomSeed = true
        )
    )

    @Synchronized
    fun listPresets(context: Context): List<GenerationPreset> {
        val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        if (!prefs.getBoolean(KEY_SEEDED, false)) {
            val defaults = defaultPresets()
            writePresets(context, defaults)
            prefs.edit().putBoolean(KEY_SEEDED, true).apply()
            return defaults
        }
        val raw = prefs.getString(KEY_PRESETS_JSON, null) ?: return emptyList()
        return runCatching {
            val arr = JSONArray(raw)
            val list = ArrayList<GenerationPreset>(arr.length())
            for (i in 0 until arr.length()) {
                val o = arr.getJSONObject(i)
                list.add(
                    GenerationPreset(
                        id = o.optString("id", UUID.randomUUID().toString().substring(0, 8)),
                        name = o.optString("name", "未命名预设"),
                        prompt = o.optString("prompt", ""),
                        negativePrompt = o.optString("negativePrompt", ""),
                        width = o.optInt("width", 512),
                        height = o.optInt("height", 512),
                        steps = o.optInt("steps", 8),
                        cfgScale = o.optDouble("cfgScale", 1.0).toFloat(),
                        seed = o.optLong("seed", 42L),
                        randomSeed = o.optBoolean("randomSeed", true)
                    )
                )
            }
            list
        }.getOrElse { emptyList() }
    }

    @Synchronized
    fun savePreset(context: Context, preset: GenerationPreset): List<GenerationPreset> {
        val current = listPresets(context).toMutableList()
        val existingIdx = current.indexOfFirst { it.name.equals(preset.name, ignoreCase = true) }
        if (existingIdx >= 0) {
            current[existingIdx] = preset.copy(id = current[existingIdx].id)
        } else {
            val newId = preset.id.ifBlank { UUID.randomUUID().toString().substring(0, 8) }
            current.add(0, preset.copy(id = newId))
        }
        writePresets(context, current)
        return current
    }

    @Synchronized
    fun deletePreset(context: Context, id: String): List<GenerationPreset> {
        val current = listPresets(context).toMutableList()
        current.removeAll { it.id == id }
        writePresets(context, current)
        return current
    }

    private fun writePresets(context: Context, list: List<GenerationPreset>) {
        val arr = JSONArray()
        for (p in list) {
            arr.put(
                JSONObject().apply {
                    put("id", p.id)
                    put("name", p.name)
                    put("prompt", p.prompt)
                    put("negativePrompt", p.negativePrompt)
                    put("width", p.width)
                    put("height", p.height)
                    put("steps", p.steps)
                    put("cfgScale", p.cfgScale.toDouble())
                    put("seed", p.seed)
                    put("randomSeed", p.randomSeed)
                }
            )
        }
        context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .edit()
            .putString(KEY_PRESETS_JSON, arr.toString())
            .apply()
    }
}
