package com.dhanzwh.roleplai

import org.json.JSONObject
import java.io.File
import java.util.regex.Pattern

class QwenBpeTokenizer(modelDirectory: File) {
    companion object {
        private const val PAT = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
    }
    private val pattern = Pattern.compile(PAT)
    private val byteToUnicode = buildByteToUnicode()
    private val vocab = HashMap<String, Int>(160_000)
    private val ranks = HashMap<String, Int>(160_000)

    init {
        val vocabFile = File(modelDirectory, "vocab.json")
        val mergesFile = File(modelDirectory, "merges.txt")
        require(vocabFile.isFile && mergesFile.isFile) { "Qwen tokenizer assets are missing." }
        val json = JSONObject(vocabFile.readText())
        val keys = json.keys()
        while (keys.hasNext()) { val key = keys.next(); vocab[key] = json.getInt(key) }
        mergesFile.useLines { lines ->
            var rank = 0
            lines.forEach { line -> if (line.isNotEmpty() && !line.startsWith("#")) ranks[line] = rank++ }
        }
    }

    private fun buildByteToUnicode(): CharArray {
        val bytes = ArrayList<Int>()
        for (value in '!'.code..'~'.code) bytes.add(value)
        for (value in '¡'.code..'¬'.code) bytes.add(value)
        for (value in '®'.code..'ÿ'.code) bytes.add(value)
        val codepoints = ArrayList(bytes)
        var extra = 0
        for (value in 0..255) if (value !in bytes) { bytes.add(value); codepoints.add(256 + extra++) }
        return CharArray(256).also { map -> for (index in bytes.indices) map[bytes[index]] = codepoints[index].toChar() }
    }

    private fun merge(word: String): List<String> {
        var symbols = word.map { it.toString() }
        while (symbols.size > 1) {
            var bestRank = Int.MAX_VALUE; var bestA = ""; var bestB = ""
            for (index in 0 until symbols.size - 1) {
                val rank = ranks[symbols[index] + " " + symbols[index + 1]] ?: continue
                if (rank < bestRank) { bestRank = rank; bestA = symbols[index]; bestB = symbols[index + 1] }
            }
            if (bestRank == Int.MAX_VALUE) break
            val merged = ArrayList<String>(symbols.size)
            var index = 0
            while (index < symbols.size) {
                if (index < symbols.size - 1 && symbols[index] == bestA && symbols[index + 1] == bestB) {
                    merged.add(bestA + bestB); index += 2
                } else { merged.add(symbols[index]); index++ }
            }
            symbols = merged
        }
        return symbols
    }

    fun encode(text: String): IntArray {
        val ids = ArrayList<Int>()
        val matcher = pattern.matcher(text)
        while (matcher.find()) {
            val bytes = matcher.group().toByteArray(Charsets.UTF_8)
            val mapped = buildString(bytes.size) { bytes.forEach { append(byteToUnicode[it.toInt() and 0xff]) } }
            merge(mapped).forEach { token -> vocab[token]?.let(ids::add) }
        }
        return ids.toIntArray()
    }
}
