package com.dhanzwh.roleplai

import android.content.Context
import android.net.Uri
import android.util.Base64
import org.json.JSONObject
import java.io.DataInputStream
import java.io.InputStream
import java.util.zip.InflaterInputStream

internal object TavernCardImporter {
    private val pngSignature = byteArrayOf(
        0x89.toByte(), 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a
    )

    fun read(context: Context, uri: Uri): CharacterCard {
        val input = context.contentResolver.openInputStream(uri)
            ?: throw IllegalArgumentException("Could not open the selected image.")
        input.use { return parse(it) }
    }

    fun parse(input: InputStream): CharacterCard {
        val data = DataInputStream(input.buffered())
        val signature = ByteArray(8)
        data.readFully(signature)
        require(signature.contentEquals(pngSignature)) { "The selected file is not a valid PNG image." }

        while (true) {
            val length = try { data.readInt() } catch (_: Exception) { break }
            require(length in 0..16_777_216) { "PNG metadata chunk is too large." }
            val typeBytes = ByteArray(4)
            data.readFully(typeBytes)
            val type = String(typeBytes, Charsets.US_ASCII)
            val chunk = ByteArray(length)
            data.readFully(chunk)
            data.readInt() // CRC is not used to decode the text payload.
            val payload = when (type) {
                "tEXt" -> parseTextChunk(chunk)
                "zTXt" -> parseCompressedTextChunk(chunk)
                "iTXt" -> parseInternationalTextChunk(chunk)
                else -> null
            }
            if (payload != null) return fromCharacterJson(payload)
            if (type == "IEND") break
        }
        throw IllegalArgumentException("No Tavern character data ('chara') was found in this PNG.")
    }

    private fun parseTextChunk(bytes: ByteArray): String? {
        val split = bytes.indexOf(0)
        if (split < 0) return null
        val keyword = String(bytes, 0, split, Charsets.ISO_8859_1)
        if (keyword != "chara") return null
        return String(bytes, split + 1, bytes.size - split - 1, Charsets.UTF_8)
    }

    private fun parseCompressedTextChunk(bytes: ByteArray): String? {
        val split = bytes.indexOf(0)
        if (split < 0 || String(bytes, 0, split, Charsets.ISO_8859_1) != "chara") return null
        if (split + 2 > bytes.size || bytes[split + 1].toInt() != 0) return null
        return InflaterInputStream(bytes.inputStream(split + 2, bytes.size - split - 2)).bufferedReader(Charsets.UTF_8).use { it.readText() }
    }

    private fun parseInternationalTextChunk(bytes: ByteArray): String? {
        var cursor = bytes.indexOf(0)
        if (cursor < 0 || String(bytes, 0, cursor, Charsets.ISO_8859_1) != "chara") return null
        cursor += 1
        if (cursor + 2 > bytes.size) return null
        val compressed = bytes[cursor].toInt() != 0
        cursor += 2 // compression flag and method
        cursor = nextZero(bytes, cursor) + 1 // language tag
        cursor = nextZero(bytes, cursor) + 1 // translated keyword
        if (cursor < 0 || cursor > bytes.size) return null
        val text = bytes.copyOfRange(cursor, bytes.size)
        val decoded = if (compressed) InflaterInputStream(text.inputStream()).bufferedReader(Charsets.UTF_8).use { it.readText() }
            else String(text, Charsets.UTF_8)
        return decoded
    }

    private fun nextZero(bytes: ByteArray, start: Int): Int {
        for (index in start until bytes.size) if (bytes[index].toInt() == 0) return index
        return -1
    }

    private fun fromCharacterJson(raw: String): CharacterCard {
        val decoded = runCatching { String(Base64.decode(raw.trim(), Base64.DEFAULT), Charsets.UTF_8) }.getOrNull()
        val jsonText = decoded?.takeIf { it.trimStart().startsWith("{") } ?: raw
        val root = JSONObject(jsonText)
        val data = root.optJSONObject("data") ?: root
        val name = data.optString("name").ifBlank { "Imported character" }
        return CharacterCard(
            name = name,
            description = data.optString("description"),
            personality = data.optString("personality"),
            scenario = data.optString("scenario"),
            firstMessage = data.optString("first_mes"),
            creatorNotes = data.optString("creator_notes"),
            rawJson = jsonText
        )
    }
}
