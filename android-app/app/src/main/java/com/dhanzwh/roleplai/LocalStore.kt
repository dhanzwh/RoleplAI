package com.dhanzwh.roleplai

import android.content.Context
import android.content.SharedPreferences
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.util.Base64
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.serialization.encodeToString
import kotlinx.serialization.decodeFromString
import kotlinx.serialization.json.Json
import java.io.File
import java.security.KeyStore
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec

internal class LocalStore(context: Context) {
    private val root = File(context.filesDir, "roleplai-data").apply { mkdirs() }
    private val sessionsDir = File(root, "sessions").apply { mkdirs() }
    private val indexFile = File(sessionsDir, "index.json")
    private val json = Json { ignoreUnknownKeys = true; encodeDefaults = true }

    suspend fun loadSessions(): List<RoleplaySession> = withContext(Dispatchers.IO) {
        if (!indexFile.isFile) return@withContext emptyList()
        val ids = runCatching { json.decodeFromString<List<String>>(indexFile.readText()) }.getOrDefault(emptyList())
        ids.mapNotNull { id ->
            val file = sessionFile(id)
            runCatching { if (file.isFile) json.decodeFromString<RoleplaySession>(file.readText()) else null }.getOrNull()
        }.sortedByDescending { it.updatedAt }
    }

    suspend fun saveSession(session: RoleplaySession) = withContext(Dispatchers.IO) {
        val destination = sessionFile(session.id)
        val temporary = File(sessionsDir, destination.name + ".tmp")
        temporary.writeText(json.encodeToString(session))
        if (!temporary.renameTo(destination)) {
            destination.writeText(temporary.readText())
            temporary.delete()
        }
        val currentIds = if (indexFile.isFile) runCatching {
            json.decodeFromString<List<String>>(indexFile.readText())
        }.getOrDefault(emptyList()) else emptyList()
        val ids = (listOf(session.id) + currentIds.filterNot { it == session.id }).distinct()
        val indexTemp = File(sessionsDir, "index.json.tmp")
        indexTemp.writeText(json.encodeToString(ids))
        if (!indexTemp.renameTo(indexFile)) {
            indexFile.writeText(indexTemp.readText())
            indexTemp.delete()
        }
    }

    suspend fun deleteSession(id: String) = withContext(Dispatchers.IO) {
        sessionFile(id).delete()
        val ids = if (indexFile.isFile) runCatching {
            json.decodeFromString<List<String>>(indexFile.readText())
        }.getOrDefault(emptyList()) else emptyList()
        indexFile.writeText(json.encodeToString(ids.filterNot { it == id }))
    }

    suspend fun loadSettings(context: Context): AppSettings = withContext(Dispatchers.IO) {
        val encrypted = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getString(SETTINGS, null)
            ?: return@withContext AppSettings()
        runCatching { json.decodeFromString<AppSettings>(SecretVault.decrypt(encrypted)) }.getOrDefault(AppSettings())
    }

    suspend fun saveSettings(context: Context, settings: AppSettings) = withContext(Dispatchers.IO) {
        val encrypted = SecretVault.encrypt(json.encodeToString(settings))
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().putString(SETTINGS, encrypted).commit()
    }

    suspend fun saveImportedCard(context: Context, card: CharacterCard) = withContext(Dispatchers.IO) {
        val folder = File(root, "characters").apply { mkdirs() }
        val safe = card.name.replace(Regex("[^A-Za-z0-9._-]"), "_").take(48).ifBlank { "character" }
        File(folder, "$safe.json").writeText(json.encodeToString(card))
    }

    private fun sessionFile(id: String): File {
        val safe = id.replace(Regex("[^A-Za-z0-9_-]"), "_")
        require(safe.isNotBlank()) { "Invalid session identifier." }
        return File(sessionsDir, "$safe.json")
    }

    private companion object {
        const val PREFS = "roleplai_secure_preferences"
        const val SETTINGS = "encrypted_settings"
    }
}

private object SecretVault {
    private const val ALIAS = "com.dhanzwh.roleplai.settings.aes"
    private const val TRANSFORMATION = "AES/GCM/NoPadding"

    private fun secretKey(): SecretKey {
        val keyStore = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
        (keyStore.getKey(ALIAS, null) as? SecretKey)?.let { return it }
        val generator = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, "AndroidKeyStore")
        generator.init(
            KeyGenParameterSpec.Builder(
                ALIAS,
                KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT
            )
                .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
                .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
                .setRandomizedEncryptionRequired(true)
                .build()
        )
        return generator.generateKey()
    }

    fun encrypt(plainText: String): String {
        val cipher = Cipher.getInstance(TRANSFORMATION)
        cipher.init(Cipher.ENCRYPT_MODE, secretKey())
        val encrypted = cipher.doFinal(plainText.toByteArray(Charsets.UTF_8))
        val payload = cipher.iv + encrypted
        return Base64.encodeToString(payload, Base64.NO_WRAP)
    }

    fun decrypt(encoded: String): String {
        val payload = Base64.decode(encoded, Base64.NO_WRAP)
        require(payload.size > 12) { "Encrypted settings are corrupted." }
        val iv = payload.copyOfRange(0, 12)
        val cipherText = payload.copyOfRange(12, payload.size)
        val cipher = Cipher.getInstance(TRANSFORMATION)
        cipher.init(Cipher.DECRYPT_MODE, secretKey(), GCMParameterSpec(128, iv))
        return String(cipher.doFinal(cipherText), Charsets.UTF_8)
    }
}
