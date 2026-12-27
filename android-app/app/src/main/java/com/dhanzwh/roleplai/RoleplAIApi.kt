package com.dhanzwh.roleplai

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.job
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.job
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import java.io.IOException
import java.util.concurrent.TimeUnit

internal class RoleplAIApi {
    private val client = OkHttpClient.Builder()
        .connectTimeout(20, TimeUnit.SECONDS)
        .writeTimeout(60, TimeUnit.SECONDS)
        .readTimeout(0, TimeUnit.MILLISECONDS)
        .retryOnConnectionFailure(true)
        .build()

    suspend fun health(backend: BackendStatus.Ready): JSONObject = get(backend, "/api/health")

    suspend fun streamChat(
        backend: BackendStatus.Ready,
        session: RoleplaySession,
        settings: AppSettings,
        onEvent: (JSONObject) -> Unit
    ) = withContext(Dispatchers.IO) {
        val messages = JSONArray()
        session.messages.forEach { message ->
            if (message.text.isNotBlank()) {
                messages.put(JSONObject().put("role", message.role).put("text", message.text).put("id", message.id))
            }
        }
        val payload = JSONObject()
            .put("messages", messages)
            .put("settings", settings.copy(systemPrompt = session.systemPrompt.ifBlank { settings.systemPrompt }).toServerJson())
            .put("sessionId", session.id)
            .put("lorebook", session.lorebook)
            .put("lorebookHash", "0")

        val request = requestBuilder(backend, "/api/chat")
            .post(payload.toString().toRequestBody(JSON))
            .build()

        val call = client.newCall(request)
        currentCoroutineContext().job.invokeOnCompletion { cause ->
            if (cause is CancellationException) call.cancel()
        }
        call.execute().use { response ->
            if (!response.isSuccessful) {
                val body = response.body?.string().orEmpty()
                throw IOException("Chat request failed (${response.code}): ${body.take(500)}")
            }
            val source = response.body?.source() ?: throw IOException("The chat stream was empty.")
            while (!source.exhausted()) {
                val line = source.readUtf8Line() ?: break
                if (line.isBlank()) continue
                val event = runCatching { JSONObject(line) }.getOrNull() ?: continue
                if (event.optString("type") != "heartbeat") onEvent(event)
            }
        }
    }

    suspend fun loadMemory(backend: BackendStatus.Ready, session: RoleplaySession): MemorySnapshot =
        withContext(Dispatchers.IO) {
            val id = session.id
            val status = post(backend, "/api/memory-v4/$id/sync",
                JSONObject().put("lorebook", session.lorebook).put("force", false))
            val records = get(backend, "/api/memory-v4/$id/records")
            val npcs = get(backend, "/api/memory-v4/$id/npc-profiles")
            val relationships = get(backend, "/api/memory-v4/$id/npc-relationships")
            val entities = get(backend, "/api/memory-v4/$id/world/entities")
            val facts = get(backend, "/api/memory-v4/$id/world/facts")
            val evolutions = get(backend, "/api/memory-v4/$id/npc-evolutions")
            val recordList = records.optJSONArray("records") ?: JSONArray()
            val entityList = entities.optJSONArray("entities") ?: JSONArray()
            val factList = facts.optJSONArray("facts") ?: JSONArray()
            val previews = (0 until minOf(recordList.length(), 5)).map { index ->
                val item = recordList.optJSONObject(index) ?: JSONObject()
                item.optString("content", item.optString("summary", item.toString()))
            }
            val world = (0 until minOf(factList.length(), 4)).map { index ->
                val item = factList.optJSONObject(index) ?: JSONObject()
                item.optString("content", item.optString("statement", item.toString()))
            }
            MemorySnapshot(
                statusJson = status.optJSONObject("status")?.toString(2) ?: status.toString(2),
                recordCount = recordList.length(),
                npcCount = (npcs.optJSONArray("profiles") ?: JSONArray()).length(),
                relationshipCount = (relationships.optJSONArray("relationships") ?: JSONArray()).length(),
                entityCount = entityList.length(),
                factCount = factList.length(),
                evolutionCount = (evolutions.optJSONArray("evolutions") ?: JSONArray()).length(),
                recordsPreview = previews,
                worldPreview = world
            )
        }

    suspend fun summarizeAndIndex(
        backend: BackendStatus.Ready,
        message: RoleplayMessage,
        session: RoleplaySession,
        settings: AppSettings
    ): Pair<String, String> = withContext(Dispatchers.IO) {
        val messages = JSONArray()
        session.messages.forEach { messages.put(JSONObject().put("role", it.role).put("text", it.text).put("id", it.id)) }
        val effectiveSettings = settings.copy(systemPrompt = session.systemPrompt.ifBlank { settings.systemPrompt })
        val result = post(
            backend,
            "/api/summarize",
            JSONObject()
                .put("text", message.text)
                .put("settings", effectiveSettings.toServerJson())
                .put("context", effectiveSettings.systemPrompt)
                .put("lorebook", session.lorebook)
                .put("messages", messages)
                .put("sourceBubbleId", message.id)
        )
        val summary = result.optString("summary")
        if (summary.isBlank()) throw IOException("The summarizer returned an empty memory summary.")
        val timestamp = result.optJSONObject("storyTimestamp")?.optString("formatted").orEmpty()
        val entry = "\n\n## \${message.id} • \${session.characterName.ifBlank { session.name }} • \${timestamp}\n\${summary}"
        val updatedLorebook = session.lorebook.trimEnd() + entry
        post(
            backend,
            "/api/lorebook/incremental-summary",
            JSONObject()
                .put("sessionId", session.id)
                .put("newSummaryEntry", entry)
                .put("fullUpdatedLorebook", updatedLorebook)
                .put("sourceBubbleId", message.id)
                .put("summaryText", summary)
                .put("timestamp", timestamp)
                .put("characterName", session.characterName.ifBlank { session.name })
                .put("settings", effectiveSettings.toServerJson())
        )
        summary to updatedLorebook
    }

    suspend fun tts(backend: BackendStatus.Ready, text: String, settings: AppSettings): ByteArray =
        withContext(Dispatchers.IO) {
            val payload = JSONObject().put("text", text).put("settings", settings.toServerJson())
            val response = post(backend, "/api/tts", payload)
            val encoded = response.optString("base64")
            if (encoded.isBlank()) throw IOException("The TTS endpoint returned no audio.")
            android.util.Base64.decode(encoded, android.util.Base64.DEFAULT)
        }

    private suspend fun get(backend: BackendStatus.Ready, path: String): JSONObject =
        withContext(Dispatchers.IO) {
            val request = requestBuilder(backend, path).get().build()
            client.newCall(request).execute().use { response ->
                val body = response.body?.string().orEmpty()
                if (!response.isSuccessful) throw IOException("GET $path failed (${response.code}): ${body.take(500)}")
                JSONObject(body)
            }
        }

    private suspend fun post(backend: BackendStatus.Ready, path: String, payload: JSONObject): JSONObject =
        withContext(Dispatchers.IO) {
            val request = requestBuilder(backend, path)
                .post(payload.toString().toRequestBody(JSON))
                .build()
            client.newCall(request).execute().use { response ->
                val body = response.body?.string().orEmpty()
                if (!response.isSuccessful) throw IOException("POST $path failed (${response.code}): ${body.take(500)}")
                JSONObject(body)
            }
        }

    private fun requestBuilder(backend: BackendStatus.Ready, path: String) =
        Request.Builder()
            .url(backend.origin + path)
            .header("X-RoleplAI-Mobile-Token", backend.token)
            .header("Accept", "application/json")
            .header("User-Agent", "RoleplAI-Android/0.1.0")

    private companion object {
        val JSON = "application/json; charset=utf-8".toMediaType()
    }
}
