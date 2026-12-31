package com.dhanzwh.roleplai

import android.app.Application
import android.content.Context
import android.net.Uri
import android.media.MediaPlayer
import android.os.PowerManager
import android.widget.Toast
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.IOException
import java.util.UUID

class RoleplAIViewModel(application: Application) : AndroidViewModel(application) {
    private val store = LocalStore(application)
    private val api = RoleplAIApi()
    private val modelFiles = OnDeviceModelFiles(application)
    private val mutableState = MutableStateFlow(RoleplayUiState())
    val state = mutableState.asStateFlow()
    private var chatJob: Job? = null
    private var player: MediaPlayer? = null

    init {
        viewModelScope.launch {
            RuntimeBridge.status.collect { backend ->
                mutableState.update { it.copy(backend = backend) }
                if (backend is BackendStatus.Ready) {
                    runCatching { api.health(backend) }
                        .onFailure { error -> mutableState.update { it.copy(error = "Local backend check failed: ${error.message}") } }
                }
            }
        }
        viewModelScope.launch {
            val settings = store.loadSettings(getApplication())
            val sessions = store.loadSessions()
            mutableState.update {
                it.copy(
                    settings = settings,
                    sessions = sessions,
                    activeSessionId = sessions.firstOrNull()?.id,
                    embeddingGemmaInstalled = modelFiles.hasEmbeddingGemma(),
                    qwenRerankerInstalled = modelFiles.hasQwenReranker(),
                    modelDownloadStatus = if (modelFiles.hasEmbeddingGemma() || modelFiles.hasQwenReranker()) {
                        "Installed model files are verified in app-private storage."
                    } else {
                        "Optional on-device models are not installed."
                    }
                )
            }
        }
    }

    fun createSession(name: String = "New story") {
        val session = RoleplaySession(name = name.ifBlank { "New story" })
        mutableState.update { it.copy(sessions = listOf(session) + it.sessions, activeSessionId = session.id, error = "") }
        persist(session)
    }

    fun importCharacterCard(context: Context, uri: Uri) {
        viewModelScope.launch {
            runCatching { withContext(Dispatchers.IO) { TavernCardImporter.read(context, uri) } }
                .onSuccess { card -> createFromCharacter(card) }
                .onFailure { error -> mutableState.update { it.copy(error = error.message ?: "Character card import failed.") } }
        }
    }

    fun createFromCharacter(card: CharacterCard) {
        viewModelScope.launch { store.saveImportedCard(getApplication(), card) }
        val first = card.firstMessage.takeIf { it.isNotBlank() }?.let {
            listOf(RoleplayMessage(role = "model", text = it))
        } ?: emptyList()
        val session = RoleplaySession(
            name = card.name,
            characterName = card.name,
            character = card,
            systemPrompt = card.buildPrompt(),
            messages = first
        )
        mutableState.update { it.copy(sessions = listOf(session) + it.sessions, activeSessionId = session.id, notice = "Imported ${card.name}.") }
        persist(session)
    }

    fun selectSession(id: String) {
        mutableState.update { it.copy(activeSessionId = id, memory = null, error = "") }
    }

    fun deleteSession(id: String) {
        mutableState.update { current ->
            val remaining = current.sessions.filterNot { it.id == id }
            current.copy(
                sessions = remaining,
                activeSessionId = if (current.activeSessionId == id) remaining.firstOrNull()?.id else current.activeSessionId,
                memory = null
            )
        }
        viewModelScope.launch { store.deleteSession(id) }
    }

    fun updateActiveSession(name: String, lorebook: String, systemPrompt: String) {
        val session = mutableState.value.activeSession ?: return
        val updated = session.copy(
            name = name.ifBlank { session.name },
            lorebook = lorebook,
            systemPrompt = systemPrompt,
            updatedAt = System.currentTimeMillis()
        )
        replaceSession(updated)
    }

    fun saveSettings(settings: AppSettings) {
        mutableState.update { it.copy(settings = settings, notice = "Settings saved on this device.") }
        viewModelScope.launch { store.saveSettings(getApplication(), settings) }
    }


    fun downloadEmbeddingGemma() {
        downloadOptionalModel("EmbeddingGemma 2") { progress ->
            modelFiles.downloadEmbeddingGemma(progress)
        }
    }

    fun downloadQwenReranker() {
        downloadOptionalModel("Qwen3-Reranker-0.6B") { progress ->
            modelFiles.downloadQwenReranker(progress)
        }
    }

    private fun downloadOptionalModel(label: String, operation: ((Int) -> Unit) -> Unit) {
        if (mutableState.value.isDownloadingModels) return
        mutableState.update {
            it.copy(isDownloadingModels = true, modelDownloadProgress = 0, modelDownloadStatus = "Downloading $label…", error = "")
        }
        viewModelScope.launch {
            try {
                withContext(Dispatchers.IO) {
                    operation { progress ->
                        mutableState.update { it.copy(modelDownloadProgress = progress) }
                    }
                }
                val embeddingInstalled = modelFiles.hasEmbeddingGemma()
                val rerankerInstalled = modelFiles.hasQwenReranker()
                mutableState.update {
                    it.copy(
                        embeddingGemmaInstalled = embeddingInstalled,
                        qwenRerankerInstalled = rerankerInstalled,
                        modelDownloadProgress = 100,
                        modelDownloadStatus = "$label installed and SHA-256 verified."
                    )
                }
            } catch (error: Throwable) {
                mutableState.update {
                    it.copy(modelDownloadStatus = "$label download failed: ${error.message ?: "unknown error"}")
                }
            } finally {
                mutableState.update { it.copy(isDownloadingModels = false) }
            }
        }
    }

    fun sendMessage(rawText: String) {
        val text = rawText.trim()
        if (text.isEmpty() || mutableState.value.isSending) return
        val current = mutableState.value
        val backend = current.backend as? BackendStatus.Ready
        if (backend == null) {
            mutableState.update { it.copy(error = "The local RoleplAI engine is not ready yet.") }
            return
        }
        val settings = current.settings
        if (settings.apiProvider == "openrouter" && settings.openRouterApiKey.isBlank() ||
            settings.apiProvider != "openrouter" && settings.apiKey.isBlank()) {
            mutableState.update { it.copy(error = "Add an API key in Settings before sending a message.") }
            return
        }

        val session = current.activeSession ?: RoleplaySession()
        val active = if (current.activeSession == null) {
            mutableState.update { it.copy(sessions = listOf(session) + it.sessions, activeSessionId = session.id) }
            session
        } else session

        val userMessage = RoleplayMessage(role = "user", text = text)
        val assistantMessage = RoleplayMessage(role = "model", text = "")
        val updated = active.copy(
            messages = active.messages + userMessage + assistantMessage,
            updatedAt = System.currentTimeMillis()
        )
        replaceSession(updated, persistNow = true)
        mutableState.update { it.copy(isSending = true, error = "", notice = "") }

        chatJob?.cancel()
        chatJob = viewModelScope.launch {
            val wakeLock = (getApplication<Application>().getSystemService(Context.POWER_SERVICE) as PowerManager)
                .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "RoleplAI::Generation")
            try {
                wakeLock.acquire(10 * 60 * 1000L)
                api.streamChat(backend, updated, settings.copy(systemPrompt = active.systemPrompt.ifBlank { settings.systemPrompt })) { event ->
                    val type = event.optString("type")
                    when (type) {
                        "text" -> appendAssistant(assistantMessage.id, event.optString("text"))
                        "replace_text" -> replaceAssistantText(assistantMessage.id, event.optString("text"))
                        "thought" -> appendAssistantThought(assistantMessage.id, event.optString("text"))
                        "warning", "error" -> {
                            val message = event.optString("message").ifBlank { event.optString("text") }
                            if (message.isNotBlank()) updateAssistantWarning(assistantMessage.id, message)
                        }
                        "v4_validation" -> {
                            val warnings = event.optJSONArray("warnings")
                            if (warnings != null && warnings.length() > 0) updateAssistantWarning(assistantMessage.id, warnings.toString())
                        }
                    }
                }
                val completedSession = mutableState.value.sessions.firstOrNull { it.id == active.id }
                val completedMessage = completedSession?.messages?.firstOrNull { it.id == assistantMessage.id }
                if (completedSession != null && completedMessage != null) {
                    store.saveSession(completedSession)
                    if (settings.autoSummarize && completedMessage.text.isNotBlank()) {
                        runCatching { api.summarizeAndIndex(backend, completedMessage, completedSession, settings) }
                            .onSuccess { (summary, updatedLorebook) ->
                                val indexed = completedSession.copy(
                                    lorebook = updatedLorebook,
                                    messages = completedSession.messages.map { if (it.id == completedMessage.id) it.copy(summary = summary) else it },
                                    updatedAt = System.currentTimeMillis()
                                )
                                replaceSession(indexed)
                            }
                            .onFailure { error ->
                                mutableState.update { it.copy(notice = "Auto-summary skipped: ${error.message}") }
                            }
                    }
                }
            } catch (error: Throwable) {
                if (error !is kotlinx.coroutines.CancellationException) {
                    updateAssistantWarning(assistantMessage.id, error.message ?: "Chat request failed.")
                    mutableState.update { it.copy(error = error.message ?: "Chat request failed.") }
                }
            } finally {
                if (wakeLock.isHeld) wakeLock.release()
                mutableState.update { it.copy(isSending = false) }
            }
        }
    }

    fun stopGeneration() {
        chatJob?.cancel()
        mutableState.update { it.copy(isSending = false, notice = "Generation cancelled.") }
    }

    fun refreshMemory() {
        val snapshot = mutableState.value
        val session = snapshot.activeSession ?: run {
            mutableState.update { it.copy(error = "Create or select a chat first.") }
            return
        }
        val backend = snapshot.backend as? BackendStatus.Ready ?: run {
            mutableState.update { it.copy(error = "Local backend is not ready.") }
            return
        }
        mutableState.update { it.copy(isLoadingMemory = true, error = "") }
        viewModelScope.launch {
            try {
                val memory = api.loadMemory(backend, session)
                mutableState.update { it.copy(memory = memory) }
            } catch (error: Throwable) {
                mutableState.update { it.copy(memory = MemorySnapshot(error = error.message ?: "Memory request failed.")) }
            } finally {
                mutableState.update { it.copy(isLoadingMemory = false) }
            }
        }
    }

    fun summarizeMessage(messageId: String) {
        val snapshot = mutableState.value
        val session = snapshot.activeSession ?: return
        val message = session.messages.firstOrNull { it.id == messageId } ?: return
        val backend = snapshot.backend as? BackendStatus.Ready ?: return
        viewModelScope.launch {
            runCatching { api.summarizeAndIndex(backend, message, session, snapshot.settings) }
                .onSuccess { (summary, updatedLorebook) ->
                    val updated = session.copy(
                        lorebook = updatedLorebook,
                        messages = session.messages.map { if (it.id == messageId) it.copy(summary = summary) else it },
                        updatedAt = System.currentTimeMillis()
                    )
                    replaceSession(updated)
                }
                .onFailure { error -> mutableState.update { it.copy(error = error.message ?: "Summary request failed.") } }
        }
    }

    fun speakMessage(messageId: String) {
        val snapshot = mutableState.value
        val session = snapshot.activeSession ?: return
        val message = session.messages.firstOrNull { it.id == messageId } ?: return
        val backend = snapshot.backend as? BackendStatus.Ready ?: return
        if (message.text.isBlank() || !snapshot.settings.ttsEnabled) return
        viewModelScope.launch {
            try {
                val bytes = api.tts(backend, message.text, snapshot.settings)
                playAudio(bytes)
            } catch (error: Throwable) {
                mutableState.update { it.copy(error = "TTS failed: ${error.message}") }
            }
        }
    }

    fun clearMessageSummary(messageId: String) {
        val session = mutableState.value.activeSession ?: return
        val updated = session.copy(messages = session.messages.map {
            if (it.id == messageId) it.copy(summary = "") else it
        }, updatedAt = System.currentTimeMillis())
        replaceSession(updated)
    }

    fun clearNotices() {
        mutableState.update { it.copy(error = "", notice = "") }
    }

    private fun appendAssistant(id: String, chunk: String) {
        if (chunk.isEmpty()) return
        updateMessage(id) { it.copy(text = it.text + chunk) }
    }

    private fun replaceAssistantText(id: String, value: String) {
        updateMessage(id) { it.copy(text = value) }
    }

    private fun appendAssistantThought(id: String, chunk: String) {
        if (chunk.isEmpty()) return
        updateMessage(id) { it.copy(thought = it.thought + chunk) }
    }

    private fun updateAssistantWarning(id: String, value: String) {
        updateMessage(id) { it.copy(warning = value) }
    }

    private fun updateMessage(id: String, transform: (RoleplayMessage) -> RoleplayMessage) {
        mutableState.update { state ->
            val session = state.sessions.firstOrNull { candidate -> candidate.messages.any { it.id == id } }
                ?: return@update state
            val updated = session.copy(
                messages = session.messages.map { if (it.id == id) transform(it) else it },
                updatedAt = System.currentTimeMillis()
            )
            state.copy(sessions = state.sessions.map { if (it.id == updated.id) updated else it })
        }
    }

    private fun replaceSession(session: RoleplaySession, persistNow: Boolean = true) {
        mutableState.update { state ->
            state.copy(
                sessions = listOf(session) + state.sessions.filterNot { it.id == session.id }
            )
        }
        if (persistNow) persist(session)
    }

    private fun persist(session: RoleplaySession) {
        viewModelScope.launch { store.saveSession(session) }
    }

    private suspend fun playAudio(data: ByteArray) = withContext(Dispatchers.IO) {
        val file = File(getApplication<Application>().cacheDir, "roleplai-tts.wav")
        val isWave = data.size > 12 && String(data, 0, 4, Charsets.US_ASCII) == "RIFF"
        file.writeBytes(if (isWave) data else pcmToWave(data, 24_000, 1, 16))
        withContext(Dispatchers.Main) {
            player?.release()
            player = MediaPlayer().apply {
                setDataSource(file.absolutePath)
                setOnCompletionListener { completed -> completed.release(); if (player === completed) player = null }
                setOnErrorListener { media, _, _ -> media.release(); player = null; true }
                setOnPreparedListener { prepared -> prepared.start() }
                prepareAsync()
            }
        }
    }

    private fun pcmToWave(pcm: ByteArray, sampleRate: Int, channels: Int, bits: Int): ByteArray {
        val dataLength = pcm.size
        val header = ByteArray(44)
        fun putAscii(offset: Int, value: String) { value.toByteArray(Charsets.US_ASCII).copyInto(header, offset) }
        fun putInt(offset: Int, value: Int) {
            header[offset] = value.toByte()
            header[offset + 1] = (value shr 8).toByte()
            header[offset + 2] = (value shr 16).toByte()
            header[offset + 3] = (value shr 24).toByte()
        }
        fun putShort(offset: Int, value: Int) {
            header[offset] = value.toByte()
            header[offset + 1] = (value shr 8).toByte()
        }
        putAscii(0, "RIFF"); putInt(4, dataLength + 36); putAscii(8, "WAVE")
        putAscii(12, "fmt "); putInt(16, 16); putShort(20, 1)
        putShort(22, channels); putInt(24, sampleRate)
        putInt(28, sampleRate * channels * bits / 8)
        putShort(32, channels * bits / 8); putShort(34, bits)
        putAscii(36, "data"); putInt(40, dataLength)
        return header + pcm
    }

    override fun onCleared() {
        player?.release()
        player = null
        chatJob?.cancel()
        super.onCleared()
    }

    class Factory(private val application: Application) : androidx.lifecycle.ViewModelProvider.Factory {
        @Suppress("UNCHECKED_CAST")
        override fun <T : androidx.lifecycle.ViewModel> create(modelClass: Class<T>): T {
            if (modelClass.isAssignableFrom(RoleplAIViewModel::class.java)) return RoleplAIViewModel(application) as T
            throw IllegalArgumentException("Unknown ViewModel class")
        }
    }
}
