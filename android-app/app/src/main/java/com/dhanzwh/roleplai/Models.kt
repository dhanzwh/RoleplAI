package com.dhanzwh.roleplai

import kotlinx.serialization.Serializable
import java.util.UUID
import org.json.JSONObject

@Serializable
data class RoleplayMessage(
    val id: String = UUID.randomUUID().toString(),
    val role: String,
    val text: String,
    val thought: String = "",
    val summary: String = "",
    val warning: String = "",
    val createdAt: Long = System.currentTimeMillis()
)

@Serializable
data class CharacterCard(
    val name: String,
    val description: String = "",
    val personality: String = "",
    val scenario: String = "",
    val firstMessage: String = "",
    val creatorNotes: String = "",
    val rawJson: String = ""
) {
    fun buildPrompt(): String = buildList {
        if (description.isNotBlank()) add("Description:\n$description")
        if (personality.isNotBlank()) add("Personality:\n$personality")
        if (scenario.isNotBlank()) add("Scenario:\n$scenario")
        if (creatorNotes.isNotBlank()) add("Creator notes:\n$creatorNotes")
    }.joinToString("\n\n")
}

@Serializable
data class RoleplaySession(
    val id: String = UUID.randomUUID().toString(),
    val name: String = "New story",
    val characterName: String = "",
    val character: CharacterCard? = null,
    val lorebook: String = "",
    val systemPrompt: String = "",
    val messages: List<RoleplayMessage> = emptyList(),
    val createdAt: Long = System.currentTimeMillis(),
    val updatedAt: Long = System.currentTimeMillis()
)

@Serializable
data class AppSettings(
    val apiProvider: String = "gemini",
    val apiKey: String = "",
    val openRouterApiKey: String = "",
    val model: String = "gemini-3.8-flash",
    val systemPrompt: String = "Anda adalah asisten AI yang membantu dan ramah.",
    val temperature: Double = 0.9,
    val topP: Double = 0.95,
    val topK: Int = 40,
    val maxOutputTokens: Int = 4096,
    val maxContextTokens: Int = 0,
    val thinkingEnabled: Boolean = false,
    val thinkingLevel: String = "LOW",
    val safetyFilter: Boolean = true,
    val nsfwVulgarity: Boolean = false,
    val recentChatShare: Int = 40,
    val autoSummarize: Boolean = false,
    val summaryMaxTokens: Int = 4096,
    val enableMemoryV4: Boolean = true,
    val memoryV4StrictKnowledge: Boolean = true,
    val memoryV4IncludeCausalRecall: Boolean = true,
    val memoryBm25Weight: Double = 1.0,
    val memoryVectorWeight: Double = 1.0,
    val memoryRrfK: Int = 60,
    val memoryCandidateTopN: Int = 30,
    val memoryReturnTopM: Int = 5,
    val embeddingProvider: String = "gemini",
    val geminiEmbeddingModel: String = "gemini-embedding-2",
    val embeddingModel: String = "gemini-embedding-2",
    val embeddingEndpoint: String = "",
    val embeddingApiKey: String = "",
    val huggingfaceApiKey: String = "",
    val huggingfaceModel: String = "google/embeddinggemma-300m",
    val enableWebSearchGrounding: Boolean = true,
    val enableMapsGrounding: Boolean = true,
    val ttsModel: String = "gemini-3.8-flash-lite-tts",
    val ttsEnabled: Boolean = true,
    val ttsVoice: String = "Kore",
    val ttsPitch: String = "adult",
    val volume: Double = 1.0,
    val studioPolish: Boolean = true
) {
    fun toServerJson(): JSONObject = JSONObject().apply {
        put("apiProvider", apiProvider)
        put("apiKey", apiKey)
        put("openRouterApiKey", openRouterApiKey)
        put("model", model)
        put("systemPrompt", systemPrompt)
        put("temperature", temperature)
        put("topP", topP)
        put("topK", topK)
        put("maxOutputTokens", maxOutputTokens)
        put("maxContextTokens", maxContextTokens)
        put("thinkingEnabled", thinkingEnabled)
        put("thinkingLevel", thinkingLevel)
        put("safetyFilter", safetyFilter)
        put("nsfwVulgarity", nsfwVulgarity)
        put("recentChatShare", recentChatShare)
        put("autoSummarize", autoSummarize)
        put("summaryMaxTokens", summaryMaxTokens)
        put("enableMemoryV4", enableMemoryV4)
        put("memoryV4StrictKnowledge", memoryV4StrictKnowledge)
        put("memoryV4IncludeCausalRecall", memoryV4IncludeCausalRecall)
        put("memoryBm25Weight", memoryBm25Weight)
        put("memoryVectorWeight", memoryVectorWeight)
        put("memoryRrfK", memoryRrfK)
        put("memoryCandidateTopN", memoryCandidateTopN)
        put("memoryReturnTopM", memoryReturnTopM)
        put("embeddingProvider", embeddingProvider)
        put("geminiEmbeddingModel", geminiEmbeddingModel)
        put("embeddingModel", embeddingModel)
        put("embeddingEndpoint", embeddingEndpoint)
        put("embeddingApiKey", embeddingApiKey)
        put("huggingfaceApiKey", huggingfaceApiKey)
        put("huggingfaceModel", huggingfaceModel)
        put("enableWebSearchGrounding", enableWebSearchGrounding)
        put("enableMapsGrounding", enableMapsGrounding)
        put("ttsModel", ttsModel)
        put("ttsVoice", ttsVoice)
        put("ttsPitch", ttsPitch)
        put("volume", volume)
        put("studioPolish", studioPolish)
    }
}

data class MemorySnapshot(
    val statusJson: String = "",
    val recordCount: Int = 0,
    val npcCount: Int = 0,
    val relationshipCount: Int = 0,
    val entityCount: Int = 0,
    val factCount: Int = 0,
    val evolutionCount: Int = 0,
    val recordsPreview: List<String> = emptyList(),
    val worldPreview: List<String> = emptyList(),
    val error: String = ""
)

data class RoleplayUiState(
    val sessions: List<RoleplaySession> = emptyList(),
    val activeSessionId: String? = null,
    val settings: AppSettings = AppSettings(),
    val backend: BackendStatus = BackendStatus.Starting,
    val isSending: Boolean = false,
    val isLoadingMemory: Boolean = false,
    val memory: MemorySnapshot? = null,
    val error: String = "",
    val notice: String = "",
    val embeddingGemmaInstalled: Boolean = false,
    val qwenRerankerInstalled: Boolean = false,
    val isDownloadingModels: Boolean = false,
    val modelDownloadProgress: Int = 0,
    val modelDownloadStatus: String = "Optional on-device models are not installed."
) {
    val activeSession: RoleplaySession?
        get() = sessions.firstOrNull { it.id == activeSessionId }
}
