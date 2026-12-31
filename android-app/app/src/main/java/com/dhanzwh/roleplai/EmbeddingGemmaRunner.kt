package com.dhanzwh.roleplai

import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.EmbeddingEngine
import com.google.ai.edge.litertlm.EmbeddingEngineConfig
import com.google.ai.edge.litertlm.InputData
import java.io.Closeable
import java.io.File

/** Text-only EmbeddingGemma 2 runner. Initialize and invoke from Dispatchers.IO. */
class EmbeddingGemmaRunner(modelFile: File) : Closeable {
    private val engine = EmbeddingEngine(EmbeddingEngineConfig(
        modelPath = modelFile.absolutePath,
        backend = Backend.CPU()
    ))
    fun initialize() = engine.initialize()
    fun embed(input: String): FloatArray {
        require(input.isNotBlank()) { "Embedding input must not be blank." }
        val result = engine.computeEmbedding(listOf(InputData.Text(input)))
        val vector = result.embedding.toFloatArray()
        require(vector.isNotEmpty() && vector.all(Float::isFinite)) { "EmbeddingGemma returned an invalid vector." }
        return vector
    }
    override fun close() = engine.close()
}
