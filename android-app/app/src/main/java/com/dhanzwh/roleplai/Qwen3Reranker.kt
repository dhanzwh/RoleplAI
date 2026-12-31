package com.dhanzwh.roleplai

import android.util.Half
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import java.io.Closeable
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import kotlin.math.exp

class Qwen3Reranker(modelDirectory: File) : Closeable {
    companion object {
        private const val SEQUENCE_LENGTH = 256
        private const val HIDDEN_SIZE = 1024
        private const val PAD_TOKEN = 151643
        private const val DEFAULT_INSTRUCTION = "Given a roleplay memory query, retrieve lorebook entries containing relevant story facts, character relationships, events, and continuity details"
        private val PREFIX_IDS = intArrayOf(151644,8948,198,60256,3425,279,11789,20027,279,8502,3118,389,279,11361,323,279,758,1235,3897,13,7036,429,279,4226,646,1172,387,330,9693,1,476,330,2152,3263,151645,198,151644,872,198)
        private val SUFFIX_IDS = intArrayOf(151645,198,151644,77091,198,151667,271,151668,271)
    }
    private val tokenizer = QwenBpeTokenizer(modelDirectory)
    private val graphFile = File(modelDirectory, "qwen3rerank_gpu_fp16.tflite")
    private val embeddingFile = File(modelDirectory, "embeddings_fp16.bin")
    private val model: CompiledModel
    private val inputs: List<com.google.ai.edge.litert.TensorBuffer>
    private val outputs: List<com.google.ai.edge.litert.TensorBuffer>
    private val embeddingChannel: FileChannel
    private val embeddingMap: java.nio.ByteBuffer

    init {
        require(graphFile.isFile && embeddingFile.isFile) { "Qwen reranker model files are missing." }
        model = runCatching {
            CompiledModel.create(graphFile.absolutePath, CompiledModel.Options(Accelerator.GPU), null)
        }.getOrElse {
            CompiledModel.create(graphFile.absolutePath, CompiledModel.Options(Accelerator.CPU), null)
        }
        inputs = model.createInputBuffers()
        outputs = model.createOutputBuffers()
        embeddingChannel = RandomAccessFile(embeddingFile, "r").channel
        embeddingMap = embeddingChannel.map(FileChannel.MapMode.READ_ONLY, 0, embeddingChannel.size()).order(ByteOrder.LITTLE_ENDIAN)
    }

    private fun lookup(ids: IntArray): FloatArray {
        val result = FloatArray(SEQUENCE_LENGTH * HIDDEN_SIZE)
        for (position in 0 until SEQUENCE_LENGTH) {
            var byteOffset = ids[position].toLong() * HIDDEN_SIZE * 2
            var outputOffset = position * HIDDEN_SIZE
            for (dimension in 0 until HIDDEN_SIZE) {
                result[outputOffset++] = Half.toFloat(embeddingMap.getShort(byteOffset.toInt()))
                byteOffset += 2
            }
        }
        return result
    }

    fun score(query: String, document: String, instruction: String = DEFAULT_INSTRUCTION): Float {
        require(query.isNotBlank() && document.isNotBlank()) { "Reranker query and document must not be blank." }
        val contentIds = tokenizer.encode("<Instruct>: $instruction\n<Query>: $query\n<Document>: $document")
        val ids = IntArray(SEQUENCE_LENGTH) { PAD_TOKEN }
        val room = SEQUENCE_LENGTH - PREFIX_IDS.size - SUFFIX_IDS.size
        var cursor = 0
        PREFIX_IDS.forEach { ids[cursor++] = it }
        for (index in 0 until minOf(contentIds.size, room)) ids[cursor++] = contentIds[index]
        SUFFIX_IDS.forEach { ids[cursor++] = it }
        val poolPosition = cursor - 1
        inputs[0].writeFloat(lookup(ids))
        model.run(inputs, outputs)
        val logits = outputs[0].readFloat()
        val no = logits[poolPosition * 2]
        val yes = logits[poolPosition * 2 + 1]
        val maximum = maxOf(no, yes)
        val noExp = exp((no - maximum).toDouble())
        val yesExp = exp((yes - maximum).toDouble())
        return (yesExp / (noExp + yesExp)).toFloat()
    }

    override fun close() {
        inputs.forEach { it.close() }; outputs.forEach { it.close() }
        model.close(); embeddingChannel.close()
    }
}
