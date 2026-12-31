package com.dhanzwh.roleplai

import android.util.Log
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.Closeable
import java.io.File
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import kotlin.concurrent.thread

/** Loopback-only JSON bridge from the embedded Node/TypeScript runtime to native LiteRT runners. */
class AndroidNativeModelServer(
    private val modelFiles: OnDeviceModelFiles,
) : Closeable {
    companion object {
        private const val TAG = "RoleplAI-Models"
        private const val MAX_BODY_BYTES = 2 * 1024 * 1024
    }

    private val server = ServerSocket(0, 16, InetAddress.getByName("127.0.0.1"))
    @Volatile private var running = true
    private var embeddingRunner: EmbeddingGemmaRunner? = null
    private var reranker: Qwen3Reranker? = null
    private val embeddingLock = Any()
    private val rerankerLock = Any()

    val port: Int get() = server.localPort

    fun start() {
        thread(name = "roleplai-native-model-bridge") {
            while (running) {
                try {
                    val socket = server.accept()
                    thread(name = "roleplai-native-model-request") { handle(socket) }
                } catch (error: Throwable) {
                    if (running) Log.e(TAG, "Native model bridge accept failed", error)
                }
            }
        }
    }

    private fun handle(socket: Socket) {
        socket.use { client ->
            try {
                client.soTimeout = 120_000
                val input = client.getInputStream()
                val headerBytes = ByteArrayOutputStream()
                var matched = 0
                val delimiter = byteArrayOf(13, 10, 13, 10)
                while (headerBytes.size() < 32 * 1024 && matched < delimiter.size) {
                    val value = input.read()
                    if (value < 0) break
                    headerBytes.write(value)
                    matched = if (value.toByte() == delimiter[matched]) matched + 1
                    else if (value.toByte() == delimiter[0]) 1 else 0
                }
                val headerText = headerBytes.toString(Charsets.US_ASCII.name())
                val requestLine = headerText.lineSequence().firstOrNull().orEmpty().split(' ')
                val method = requestLine.getOrNull(0).orEmpty()
                val path = requestLine.getOrNull(1).orEmpty()
                val contentLength = Regex("(?im)^Content-Length:\\s*(\\d+)\\s*$")
                    .find(headerText)?.groupValues?.get(1)?.toIntOrNull() ?: 0
                require(contentLength in 0..MAX_BODY_BYTES) { "Request body is too large." }
                val bodyBytes = ByteArray(contentLength)
                var offset = 0
                while (offset < contentLength) {
                    val count = input.read(bodyBytes, offset, contentLength - offset)
                    if (count < 0) break
                    offset += count
                }
                require(offset == contentLength) { "Request body is truncated." }
                val body = if (contentLength > 0) JSONObject(String(bodyBytes, Charsets.UTF_8)) else JSONObject()
                val response = when {
                    method == "GET" && path == "/health" -> health()
                    method == "POST" && path == "/embedding" -> embedding(body)
                    method == "POST" && path == "/rerank" -> rerank(body)
                    else -> JSONObject().put("error", "Unknown native model endpoint.")
                }
                writeResponse(client, 200, response)
            } catch (error: Throwable) {
                Log.w(TAG, "Native model request failed", error)
                runCatching { writeResponse(client, 500, JSONObject().put("error", error.message ?: "Native inference failed.")) }
            }
        }
    }

    private fun health() = JSONObject()
        .put("success", true)
        .put("embeddingGemmaInstalled", modelFiles.hasEmbeddingGemma())
        .put("qwenRerankerInstalled", modelFiles.hasQwenReranker())

    private fun embedding(body: JSONObject): JSONObject {
        val input = body.optString("input").trim()
        require(input.isNotEmpty()) { "Embedding input is required." }
        val vector = synchronized(embeddingLock) {
            check(modelFiles.hasEmbeddingGemma()) { "EmbeddingGemma 2 is not installed." }
            val runner = embeddingRunner ?: EmbeddingGemmaRunner(modelFiles.embeddingPath()).also {
                it.initialize()
                embeddingRunner = it
            }
            runner.embed(input)
        }
        return JSONObject().put("success", true).put("embedding", JSONArray(vector.toList()))
    }

    private fun rerank(body: JSONObject): JSONObject {
        val query = body.optString("query").trim()
        val document = body.optString("document").trim()
        require(query.isNotEmpty() && document.isNotEmpty()) { "Reranker query and document are required." }
        val score = synchronized(rerankerLock) {
            check(modelFiles.hasQwenReranker()) { "Qwen3 Reranker is not installed." }
            val runner = reranker ?: Qwen3Reranker(modelFiles.qwenModelDirectory()).also { reranker = it }
            runner.score(query, document)
        }
        return JSONObject().put("success", true).put("score", score)
    }

    private fun writeResponse(socket: Socket, status: Int, payload: JSONObject) {
        val bytes = payload.toString().toByteArray(Charsets.UTF_8)
        val reason = if (status == 200) "OK" else "Internal Server Error"
        val headers = "HTTP/1.1 $status $reason\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: ${bytes.size}\r\nConnection: close\r\n\r\n"
        socket.getOutputStream().apply {
            write(headers.toByteArray(Charsets.US_ASCII))
            write(bytes)
            flush()
        }
    }

    override fun close() {
        running = false
        runCatching { server.close() }
        synchronized(embeddingLock) { embeddingRunner?.close(); embeddingRunner = null }
        synchronized(rerankerLock) { reranker?.close(); reranker = null }
    }
}
