package com.dhanzwh.roleplai

import android.content.Context
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest

data class ModelAsset(val name: String, val url: String, val sha256: String?, val minimumBytes: Long)

object OnDeviceModelManifest {
    private const val GEMMA_REVISION = "9be6e8b90982095dc05c2bd162e4b954ee4dbac7"
    private const val QWEN_REVISION = "cf03b1fe9a326b368c833c3d032489d7d3574b3f"
    private const val GEMMA_REPO = "https://huggingface.co/litert-community/embeddinggemma-2-text-270m-litert-lm/resolve/$GEMMA_REVISION"
    private const val QWEN_REPO = "https://huggingface.co/litert-community/Qwen3-Reranker-0.6B-LiteRT/resolve/$QWEN_REVISION"

    val embeddingGemma = listOf(ModelAsset(
        "embeddinggemma-2-text-270m.litertlm",
        "$GEMMA_REPO/embeddinggemma-2-text-270m.litertlm",
        "2d079ee2f6f066b1f368e8d7c819f55214eaef1d0513b312321901f30ab286fb",
        150_000_000L
    ))
    val qwenReranker = listOf(
        ModelAsset("qwen3rerank_gpu_fp16.tflite", "$QWEN_REPO/qwen3rerank_gpu_fp16.tflite",
            "d030d236b4f41c96bb62e3eca94a6252a74bf742a66b141124bab943a64b7c93", 800_000_000L),
        ModelAsset("embeddings_fp16.bin", "$QWEN_REPO/embeddings_fp16.bin",
            "4db07e67017a280cfc1db7788d5ad70b1553011cf51ba4ae57ba9af1b39ca341", 280_000_000L),
        ModelAsset("vocab.json", "$QWEN_REPO/vocab.json", null, 1_000_000L),
        ModelAsset("merges.txt", "$QWEN_REPO/merges.txt", null, 500_000L)
    )
}

class OnDeviceModelFiles(context: Context) {
    private val context = context.applicationContext
    private val directory = File(context.filesDir, "on-device-models").apply { mkdirs() }
    fun embeddingPath() = File(directory, OnDeviceModelManifest.embeddingGemma.first().name)
    fun qwenModelDirectory() = directory
    fun hasEmbeddingGemma() = OnDeviceModelManifest.embeddingGemma.all(::isValid)
    fun hasQwenReranker() = OnDeviceModelManifest.qwenReranker.all(::isValid)
    fun downloadEmbeddingGemma(progress: (Int) -> Unit) = download(OnDeviceModelManifest.embeddingGemma, progress)
    fun downloadQwenReranker(progress: (Int) -> Unit) = download(OnDeviceModelManifest.qwenReranker, progress)
    fun removeEmbeddingGemma() { OnDeviceModelManifest.embeddingGemma.forEach { File(directory, it.name).delete() } }
    fun removeQwenReranker() { OnDeviceModelManifest.qwenReranker.forEach { File(directory, it.name).delete() } }

    private fun isValid(asset: ModelAsset): Boolean {
        val file = File(directory, asset.name)
        if (!file.isFile || file.length() < asset.minimumBytes) return false
        if (asset.sha256 == null) return true
        val marker = File(directory, "${asset.name}.verified")
        val expectedMarker = "${asset.sha256}|${file.length()}|${file.lastModified()}"
        if (marker.isFile && marker.readText() == expectedMarker) return true
        if (!sha256(file).equals(asset.sha256, ignoreCase = true)) return false
        marker.writeText(expectedMarker)
        return true
    }

    private fun download(assets: List<ModelAsset>, progress: (Int) -> Unit) {
        val total = assets.sumOf { it.minimumBytes }
        var completed = 0L
        for (asset in assets) {
            if (isValid(asset)) { completed += File(directory, asset.name).length(); continue }
            val target = File(directory, asset.name)
            val part = File(directory, "${asset.name}.part").apply { delete() }
            var connection: HttpURLConnection? = null
            try {
                val bundled = runCatching { context.assets.open("models/${asset.name}") }.getOrNull()
                val input = if (bundled != null) bundled else {
                    connection = (URL(asset.url).openConnection() as HttpURLConnection).apply {
                        connectTimeout = 30_000; readTimeout = 120_000; instanceFollowRedirects = true
                        setRequestProperty("User-Agent", "RoleplAI-Android")
                    }
                    connection!!.connect()
                    check(connection!!.responseCode in 200..299) { "Model download failed (${connection!!.responseCode}) for ${asset.name}." }
                    connection!!.inputStream
                }
                input.buffered().use { source ->
                    part.outputStream().buffered().use { output ->
                        val buffer = ByteArray(256 * 1024)
                        var downloaded = 0L
                        while (true) {
                            val count = source.read(buffer)
                            if (count < 0) break
                            downloaded += count
                            output.write(buffer, 0, count)
                            progress(((completed + downloaded).coerceAtMost(total) * 100 / total).toInt())
                        }
                    }
                }
                check(part.length() >= asset.minimumBytes) { "Downloaded or bundled model ${asset.name} is truncated." }
                if (asset.sha256 != null) check(sha256(part).equals(asset.sha256, true)) { "SHA-256 verification failed for ${asset.name}." }
                if (asset.name == "vocab.json") check(part.inputStream().bufferedReader().use { it.readLine() }?.trimStart()?.startsWith("{") == true) { "Tokenizer vocabulary is not valid JSON." }
                target.delete()
                check(part.renameTo(target)) { "Could not atomically install ${asset.name}." }
                if (asset.sha256 != null) {
                    File(directory, "${asset.name}.verified").writeText("${asset.sha256}|${target.length()}|${target.lastModified()}")
                }
                completed += target.length()
                progress((completed.coerceAtMost(total) * 100 / total).toInt())
            } finally {
                connection?.disconnect()
                part.delete()
            }
        }
        progress(100)
    }

    private fun sha256(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().buffered().use { input ->
            val buffer = ByteArray(256 * 1024)
            while (true) { val count = input.read(buffer); if (count < 0) break; digest.update(buffer, 0, count) }
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }
}
