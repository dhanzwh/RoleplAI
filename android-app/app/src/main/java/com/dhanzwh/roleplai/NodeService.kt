package com.dhanzwh.roleplai

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.util.Log
import androidx.core.app.NotificationCompat
import org.json.JSONObject
import java.io.File
import java.security.SecureRandom
import android.util.Base64
import kotlin.concurrent.thread

class NodeService : Service() {
    private var nativeModelServer: AndroidNativeModelServer? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        startRuntimeForeground()
        if (!started.compareAndSet(false, true)) return
        RuntimeBridge.failed("Starting local RoleplAI runtime…")

        thread(name = "roleplai-node-runtime") {
            try {
                val runtimeRoot = prepareRuntimeBundle()
                val nativeModels = AndroidNativeModelServer(OnDeviceModelFiles(this)).also { it.start() }
                nativeModelServer = nativeModels
                val dataRoot = File(filesDir, "roleplai-data").apply { mkdirs() }
                val logRoot = File(filesDir, "roleplai-logs").apply { mkdirs() }
                val readyFile = File(cacheDir, "roleplai-ready-${System.currentTimeMillis()}.txt")
                readyFile.delete()

                val tokenBytes = ByteArray(32).also { SecureRandom().nextBytes(it) }
                val token = Base64.encodeToString(tokenBytes, Base64.URL_SAFE or Base64.NO_WRAP or Base64.NO_PADDING)
                val configFile = File(cacheDir, "roleplai-runtime.json")
                val config = JSONObject()
                    .put("runtimeRoot", runtimeRoot.absolutePath)
                    .put("dataRoot", dataRoot.absolutePath)
                    .put("readyFile", readyFile.absolutePath)
                    .put("token", token)
                    .put("nativeModelPort", nativeModels.port)
                configFile.writeText(config.toString())

                val logFile = File(logRoot, "node.log")
                thread(name = "roleplai-node-start") {
                    try {
                        val code = NativeNode.startNode(
                            arrayOf("node", File(runtimeRoot, "bootstrap.cjs").absolutePath, configFile.absolutePath),
                            logFile.absolutePath
                        )
                        RuntimeBridge.failed("Embedded Node.js stopped (exit code $code). Reopen RoleplAI to restart it.")
                        Log.e(TAG, "Node runtime exited with code $code")
                    } catch (error: Throwable) {
                        RuntimeBridge.failed(error.message ?: "Could not start embedded Node.js.")
                        Log.e(TAG, "Native Node runtime failed", error)
                    }
                }

                val deadline = System.currentTimeMillis() + STARTUP_TIMEOUT_MS
                while (System.currentTimeMillis() < deadline) {
                    if (readyFile.isFile) {
                        val port = readyFile.readText().trim().toIntOrNull()
                        if (port != null && port in 1..65535) {
                            RuntimeBridge.ready(port, token)
                            Log.i(TAG, "RoleplAI local API ready on 127.0.0.1:$port")
                            return@thread
                        }
                    }
                    Thread.sleep(150)
                }
                RuntimeBridge.failed("RoleplAI backend did not become ready. Check the diagnostic log in app-private storage.")
            } catch (error: Throwable) {
                RuntimeBridge.failed(error.message ?: "Unable to prepare the embedded RoleplAI backend.")
                Log.e(TAG, "Could not prepare RoleplAI runtime", error)
            }
        }
    }

    private fun prepareRuntimeBundle(): File {
        val target = File(filesDir, "roleplai-runtime")
        val version = assets.open("$ASSET_ROOT/bundle-version.txt").bufferedReader().use { it.readText().trim() }
        val installedVersion = File(target, "bundle-version.txt").takeIf { it.isFile }?.readText()?.trim()
        if (version != installedVersion) {
            target.deleteRecursively()
            target.mkdirs()
            val entries = assets.open("$ASSET_ROOT/bundle-files.txt").bufferedReader().use { it.readLines() }
            for (relative in entries) {
                if (relative.isBlank()) continue
                val clean = relative.replace('\\', '/')
                require(!clean.startsWith("/") && clean.split('/').none { it == ".." }) { "Invalid runtime asset path." }
                val destination = File(target, clean)
                destination.parentFile?.mkdirs()
                assets.open("$ASSET_ROOT/$clean").use { input ->
                    destination.outputStream().buffered().use { output -> input.copyTo(output) }
                }
            }
            File(target, "bundle-version.txt").writeText(version)
        }
        check(File(target, "dist/server.cjs").isFile) { "Android backend bundle is missing dist/server.cjs." }
        check(File(target, "bootstrap.cjs").isFile) { "Android backend bundle is missing bootstrap.cjs." }
        return target
    }

    private fun startRuntimeForeground() {
        val manager = getSystemService(NotificationManager::class.java)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            manager.createNotificationChannel(
                NotificationChannel(CHANNEL_ID, "RoleplAI local engine", NotificationManager.IMPORTANCE_LOW)
            )
        }
        val notification: Notification = NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.stat_notify_sync)
            .setContentTitle("RoleplAI is running")
            .setContentText("Local AI, memory and voice engine")
            .setOngoing(true)
            .setCategory(NotificationCompat.CATEGORY_SERVICE)
            .build()

        if (Build.VERSION.SDK_INT >= 34) {
            startForeground(NOTIFICATION_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE)
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int = START_STICKY

    override fun onDestroy() {
        nativeModelServer?.close()
        nativeModelServer = null
        super.onDestroy()
    }

    companion object {
        private const val TAG = "RoleplAI-Node"
        private const val ASSET_ROOT = "roleplai"
        private const val CHANNEL_ID = "roleplai-engine"
        private const val NOTIFICATION_ID = 4319
        private const val STARTUP_TIMEOUT_MS = 45_000L
        private val started = java.util.concurrent.atomic.AtomicBoolean(false)
    }
}
