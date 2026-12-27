package com.dhanzwh.roleplai

import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow

internal sealed interface BackendStatus {
    data object Starting : BackendStatus
    data class Ready(val origin: String, val token: String) : BackendStatus
    data class Failed(val reason: String) : BackendStatus
}

internal object RuntimeBridge {
    private val mutableStatus = MutableStateFlow<BackendStatus>(BackendStatus.Starting)
    val status = mutableStatus.asStateFlow()

    @Volatile
    var currentToken: String = ""
        private set

    fun ready(port: Int, token: String) {
        currentToken = token
        mutableStatus.value = BackendStatus.Ready("http://127.0.0.1:$port", token)
    }

    fun failed(reason: String) {
        mutableStatus.value = BackendStatus.Failed(reason)
    }
}
