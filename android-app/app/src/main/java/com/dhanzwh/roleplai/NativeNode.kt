package com.dhanzwh.roleplai

internal object NativeNode {
    init { System.loadLibrary("roleplai-node") }

    external fun startNode(arguments: Array<String>, logPath: String): Int
}
