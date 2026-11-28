package com.localai.chat

internal object NativeLlama {
    init { System.loadLibrary("localai") }
    external fun loadModelNative(modelPath: String, contextSize: Int): Boolean
    external fun generateNative(prompt: String, maxTokens: Int): String
    external fun getTokenStatsNative(): IntArray
    external fun cancelNative()
    external fun releaseNative()
    fun loadModel(path: String, contextSize: Int = 2048) = loadModelNative(path, contextSize)
    fun generate(prompt: String, maxTokens: Int = 256) = generateNative(prompt, maxTokens)
    fun tokenStats() = getTokenStatsNative()
    fun cancel() = cancelNative()
    fun release() = releaseNative()
}
