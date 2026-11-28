package com.localai.chat

internal interface GenerationListener {
    fun onToken(text: String)
    fun onProgress(text: String)
}

internal object NativeLlama {
    init { System.loadLibrary("localai") }
    external fun loadModelNative(modelPath: String, contextSize: Int, threads: Int, batchSize: Int, microBatchSize: Int): Boolean
    external fun generateNative(prompt: String, maxTokens: Int, temperature: Float, topK: Int, topP: Float, minP: Float, repeatPenalty: Float, listener: GenerationListener): String
    external fun getTokenStatsNative(): IntArray
    external fun cancelNative()
    external fun releaseNative()
    fun loadModel(path: String, contextSize: Int = 2048, threads: Int = 4, batchSize: Int = 512, microBatchSize: Int = 128) =
        loadModelNative(path, contextSize, threads, batchSize, microBatchSize)
    fun generate(prompt: String, maxTokens: Int = 256, listener: GenerationListener) =
        generateNative(prompt, maxTokens, 0.7f, 40, 0.9f, 0.05f, 1.1f, listener)
    fun generateAdvanced(prompt: String, maxTokens: Int = 256, temperature: Float = 0.7f, topK: Int = 40, topP: Float = 0.9f, minP: Float = 0.05f, repeatPenalty: Float = 1.1f, listener: GenerationListener) =
        generateNative(prompt, maxTokens, temperature, topK, topP, minP, repeatPenalty, listener)
    fun tokenStats() = getTokenStatsNative()
    fun cancel() = cancelNative()
    fun release() = releaseNative()
}
