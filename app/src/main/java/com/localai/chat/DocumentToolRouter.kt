package com.localai.chat

import org.json.JSONObject

object DocumentToolRouter {
    private val acceptedFormats = setOf("pdf", "docx", "xlsx", "csv")

    fun parse(response: String): JSONObject? {
        val text = response.trim()
            .removePrefix("```json")
            .removePrefix("```")
            .removeSuffix("```")
            .trim()

        val start = text.indexOf('{')
        if (start < 0) return null

        var depth = 0
        var inString = false
        var escaped = false
        var end = -1
        for (i in start until text.length) {
            val ch = text[i]
            if (inString) {
                if (escaped) escaped = false
                else if (ch == '\\') escaped = true
                else if (ch == '"') inString = false
            } else {
                when (ch) {
                    '"' -> inString = true
                    '{' -> depth++
                    '}' -> {
                        depth--
                        if (depth == 0) {
                            end = i
                            break
                        }
                    }
                }
            }
        }
        if (end < 0) return null

        val root = runCatching { JSONObject(text.substring(start, end + 1)) }.getOrNull()
            ?: return null
        if (root.optString("tool") != "create_document") return null

        val args = root.optJSONObject("arguments")
            ?: throw IllegalArgumentException("Missing document arguments")
        val format = args.optString("format", "pdf").lowercase()
        require(format in acceptedFormats) { "Unsupported document format: $format" }
        require(args.toString().length <= 500_000) { "Document request is too large" }
        return args
    }
}
