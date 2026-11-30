package com.localai.chat

import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/**
 * Embedded in-process MCP server. Uses JSON-RPC MCP initialize/tools/list/tools/call
 * over an in-memory transport: no localhost port, socket, internet, or subprocess.
 */
class EmbeddedMcpDocumentServer(private val documentEngine: PythonDocumentEngine) {
    companion object {
        const val PROTOCOL_VERSION = "2024-11-05"
        private val FORMATS = mapOf(
            "create_pdf" to "pdf",
            "create_docx" to "docx",
            "create_xlsx" to "xlsx",
            "create_csv" to "csv"
        )
    }

    suspend fun handle(message: JSONObject): JSONObject? {
        val method = message.optString("method")
        val id = message.opt("id")
        if (method.startsWith("notifications/")) return null
        return try {
            val result = when (method) {
                "initialize" -> JSONObject()
                    .put("protocolVersion", PROTOCOL_VERSION)
                    .put("capabilities", JSONObject().put("tools", JSONObject()))
                    .put("serverInfo", JSONObject().put("name", "localai-offline-documents").put("version", "1.0.0"))
                "tools/list" -> JSONObject().put("tools", toolDefinitions())
                "tools/call" -> callTool(message.optJSONObject("params") ?: JSONObject())
                else -> return errorResponse(id, -32601, "Method not found: $method")
            }
            JSONObject().put("jsonrpc", "2.0").put("id", id).put("result", result)
        } catch (e: Exception) {
            JSONObject().put("jsonrpc", "2.0").put("id", id)
                .put("result", JSONObject()
                    .put("content", JSONArray().put(JSONObject().put("type", "text").put("text", e.message ?: "Document tool failed")))
                    .put("isError", true))
        }
    }

    private fun toolDefinitions(): JSONArray {
        val tools = JSONArray()
        FORMATS.forEach { (name, format) ->
            tools.put(JSONObject()
                .put("name", name)
                .put("description", "Create an offline " + format.uppercase() + " document from Markdown content.")
                .put("inputSchema", JSONObject()
                    .put("type", "object")
                    .put("properties", JSONObject()
                        .put("title", JSONObject().put("type", "string").put("description", "Document title"))
                        .put("markdown", JSONObject().put("type", "string").put("description", "Document body in Markdown"))
                        .put("content", JSONObject().put("type", "string").put("description", "Plain-text body, used when markdown is absent")))
                    .put("required", JSONArray().put("title"))))
        }
        return tools
    }

    private suspend fun callTool(params: JSONObject): JSONObject {
        val name = params.optString("name")
        val format = FORMATS[name] ?: throw IllegalArgumentException("Unknown document tool: $name")
        val supplied = params.optJSONObject("arguments") ?: JSONObject()
        val arguments = JSONObject(supplied.toString()).put("format", format)
        if (!arguments.has("markdown") && arguments.has("content")) {
            arguments.put("markdown", arguments.optString("content"))
        }
        require(arguments.optString("title").isNotBlank()) { "A document title is required" }
        val file = documentEngine.createDocument(arguments)
        return JSONObject().put("content", JSONArray().put(JSONObject()
            .put("type", "text").put("text", file.absolutePath))).put("isError", false)
    }

    private fun errorResponse(id: Any?, code: Int, message: String) =
        JSONObject().put("jsonrpc", "2.0").put("id", id)
            .put("error", JSONObject().put("code", code).put("message", message))
}

/** MCP client which performs initialization, tool discovery and tools/call. */
class EmbeddedMcpDocumentClient(private val server: EmbeddedMcpDocumentServer) {
    private var initialized = false
    private val availableTools = mutableSetOf<String>()
    private var nextId = 1

    suspend fun createDocument(arguments: JSONObject): File {
        ensureInitialized()
        val format = arguments.optString("format", "pdf").lowercase()
        val toolName = when (format) {
            "pdf" -> "create_pdf"
            "docx" -> "create_docx"
            "xlsx" -> "create_xlsx"
            "csv" -> "create_csv"
            else -> throw IllegalArgumentException("Unsupported document format: $format")
        }
        check(toolName in availableTools) { "MCP tool $toolName is not available" }
        val params = JSONObject().put("name", toolName)
            .put("arguments", JSONObject(arguments.toString()).put("format", format))
        val response = request("tools/call", params)
        val result = response.optJSONObject("result")
            ?: throw IllegalStateException(response.optJSONObject("error")?.optString("message") ?: "MCP server returned no result")
        if (result.optBoolean("isError")) {
            val message = result.optJSONArray("content")?.optJSONObject(0)?.optString("text")
            throw IllegalStateException(message ?: "MCP document tool failed")
        }
        val path = result.optJSONArray("content")?.optJSONObject(0)?.optString("text")
            ?.takeIf { it.isNotBlank() } ?: throw IllegalStateException("MCP tool returned no file path")
        return File(path).also { check(it.isFile && it.length() > 0L) { "MCP output file is missing or empty" } }
    }

    private suspend fun ensureInitialized() {
        if (initialized) return
        val init = request("initialize", JSONObject()
            .put("protocolVersion", EmbeddedMcpDocumentServer.PROTOCOL_VERSION)
            .put("capabilities", JSONObject())
            .put("clientInfo", JSONObject().put("name", "localai-android").put("version", "1.0.0")))
        val result = init.optJSONObject("result") ?: throw IllegalStateException("MCP initialization failed")
        check(result.optString("protocolVersion") == EmbeddedMcpDocumentServer.PROTOCOL_VERSION) {
            "MCP protocol version mismatch"
        }
        // MCP lifecycle notification: initialization is complete.
        server.handle(JSONObject().put("jsonrpc", "2.0").put("method", "notifications/initialized"))
        val tools = request("tools/list", JSONObject()).optJSONObject("result")?.optJSONArray("tools")
            ?: throw IllegalStateException("MCP server did not return its tool list")
        for (i in 0 until tools.length()) {
            tools.optJSONObject(i)?.optString("name")?.takeIf { it.isNotBlank() }?.let(availableTools::add)
        }
        initialized = true
    }

    private suspend fun request(method: String, params: JSONObject): JSONObject {
        val id = nextId++
        val response = server.handle(JSONObject().put("jsonrpc", "2.0").put("id", id).put("method", method).put("params", params))
            ?: throw IllegalStateException("MCP server returned no response for $method")
        check(response.optInt("id", -1) == id) { "MCP response ID mismatch" }
        return response
    }
}
