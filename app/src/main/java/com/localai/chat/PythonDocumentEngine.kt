package com.localai.chat

import android.content.Context
import com.chaquo.python.Python
import com.chaquo.python.android.AndroidPlatform
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File

class PythonDocumentEngine(context: Context) {
    private val appContext = context.applicationContext

    suspend fun createDocument(arguments: JSONObject): File {
        val format = arguments.optString("format", "pdf").lowercase()
        require(format in setOf("pdf", "docx", "xlsx", "csv")) {
            "Unsupported document format: $format"
        }
        require(arguments.toString().length <= 500_000) {
            "Document request is too large"
        }

        // Initialize the interpreter on the caller (normally main) thread.
        synchronized(PythonDocumentEngine::class.java) {
            if (!Python.isStarted()) {
                Python.start(AndroidPlatform(appContext))
            }
        }

        return withContext(Dispatchers.IO) {
            val module = Python.getInstance().getModule("document_engine")
            val path = module.callAttr("create_document", arguments.toString()).toString()
            File(path).also { file ->
                check(file.isFile && file.length() > 0L) {
                    "Python did not create a valid document"
                }
            }
        }
    }
}
