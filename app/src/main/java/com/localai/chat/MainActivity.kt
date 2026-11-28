package com.localai.chat

import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

private data class ChatMessage(val text: String, val user: Boolean)

class MainActivity : ComponentActivity() {
    private var modelPath by mutableStateOf<String?>(null)
    private var ready by mutableStateOf(false)
    private var status by mutableStateOf("Choose a GGUF model to start.")
    private var busy by mutableStateOf(false)
    private val chat = mutableStateListOf<ChatMessage>()

    private val picker = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) importModel(uri)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme(colorScheme = darkColorScheme(
                primary = Color(0xFF9CC7FF), background = Color(0xFF101318),
                surface = Color(0xFF1B222B), onSurface = Color(0xFFE8EDF4)
            )) {
                ChatUi(chat, ready, modelPath?.let { File(it).name }, status, busy,
                    { picker.launch(arrayOf("*/*")) }, ::send)
            }
        }
    }

    private fun importModel(uri: Uri) {
        lifecycleScope.launch {
            busy = true; ready = false; status = "Copying model to app storage…"
            val path = withContext(Dispatchers.IO) {
                runCatching {
                    val target = File(filesDir, "selected-model.gguf")
                    contentResolver.openInputStream(uri).use { input ->
                        requireNotNull(input) { "Unable to read selected file" }
                        target.outputStream().use { output -> input.copyTo(output) }
                    }
                    target.absolutePath
                }
            }
            path.onSuccess { localPath ->
                modelPath = localPath; status = "Loading model (first load may take a while)…"
                ready = withContext(Dispatchers.IO) {
                    runCatching { NativeLlama.loadModel(localPath, 2048) }.getOrDefault(false)
                }
                status = if (ready) "Model ready • context 2048" else "Could not load model. Confirm it is a valid GGUF."
            }.onFailure { status = "Import failed: ${it.message}" }
            busy = false
        }
    }

    private fun send(text: String) {
        val q = text.trim()
        if (q.isEmpty() || busy) return
        if (!ready) { status = "Load a GGUF model first."; return }
        chat.add(ChatMessage(q, true)); busy = true; status = "Generating…"
        lifecycleScope.launch {
            val answer = withContext(Dispatchers.IO) {
                runCatching {
                    val history = chat.takeLast(8).joinToString("\n") {
                        if (it.user) "user: ${it.text}" else "assistant: ${it.text}"
                    }
                    val prompt = "<|im_start|>system\nYou are a helpful assistant.\n<|im_end|>\n" +
                        history + "\n<|im_start|>assistant\n"
                    NativeLlama.generate(prompt, 256)
                }.getOrElse { "Generation error: ${it.message}" }
            }
            chat.add(ChatMessage(answer.trim(), false)); busy = false; status = "Ready"
        }
    }

    override fun onDestroy() {
        if (isFinishing && ready) lifecycleScope.launch(Dispatchers.IO) { runCatching { NativeLlama.release() } }
        super.onDestroy()
    }
}

@Composable
private fun ChatUi(
    messages: List<ChatMessage>, ready: Boolean, modelName: String?, status: String,
    busy: Boolean, pick: () -> Unit, send: (String) -> Unit
) {
    var draft by remember { mutableStateOf("") }
    val scroll = rememberLazyListState()
    LaunchedEffect(messages.size) { if (messages.isNotEmpty()) scroll.animateScrollToItem(messages.lastIndex) }
    Surface(Modifier.fillMaxSize(), color = Color(0xFF101318)) {
        Column(Modifier.fillMaxSize().navigationBarsPadding().padding(14.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text("Local AI", color = Color.White, fontSize = 24.sp, fontWeight = FontWeight.Bold)
                    Text(modelName ?: "On-device GGUF chat", color = Color(0xFF9BA8B8), fontSize = 12.sp)
                }
                OutlinedButton(onClick = pick, enabled = !busy) { Text(if (ready) "Change model" else "Select GGUF") }
            }
            Text(status, color = Color(0xFF9CC7FF), fontSize = 12.sp, modifier = Modifier.padding(top = 8.dp))
            Spacer(Modifier.height(10.dp))
            if (messages.isEmpty()) {
                Box(Modifier.weight(1f).fillMaxWidth(), contentAlignment = Alignment.Center) {
                    Column(horizontalAlignment = Alignment.CenterHorizontally) {
                        Text("Your private AI chat", color = Color.White, fontSize = 20.sp, fontWeight = FontWeight.SemiBold)
                        Spacer(Modifier.height(8.dp))
                        Text("Load a GGUF model stored on your device.", color = Color(0xFF9BA8B8))
                        Text("Try a small Qwen instruct model (Q4_K_M).", color = Color(0xFF9CC7FF), fontSize = 12.sp)
                    }
                }
            } else {
                LazyColumn(Modifier.weight(1f).fillMaxWidth(), state = scroll, verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    items(messages) { msg ->
                        Row(Modifier.fillMaxWidth(), horizontalArrangement = if (msg.user) Arrangement.End else Arrangement.Start) {
                            Surface(
                                Modifier.fillMaxWidth(0.88f),
                                shape = RoundedCornerShape(18.dp),
                                color = if (msg.user) Color(0xFF263C55) else Color(0xFF1B222B)
                            ) {
                                Text(msg.text, Modifier.padding(14.dp), color = Color(0xFFE8EDF4), fontSize = 14.sp)
                            }
                        }
                    }
                    if (busy) item { CircularProgressIndicator(Modifier.size(18.dp), strokeWidth = 2.dp) }
                }
            }
            Spacer(Modifier.height(10.dp))
            Row(verticalAlignment = Alignment.Bottom, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedTextField(
                    value = draft, onValueChange = { draft = it }, modifier = Modifier.weight(1f),
                    placeholder = { Text("Message Local AI…") }, maxLines = 5, shape = RoundedCornerShape(22.dp)
                )
                Button(
                    onClick = { val value = draft; draft = ""; send(value) },
                    enabled = !busy && draft.isNotBlank(), modifier = Modifier.padding(bottom = 4.dp),
                    shape = CircleShape
                ) { Text("Send") }
            }
            Text("Runs locally • Your model stays on this device", color = Color(0xFF748092),
                fontSize = 10.sp, modifier = Modifier.align(Alignment.CenterHorizontally).padding(top = 8.dp))
        }
    }
}
