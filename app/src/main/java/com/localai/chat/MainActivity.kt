package com.localai.chat

import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.clickable
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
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
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

private data class ChatMessage(val text: String, val user: Boolean, val thinkingSummary: String = "")
private data class VisibleGeneration(val summary: String, val answer: String)

/** Hide private <think> scratchpad; show only concise user-facing <summary> and <answer>. */
private fun splitVisibleGeneration(raw: String): VisibleGeneration {
    var visible = raw
    val thinkStart = visible.indexOf("<think>")
    if (thinkStart >= 0) {
        val thinkEnd = visible.indexOf("</think>", thinkStart + 7)
        if (thinkEnd < 0) return VisibleGeneration("", "")
        visible = visible.substring(thinkEnd + 8)
    } else {
        visible = visible.replace("</think>", "")
    }
    val summaryStart = visible.indexOf("<summary>")
    if (summaryStart >= 0) {
        val contentStart = summaryStart + "<summary>".length
        val summaryEnd = visible.indexOf("</summary>", contentStart)
        if (summaryEnd < 0) return VisibleGeneration(visible.substring(contentStart).trim(), "")
        val summary = visible.substring(contentStart, summaryEnd).trim()
        val rest = visible.substring(summaryEnd + "</summary>".length)
        val answerStart = rest.indexOf("<answer>")
        val answer = if (answerStart >= 0) {
            val body = rest.substring(answerStart + "<answer>".length)
            val end = body.indexOf("</answer>")
            if (end >= 0) body.substring(0, end).trim() else body.trim()
        } else rest.replace("</answer>", "").trim()
        return VisibleGeneration(summary, answer)
    }
    val answerStart = visible.indexOf("<answer>")
    if (answerStart >= 0) {
        val body = visible.substring(answerStart + "<answer>".length)
        val end = body.indexOf("</answer>")
        return VisibleGeneration("", if (end >= 0) body.substring(0, end).trim() else body.trim())
    }
    return VisibleGeneration("", visible.trim())
}

class MainActivity : ComponentActivity() {
    private var modelPath by mutableStateOf<String?>(null)
    private var ready by mutableStateOf(false)
    private var status by mutableStateOf("Choose a GGUF model to start.")
    private var busy by mutableStateOf(false)
    private var contextSize by mutableIntStateOf(4096)
    private var thinkingBudget by mutableIntStateOf(3277)
    private var thinkingMode by mutableStateOf("Auto")
    private var historyTurns by mutableIntStateOf(4)
    private var maxOutputTokens by mutableIntStateOf(256)
    private var cpuThreads by mutableIntStateOf(4)
    private var promptBatchSize by mutableIntStateOf(512)
    private var microBatchSize by mutableIntStateOf(128)
    private var temperature by mutableFloatStateOf(0.7f)
    private var topK by mutableIntStateOf(40)
    private var topP by mutableFloatStateOf(0.9f)
    private var minP by mutableFloatStateOf(0.05f)
    private var repeatPenalty by mutableFloatStateOf(1.1f)
    private var sidebarOpen by mutableStateOf(true)
    private val recentChats = mutableStateListOf<Pair<String, List<ChatMessage>>>()
    private val projects = mutableStateListOf<String>()
    private var loadedContext by mutableIntStateOf(0)
    private var loadedCpuThreads by mutableIntStateOf(0)
    private var loadedPromptBatch by mutableIntStateOf(0)
    private var loadedMicroBatch by mutableIntStateOf(0)
    private var promptTokens by mutableIntStateOf(0)
    private var completionTokens by mutableIntStateOf(0)
    private var usedTokens by mutableIntStateOf(0)
    private var liveOutput by mutableStateOf("")
    private var liveThinkingSummary by mutableStateOf("")
    private var streamingTokens by mutableIntStateOf(0)
    private var tokensPerSecond by mutableIntStateOf(0)
    private val chat = mutableStateListOf<ChatMessage>()

    private val picker = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) importModel(uri)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val prefs = getSharedPreferences("generation_settings", MODE_PRIVATE)
        thinkingBudget = prefs.getInt("thinking_budget", 3277)
        val savedContext = prefs.getInt("context_size", 4096)
        contextSize = savedContext
        thinkingMode = prefs.getString("thinking_mode", "Auto") ?: "Auto"
        historyTurns = prefs.getInt("history_turns", 4)
        maxOutputTokens = prefs.getInt("max_output_tokens", 256)
        cpuThreads = prefs.getInt("cpu_threads", 4)
        promptBatchSize = prefs.getInt("prompt_batch", 512)
        microBatchSize = prefs.getInt("micro_batch", 128)
        temperature = prefs.getFloat("temperature", 0.7f)
        topK = prefs.getInt("top_k", 40)
        topP = prefs.getFloat("top_p", 0.9f)
        minP = prefs.getFloat("min_p", 0.05f)
        repeatPenalty = prefs.getFloat("repeat_penalty", 1.1f)
        prefs.getString("projects", "")?.split("|")?.filter { it.isNotBlank() }?.forEach { projects.add(it) }
        val savedModelPath = prefs.getString("model_path", null)?.takeIf { File(it).isFile }
        modelPath = savedModelPath
        setContent {
            MaterialTheme(colorScheme = darkColorScheme(
                primary = Color(0xFF9CC7FF), background = Color(0xFF101318),
                surface = Color(0xFF1B222B), onSurface = Color(0xFFE8EDF4)
            )) {
                ChatUi(
                    messages = chat, ready = ready, modelName = modelPath?.let { File(it).name },
                    status = status, busy = busy, contextSize = contextSize,
                    thinkingBudget = thinkingBudget, thinkingMode = thinkingMode, historyTurns = historyTurns,
                    maxOutputTokens = maxOutputTokens, cpuThreads = cpuThreads, promptBatchSize = promptBatchSize,
                    microBatchSize = microBatchSize, temperature = temperature, topK = topK, topP = topP,
                    minP = minP, repeatPenalty = repeatPenalty, recentChats = recentChats, projects = projects,
                    promptTokens = promptTokens, completionTokens = completionTokens, usedTokens = usedTokens,
                    liveOutput = liveOutput, liveThinkingSummary = liveThinkingSummary, streamingTokens = streamingTokens, tokensPerSecond = tokensPerSecond,
                    contextNeedsReload = ready && (loadedContext != contextSize || loadedCpuThreads != cpuThreads || loadedPromptBatch != promptBatchSize || loadedMicroBatch != microBatchSize),
                    pick = { picker.launch(arrayOf("*/*")) }, send = ::send, stop = ::stopGeneration,
                    onContextChange = { contextSize = it; prefs.edit().putInt("context_size", it).apply() },
                    onBudgetChange = {
                        thinkingBudget = it
                        prefs.edit().putInt("thinking_budget", it).apply()
                    },
                    onThinkingModeChange = {
                        thinkingMode = it
                        prefs.edit().putString("thinking_mode", it).apply()
                    },
                    onHistoryChange = { historyTurns = it; prefs.edit().putInt("history_turns", it).apply() },
                    onNewChat = {
                        if (chat.isNotEmpty()) recentChats.add(0, (chat.firstOrNull { it.user }?.text?.take(32) ?: "Chat") to chat.toList())
                        chat.clear()
                    },
                    onOpenChat = { index ->
                        if (index in recentChats.indices) {
                            val selected = recentChats.removeAt(index)
                            if (chat.isNotEmpty()) recentChats.add(0, (chat.firstOrNull { it.user }?.text?.take(32) ?: "Chat") to chat.toList())
                            chat.clear()
                            chat.addAll(selected.second)
                        }
                    },
                    onNewProject = { name ->
                        if (name.isNotBlank()) {
                            projects.add(name)
                            prefs.edit().putString("projects", projects.joinToString("|")).apply()
                        }
                    },
                    onAdvancedSettingsChange = { maxOut, threads, batch, micro, temp, k, p, mp, penalty ->
                        maxOutputTokens = maxOut
                        cpuThreads = threads
                        promptBatchSize = batch
                        microBatchSize = micro.coerceAtMost(batch)
                        temperature = temp
                        topK = k
                        topP = p
                        minP = mp
                        repeatPenalty = penalty
                        prefs.edit().putInt("max_output_tokens", maxOut).putInt("cpu_threads", threads)
                            .putInt("prompt_batch", batch).putInt("micro_batch", microBatchSize)
                            .putFloat("temperature", temp).putInt("top_k", k).putFloat("top_p", p)
                            .putFloat("min_p", mp).putFloat("repeat_penalty", penalty).apply()
                    },
                    applyContext = ::reloadWithSelectedContext
                )
            }
        }
        if (savedModelPath != null) {
            busy = true
            lifecycleScope.launch {
                loadSelectedModel()
                busy = false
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
                modelPath = localPath
                getSharedPreferences("generation_settings", MODE_PRIVATE)
                    .edit().putString("model_path", localPath).apply()
                loadSelectedModel()
            }.onFailure { status = "Import failed: ${it.message}" }
            busy = false
        }
    }

    private suspend fun loadSelectedModel() {
        val path = modelPath ?: return
        status = "Loading model with context $contextSize…"
        ready = withContext(Dispatchers.IO) {
            runCatching { NativeLlama.loadModel(path, contextSize, cpuThreads, promptBatchSize, microBatchSize) }.getOrDefault(false)
        }
        if (ready) { loadedContext = contextSize; loadedCpuThreads = cpuThreads; loadedPromptBatch = promptBatchSize; loadedMicroBatch = microBatchSize }
        status = if (ready) "Model ready • context $loadedContext • output cap $maxOutputTokens"
                 else "Could not load model. Confirm it is a valid GGUF."
    }

    private fun reloadWithSelectedContext() {
        if (busy || modelPath == null) return
        lifecycleScope.launch {
            busy = true
            ready = false
            withContext(Dispatchers.IO) { runCatching { NativeLlama.release() } }
            loadSelectedModel()
            busy = false
        }
    }

    private fun send(text: String) {
        val q = text.trim()
        if (q.isEmpty() || busy) return
        if (!ready) { status = "Load a GGUF model first."; return }
        chat.add(ChatMessage(q, true)); busy = true
        liveOutput = ""; liveThinkingSummary = ""; streamingTokens = 0; tokensPerSecond = 0
        status = "Preparing prompt…"
        val generationStarted = android.os.SystemClock.elapsedRealtime()
        lifecycleScope.launch {
            status = "Evaluating prompt…"
            val result = withContext(Dispatchers.IO) {
                runCatching {
                    val recent = chat.takeLast(historyTurns * 2)
                    val systemText = buildString {
                        append("You are a helpful assistant. Answer the user's request directly. Avoid unrelated additions, invented context, and unnecessary commentary. ")
                        append("Never reveal private chain-of-thought or hidden scratchpad text. ")
                        when (thinkingMode) {
                            "On" -> append("Provide a brief user-facing reasoning summary (key approach and checks only, at most 3 concise bullets) inside <summary>...</summary>, then put the response inside <answer>...</answer>. Do not narrate private thoughts.")
                            "Auto" -> append("For tasks that benefit from explanation, provide a brief user-facing reasoning summary (key approach and checks only, at most 3 concise bullets) inside <summary>...</summary>, then put the response inside <answer>...</answer>. For simple chat, answer directly. Do not narrate private thoughts.")
                            "Off" -> append("Give only a direct answer without a reasoning summary.")
                        }
                    }
                    val roles = (listOf("system") + recent.map { if (it.user) "user" else "assistant" }).toTypedArray()
                    val contents = (listOf(systemText) + recent.map { it.text }).toTypedArray()
                    var uiChunkCount = 0
                    val generatedRaw = StringBuilder()
                    val answer = NativeLlama.generateChat(roles, contents, maxOutputTokens, temperature, topK, topP, minP, repeatPenalty, object : GenerationListener {
                        override fun onToken(chunk: String) {
                            uiChunkCount++
                            generatedRaw.append(chunk)
                            // Batch UI updates to avoid recomposing the chat for every token.
                            if (uiChunkCount % 4 == 0) {
                                val parsed = splitVisibleGeneration(generatedRaw.toString())
                                runOnUiThread {
                                    liveThinkingSummary = parsed.summary
                                    liveOutput = parsed.answer
                                    streamingTokens = uiChunkCount
                                    val elapsed = ((android.os.SystemClock.elapsedRealtime() - generationStarted).coerceAtLeast(1)) / 1000.0
                                    tokensPerSecond = (streamingTokens / elapsed).toInt()
                                    status = "Generating • $tokensPerSecond tokens/sec"
                                }
                            }
                        }
                        override fun onProgress(message: String) {
                            runOnUiThread { status = message }
                        }
                    })
                    val stats = NativeLlama.tokenStats()
                    Triple(answer, stats.getOrElse(0) { 0 }, stats.getOrElse(1) { 0 })
                }.getOrElse { Triple("Generation error: ${it.message}", 0, 0) }
            }
            val parsed = splitVisibleGeneration(result.first)
            val answer = parsed.answer
            promptTokens = result.second
            completionTokens = result.third
            usedTokens = promptTokens + completionTokens
            if (answer.isNotBlank() || parsed.summary.isNotBlank()) {
                chat.add(ChatMessage(answer.trim(), false, parsed.summary.trim()))
            }
            liveOutput = ""
            liveThinkingSummary = ""
            busy = false
            status = if (answer.contains("[Generation stopped]") || answer.startsWith("Generation stopped")) "Generation stopped."
                     else "Ready • context $loadedContext • max output $maxOutputTokens"
        }
    }

    private fun stopGeneration() {
        if (!busy) return
        status = "Stopping generation…"
        NativeLlama.cancel()
    }

    override fun onDestroy() {
        if (isFinishing && ready) lifecycleScope.launch(Dispatchers.IO) { runCatching { NativeLlama.release() } }
        super.onDestroy()
    }
}

@Composable
private fun ChatUi(
    messages: List<ChatMessage>, ready: Boolean, modelName: String?, status: String,
    busy: Boolean, contextSize: Int, thinkingBudget: Int, thinkingMode: String, historyTurns: Int,
    maxOutputTokens: Int, cpuThreads: Int, promptBatchSize: Int, microBatchSize: Int,
    temperature: Float, topK: Int, topP: Float, minP: Float, repeatPenalty: Float,
    recentChats: List<Pair<String, List<ChatMessage>>>, projects: List<String>,
    promptTokens: Int, completionTokens: Int, usedTokens: Int,
    liveOutput: String, liveThinkingSummary: String, streamingTokens: Int, tokensPerSecond: Int,
    contextNeedsReload: Boolean, pick: () -> Unit, send: (String) -> Unit, stop: () -> Unit,
    onContextChange: (Int) -> Unit, onBudgetChange: (Int) -> Unit,
    onThinkingModeChange: (String) -> Unit, onHistoryChange: (Int) -> Unit,
    onAdvancedSettingsChange: (Int, Int, Int, Int, Float, Int, Float, Float, Float) -> Unit,
    onNewChat: () -> Unit, onOpenChat: (Int) -> Unit, onNewProject: (String) -> Unit,
    applyContext: () -> Unit
) {
    var draft by remember { mutableStateOf("") }
    val clipboard = LocalClipboardManager.current
    var showSettings by remember { mutableStateOf(false) }
    var showSidebar by remember { mutableStateOf(true) }
    var showProjectDialog by remember { mutableStateOf(false) }
    var projectName by remember { mutableStateOf("") }
    val scroll = rememberLazyListState()
    LaunchedEffect(messages.size) { if (messages.isNotEmpty()) scroll.animateScrollToItem(messages.lastIndex) }
    Surface(Modifier.fillMaxSize(), color = Color(0xFF101318)) {
        Row(Modifier.fillMaxSize().navigationBarsPadding()) {
            if (showSidebar) Surface(Modifier.fillMaxHeight().width(230.dp), color = Color(0xFF171D25)) {
                Column(Modifier.fillMaxSize().padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text("Local AI", color = Color.White, fontSize = 20.sp, fontWeight = FontWeight.Bold)
                    Button(onClick = onNewChat, modifier = Modifier.fillMaxWidth(), enabled = !busy) { Text("+  New chat") }
                    Text("PROJECTS", color = Color(0xFF8996A7), fontSize = 11.sp)
                    TextButton(onClick = { showProjectDialog = true }, modifier = Modifier.fillMaxWidth()) { Text("+ New project") }
                    projects.forEach { Text(it, color = Color(0xFFD6DFEA), modifier = Modifier.padding(start = 10.dp)) }
                    Divider(color = Color(0xFF303946))
                    Text("RECENT CHATS", color = Color(0xFF8996A7), fontSize = 11.sp)
                    recentChats.forEachIndexed { index, item ->
                        TextButton(onClick = { onOpenChat(index) }, modifier = Modifier.fillMaxWidth()) {
                            Text(item.first, maxLines = 1, color = Color(0xFFD6DFEA))
                        }
                    }
                    Spacer(Modifier.weight(1f))
                    TextButton(onClick = { showSettings = true }) { Text("Settings") }
                }
            }
            Column(Modifier.weight(1f).fillMaxHeight().padding(14.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                TextButton(onClick = { showSidebar = !showSidebar }) { Text("☰") }
                Column(Modifier.weight(1f)) {
                    Text("Local AI", color = Color.White, fontSize = 24.sp, fontWeight = FontWeight.Bold)
                    Text(modelName ?: "On-device GGUF chat", color = Color(0xFF9BA8B8), fontSize = 12.sp)
                }
                TextButton(onClick = { showSettings = true }) { Text("Settings") }
                OutlinedButton(onClick = pick, enabled = !busy) { Text(if (ready) "Change model" else "Select GGUF") }
            }
            Text(status, color = Color(0xFF9CC7FF), fontSize = 12.sp, modifier = Modifier.padding(top = 8.dp))
            if (ready) TokenUsagePanel(promptTokens, completionTokens, usedTokens, contextSize)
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
                        Column(Modifier.fillMaxWidth(), horizontalAlignment = if (msg.user) Alignment.End else Alignment.Start,
                            verticalArrangement = Arrangement.spacedBy(6.dp)) {
                            if (!msg.user && msg.thinkingSummary.isNotBlank()) {
                                var summaryExpanded by remember(msg.thinkingSummary) { mutableStateOf(true) }
                                Surface(
                                    Modifier.fillMaxWidth(0.88f).clickable { summaryExpanded = !summaryExpanded },
                                    shape = RoundedCornerShape(14.dp), color = Color(0xFF202B38),
                                    border = androidx.compose.foundation.BorderStroke(1.dp, Color(0xFF34465B))
                                ) {
                                    Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                                        Row(verticalAlignment = Alignment.CenterVertically) {
                                            Text("Thinking summary", color = Color(0xFF9CC7FF), fontSize = 12.sp, fontWeight = FontWeight.SemiBold, modifier = Modifier.weight(1f))
                                            Text(if (summaryExpanded) "Hide ▲" else "Show ▼", color = Color(0xFF9BA8B8), fontSize = 10.sp)
                                        }
                                        if (summaryExpanded) Text(msg.thinkingSummary, color = Color(0xFFD6DFEA), fontSize = 13.sp)
                                    }
                                }
                            }
                            if (msg.text.isNotBlank()) {
                                Surface(Modifier.fillMaxWidth(0.88f), shape = RoundedCornerShape(18.dp),
                                    color = if (msg.user) Color(0xFF263C55) else Color(0xFF1B222B)) {
                                    Text(msg.text, Modifier.padding(14.dp), color = Color(0xFFE8EDF4), fontSize = 14.sp)
                                }
                                if (msg.user) {
                                    Row(Modifier.fillMaxWidth(0.88f), horizontalArrangement = Arrangement.End,
                                        verticalAlignment = Alignment.CenterVertically) {
                                        TextButton(onClick = { clipboard.setText(AnnotatedString(msg.text)) }) {
                                            Text("Copy", fontSize = 11.sp)
                                        }
                                        TextButton(onClick = { draft = msg.text }) {
                                            Text("Edit", fontSize = 11.sp)
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (busy) item {
                        Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                                CircularProgressIndicator(Modifier.size(18.dp), strokeWidth = 2.dp)
                                Text(
                                    if (streamingTokens == 0) status
                                    else "Generating • $streamingTokens tokens • $tokensPerSecond tokens/sec",
                                    color = Color(0xFF9CC7FF), fontSize = 12.sp
                                )
                            }
                            if (liveThinkingSummary.isNotEmpty()) {
                                Surface(Modifier.fillMaxWidth(), shape = RoundedCornerShape(14.dp), color = Color(0xFF202B38),
                                    border = androidx.compose.foundation.BorderStroke(1.dp, Color(0xFF34465B))) {
                                    Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                                        Text("Thinking summary", color = Color(0xFF9CC7FF), fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
                                        Text(liveThinkingSummary, color = Color(0xFFD6DFEA), fontSize = 13.sp)
                                    }
                                }
                            }
                            if (liveOutput.isNotEmpty()) {
                                Surface(Modifier.fillMaxWidth(), shape = RoundedCornerShape(18.dp), color = Color(0xFF1B222B)) {
                                    Text(liveOutput, Modifier.padding(14.dp), color = Color(0xFFE8EDF4), fontSize = 14.sp)
                                }
                            }
                        }
                    }
                }
            }
            Spacer(Modifier.height(10.dp))
            Row(verticalAlignment = Alignment.Bottom, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedTextField(value = draft, onValueChange = { draft = it }, modifier = Modifier.weight(1f),
                    placeholder = { Text("Message Local AI…") }, maxLines = 5, shape = RoundedCornerShape(22.dp))
                if (busy) {
                    Button(onClick = stop, modifier = Modifier.padding(bottom = 4.dp),
                        colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF9B3F3F)),
                        shape = CircleShape) { Text("Stop") }
                } else {
                    Button(onClick = { val value = draft; draft = ""; send(value) },
                        enabled = ready && draft.isNotBlank(), modifier = Modifier.padding(bottom = 4.dp),
                        shape = CircleShape) { Text("Send") }
                }
            }
            Text("Runs locally • Your model stays on this device", color = Color(0xFF748092),
                fontSize = 10.sp, modifier = Modifier.align(Alignment.CenterHorizontally).padding(top = 8.dp))
            }
        }
    }

    if (showProjectDialog) {
        AlertDialog(
            onDismissRequest = { showProjectDialog = false },
            title = { Text("New project") },
            text = { OutlinedTextField(value = projectName, onValueChange = { projectName = it }, label = { Text("Project name") }) },
            confirmButton = { TextButton(onClick = { onNewProject(projectName.trim()); projectName = ""; showProjectDialog = false }) { Text("Create") } },
            dismissButton = { TextButton(onClick = { showProjectDialog = false }) { Text("Cancel") } }
        )
    }

    if (showSettings) {
        AlertDialog(
            onDismissRequest = { showSettings = false },
            title = { Text("Generation settings") },
            text = {
                Column(
                    Modifier.heightIn(max = 560.dp).verticalScroll(rememberScrollState()),
                    verticalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    SettingDropdown("Context size", contextSize, listOf(1024, 2048, 4096, 8192, 16384, 24576, 32768), onContextChange)
                    StringSettingDropdown("Thinking mode", thinkingMode, listOf("Auto", "On", "Off"), onThinkingModeChange)
                    SettingDropdown("Conversation history (turns)", historyTurns, listOf(1, 2, 4, 6, 8), onHistoryChange)
                    SettingDropdown("Maximum output tokens", maxOutputTokens, listOf(64, 128, 256, 384, 512, 768, 1024), {
                        onAdvancedSettingsChange(it, cpuThreads, promptBatchSize, microBatchSize, temperature, topK, topP, minP, repeatPenalty)
                    })
                    Text("Maximum output tokens controls actual response length. CPU and batch changes require reloading the model.", style = MaterialTheme.typography.bodySmall, color = Color.Gray)
                    Divider()
                    Text("PERFORMANCE", color = Color(0xFF9CC7FF), fontWeight = FontWeight.Bold)
                    SettingDropdown("CPU threads", cpuThreads, (1..8).toList(), {
                        onAdvancedSettingsChange(maxOutputTokens, it, promptBatchSize, microBatchSize, temperature, topK, topP, minP, repeatPenalty)
                    })
                    SettingDropdown("Prompt batch size", promptBatchSize, listOf(32, 64, 128, 256, 512, 1024, 2048), {
                        onAdvancedSettingsChange(maxOutputTokens, cpuThreads, it, microBatchSize.coerceAtMost(it), temperature, topK, topP, minP, repeatPenalty)
                    })
                    SettingDropdown("Micro-batch size", microBatchSize, listOf(16, 32, 64, 128, 256, 512).filter { it <= promptBatchSize }, {
                        onAdvancedSettingsChange(maxOutputTokens, cpuThreads, promptBatchSize, it, temperature, topK, topP, minP, repeatPenalty)
                    })
                    Text("Larger batches may speed up prompt processing but use more RAM. Micro-batch must not exceed prompt batch.", style = MaterialTheme.typography.bodySmall, color = Color.Gray)
                    Divider()
                    Text("SAMPLING", color = Color(0xFF9CC7FF), fontWeight = FontWeight.Bold)
                    FloatSetting("Temperature", temperature, 0f, 2f, 0.05f) {
                        onAdvancedSettingsChange(maxOutputTokens, cpuThreads, promptBatchSize, microBatchSize, it, topK, topP, minP, repeatPenalty)
                    }
                    SettingDropdown("Top-K (0 = disabled)", topK, listOf(0, 20, 40, 60, 80, 100, 120), {
                        onAdvancedSettingsChange(maxOutputTokens, cpuThreads, promptBatchSize, microBatchSize, temperature, it, topP, minP, repeatPenalty)
                    })
                    FloatSetting("Top-P", topP, 0.1f, 1f, 0.05f) {
                        onAdvancedSettingsChange(maxOutputTokens, cpuThreads, promptBatchSize, microBatchSize, temperature, topK, it, minP, repeatPenalty)
                    }
                    FloatSetting("Min-P", minP, 0f, 0.3f, 0.01f) {
                        onAdvancedSettingsChange(maxOutputTokens, cpuThreads, promptBatchSize, microBatchSize, temperature, topK, topP, it, repeatPenalty)
                    }
                    FloatSetting("Repetition penalty", repeatPenalty, 1f, 1.5f, 0.01f) {
                        onAdvancedSettingsChange(maxOutputTokens, cpuThreads, promptBatchSize, microBatchSize, temperature, topK, topP, minP, it)
                    }
                    Text("Temperature 0 selects greedy decoding. Sampling changes response style, not inference speed.", style = MaterialTheme.typography.bodySmall, color = Color.Gray)
                    Text("Large contexts use more RAM. On a 6 GB tablet, begin around 2048–4096.", style = MaterialTheme.typography.bodySmall, color = Color.Gray)
                }
            },
            confirmButton = {
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    if (contextNeedsReload) TextButton(onClick = { applyContext(); showSettings = false }, enabled = !busy) { Text("Apply & reload") }
                    TextButton(onClick = { showSettings = false }) { Text("Done") }
                }
            }
        )
    }
}


@Composable
private fun FloatSetting(label: String, value: Float, min: Float, max: Float, step: Float, onChange: (Float) -> Unit) {
    Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
        Text("$label: ${String.format(java.util.Locale.US, "%.2f", value)}", style = MaterialTheme.typography.labelLarge)
        Slider(
            value = value,
            onValueChange = { raw -> onChange((kotlin.math.round(raw / step) * step).coerceIn(min, max)) },
            valueRange = min..max
        )
    }
}

@Composable
private fun TokenUsagePanel(prompt: Int, completion: Int, used: Int, total: Int) {
    val available = (total - used).coerceAtLeast(0)
    val fraction = if (total > 0) (used.toFloat() / total).coerceIn(0f, 1f) else 0f
    Surface(
        modifier = Modifier.fillMaxWidth(),
        color = Color(0xFF171D25),
        shape = RoundedCornerShape(14.dp),
        border = androidx.compose.foundation.BorderStroke(1.dp, Color(0xFF303946))
    ) {
        Column(Modifier.padding(horizontal = 12.dp, vertical = 10.dp), verticalArrangement = Arrangement.spacedBy(7.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text("Context window", color = Color(0xFFE8EDF4), fontWeight = FontWeight.SemiBold, modifier = Modifier.weight(1f))
                Text("${formatTokens(used)} / ${formatTokens(total)}", color = Color(0xFFB8C5D5), fontSize = 12.sp)
            }
            Box(Modifier.fillMaxWidth().height(7.dp).then(Modifier), contentAlignment = Alignment.CenterStart) {
                Surface(Modifier.fillMaxSize(), color = Color(0xFF303946), shape = CircleShape) {}
                Surface(Modifier.fillMaxWidth(fraction).height(7.dp), color = Color(0xFFE8795E), shape = CircleShape) {}
            }
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                TokenMetric("Prompt", prompt)
                TokenMetric("Completion", completion)
            }
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                TokenMetric("Used", used)
                TokenMetric("Available", available, Color(0xFF8DD6A8))
                TokenMetric("Total", total)
            }
        }
    }
}

@Composable
private fun TokenMetric(label: String, value: Int, valueColor: Color = Color(0xFFE8EDF4)) {
    Column {
        Text(label, color = Color(0xFF8996A7), fontSize = 10.sp)
        Text(formatTokens(value), color = valueColor, fontSize = 13.sp, fontWeight = FontWeight.Medium)
    }
}

private fun formatTokens(value: Int): String =
    if (value >= 1000) String.format(java.util.Locale.US, "%.1fK", value / 1000.0) else value.toString()

private fun budgetLabel(value: Int): String = when (value) {
    3277 -> "Low (~3.3K)"
    8192 -> "Medium (8.2K)"
    16384 -> "High (16.4K)"
    24576 -> "XHigh (24.6K)"
    else -> "Unlimited"
}

@Composable
private fun StringSettingDropdown(label: String, selected: String, options: List<String>, onSelect: (String) -> Unit) {
    var expanded by remember { mutableStateOf(false) }
    Column {
        Text(label, style = MaterialTheme.typography.labelLarge)
        Box {
            OutlinedButton(onClick = { expanded = true }, modifier = Modifier.fillMaxWidth()) {
                Text(selected)
            }
            DropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }) {
                options.forEach { value ->
                    DropdownMenuItem(text = { Text(value) }, onClick = {
                        onSelect(value); expanded = false
                    })
                }
            }
        }
    }
}

@Composable
private fun ThinkingBudgetDropdown(selected: Int, onSelect: (Int) -> Unit) {
    var expanded by remember { mutableStateOf(false) }
    val choices = listOf(
        3277 to "Low      ~3277",
        8192 to "Medium  ~8192",
        16384 to "High     ~16384",
        24576 to "XHigh    ~24576",
        -1 to "Unlimited"
    )
    Column {
        Text("Thinking Budget", style = MaterialTheme.typography.labelLarge)
        Box {
            OutlinedButton(onClick = { expanded = true }, modifier = Modifier.fillMaxWidth()) {
                Text(budgetLabel(selected))
            }
            DropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }) {
                choices.forEach { (value, label) ->
                    DropdownMenuItem(text = { Text(label) }, onClick = {
                        onSelect(value); expanded = false
                    })
                }
            }
        }
    }
}

@Composable
private fun SettingDropdown(label: String, selected: Int, options: List<Int>, onSelect: (Int) -> Unit) {
    var expanded by remember { mutableStateOf(false) }
    Column {
        Text(label, style = MaterialTheme.typography.labelLarge)
        Box {
            OutlinedButton(onClick = { expanded = true }, modifier = Modifier.fillMaxWidth()) {
                Text(selected.toString())
            }
            DropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }) {
                options.forEach { value ->
                    DropdownMenuItem(text = { Text(value.toString()) }, onClick = {
                        onSelect(value); expanded = false
                    })
                }
            }
        }
    }
}
