package com.dhanzwh.roleplai

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.ArrowDropDown
import androidx.compose.material.icons.filled.AutoAwesome
import androidx.compose.material.icons.filled.Book
import androidx.compose.material.icons.filled.Chat
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.Edit
import androidx.compose.material.icons.filled.Memory
import androidx.compose.material.icons.filled.PersonAdd
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Send
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material.icons.filled.VolumeUp
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.input.VisualTransformation
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle

private enum class AppTab { CHAT, MEMORY, SETTINGS }

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun RoleplAIApp(viewModel: RoleplAIViewModel, onImportCharacter: () -> Unit) {
    val state by viewModel.state.collectAsStateWithLifecycle()
    var selectedTab by remember { mutableStateOf(AppTab.CHAT) }
    var showNewSession by remember { mutableStateOf(false) }
    var showSessionEditor by remember { mutableStateOf(false) }

    Scaffold(
        containerColor = MaterialTheme.colorScheme.background,
        topBar = {
            TopAppBar(
                title = {
                    Column {
                        Text("RoleplAI", style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
                        Text(
                            when (state.backend) {
                                is BackendStatus.Ready -> "LOCAL ENGINE • READY"
                                is BackendStatus.Starting -> "STARTING LOCAL ENGINE"
                                is BackendStatus.Failed -> "ENGINE NEEDS ATTENTION"
                            },
                            style = MaterialTheme.typography.labelSmall,
                            color = when (state.backend) {
                                is BackendStatus.Ready -> MaterialTheme.colorScheme.tertiary
                                else -> MaterialTheme.colorScheme.onSurfaceVariant
                            }
                        )
                    }
                },
                actions = {
                    when (selectedTab) {
                        AppTab.CHAT -> {
                            IconButton(onClick = onImportCharacter) { Icon(Icons.Default.PersonAdd, "Import character card") }
                            IconButton(onClick = { showSessionEditor = true }, enabled = state.activeSession != null) {
                                Icon(Icons.Default.Edit, "Edit story")
                            }
                            IconButton(onClick = { showNewSession = true }) { Icon(Icons.Default.Add, "New chat") }
                        }
                        AppTab.MEMORY -> IconButton(onClick = { viewModel.refreshMemory() }, enabled = !state.isLoadingMemory) {
                            Icon(Icons.Default.Refresh, "Refresh memory")
                        }
                        AppTab.SETTINGS -> Unit
                    }
                },
                colors = TopAppBarDefaults.topAppBarColors(
                    containerColor = MaterialTheme.colorScheme.background,
                    titleContentColor = MaterialTheme.colorScheme.onBackground
                )
            )
        },
        bottomBar = {
            NavigationBar(containerColor = MaterialTheme.colorScheme.surface) {
                NavigationBarItem(
                    selected = selectedTab == AppTab.CHAT,
                    onClick = { selectedTab = AppTab.CHAT },
                    icon = { Icon(Icons.Default.Chat, null) },
                    label = { Text("Chats") }
                )
                NavigationBarItem(
                    selected = selectedTab == AppTab.MEMORY,
                    onClick = { selectedTab = AppTab.MEMORY; viewModel.refreshMemory() },
                    icon = { Icon(Icons.Default.Memory, null) },
                    label = { Text("Memory") }
                )
                NavigationBarItem(
                    selected = selectedTab == AppTab.SETTINGS,
                    onClick = { selectedTab = AppTab.SETTINGS },
                    icon = { Icon(Icons.Default.Settings, null) },
                    label = { Text("Settings") }
                )
            }
        }
    ) { innerPadding ->
        Column(Modifier.fillMaxSize().padding(innerPadding)) {
            if (state.error.isNotBlank()) {
                NoticeBar(state.error, isError = true, onClose = viewModel::clearNotices)
            } else if (state.notice.isNotBlank()) {
                NoticeBar(state.notice, isError = false, onClose = viewModel::clearNotices)
            }
            when (selectedTab) {
                AppTab.CHAT -> ChatScreen(state, viewModel)
                AppTab.MEMORY -> MemoryScreen(state, viewModel)
                AppTab.SETTINGS -> SettingsScreen(state.settings, state, viewModel::saveSettings, viewModel::downloadEmbeddingGemma, viewModel::downloadQwenReranker)
            }
        }
    }

    if (showNewSession) {
        var name by remember { mutableStateOf("") }
        AlertDialog(
            onDismissRequest = { showNewSession = false },
            title = { Text("Start a new story") },
            text = {
                OutlinedTextField(
                    value = name,
                    onValueChange = { name = it },
                    label = { Text("Story / session name") },
                    placeholder = { Text("A new adventure") },
                    singleLine = true
                )
            },
            confirmButton = {
                TextButton(onClick = { viewModel.createSession(name); showNewSession = false }) { Text("Create") }
            },
            dismissButton = { TextButton(onClick = { showNewSession = false }) { Text("Cancel") } }
        )
    }

    if (showSessionEditor && state.activeSession != null) {
        val session = state.activeSession!!
        var name by remember(session.id) { mutableStateOf(session.name) }
        var lorebook by remember(session.id) { mutableStateOf(session.lorebook) }
        var prompt by remember(session.id) { mutableStateOf(session.systemPrompt) }
        AlertDialog(
            onDismissRequest = { showSessionEditor = false },
            title = { Text("Story setup") },
            text = {
                Column(
                    Modifier.fillMaxWidth().heightIn(max = 520.dp).verticalScroll(rememberScrollState()),
                    verticalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    OutlinedTextField(name, { name = it }, label = { Text("Story name") }, singleLine = true)
                    OutlinedTextField(
                        prompt, { prompt = it }, label = { Text("System prompt / character instructions") },
                        modifier = Modifier.fillMaxWidth().heightIn(min = 120.dp), minLines = 4
                    )
                    OutlinedTextField(
                        lorebook, { lorebook = it }, label = { Text("Lorebook / world canon") },
                        modifier = Modifier.fillMaxWidth().heightIn(min = 160.dp), minLines = 5
                    )
                }
            },
            confirmButton = {
                TextButton(onClick = {
                    viewModel.updateActiveSession(name, lorebook, prompt)
                    showSessionEditor = false
                }) { Text("Save") }
            },
            dismissButton = { TextButton(onClick = { showSessionEditor = false }) { Text("Cancel") } }
        )
    }
}

@Composable
private fun NoticeBar(message: String, isError: Boolean, onClose: () -> Unit) {
    Row(
        Modifier.fillMaxWidth().background(if (isError) Color(0xFF4B202B) else Color(0xFF1D3B36)).padding(horizontal = 14.dp, vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(message, modifier = Modifier.weight(1f), style = MaterialTheme.typography.bodySmall)
        TextButton(onClick = onClose) { Text("Dismiss") }
    }
}

@Composable
private fun ChatScreen(state: RoleplayUiState, vm: RoleplAIViewModel) {
    val session = state.activeSession
    if (session == null) {
        Box(Modifier.fillMaxSize().padding(24.dp), contentAlignment = Alignment.Center) {
            Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(14.dp)) {
                Icon(Icons.Default.AutoAwesome, null, tint = MaterialTheme.colorScheme.primary, modifier = Modifier.size(52.dp))
                Text("Your next story starts here.", style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.SemiBold)
                Text("Create a conversation or import a Tavern character card to begin.", color = MaterialTheme.colorScheme.onSurfaceVariant, textAlign = TextAlign.Center)
                Button(onClick = { vm.createSession() }) { Icon(Icons.Default.Add, null); Spacer(Modifier.width(8.dp)); Text("New story") }
            }
        }
        return
    }

    var sessionMenu by remember { mutableStateOf(false) }
    var draft by remember(session.id) { mutableStateOf("") }
    Column(Modifier.fillMaxSize()) {
        Row(
            Modifier.fillMaxWidth().padding(horizontal = 14.dp, vertical = 7.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Box {
                OutlinedButton(onClick = { sessionMenu = true }, shape = RoundedCornerShape(18.dp)) {
                    Text(session.characterName.ifBlank { session.name }, maxLines = 1)
                    Icon(Icons.Default.ArrowDropDown, null)
                }
                DropdownMenu(expanded = sessionMenu, onDismissRequest = { sessionMenu = false }) {
                    state.sessions.forEach { item ->
                        DropdownMenuItem(
                            text = {
                                Column {
                                    Text(item.name, fontWeight = FontWeight.Medium)
                                    if (item.characterName.isNotBlank()) Text(item.characterName, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                                }
                            },
                            onClick = { vm.selectSession(item.id); sessionMenu = false },
                            trailingIcon = if (item.id == session.id) ({ Icon(Icons.Default.Check, null) }) else null
                        )
                    }
                }
            }
            Spacer(Modifier.weight(1f))
            Text("${session.messages.size} messages", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }

        if (session.messages.isEmpty()) {
            Box(Modifier.weight(1f).fillMaxWidth(), contentAlignment = Alignment.Center) {
                Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Icon(Icons.Default.Book, null, tint = MaterialTheme.colorScheme.secondary, modifier = Modifier.size(40.dp))
                    Text("A blank page, full of possibility.", style = MaterialTheme.typography.titleMedium)
                    Text("Write the opening scene below.", color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
            }
        } else {
            LazyColumn(
                modifier = Modifier.weight(1f).fillMaxWidth(),
                contentPadding = PaddingValues(horizontal = 14.dp, vertical = 12.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                items(session.messages, key = { it.id }) { message ->
                    MessageBubble(
                        message = message,
                        characterName = session.characterName,
                        onSpeak = { vm.speakMessage(message.id) },
                        onSummarize = { vm.summarizeMessage(message.id) }
                    )
                }
            }
        }

        Surface(color = MaterialTheme.colorScheme.surface, tonalElevation = 2.dp) {
            Row(
                Modifier.fillMaxWidth().navigationBarsPadding().imePadding().padding(horizontal = 12.dp, vertical = 10.dp),
                verticalAlignment = Alignment.Bottom
            ) {
                OutlinedTextField(
                    value = draft,
                    onValueChange = { draft = it },
                    modifier = Modifier.weight(1f),
                    placeholder = { Text("Write your next move…") },
                    maxLines = 5,
                    shape = RoundedCornerShape(22.dp)
                )
                Spacer(Modifier.width(8.dp))
                if (state.isSending) {
                    FilledIconButton(onClick = vm::stopGeneration, modifier = Modifier.size(52.dp)) {
                        Icon(Icons.Default.Stop, "Stop generation")
                    }
                } else {
                    FilledIconButton(
                        onClick = { vm.sendMessage(draft); draft = "" },
                        enabled = draft.isNotBlank() && state.backend is BackendStatus.Ready,
                        modifier = Modifier.size(52.dp)
                    ) { Icon(Icons.Default.Send, "Send message") }
                }
            }
        }
    }
}

@Composable
private fun MessageBubble(
    message: RoleplayMessage,
    characterName: String,
    onSpeak: () -> Unit,
    onSummarize: () -> Unit
) {
    val isUser = message.role == "user"
    Row(Modifier.fillMaxWidth(), horizontalArrangement = if (isUser) Arrangement.End else Arrangement.Start) {
        Card(
            modifier = Modifier.widthIn(max = 760.dp).fillMaxWidth(0.94f),
            shape = RoundedCornerShape(20.dp),
            colors = CardDefaults.cardColors(
                containerColor = if (isUser) MaterialTheme.colorScheme.primaryContainer else MaterialTheme.colorScheme.surfaceVariant
            )
        ) {
            Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text(
                    if (isUser) "You" else characterName.ifBlank { "RoleplAI" },
                    style = MaterialTheme.typography.labelMedium,
                    fontWeight = FontWeight.Bold,
                    color = if (isUser) MaterialTheme.colorScheme.onPrimaryContainer else MaterialTheme.colorScheme.secondary
                )
                Text(
                    message.text.ifBlank { if (!isUser) "…" else "" },
                    style = MaterialTheme.typography.bodyLarge,
                    color = if (isUser) MaterialTheme.colorScheme.onPrimaryContainer else MaterialTheme.colorScheme.onSurfaceVariant
                )
                AnimatedVisibility(message.thought.isNotBlank()) {
                    Column {
                        Text("THINKING", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.secondary, fontWeight = FontWeight.Bold)
                        Text(message.thought, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                }
                AnimatedVisibility(message.summary.isNotBlank()) {
                    Column(Modifier.fillMaxWidth().background(MaterialTheme.colorScheme.surface.copy(alpha = 0.7f), RoundedCornerShape(12.dp)).padding(10.dp)) {
                        Text("MEMORY SUMMARY", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.tertiary, fontWeight = FontWeight.Bold)
                        Text(message.summary, style = MaterialTheme.typography.bodySmall)
                    }
                }
                if (message.warning.isNotBlank()) {
                    Text(message.warning, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.error)
                }
                if (!isUser && message.text.isNotBlank()) {
                    Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        TextButton(onClick = onSpeak, contentPadding = PaddingValues(horizontal = 7.dp)) {
                            Icon(Icons.Default.VolumeUp, null, modifier = Modifier.size(16.dp)); Spacer(Modifier.width(4.dp)); Text("Speak")
                        }
                        TextButton(onClick = onSummarize, contentPadding = PaddingValues(horizontal = 7.dp)) {
                            Icon(Icons.Default.AutoAwesome, null, modifier = Modifier.size(16.dp)); Spacer(Modifier.width(4.dp)); Text("Summarize")
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun MemoryScreen(state: RoleplayUiState, vm: RoleplAIViewModel) {
    val memory = state.memory
    if (state.activeSession == null) {
        EmptyPanel("Select a story first", "Memory v4 belongs to each individual story.")
        return
    }
    if (memory == null && !state.isLoadingMemory) {
        EmptyPanel("Memory is ready to inspect", "Sync this story's lorebook, then inspect memories, NPC relationships and world facts.") {
            Button(onClick = vm::refreshMemory) { Icon(Icons.Default.Refresh, null); Spacer(Modifier.width(8.dp)); Text("Load memory") }
        }
        return
    }
    Column(Modifier.fillMaxSize()) {
        if (state.isLoadingMemory) LinearProgressIndicator(Modifier.fillMaxWidth())
        memory?.let { data ->
            if (data.error.isNotBlank()) {
                NoticeBar(data.error, true) {}
            } else {
                LazyColumn(
                    modifier = Modifier.fillMaxSize(),
                    contentPadding = PaddingValues(16.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    item {
                        Text("World memory", style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold)
                        Text("Structured continuity for ${state.activeSession?.name}", color = MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                    item {
                        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                CountCard("Records", data.recordCount, Modifier.weight(1f))
                                CountCard("NPCs", data.npcCount, Modifier.weight(1f))
                                CountCard("Bonds", data.relationshipCount, Modifier.weight(1f))
                            }
                            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                CountCard("Entities", data.entityCount, Modifier.weight(1f))
                                CountCard("World facts", data.factCount, Modifier.weight(1f))
                                CountCard("Evolutions", data.evolutionCount, Modifier.weight(1f))
                            }
                        }
                    }
                    item { Text("Recent memory records", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold) }
                    if (data.recordsPreview.isEmpty()) {
                        item { Text("No structured records yet. Continue the story to create memory.", color = MaterialTheme.colorScheme.onSurfaceVariant) }
                    } else {
                        items(data.recordsPreview) { record -> MemoryLine(record) }
                    }
                    item { Text("World facts", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold) }
                    if (data.worldPreview.isEmpty()) {
                        item { Text("No world facts have been recorded yet.", color = MaterialTheme.colorScheme.onSurfaceVariant) }
                    } else {
                        items(data.worldPreview) { fact -> MemoryLine(fact) }
                    }
                    item {
                        Text("Engine status", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
                        Text(data.statusJson, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                }
            }
        }
    }
}

@Composable
private fun CountCard(title: String, count: Int, modifier: Modifier = Modifier) {
    Card(modifier, colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant)) {
        Column(Modifier.padding(12.dp)) {
            Text(count.toString(), style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.primary)
            Text(title, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

@Composable
private fun MemoryLine(value: String) {
    Card(colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant)) {
        Text(value, Modifier.fillMaxWidth().padding(12.dp), style = MaterialTheme.typography.bodyMedium)
    }
}

@Composable
private fun EmptyPanel(title: String, description: String, action: (@Composable () -> Unit)? = null) {
    Box(Modifier.fillMaxSize().padding(24.dp), contentAlignment = Alignment.Center) {
        Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Icon(Icons.Default.Memory, null, tint = MaterialTheme.colorScheme.secondary, modifier = Modifier.size(44.dp))
            Text(title, style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.SemiBold)
            Text(description, textAlign = TextAlign.Center, color = MaterialTheme.colorScheme.onSurfaceVariant)
            action?.invoke()
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun SettingsScreen(settings: AppSettings, state: RoleplayUiState, onSave: (AppSettings) -> Unit, onDownloadEmbeddingGemma: () -> Unit, onDownloadQwenReranker: () -> Unit) {
    var provider by remember(settings) { mutableStateOf(settings.apiProvider) }
    var apiKey by remember(settings) { mutableStateOf(settings.apiKey) }
    var openRouterKey by remember(settings) { mutableStateOf(settings.openRouterApiKey) }
    var model by remember(settings) { mutableStateOf(settings.model) }
    var temperature by remember(settings) { mutableFloatStateOf(settings.temperature.toFloat()) }
    var outputTokens by remember(settings) { mutableStateOf(settings.maxOutputTokens.toString()) }
    var contextTokens by remember(settings) { mutableStateOf(settings.maxContextTokens.toString()) }
    var embeddingModel by remember(settings) { mutableStateOf(settings.geminiEmbeddingModel) }
    var ttsVoice by remember(settings) { mutableStateOf(settings.ttsVoice) }
    var memoryV4 by remember(settings) { mutableStateOf(settings.enableMemoryV4) }
    var thinking by remember(settings) { mutableStateOf(settings.thinkingEnabled) }
    var autoSummary by remember(settings) { mutableStateOf(settings.autoSummarize) }
    var tts by remember(settings) { mutableStateOf(settings.ttsEnabled) }
    var revealKey by remember { mutableStateOf(false) }
    var providerMenu by remember { mutableStateOf(false) }

    Column(
        Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        Text("Model connection", style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold)
        Text("API keys are encrypted with Android Keystore and stay on this device.", color = MaterialTheme.colorScheme.tertiary, style = MaterialTheme.typography.bodySmall)
        ExposedDropdownMenuBox(expanded = providerMenu, onExpandedChange = { providerMenu = it }) {
            OutlinedTextField(
                value = if (provider == "openrouter") "OpenRouter" else "Google Gemini",
                onValueChange = {},
                readOnly = true,
                label = { Text("Provider") },
                trailingIcon = { ExposedDropdownMenuDefaults.TrailingIcon(providerMenu) },
                modifier = Modifier.menuAnchor().fillMaxWidth()
            )
            ExposedDropdownMenu(expanded = providerMenu, onDismissRequest = { providerMenu = false }) {
                DropdownMenuItem(text = { Text("Google Gemini") }, onClick = { provider = "gemini"; providerMenu = false })
                DropdownMenuItem(text = { Text("OpenRouter") }, onClick = { provider = "openrouter"; providerMenu = false })
            }
        }
        OutlinedTextField(
            value = apiKey,
            onValueChange = { apiKey = it },
            label = { Text("Gemini API key") },
            modifier = Modifier.fillMaxWidth(),
            singleLine = true,
            visualTransformation = if (revealKey) VisualTransformation.None else PasswordVisualTransformation(),
            trailingIcon = { TextButton(onClick = { revealKey = !revealKey }) { Text(if (revealKey) "Hide" else "Show") } }
        )
        OutlinedTextField(
            value = openRouterKey,
            onValueChange = { openRouterKey = it },
            label = { Text("OpenRouter API key") },
            modifier = Modifier.fillMaxWidth(),
            singleLine = true,
            visualTransformation = PasswordVisualTransformation()
        )
        OutlinedTextField(value = model, onValueChange = { model = it }, label = { Text("Chat model") }, modifier = Modifier.fillMaxWidth(), singleLine = true)
        Text("Temperature  ${"%.2f".format(temperature)}", style = MaterialTheme.typography.titleSmall)
        Slider(value = temperature, onValueChange = { temperature = it }, valueRange = 0f..2f)
        Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            OutlinedTextField(
                value = outputTokens, onValueChange = { outputTokens = it.filter(Char::isDigit) },
                label = { Text("Output tokens") }, modifier = Modifier.weight(1f),
                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number), singleLine = true
            )
            OutlinedTextField(
                value = contextTokens, onValueChange = { contextTokens = it.filter(Char::isDigit) },
                label = { Text("Context tokens") }, modifier = Modifier.weight(1f),
                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number), singleLine = true
            )
        }

        HorizontalDivider()
        Text("Roleplay engine", style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
        SettingToggle("Memory Engine (Alpha)", "Temporal facts, NPC knowledge, relationships and recall", memoryV4) { memoryV4 = it }
        SettingToggle("Thinking output", "Allow supported models to return reasoning metadata", thinking) { thinking = it }
        SettingToggle("Auto-summarize", "Create compact lorebook memory from new replies", autoSummary) { autoSummary = it }
        OutlinedTextField(
            value = embeddingModel, onValueChange = { embeddingModel = it },
            label = { Text("Gemini embedding model") }, modifier = Modifier.fillMaxWidth(), singleLine = true
        )

        HorizontalDivider()
        Text("On-device memory models", style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
        Text("Optional local retrieval. Models are downloaded only when you request them and stored in private app storage. BM25F remains available without either model.", color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.bodySmall)
        Card {
            Column(Modifier.fillMaxWidth().padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("EmbeddingGemma 2 Text 270M", fontWeight = FontWeight.SemiBold)
                Text("About 165 MB • multilingual dense embeddings • LiteRT-LM", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                Text(if (state.embeddingGemmaInstalled) "Installed and verified" else "Not installed", color = if (state.embeddingGemmaInstalled) MaterialTheme.colorScheme.tertiary else MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.labelMedium)
                OutlinedButton(onClick = onDownloadEmbeddingGemma, enabled = !state.isDownloadingModels && !state.embeddingGemmaInstalled, modifier = Modifier.fillMaxWidth()) {
                    Text(if (state.embeddingGemmaInstalled) "Installed" else "Download EmbeddingGemma")
                }
            }
        }
        Card {
            Column(Modifier.fillMaxWidth().padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("Qwen3-Reranker-0.6B", fontWeight = FontWeight.SemiBold)
                Text("About 1.2 GB • cross-encoder reranking • LiteRT CompiledModel", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                Text(if (state.qwenRerankerInstalled) "Installed and verified" else "Not installed", color = if (state.qwenRerankerInstalled) MaterialTheme.colorScheme.tertiary else MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.labelMedium)
                OutlinedButton(onClick = onDownloadQwenReranker, enabled = !state.isDownloadingModels && !state.qwenRerankerInstalled, modifier = Modifier.fillMaxWidth()) {
                    Text(if (state.qwenRerankerInstalled) "Installed" else "Download Qwen3 Reranker")
                }
            }
        }
        if (state.isDownloadingModels) LinearProgressIndicator(progress = { state.modelDownloadProgress / 100f }, modifier = Modifier.fillMaxWidth())
        Text(state.modelDownloadStatus, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)

        HorizontalDivider()
        Text("Voice", style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
        SettingToggle("Text to speech", "Use the original RoleplAI TTS endpoint", tts) { tts = it }
        OutlinedTextField(value = ttsVoice, onValueChange = { ttsVoice = it }, label = { Text("Voice name") }, modifier = Modifier.fillMaxWidth(), singleLine = true)

        Button(
            onClick = {
                onSave(
                    settings.copy(
                        apiProvider = provider,
                        apiKey = apiKey.trim(),
                        openRouterApiKey = openRouterKey.trim(),
                        model = model.trim().ifBlank { settings.model },
                        temperature = temperature.toDouble(),
                        maxOutputTokens = outputTokens.toIntOrNull()?.coerceIn(128, 65536) ?: settings.maxOutputTokens,
                        maxContextTokens = contextTokens.toIntOrNull()?.coerceIn(1024, 1_000_000) ?: settings.maxContextTokens,
                        geminiEmbeddingModel = embeddingModel.trim().ifBlank { settings.geminiEmbeddingModel },
                        embeddingModel = embeddingModel.trim().ifBlank { settings.embeddingModel },
                        ttsEnabled = tts,
                        ttsVoice = ttsVoice.trim().ifBlank { settings.ttsVoice },
                        enableMemoryV4 = memoryV4,
                        thinkingEnabled = thinking,
                        autoSummarize = autoSummary
                    )
                )
            },
            modifier = Modifier.fillMaxWidth()
        ) {
            Icon(Icons.Default.Check, null); Spacer(Modifier.width(8.dp)); Text("Save settings securely")
        }
        Text("The Android build currently targets arm64 devices. Your API key is never included in a GitHub build or APK source bundle.", color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.bodySmall)
    }
}

@Composable
private fun SettingToggle(title: String, detail: String, checked: Boolean, onChange: (Boolean) -> Unit) {
    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
        Column(Modifier.weight(1f)) {
            Text(title, fontWeight = FontWeight.Medium)
            Text(detail, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        Switch(checked = checked, onCheckedChange = onChange)
    }
}
