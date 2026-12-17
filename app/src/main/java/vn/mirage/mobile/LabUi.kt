package vn.mirage.mobile

import android.app.ActivityManager
import android.graphics.Bitmap
import android.os.Build
import android.os.PowerManager
import android.os.SystemClock
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.selection.toggleable
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext

private val ink = Color(0xff101112)
private val muted = Color(0xff56585a)
private val primary = Color(0xff141516)
private val selectedSurface = Color(0xffeeeeee)
private val paper = Color(0xfffafafa)
private val card = Color.White
private val line = Color(0xffe0e0e0)
private val dark = Color(0xff17191b)
private val bright = Color.White
private val rounding = RoundedCornerShape(22.dp)

private val palette = lightColorScheme(
    primary = primary, onPrimary = Color.White, primaryContainer = selectedSurface, onPrimaryContainer = dark,
    background = paper, onBackground = ink, surface = card, onSurface = ink,
    surfaceVariant = Color(0xfff2f2f2), onSurfaceVariant = muted, outline = Color(0xffb6b6b6),
    outlineVariant = line,
)

private val labType = Typography().let {
    it.copy(
        displaySmall = it.displaySmall.copy(fontWeight = FontWeight.Bold, letterSpacing = (-1.5).sp, lineHeight = 41.sp),
        headlineMedium = it.headlineMedium.copy(fontWeight = FontWeight.Bold, letterSpacing = (-0.8).sp),
        titleLarge = it.titleLarge.copy(fontWeight = FontWeight.SemiBold, letterSpacing = (-0.35).sp),
        titleMedium = it.titleMedium.copy(fontWeight = FontWeight.SemiBold),
    )
}

private val yoloModels = listOf(Model.Detection, Model.Segmentation)
private val researchModels = listOf(Model.Mirage) + yoloModels
private val workPages = setOf(Page.Restore, Page.Yolo, Page.Evaluate, Page.Benchmark)

@Composable
fun MirageApp(vm: MirageViewModel) {
    var historyFilter by rememberSaveable { mutableStateOf("Tất cả") }
    var export by remember { mutableStateOf<Pair<Record, String>?>(null) }
    val importImage = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { it?.let(vm::import) }
    val saveJson = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("application/json")) { uri ->
        if (uri != null) export?.let { vm.export(uri, it.first, it.second) }
    }
    val saveCsv = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("text/csv")) { uri ->
        if (uri != null) export?.let { vm.export(uri, it.first, it.second) }
    }
    val savePng = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("image/png")) { uri ->
        if (uri != null) export?.let { vm.export(uri, it.first, it.second) }
    }
    val exportRecord: (Record, String) -> Unit = { record, type ->
        export = record to type
        val name = "mirage-${record.kind.lowercase()}-${record.id.take(13)}.$type"
        when (type) {
            "csv" -> saveCsv.launch(name)
            "png" -> savePng.launch(name)
            else -> saveJson.launch(name)
        }
    }
    val back = { vm.navigate(if (vm.page == Page.Dataset) vm.datasetDestination else Page.Home) }
    val active = vm.page
    val canRun = !vm.busy && (vm.selected.isNotEmpty() || active == Page.Evaluate)
    BackHandler(active != Page.Home && !vm.busy, onBack = back)
    MaterialTheme(colorScheme = palette, typography = labType) {
        Scaffold(
            containerColor = paper,
            topBar = { Header(active, !vm.busy, back) },
            bottomBar = {
                when {
                    vm.busy -> OperationBar(vm.progress, vm::cancel)
                    active == Page.Benchmark -> Unit
                    active in workPages -> ActionBar(
                        if (canRun) active.action else "Chọn ảnh", if (canRun) active else Page.Dataset
                    ) { if (canRun) vm.start() else vm.openDataset(active) }
                    active == Page.Dataset && vm.selected.isNotEmpty() ->
                        ActionBar("Dùng ${vm.selected.size} ảnh", vm.datasetDestination) {
                            vm.navigate(vm.datasetDestination)
                        }
                    else -> BottomNav(active) { if (it == Page.Dataset) vm.openDataset() else vm.navigate(it) }
                }
            }
        ) { insets ->
            BoxWithConstraints(Modifier.fillMaxSize().padding(insets)) {
                val wide = maxWidth >= 630.dp
                key(active) {
                    LazyColumn(
                        modifier = Modifier.widthIn(max = 960.dp).fillMaxSize().align(Alignment.TopCenter),
                        contentPadding = PaddingValues(start = 20.dp, top = 8.dp, end = 20.dp, bottom = 24.dp),
                        verticalArrangement = Arrangement.spacedBy(14.dp),
                    ) {
                        vm.message?.let { message -> item { Notice(message) } }
                        when (active) {
                            Page.Home -> item {
                                if (wide) {
                                    Row(horizontalArrangement = Arrangement.spacedBy(16.dp)) {
                                        Hero(vm, Modifier.weight(1.1f), compact = true)
                                        Column(Modifier.weight(1f)) { HomeTools(vm) }
                                    }
                                } else {
                                    Column(verticalArrangement = Arrangement.spacedBy(14.dp)) {
                                        Hero(vm)
                                        HomeTools(vm)
                                    }
                                }
                            }
                            Page.Dataset -> {
                                item {
                                    TitleBlock(Page.Dataset, "${vm.samples.size} ảnh mẫu · ${vm.selected.size} đã chọn")
                                }
                                item {
                                    ChoiceRow(Degradation.entries, vm.group, { vm.group = it }, { it.dataset }, !vm.busy)
                                    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                        OutlinedButton(
                                            enabled = !vm.busy,
                                            onClick = { importImage.launch(arrayOf("image/*")) },
                                        ) { Text("Nhập ảnh từ máy") }
                                        if (vm.selected.isNotEmpty()) {
                                            TextButton(onClick = vm::clearSelection, enabled = !vm.busy) { Text("Bỏ chọn") }
                                        }
                                    }
                                    if (vm.datasetDestination == Page.Evaluate) SelectAllEvaluationImages(vm)
                                }
                                val subset = vm.samples.filter { it.group == vm.group }
                                if (subset.isEmpty() && !vm.busy) item { Notice("Chưa có ảnh trong nhóm ${vm.group.dataset}.") }
                                val columns = if (wide) 4 else 2
                                items(subset.chunked(columns), key = { it.first().id }) { row ->
                                    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                                        row.forEach { sample -> SampleTile(vm, sample, Modifier.weight(1f)) }
                                        repeat(columns - row.size) { Spacer(Modifier.weight(1f)) }
                                    }
                                }
                            }
                            Page.Settings -> {
                                item { TitleBlock(active, active.text) }
                                item {
                                    Panel {
                                        Text("Chế độ thực thi", style = labType.titleMedium)
                                        ChoiceRow(Mode.entries.filter { it != Mode.All }, vm.settings.mode,
                                            { vm.update(vm.settings.copy(mode = it)) }, { it.title }, !vm.busy)
                                        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                                            Text("Dùng CPU khi Auto gặp lỗi", Modifier.weight(1f))
                                            Switch(vm.settings.fallback, { vm.update(vm.settings.copy(fallback = it)) }, enabled = !vm.busy)
                                        }
                                        Text("Số luồng CPU", style = labType.titleSmall)
                                        ChoiceRow(listOf(1, 2, 3, 4, 6, 8), vm.settings.threads,
                                            { vm.update(vm.settings.copy(threads = it)) }, { it.toString() }, !vm.busy)
                                    }
                                }
                                val available = vm.models.available()
                                items(Model.entries) { model ->
                                    Panel {
                                        Text(model.title, style = labType.titleMedium)
                                        Text(listOf("onnx", "tflite").joinToString("  ·  ") { ext ->
                                            val file = "${model.stem}.$ext"
                                            "$ext ${if (file in available && "$file.json" in available) "FP32" else "chưa có"}"
                                        }, color = muted)
                                    }
                                }
                            }
                            Page.Device -> {
                                item { TitleBlock(active, active.text) }
                                item { DeviceInfo() }
                            }
                            Page.History -> {
                                item { TitleBlock(active, "${vm.records.size} kết quả trên thiết bị") }
                                item {
                                    ChoiceRow(listOf("Tất cả", "Mirage", "Detection", "Classification", "Segmentation", "Evaluation", "Benchmark"),
                                        historyFilter, { historyFilter = it }, { historyName(it) }, !vm.busy)
                                }
                                val visible = vm.records.filter { historyFilter == "Tất cả" || it.kind == historyFilter }
                                if (visible.isEmpty() && !vm.busy) item { Notice("Chưa có kết quả.") }
                                items(visible, key = { it.id }) { record ->
                                    ResultCard(record, !vm.busy, exportRecord) { vm.remove(record) }
                                }
                            }
                            Page.Benchmark -> {
                                item { BenchmarkForm(vm, wide) }
                                item {
                                    Text("Benchmark Results", style = labType.titleLarge)
                                    if (vm.outcome == null && !vm.busy) {
                                        Text("Not run", Modifier.padding(top = 5.dp), style = labType.bodyMedium, color = muted)
                                    }
                                }
                                vm.outcome?.let { outcome ->
                                    items(outcome.records, key = { it.id }) { ResultCard(it, !vm.busy, exportRecord) }
                                }
                            }
                            else -> {
                                item { TitleBlock(active, active.text) }
                                vm.outcome?.let { outcome ->
                                    item {
                                        Panel(color = selectedSurface) {
                                            Text("Kết quả", style = labType.titleLarge)
                                            Text(outcome.summary, style = labType.bodyMedium, color = dark)
                                        }
                                    }
                                    if (outcome.previews.isNotEmpty()) item { ComparePanel(outcome.previews) }
                                    items(outcome.records, key = { it.id }) { ResultCard(it, !vm.busy, exportRecord) }
                                }
                                item { InputPanel(vm, active) }
                                item {
                                    Panel {
                                        if (active == Page.Yolo) {
                                            RadioGroup("Ảnh đưa vào YOLO", YoloInput.entries, vm.yoloInput, !vm.busy,
                                                { it.title }, vm::selectYoloInput)
                                            HorizontalDivider(color = line)
                                            RadioGroup("Loại kết quả", yoloModels,
                                                vm.yoloTask, !vm.busy,
                                                { if (it == Model.Detection) "Bounding box" else "Instance mask" },
                                                vm::selectYoloTask)
                                            HorizontalDivider(color = line)
                                        }
                                        if (active == Page.Evaluate) {
                                            RadioGroup("Mô hình YOLO", yoloModels, vm.evaluationModel, !vm.busy,
                                                { if (it == Model.Detection) "YOLO11n · Bounding box" else "YOLO11n-seg · Instance mask" },
                                                { vm.evaluationModel = it })
                                        }
                                        if (active == Page.Evaluate && vm.selected.isEmpty()) {
                                            Text("Tập đánh giá", style = labType.titleMedium)
                                            ChoiceRow(Degradation.entries, vm.group, { vm.group = it }, { it.dataset }, !vm.busy)
                                        }
                                        Text("Chế độ thực thi", style = labType.titleMedium)
                                        val mode = if (vm.settings.mode == Mode.All) Mode.CPU else vm.settings.mode
                                        ChoiceRow(Mode.entries.filter { it != Mode.All }, mode,
                                            { vm.update(vm.settings.copy(mode = it)) }, { it.title }, !vm.busy)
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

private val Page.action get() = when (this) {
    Page.Restore -> "Phục hồi ảnh"
    Page.Evaluate -> "Chạy đánh giá"
    Page.Benchmark -> "Chạy benchmark"
    else -> title
}

private fun historyName(kind: String) = when (kind) {
    "Mirage" -> "Phục hồi"
    "Detection" -> "Phát hiện"
    "Classification" -> "Phân loại"
    "Segmentation" -> "Phân đoạn"
    "Evaluation" -> "Đánh giá"
    else -> kind
}

@Composable
private fun Header(page: Page, enabled: Boolean, back: () -> Unit) {
    Row(
        Modifier.fillMaxWidth().height(60.dp).padding(horizontal = 20.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        if (page in workPages || page == Page.Device) {
            IconButton(onClick = back, enabled = enabled, modifier = Modifier.offset(x = (-10).dp).semantics { contentDescription = "Quay lại" }) {
                Glyph("back", ink)
            }
            if (page == Page.Benchmark) {
                Text("Performance Benchmark", style = labType.titleLarge, fontWeight = FontWeight.Bold)
                return@Row
            }
        } else {
            Box(Modifier.size(31.dp).clip(RoundedCornerShape(10.dp)).background(primary), contentAlignment = Alignment.Center) {
                Glyph("brand", bright, Modifier.size(20.dp))
            }
            Spacer(Modifier.width(10.dp))
        }
        Text("MIRAGE", style = labType.titleLarge, fontWeight = FontWeight.Bold, letterSpacing = 1.5.sp)
        Text("Mobile", Modifier.padding(start = 7.dp), color = muted, style = labType.bodyMedium)
    }
}

@Composable
private fun BottomNav(page: Page, navigate: (Page) -> Unit) {
    val targets = listOf(Page.Home to "Trang chủ", Page.Dataset to "Dữ liệu", Page.History to "Lịch sử", Page.Settings to "Cài đặt")
    Surface(color = card) {
        Column {
            HorizontalDivider(color = line)
            NavigationBar(containerColor = card, tonalElevation = 0.dp) {
                targets.forEach { (target, label) ->
                    NavigationBarItem(page == target, { navigate(target) },
                        icon = { Glyph(target.name, if (page == target) primary else muted) },
                        label = { Text(label, maxLines = 1) },
                        colors = NavigationBarItemDefaults.colors(indicatorColor = selectedSurface, selectedTextColor = primary))
                }
            }
        }
    }
}

@Composable
private fun ActionBar(label: String, page: Page, action: () -> Unit) {
    Surface(color = card) {
        Column {
            HorizontalDivider(color = line)
            Button(action, Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 10.dp).height(50.dp)) {
                Glyph(page.name, Color.White, Modifier.size(20.dp))
                Spacer(Modifier.width(9.dp))
                Text(label, style = labType.titleSmall)
            }
        }
    }
}

@Composable
private fun OperationBar(progress: String, cancel: () -> Unit) {
    var seconds by remember { mutableLongStateOf(0) }
    LaunchedEffect(Unit) {
        val start = SystemClock.elapsedRealtime()
        while (true) {
            seconds = (SystemClock.elapsedRealtime() - start) / 1000
            delay(1000)
        }
    }
    Surface(color = card, shadowElevation = 4.dp) {
        Column(Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 9.dp)) {
            LinearProgressIndicator(Modifier.fillMaxWidth().height(3.dp).clip(CircleShape), trackColor = selectedSurface)
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text("$progress  ·  ${seconds}s", Modifier.weight(1f).padding(end = 8.dp), style = labType.labelLarge)
                TextButton(cancel) { Text("Hủy") }
            }
        }
    }
}

@Composable
private fun TitleBlock(page: Page, text: String) {
    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Text(page.title, style = labType.headlineMedium)
        Text(text, color = muted, style = labType.bodyMedium)
    }
}

@Composable
private fun Hero(vm: MirageViewModel, modifier: Modifier = Modifier, compact: Boolean = false) {
    val example = vm.samples.firstOrNull { it.group == Degradation.Haze && "0014_" in it.id }
        ?: vm.samples.firstOrNull()
    val image = example?.let { sampleImage(vm, it, clean = true, maxSide = 720) }
    Box(
        modifier.fillMaxWidth().heightIn(min = if (compact) 215.dp else 264.dp).clip(RoundedCornerShape(24.dp)).background(dark)
    ) {
        image?.let {
            Image(it.asImageBitmap(), null, Modifier.matchParentSize(), contentScale = ContentScale.Crop)
            Box(Modifier.matchParentSize().background(Brush.horizontalGradient(
                0f to Color(0xf1151618), 0.55f to Color(0xc316181a), 1f to Color(0x3516181a))))
        }
        Column(Modifier.padding(23.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Text(if (compact) "Phục hồi ảnh" else "Phục hồi\nảnh", color = Color.White, style = labType.displaySmall)
            Text("Xem ảnh trước và sau khi xử lý bằng MIRAGE Small.", color = Color(0xffe4e4e4),
                modifier = Modifier.widthIn(max = 225.dp), style = labType.bodyLarge)
            Button(
                onClick = { if (vm.selected.isEmpty()) vm.openDataset(Page.Restore) else vm.navigate(Page.Restore) },
                enabled = !vm.busy,
                colors = ButtonDefaults.buttonColors(containerColor = bright, contentColor = dark),
            ) {
                Text(if (vm.selected.isEmpty()) "Chọn ảnh" else "Phục hồi ${vm.selected.size} ảnh", fontWeight = FontWeight.SemiBold)
                Spacer(Modifier.width(8.dp))
                Glyph("arrow", dark, Modifier.size(17.dp))
            }
        }
    }
}

@Composable
private fun HomeTools(vm: MirageViewModel) {
    Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
        ToolRow(Page.Yolo, "Bounding box hoặc instance mask") { vm.navigate(Page.Yolo) }
        Text("Đo và đối chiếu", style = labType.titleLarge)
        ToolRow(Page.Evaluate, "mAP trên ảnh gốc và ảnh đã phục hồi") { vm.navigate(Page.Evaluate) }
        ToolRow(Page.Benchmark, "5 warm-up · 50 lần đo") { vm.navigate(Page.Benchmark) }
        ToolRow(Page.Device, "CPU, RAM và runtime") { vm.navigate(Page.Device) }
    }
}

@Composable
private fun BenchmarkForm(vm: MirageViewModel, wide: Boolean) {
    Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(13.dp)) {
        if (wide) {
            Row(horizontalArrangement = Arrangement.spacedBy(24.dp)) {
                Column(Modifier.weight(1f)) { BenchmarkModels(vm) }
                Column(Modifier.weight(1f)) { BenchmarkModes(vm) }
            }
        } else {
            BenchmarkModels(vm)
            HorizontalDivider(color = line)
            BenchmarkModes(vm)
        }
        if (vm.model == Model.Mirage) {
            Text("Mỗi lượt đo dùng mảnh 256×256 ở góc trên bên trái của ảnh.", style = labType.bodySmall)
        }
        Row(Modifier.fillMaxWidth().padding(horizontal = 13.dp), horizontalArrangement = Arrangement.spacedBy(18.dp)) {
            BenchmarkCount("Warm-up", "5", Modifier.weight(1f))
            BenchmarkCount("Measured runs", "50", Modifier.weight(1f))
        }
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Text(
                if (vm.selected.isEmpty()) "Input image" else "Input · ${vm.selected.size} ảnh đã chọn",
                Modifier.weight(1f), color = muted, style = labType.bodyMedium,
            )
            TextButton(enabled = !vm.busy, onClick = { vm.openDataset(Page.Benchmark) }) {
                Text(if (vm.selected.isEmpty()) "Chọn ảnh" else "Đổi ảnh")
            }
        }
        Button(
            onClick = { vm.start() },
            enabled = !vm.busy && vm.selected.isNotEmpty(),
            modifier = Modifier.fillMaxWidth().height(49.dp),
            colors = ButtonDefaults.buttonColors(disabledContainerColor = selectedSurface, disabledContentColor = Color(0xff757575)),
        ) {
            Glyph("play", if (vm.selected.isEmpty() || vm.busy) Color(0xff757575) else Color.White, Modifier.size(19.dp))
            Spacer(Modifier.width(7.dp))
            Text("Run Benchmark")
        }
        HorizontalDivider(Modifier.padding(top = 7.dp), color = line)
    }
}

@Composable
private fun BenchmarkModels(vm: MirageViewModel) {
    RadioGroup("Model", researchModels, vm.model, !vm.busy,
        { if (it == Model.Mirage) "MIRAGE Small (10M)" else it.title }, { vm.model = it })
}

@Composable
private fun BenchmarkModes(vm: MirageViewModel) {
    RadioGroup("Execution mode", Mode.entries, vm.settings.mode, !vm.busy, {
        when (it) {
            Mode.CPU -> "CPU-only"
            Mode.GPU -> "Full GPU"
            Mode.Auto -> "Hybrid GPU + CPU"
            Mode.All -> "All supported modes"
        }
    }, { vm.update(vm.settings.copy(mode = it)) })
}

@Composable
private fun <T> RadioGroup(
    title: String, items: List<T>, selected: T, enabled: Boolean, label: (T) -> String, choose: (T) -> Unit,
) {
    Column(Modifier.fillMaxWidth().selectableGroup()) {
        Text(title, Modifier.padding(top = 4.dp, bottom = 8.dp), color = muted, style = labType.bodyLarge)
        items.forEach { item ->
            val checked = item == selected
            Row(
                Modifier.fillMaxWidth().heightIn(min = 47.dp).selectable(
                    selected = checked, enabled = enabled, role = Role.RadioButton, onClick = { choose(item) },
                ),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(13.dp),
            ) {
                RadioButton(
                    selected = checked, onClick = null, enabled = enabled,
                    colors = RadioButtonDefaults.colors(selectedColor = primary, unselectedColor = Color(0xffc2c2c2)),
                )
                Text(label(item), style = labType.titleMedium.copy(fontWeight = FontWeight.Normal))
            }
        }
    }
}

@Composable
private fun BenchmarkCount(label: String, amount: String, modifier: Modifier) {
    Column(modifier.padding(vertical = 5.dp), verticalArrangement = Arrangement.spacedBy(3.dp)) {
        Text(label, color = muted, style = labType.bodyMedium)
        Text(amount, style = labType.headlineMedium)
        Text("Iterations", color = muted, style = labType.bodySmall)
    }
}

@Composable
private fun ToolRow(page: Page, subtitle: String, click: () -> Unit) {
    Surface(onClick = click, modifier = Modifier.fillMaxWidth(), shape = RoundedCornerShape(16.dp),
        color = card, border = BorderStroke(1.dp, line)) {
        Row(Modifier.padding(12.dp), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            Glyph(page.name, primary)
            Column(Modifier.weight(1f)) {
                Text(page.title, style = labType.titleMedium)
                Text(subtitle, style = labType.bodySmall, color = muted)
            }
            Glyph("arrow", muted, Modifier.size(17.dp))
        }
    }
}

@Composable
private fun Panel(color: Color = card, content: @Composable ColumnScope.() -> Unit) {
    Surface(Modifier.fillMaxWidth(), shape = rounding, color = color, border = BorderStroke(1.dp, line)) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp), content = content)
    }
}

@Composable
private fun Notice(message: String) {
    Panel(color = palette.surfaceVariant) { Text(message, color = ink, style = labType.bodyMedium) }
}

@Composable
private fun <T> ChoiceRow(values: List<T>, selected: T, choose: (T) -> Unit, label: (T) -> String, enabled: Boolean) {
    Row(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(7.dp)) {
        values.forEach { value ->
            FilterChip(value == selected, { choose(value) }, { Text(label(value), maxLines = 1) }, enabled = enabled,
                shape = RoundedCornerShape(13.dp), colors = FilterChipDefaults.filterChipColors(selectedContainerColor = selectedSurface))
        }
    }
}

@Composable
private fun sampleImage(vm: MirageViewModel, sample: Sample, clean: Boolean = false, maxSide: Int = 440): Bitmap? {
    val thumbnail by produceState<Bitmap?>(null, sample.id, clean, maxSide) {
        value = try { vm.thumbnail(sample, clean, maxSide) }
        catch (e: CancellationException) { throw e }
        catch (_: Exception) { null }
    }
    return thumbnail
}

@Composable
private fun SampleTile(vm: MirageViewModel, sample: Sample, modifier: Modifier) {
    val isChosen = sample.id in vm.selected
    val thumbnail = sampleImage(vm, sample)
    Surface(
        modifier.toggleable(isChosen, enabled = !vm.busy, role = Role.Checkbox) { vm.toggle(sample) },
        shape = RoundedCornerShape(18.dp),
        color = if (isChosen) selectedSurface else card,
        border = BorderStroke(if (isChosen) 2.dp else 1.dp, if (isChosen) primary else line),
    ) {
        Column {
            Box(Modifier.fillMaxWidth().aspectRatio(1.32f).background(palette.surfaceVariant)) {
                thumbnail?.let { Image(it.asImageBitmap(), "Ảnh ${sample.id}", Modifier.fillMaxSize(), contentScale = ContentScale.Crop) }
                Box(
                    Modifier.align(Alignment.TopEnd).padding(9.dp).size(24.dp).clip(CircleShape)
                        .background(if (isChosen) primary else Color(0xc9ffffff)), contentAlignment = Alignment.Center,
                ) {
                    if (isChosen) Glyph("check", Color.White, Modifier.size(16.dp))
                }
            }
            Column(Modifier.padding(horizontal = 10.dp, vertical = 8.dp), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                Text(if (sample.local) "Ảnh đã nhập" else sample.id, style = labType.titleSmall, maxLines = 1, overflow = TextOverflow.Ellipsis)
                Text("${sample.width} × ${sample.height}", color = muted, style = labType.bodySmall)
                Text(
                    listOfNotNull("Có ảnh sạch".takeIf { sample.clean != null }, "Có nhãn".takeIf { sample.annotation != null })
                        .joinToString(" · ").ifBlank { "Chỉ có ảnh đầu vào" },
                    color = muted, style = labType.labelSmall,
                )
            }
        }
    }
}

@Composable
private fun SelectAllEvaluationImages(vm: MirageViewModel) {
    val samples = vm.evaluationSamples
    if (samples.isNotEmpty()) {
        OutlinedButton(
            enabled = !vm.busy && (vm.selected.size != samples.size || samples.any { it.id !in vm.selected }),
            onClick = vm::selectAllEvaluationImages,
        ) { Text("Chọn tất cả ${samples.size} ảnh") }
    }
}

@Composable
private fun InputPanel(vm: MirageViewModel, page: Page) {
    val first = vm.samples.firstOrNull { it.id in vm.selected }
    Panel {
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Text("Ảnh đầu vào", Modifier.weight(1f), style = labType.titleLarge)
            TextButton(enabled = !vm.busy, onClick = { vm.openDataset(page) }) {
                Text(if (first == null) "Chọn ảnh" else "Đổi ảnh")
            }
        }
        if (page == Page.Evaluate) SelectAllEvaluationImages(vm)
        if (first == null) {
            Text(if (page == Page.Evaluate) "Đánh giá tập ảnh mẫu hoặc chọn ảnh riêng." else "Chọn ảnh mẫu hoặc nhập ảnh từ máy.", color = muted)
        } else {
            val thumbnail = sampleImage(vm, first)
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                thumbnail?.let {
                    Image(it.asImageBitmap(), null, Modifier.size(74.dp, 59.dp).clip(RoundedCornerShape(10.dp)), contentScale = ContentScale.Crop)
                }
                Column(Modifier.weight(1f)) {
                    Text(if (first.local) "Ảnh đã nhập" else first.id, style = labType.titleMedium, maxLines = 2, overflow = TextOverflow.Ellipsis)
                    Text("${vm.selected.size} ảnh đã chọn · ${first.width} × ${first.height}", color = muted, style = labType.bodySmall)
                }
            }
        }
    }
}

@Composable
private fun ComparePanel(previews: List<Preview>) {
    var current by remember(previews) { mutableIntStateOf(if (previews.size > 1) 1 else 0) }
    val preview = previews[current]
    val bitmap = preview.bitmap
    val instances = preview.instances
    val maskOverlay by produceState<ImageBitmap?>(null, preview) {
        value = withContext(Dispatchers.Default) {
            if (instances.none { it.mask != null }) return@withContext null
            val pixels = IntArray(bitmap.width * bitmap.height)
            instances.forEachIndexed { index, entry ->
                val mask = entry.mask ?: return@forEachIndexed
                val color = android.graphics.Color.HSVToColor(100, floatArrayOf((index * 61f) % 360f, 0.68f, 1f))
                var at = mask.nextSetBit(0)
                while (at >= 0) {
                    pixels[at] = color
                    at = mask.nextSetBit(at + 1)
                }
            }
            Bitmap.createBitmap(pixels, bitmap.width, bitmap.height, Bitmap.Config.ARGB_8888).asImageBitmap()
        }
    }
    Panel {
        if (previews.size > 1) {
            ChoiceRow(previews.indices.toList(), current, { current = it }, { previews[it].label.substringBefore(" · ") }, true)
        }
        val ratio = bitmap.width.toFloat() / bitmap.height
        Box(Modifier.widthIn(max = 350.dp * ratio).fillMaxWidth().aspectRatio(ratio).clip(RoundedCornerShape(12.dp))) {
            Image(bitmap.asImageBitmap(), preview.label, Modifier.fillMaxSize(), contentScale = ContentScale.FillBounds)
            maskOverlay?.let { Image(it, "Instance masks", Modifier.fillMaxSize(), contentScale = ContentScale.FillBounds) }
            Canvas(Modifier.fillMaxSize()) {
                for ((index, item) in instances.withIndex()) {
                    val box = item.box
                    val sx = size.width / bitmap.width
                    val sy = size.height / bitmap.height
                    drawRect(Color.hsv((index * 61f) % 360f, 0.68f, 1f), Offset(box.left * sx, box.top * sy),
                        Size((box.right - box.left) * sx, (box.bottom - box.top) * sy), style = Stroke(2.dp.toPx()))
                }
            }
        }
        if (preview.classifications.isNotEmpty()) {
            Text("5 nhãn ImageNet · Ảnh phục hồi", style = labType.titleSmall)
            preview.classifications.forEach { item ->
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text(item.label, Modifier.weight(1f), style = labType.bodyMedium)
                    Text("${fmt(item.probability * 100.0)}%", color = muted, style = labType.bodySmall)
                }
            }
        }
        if (instances.isNotEmpty()) Text("${instances.size} đối tượng", style = labType.titleSmall)
        instances.forEachIndexed { index, instance ->
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Box(Modifier.size(9.dp).clip(CircleShape).background(Color.hsv((index * 61f) % 360f, 0.68f, 0.7f)))
                Text(categoryName(instance.category), Modifier.weight(1f), style = labType.bodyMedium)
                Text("${fmt(instance.score * 100.0)}%", color = muted, style = labType.bodySmall)
            }
        }
    }
}

@Composable
private fun ResultCard(record: Record, enabled: Boolean, export: (Record, String) -> Unit, remove: (() -> Unit)? = null) {
    var expanded by remember { mutableStateOf(false) }
    var confirm by remember { mutableStateOf(false) }
    if (confirm && remove != null) AlertDialog(onDismissRequest = { confirm = false }, title = { Text("Xóa kết quả này?") },
        confirmButton = { TextButton(onClick = { confirm = false; remove() }) { Text("Xóa") } },
        dismissButton = { TextButton(onClick = { confirm = false }) { Text("Giữ lại") } })
    Panel {
        Text(record.title, style = labType.titleMedium)
        val details = record.data.getJSONObject("details")
        if (record.kind == "Evaluation" && yoloModels.any { it.title == record.title }) {
            YoloEvaluationComparison(details)
        } else {
            Text(record.summary, color = muted, style = labType.bodyMedium)
        }
        HorizontalDivider(color = line)
        Row(Modifier.horizontalScroll(rememberScrollState())) {
            TextButton(onClick = { expanded = !expanded }) { Text(if (expanded) "Thu gọn" else "Chi tiết") }
            TextButton(enabled = enabled, onClick = { export(record, "json") }) { Text("JSON") }
            TextButton(enabled = enabled, onClick = { export(record, "csv") }) { Text("CSV") }
            if (record.data.has("png")) TextButton(enabled = enabled, onClick = { export(record, "png") }) { Text("PNG") }
            if (remove != null) TextButton(enabled = enabled, onClick = { confirm = true }) { Text("Xóa", color = palette.error) }
        }
        if (expanded) Text(details.toString(2).take(5000), style = labType.bodySmall)
    }
}

private data class MapComparison(val label: String, val before: Double?, val after: Double?) {
    val delta: Double? get() = if (before != null && after != null) (after - before) * 100 else null
}

@Composable
private fun YoloEvaluationComparison(details: org.json.JSONObject) {
    val group = details.optString("group")
    val dataset = Degradation.entries.firstOrNull { it.name == group }?.dataset ?: group
    val valid = details.optInt("validAnnotationImages")
    val total = details.optInt("imagesTotal")
    val before = details.optJSONObject("before")
    val after = details.optJSONObject("after")
    val rows = listOf("mAP@50" to "ap50", "mAP@50:95" to "ap50_95").map { (label, key) ->
        MapComparison(label, before?.optDouble(key)?.takeIf { it.isFinite() },
            after?.optDouble(key)?.takeIf { it.isFinite() })
    }
    Text("$dataset · $valid/$total ảnh có nhãn hợp lệ", color = muted, style = labType.bodyMedium)
    val restoration = details.optJSONObject("restorationBackend")?.optString("actual").orEmpty()
    val downstream = details.optJSONObject("downstreamBackend")?.optString("actual").orEmpty()
    if (restoration.isNotBlank() && downstream.isNotBlank()) {
        Text("MIRAGE · $restoration\nYOLO · $downstream", color = muted, style = labType.bodySmall)
    }

    HorizontalDivider(color = line)
    MapTableRow("Chỉ số", "Ảnh gốc", "Đã phục hồi", "Δ (đpt)", header = true)
    for (row in rows) {
        HorizontalDivider(color = line)
        MapTableRow(row.label, mapPercent(row.before), mapPercent(row.after), mapDelta(row.delta))
    }
    HorizontalDivider(color = line)

    if (rows.any { it.before == null || it.after == null }) {
        Text("N/A · Tập ảnh hợp lệ thiếu nhãn đối tượng để tính mAP.", color = muted, style = labType.bodySmall)
    } else {
        Text("Δ là mức thay đổi sau phục hồi, tính bằng điểm phần trăm.", color = muted, style = labType.bodySmall)
        MapBarChart(rows)
    }
}

private fun mapPercent(value: Double?) = value?.let { "${fmt(it * 100)}%" } ?: "N/A"
private fun mapDelta(value: Double?) = when {
    value == null -> "N/A"
    kotlin.math.abs(value) < 0.005 -> fmt(0.0)
    value > 0 -> "+${fmt(value)}"
    else -> fmt(value)
}

@Composable
private fun MapTableRow(label: String, before: String, after: String, delta: String, header: Boolean = false) {
    val style = if (header) labType.labelMedium else labType.bodySmall
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(4.dp), verticalAlignment = Alignment.CenterVertically) {
        Text(label, Modifier.weight(1.35f), style = style)
        Text(before, Modifier.weight(1f), style = style)
        Text(after, Modifier.weight(1.18f), style = style)
        Text(delta, Modifier.weight(0.86f), style = style)
    }
}

@Composable
private fun MapBarChart(rows: List<MapComparison>) {
    val originalColor = Color(0xff636c76)
    val restoredColor = Color(0xff00796b)
    val series = listOf("Ảnh gốc" to originalColor, "Đã phục hồi" to restoredColor)
    Text("Biểu đồ mAP (%)", style = labType.titleSmall)
    Row(horizontalArrangement = Arrangement.spacedBy(14.dp)) {
        series.forEach { (label, color) ->
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(5.dp)) {
                Box(Modifier.size(9.dp).background(color, CircleShape))
                Text(label, color = muted, style = labType.bodySmall)
            }
        }
    }
    for (row in rows) {
        Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Text(row.label, style = labType.labelMedium)
            listOf(row.before to series[0], row.after to series[1]).forEach { (value, entry) ->
                val (label, color) = entry
                Box(Modifier.fillMaxWidth().height(8.dp).background(selectedSurface, CircleShape)
                    .semantics { contentDescription = "${row.label}, $label, ${mapPercent(value)}" }) {
                    Box(Modifier.fillMaxWidth((value ?: 0.0).coerceIn(0.0, 1.0).toFloat())
                        .fillMaxHeight().background(color, CircleShape))
                }
            }
        }
    }
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
        listOf("0", "25", "50", "75", "100%").forEach { Text(it, color = muted, style = labType.labelSmall) }
    }
}

@Composable
private fun DeviceInfo() {
    val context = LocalContext.current
    val manager = context.getSystemService(ActivityManager::class.java)
    val ram = ActivityManager.MemoryInfo().also(manager::getMemoryInfo).totalMem / 1073741824.0
    val power = context.getSystemService(PowerManager::class.java)
    Panel {
        Text("${Build.MANUFACTURER} ${Build.MODEL}", style = labType.titleLarge)
        listOf(
            "Android" to "${Build.VERSION.RELEASE} · API ${Build.VERSION.SDK_INT}",
            "Kiến trúc" to Build.SUPPORTED_ABIS.joinToString(),
            "CPU" to "${Runtime.getRuntime().availableProcessors()} lõi",
            "RAM" to "${fmt(ram)} GiB",
            "Nhiệt độ" to "Thermal status ${power.currentThermalStatus}",
            "Runtime" to "ONNX Runtime 1.24.3 · LiteRT 2.17",
        ).forEach { (key, value) ->
            HorizontalDivider(color = line)
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                Text(key, color = muted)
                Text(value, style = labType.bodyMedium)
            }
        }
    }
}

@Composable
private fun Glyph(name: String, color: Color, modifier: Modifier = Modifier.size(23.dp)) {
    Canvas(modifier) {
        val unit = size.minDimension / 24
        fun point(x: Int, y: Int) = Offset(x * unit, y * unit)
        fun segment(x: Int, y: Int, xx: Int, yy: Int) =
            drawLine(color, point(x, y), point(xx, yy), 1.75f * unit, StrokeCap.Round)
        fun rect(x: Int, y: Int, w: Int, h: Int) = drawRoundRect(
            color, point(x, y), Size(w * unit, h * unit), CornerRadius(2 * unit), style = Stroke(1.65f * unit),
        )
        fun dot(x: Int, y: Int, r: Float = 1.4f) = drawCircle(color, r * unit, point(x, y))
        when (name) {
            "Home" -> {
                segment(3, 11, 12, 4); segment(12, 4, 21, 11); segment(5, 10, 5, 20)
                segment(19, 10, 19, 20); segment(5, 20, 19, 20); rect(10, 13, 4, 7)
            }
            "Dataset" -> {
                rect(3, 4, 18, 16); dot(8, 9); segment(4, 17, 10, 12); segment(10, 12, 15, 17)
                segment(15, 15, 17, 13); segment(17, 13, 20, 16)
            }
            "History" -> {
                drawCircle(color, 8.0f * unit, point(12, 12), style = Stroke(1.7f * unit))
                segment(12, 7, 12, 12); segment(12, 12, 16, 14)
            }
            "Settings" -> {
                for (y in listOf(6, 12, 18)) segment(4, y, 20, y)
                dot(9, 6, 2.1f); dot(15, 12, 2.1f); dot(10, 18, 2.1f)
            }
            "Yolo" -> {
                segment(4, 9, 4, 4); segment(4, 4, 9, 4); segment(15, 4, 20, 4); segment(20, 4, 20, 9)
                segment(4, 15, 4, 20); segment(4, 20, 9, 20); segment(15, 20, 20, 20); segment(20, 20, 20, 15)
                rect(9, 9, 6, 6)
            }
            "Evaluate" -> {
                segment(4, 4, 4, 20); segment(4, 20, 21, 20)
                segment(8, 16, 8, 13); segment(12, 16, 12, 9); segment(16, 16, 16, 11); segment(20, 16, 20, 6)
            }
            "Benchmark" -> {
                drawArc(color, 180f, 180f, false, point(3, 5), Size(18 * unit, 18 * unit), style = Stroke(1.75f * unit))
                segment(12, 14, 17, 9); dot(12, 14, 1.45f); segment(5, 18, 19, 18)
            }
            "Device" -> {
                rect(7, 3, 10, 18); segment(10, 18, 14, 18)
            }
            "arrow", "back" -> {
                val left = name == "back"
                segment(4, 12, 20, 12)
                if (left) { segment(4, 12, 10, 6); segment(4, 12, 10, 18) }
                else { segment(20, 12, 14, 6); segment(20, 12, 14, 18) }
            }
            "play" -> {
                drawCircle(color, 9 * unit, point(12, 12), style = Stroke(1.7f * unit))
                segment(10, 8, 16, 12); segment(16, 12, 10, 16); segment(10, 16, 10, 8)
            }
            "check" -> {
                segment(5, 12, 10, 17); segment(10, 17, 19, 7)
            }
            else -> {
                segment(12, 3, 12, 21); segment(3, 12, 21, 12)
                segment(6, 6, 18, 18); segment(6, 18, 18, 6)
            }
        }
    }
}
