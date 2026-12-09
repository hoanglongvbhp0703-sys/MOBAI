package vn.mirage.mobile

import android.app.Application
import android.graphics.Bitmap
import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.compose.runtime.*
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import androidx.lifecycle.viewmodel.compose.viewModel
import java.util.concurrent.Executors
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

enum class Page(val title: String, val text: String) {
    Home("MIRAGE Mobile", ""),
    Dataset("Bộ dữ liệu", "Chọn ảnh từ các nhóm suy thoái hoặc nhập ảnh trên thiết bị."),
    Restore("Phục hồi ảnh", "Phục hồi một ảnh hoặc nhiều ảnh tuần tự bằng MIRAGE Small."),
    Yolo("Chạy YOLO", "Chọn ảnh đưa vào YOLO và loại kết quả cần xem."),
    Evaluate("Đánh giá YOLO", "So sánh mAP của cùng mô hình YOLO trên ảnh gốc và ảnh đã phục hồi."),
    Benchmark("Benchmark", "5 warm-up và 50 lần đo trên cùng một tensor cho mỗi cấu hình."),
    Device("Thiết bị", "Thông tin môi trường thực thi."),
    History("Lịch sử", "Kết quả cục bộ và tệp xuất."),
    Settings("Cài đặt", "Model, backend và chính sách fallback.")
}

enum class YoloInput(val title: String) {
    Original("Ảnh không phục hồi"),
    Restored("Ảnh phục hồi"),
}

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent { MirageApp(viewModel()) }
    }
}

class MirageViewModel(application: Application) : AndroidViewModel(application) {
    private val preferences = Preferences(application)
    private val worker = Executors.newSingleThreadExecutor().asCoroutineDispatcher()
    private val datasets = DatasetStore(application)
    private val results = ResultStore(application)
    val models = ModelStore(application)
    private val research = Research(application, datasets, results, models)
    private var job: Job? = null

    var page by mutableStateOf(Page.Home)
        private set
    var datasetDestination by mutableStateOf(Page.Restore)
        private set
    var group by mutableStateOf(Degradation.Noise)
    var selected by mutableStateOf(emptySet<String>())
        private set
    var samples by mutableStateOf(emptyList<Sample>())
        private set
    var records by mutableStateOf(emptyList<Record>())
        private set
    var yoloInput by mutableStateOf(YoloInput.Original)
        private set
    var yoloTask by mutableStateOf(Model.Detection)
        private set
    var evaluationModel by mutableStateOf(Model.Detection)
    var model by mutableStateOf(Model.Mirage)
    var settings by mutableStateOf(Settings())
        private set
    var busy by mutableStateOf(false)
        private set
    var progress by mutableStateOf("")
        private set
    var message by mutableStateOf<String?>(null)
        private set
    var outcome by mutableStateOf<Outcome?>(null)
        private set

    init {
        launch("Đang đọc manifest") {
            settings = preferences.load()
            samples = datasets.list()
        }
    }

    private fun launch(text: String, block: suspend () -> Unit) {
        if (busy) return
        busy = true
        progress = text
        message = null
        job = viewModelScope.launch {
            try {
                withContext(worker) { block() }
            } catch (_: CancellationException) {
                message = "Đã hủy tại điểm an toàn."
            } catch (failure: Exception) {
                message = failure.message ?: failure.javaClass.simpleName
            } catch (_: OutOfMemoryError) {
                message = "Không đủ bộ nhớ cho ảnh hoặc model đã chọn."
            } catch (error: LinkageError) {
                message = error.message ?: "Runtime native không khởi tạo được."
            } finally {
                busy = false
                progress = ""
            }
        }
    }

    fun navigate(target: Page) {
        if (target != Page.Home && busy) return
        page = target
        if (!busy) outcome = null
        if (target == Page.History && !busy) launch("Đang đọc lịch sử") { records = results.list() }
    }

    fun openDataset(destination: Page = Page.Restore) {
        if (busy) return
        datasetDestination = destination
        navigate(Page.Dataset)
    }

    fun toggle(sample: Sample) {
        selected = if (sample.id in selected) selected - sample.id else selected + sample.id
    }

    val evaluationSamples get() = samples.filter { it.annotation != null }

    fun selectAllEvaluationImages() {
        if (busy) return
        selected = evaluationSamples.mapTo(mutableSetOf()) { it.id }
        outcome = null
    }

    fun clearSelection() { selected = emptySet() }

    fun update(settings: Settings) {
        this.settings = settings
        viewModelScope.launch { preferences.save(settings) }
    }

    fun import(uri: Uri) = launch("Đang nhập ảnh") {
        val image = datasets.import(uri, group)
        samples = datasets.list()
        selected = selected + image.id
        message = "Đã nhập ảnh ${image.width} × ${image.height}."
    }

    fun selectYoloInput(input: YoloInput) {
        if (busy || yoloInput == input) return
        yoloInput = input
        outcome = null
    }

    fun selectYoloTask(task: Model) {
        if (busy || yoloTask == task) return
        yoloTask = task
        outcome = null
    }

    fun start() = launch("Đang khởi tạo") {
        val chosen = samples.filter { it.id in selected }
        val currentPage = page
        val state = if (currentPage != Page.Benchmark && settings.mode == Mode.All) settings.copy(mode = Mode.CPU) else settings
        outcome = null
        try {
            outcome = when (currentPage) {
                Page.Restore -> research.processRestoration(chosen, state) { progress = it }
                Page.Yolo -> research.processYolo(chosen, yoloTask, yoloInput, state) { progress = it }
                Page.Evaluate -> research.evaluation(
                    if (chosen.isNotEmpty()) chosen else samples.filter { it.group == group },
                    evaluationModel, state, { progress = it })
                Page.Benchmark -> research.benchmark(chosen, model, state, { progress = it })
                else -> null
            }
        } finally {
            records = results.list()
        }
    }

    fun cancel() { job?.cancel() }

    fun remove(record: Record) = launch("Đang xóa kết quả") {
        results.remove(record)
        records = results.list()
    }

    fun export(uri: Uri, record: Record, type: String) = launch("Đang xuất tệp") {
        results.export(uri, record, type)
        message = "Đã xuất ${type.uppercase()}."
    }

    suspend fun thumbnail(sample: Sample, clean: Boolean = false, maxSide: Int = 440): Bitmap = withContext(Dispatchers.IO) {
        datasets.thumbnail(sample, if (clean) sample.clean ?: sample.input else sample.input, maxSide)
    }

    override fun onCleared() {
        super.onCleared()
        worker.close()
    }
}

