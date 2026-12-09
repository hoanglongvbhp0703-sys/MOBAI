package vn.mirage.mobile

import android.content.Context
import android.graphics.Bitmap
import android.os.Build
import android.os.PowerManager
import android.util.Size
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.roundToInt
import kotlin.math.sqrt

private const val EVALUATION_RESTORATION_MAX_SIDE = 480

data class Settings(val mode: Mode = Mode.CPU, val threads: Int = 2, val fallback: Boolean = false)
data class Outcome(val summary: String, val previews: List<Preview> = emptyList(), val records: List<Record> = emptyList())

class Research(private val context: Context, val datasets: DatasetStore, val results: ResultStore, private val models: ModelStore) {
    private val runtime = RuntimeFactory(models, context.cacheDir)

    private suspend fun <T> useSession(
        model: Model, settings: Settings, mirageInput: Size? = null, verifiedYolo: Boolean = false,
        block: suspend (RuntimeSession) -> T,
    ): T {
        val session = runtime.open(model, settings.mode, settings.threads, settings.fallback, mirageInput, verifiedYolo)
        val tryCpu = settings.mode == Mode.Auto && settings.fallback && session.backend.actual != Actual.CPU
        return try {
            session.use { block(it) }
        } catch (error: Exception) {
            if (error is CancellationException || !tryCpu) throw error
            runtime.cpu(model, settings.mode, settings.threads, error.message ?: "Lỗi thực thi GPU").use { block(it) }
        }
    }

    private fun <T> infer(session: RuntimeSession, model: Model, bitmap: Bitmap, load: Double,
                          decode: (List<Tensor>, Prepared, String) -> T): Inference<T> {
        val start = clock()
        val input = prepareImage(bitmap, model, session.inputLayout)
        return session.prepare(input.tensor).use { invocation ->
            val preprocess = elapsed(start)
            val graph = clock()
            val output = invocation.run()
            val inference = elapsed(graph)
            val post = clock()
            val value = decode(output, input, session.outputLayout)
            Inference(value, session.backend, Timings(load, preprocess, inference, elapsed(post), load + elapsed(start)))
        }
    }

    private suspend fun restore(bitmap: Bitmap, settings: Settings, progress: (String) -> Unit): Inference<Bitmap> {
        progress("Đang nạp MIRAGE…")
        val load = clock()
        return useSession(Model.Mirage, settings, miragePaddedSize(bitmap)) { session ->
            val backend = session.backend
            val label = if (backend.actual == Actual.Unverified) backend.requested.title else backend.actual.title
            progress("Đang phục hồi ảnh trên $label…")
            infer(session, Model.Mirage, bitmap, elapsed(load), ::restoredBitmap)
        }
    }

    private suspend fun restoreForEvaluation(
        bitmap: Bitmap, settings: Settings, progress: (String) -> Unit,
    ): Inference<Bitmap> {
        val longest = maxOf(bitmap.width, bitmap.height)
        if (longest <= EVALUATION_RESTORATION_MAX_SIDE) return restore(bitmap, settings, progress)
        val scale = EVALUATION_RESTORATION_MAX_SIDE.toDouble() / longest
        val width = (bitmap.width * scale).roundToInt().coerceAtLeast(1)
        val height = (bitmap.height * scale).roundToInt().coerceAtLeast(1)
        val resized = Bitmap.createScaledBitmap(bitmap, width, height, true)
        try {
            return restore(resized, settings, progress)
        } finally {
            resized.recycle()
        }
    }

    private suspend fun predictPair(
        input: Bitmap, restored: Bitmap, task: Model, settings: Settings, truth: Map<Int, List<Truth>>,
    ): Pair<Inference<Map<Int, List<EvaluationMatch>>>, Inference<Map<Int, List<EvaluationMatch>>>> {
        val segmentation = task == Model.Segmentation
        fun match(output: List<Tensor>, image: Prepared, layout: String): Map<Int, List<EvaluationMatch>> {
            val predictions = yoloInstanceSequence(output, image, task, layout, maskCategories = truth.keys)
            return matchDetections(predictions, truth, segmentation)
        }
        val load = clock()
        return useSession(task, settings, verifiedYolo = true) { session ->
            val before = infer(session, task, input, elapsed(load), ::match)
            currentCoroutineContext().ensureActive()
            val after = infer(session, task, restored, 0.0) { output, image, layout ->
                // Keep the prediction coordinates in the original COCO annotation space.
                val originalSpace = image.copy(
                    width = input.width,
                    height = input.height,
                    scaleX = image.scaleX * restored.width / input.width,
                    scaleY = image.scaleY * restored.height / input.height,
                )
                match(output, originalSpace, layout)
            }
            before to after
        }
    }

    suspend fun processRestoration(
        samples: List<Sample>, settings: Settings, progress: (String) -> Unit,
    ): Outcome {
        require(samples.isNotEmpty()) { "Chọn ít nhất một ảnh." }
        val records = mutableListOf<Record>()
        var previews = emptyList<Preview>()
        for ((index, sample) in samples.withIndex()) {
            currentCoroutineContext().ensureActive()
            val prefix = "Ảnh ${index + 1}/${samples.size}"
            progress("$prefix · Đang đọc ảnh…")
            previews.forEach { it.bitmap.recycle() }
            val input = datasets.open(sample, sample.input)
            var restored: Bitmap? = null
            var clean: Bitmap? = null
            var completed = false
            try {
                val restoration = restore(input, settings) { progress("$prefix · $it") }
                val image = restoration.result
                restored = image
                currentCoroutineContext().ensureActive()
                progress("$prefix · Đang tính PSNR và SSIM…")
                clean = sample.clean?.let { datasets.open(sample, it) }
                val metrics = qualityJson(clean, input, image)
                val details = JSONObject().put("sampleId", sample.id).put("dataset", sample.group.dataset)
                    .put("split", sample.split).put("restorationBackend", restoration.backend.json())
                    .put("restorationTiming", restoration.timing.json()).put("quality", metrics)
                val summary = "${restoration.backend.actual.title} · ${fmt(restoration.timing.inference)} ms\n${qualitySummary(metrics)}"
                progress("$prefix · Đang lưu kết quả…")
                records += results.save(Model.Mirage.name, Model.Mirage.title, summary, details, image)
                previews = listOfNotNull(Preview("Đầu vào", input), Preview("Đã phục hồi", image),
                    clean?.let { Preview("Ảnh sạch", it) })
                completed = true
            } finally {
                if (!completed) {
                    input.recycle()
                    restored?.recycle()
                    clean?.recycle()
                }
            }
        }
        return Outcome(records.last().summary, previews, records)
    }

    suspend fun processYolo(
        samples: List<Sample>, task: Model, source: YoloInput, settings: Settings, progress: (String) -> Unit,
    ): Outcome {
        require(samples.isNotEmpty()) { "Chọn ít nhất một ảnh." }
        require(task == Model.Detection || task == Model.Segmentation)
        val records = mutableListOf<Record>()
        var previews = emptyList<Preview>()
        for ((index, sample) in samples.withIndex()) {
            currentCoroutineContext().ensureActive()
            val prefix = "Ảnh ${index + 1}/${samples.size}"
            progress("$prefix · Đang đọc ảnh gốc…")
            previews.forEach { it.bitmap.recycle() }
            val original = datasets.open(sample, sample.input)
            var restored: Bitmap? = null
            var completed = false
            try {
                val restoration = if (source == YoloInput.Restored) {
                    restore(original, settings) { progress("$prefix · $it") }
                } else null
                restored = restoration?.result
                val image = restored ?: original
                val inputLabel = if (restoration == null) "Ảnh gốc" else "Ảnh phục hồi"
                currentCoroutineContext().ensureActive()
                progress("$prefix · Đang chạy ${task.title} trên ${inputLabel.lowercase()}…")
                val load = clock()
                val prediction = useSession(task, settings) { session ->
                    infer(session, task, image, elapsed(load)) { output, prepared, layout ->
                        yoloInstances(output, prepared, task, layout).filter { it.score >= DISPLAY_THRESHOLD }
                    }
                }
                currentCoroutineContext().ensureActive()
                val instances = prediction.result
                val timing = "YOLO ${fmt(prediction.timing.inference)} ms"
                val details = JSONObject().put("sampleId", sample.id).put("dataset", sample.group.dataset)
                    .put("split", sample.split).put("downstreamBackend", prediction.backend.json())
                val detected = predictions(instances, image.width, image.height)
                val summary = if (restoration == null) {
                    details.put("pipeline", task.stem).put("yoloInput", "original")
                        .put("beforeTiming", prediction.timing.json()).put("before", detected)
                    "${instances.size} đối tượng trên ảnh gốc\n$timing"
                } else {
                    details.put("pipeline", "MIRAGE->${task.stem}").put("yoloInput", "restored")
                        .put("restorationBackend", restoration.backend.json()).put("restorationTiming", restoration.timing.json())
                        .put("afterTiming", prediction.timing.json()).put("after", detected)
                    "${instances.size} đối tượng trên ảnh đã phục hồi\nMIRAGE ${fmt(restoration.timing.inference)} ms · $timing"
                }
                progress("$prefix · Đang lưu kết quả…")
                records += results.save(task.name, task.title, summary, details, image)
                val predictionPreview = Preview(inputLabel, image, instances)
                previews = if (restoration == null) listOf(predictionPreview)
                    else listOf(Preview("Ảnh gốc", original), predictionPreview)
                completed = true
            } finally {
                if (!completed) {
                    original.recycle()
                    restored?.recycle()
                }
            }
        }
        return Outcome(records.last().summary, previews, records)
    }

    suspend fun evaluation(samples: List<Sample>, task: Model, settings: Settings, progress: (String) -> Unit): Outcome {
        require(samples.isNotEmpty()) { "Tập đã chọn chưa có ảnh." }
        require(task == Model.Detection || task == Model.Segmentation)
        val segmentation = task == Model.Segmentation
        val reports = mutableListOf<Record>()
        for ((group, members) in samples.groupBy { it.group }) {
            val paired = mutableListOf<EvaluatedImage>()
            val excluded = JSONArray()
            var downstreamBackend: Backend? = null
            var restorationBackend: Backend? = null
            for ((index, sample) in members.withIndex()) {
                currentCoroutineContext().ensureActive()
                val prefix = "${group.dataset} · ${index + 1}/${members.size}"
                progress("$prefix · Đang kiểm tra nhãn…")
                val truth = try {
                    datasets.truth(sample, segmentation)
                } catch (error: IllegalArgumentException) {
                    excluded.put(JSONObject().put("image", sample.id).put("reason", error.message))
                    continue
                }
                if (truth == null) {
                    excluded.put(JSONObject().put("image", sample.id).put("reason", "Thiếu nhãn cho tác vụ đã chọn"))
                    continue
                }
                val input = datasets.open(sample, sample.input)
                try {
                    val restored = restoreForEvaluation(input, settings) { progress("$prefix · $it") }
                    try {
                        val backend = restored.backend.copy(cpuNodes = null, gpuNodes = null)
                        require(restorationBackend == null || backend == restorationBackend) {
                            "Backend MIRAGE thay đổi trong tập. Hãy chọn một cấu hình cố định."
                        }
                        restorationBackend = backend
                        currentCoroutineContext().ensureActive()
                        progress("$prefix · Đang chạy ${task.title} trên cả hai ảnh…")
                        val truthByClass = truth.groupBy { it.category }
                            .mapValues { (_, labels) -> labels.sortedBy { it.ignore || it.crowd } }
                        val (before, after) = predictPair(input, restored.result, task, settings, truthByClass)
                        require(downstreamBackend == null || before.backend == downstreamBackend) {
                            "Backend YOLO thay đổi trong tập. Hãy chọn một cấu hình cố định."
                        }
                        downstreamBackend = before.backend
                        val labels = truthByClass.mapValues { (_, values) ->
                            values.map { EvaluationLabel(it.ignore, it.crowd) }
                        }
                        paired += EvaluatedImage(sample.id, labels, before.result, after.result)
                    } finally {
                        restored.result.recycle()
                    }
                } finally {
                    input.recycle()
                }
            }
            currentCoroutineContext().ensureActive()
            progress("${group.dataset} · Đang tính mAP…")
            val before = evaluate(paired, restored = false)
            val after = evaluate(paired, restored = true)
            val details = JSONObject().put("group", group.name).put("task", task.title).put("imagesTotal", members.size)
                .put("validAnnotationImages", paired.size)
                .put("images", JSONArray(paired.map { it.id })).put("excluded", excluded)
                .put("restorationBackend", restorationBackend?.json() ?: JSONObject.NULL)
                .put("downstreamBackend", downstreamBackend?.json() ?: JSONObject.NULL)
                .put("restorationMaxSide", EVALUATION_RESTORATION_MAX_SIDE)
                .put("evaluationConfig", "COCO-style AP101, IoU .50:.05:.95, maxDets=100/category/image, YOLO input=640, score≥0.001, class-aware NMS=0.7")
                .put("before", before?.json() ?: JSONObject.NULL).put("after", after?.json() ?: JSONObject.NULL)
            val summary = if (before == null || after == null) {
                "${group.dataset} · mAP N/A · ${paired.size} ảnh hợp lệ, ${excluded.length()} ảnh bị loại"
            } else {
                val delta50 = 100 * (after.overall.ap50 - before.overall.ap50)
                val delta5095 = 100 * (after.overall.ap5095 - before.overall.ap5095)
                details.put("deltaAp50Pp", delta50).put("deltaAp50_95Pp", delta5095)
                "${group.dataset} · ${paired.size} ảnh hợp lệ\n" +
                    "mAP@50 ${fmt(before.overall.ap50 * 100)}% → ${fmt(after.overall.ap50 * 100)}% (Δ ${fmt(delta50)} pp)\n" +
                    "mAP@50:95 ${fmt(before.overall.ap5095 * 100)}% → ${fmt(after.overall.ap5095 * 100)}% (Δ ${fmt(delta5095)} pp)"
            }
            reports += results.save("Evaluation", task.title, summary, details)
        }
        return Outcome("So sánh trên ${reports.size} nhóm ảnh", records = reports)
    }

    suspend fun benchmark(samples: List<Sample>, model: Model, settings: Settings, progress: (String) -> Unit): Outcome {
        require(samples.isNotEmpty()) { "Chọn ảnh benchmark." }
        val modes = if (settings.mode == Mode.All) listOf(Mode.CPU, Mode.GPU, Mode.Auto) else listOf(settings.mode)
        val records = mutableListOf<Record>()
        for (sample in samples) {
            val bitmap = datasets.open(sample, sample.input)
            try {
                for (mode in modes) {
                    currentCoroutineContext().ensureActive()
                    val configuration = settings.copy(mode = mode)
                    val entry = measure(sample, bitmap, model, configuration, progress)
                    records += entry
                    val data = entry.data.getJSONObject("details")
                    if (settings.mode != Mode.All && mode != Mode.CPU && settings.fallback &&
                        (mode == Mode.Auto || model != Model.Mirage) &&
                        data.optString("status") in listOf("Unsupported", "Failed")) {
                        currentCoroutineContext().ensureActive()
                        val reason = data.optString("failure", "Cấu hình GPU không hoàn tất")
                        records += measure(sample, bitmap, model, configuration, progress, reason)
                    }
                }
            } finally {
                bitmap.recycle()
            }
        }
        return Outcome(records.joinToString("\n\n") { it.summary }, records = records)
    }

    private suspend fun measure(sample: Sample, bitmap: Bitmap, model: Model, settings: Settings,
                                progress: (String) -> Unit, fallbackReason: String? = null): Record {
        var warmup = 0
        var backend: Backend? = null
        var status = "Complete"
        var failure: String? = null
        var cancelled: CancellationException? = null
        val timings = mutableListOf<Double>()
        val thermal = context.getSystemService(PowerManager::class.java)
        val metadata = JSONObject().put("precision", "FP32").put("threads", settings.threads)
            .put("device", "${Build.MANUFACTURER} ${Build.MODEL}").put("api", Build.VERSION.SDK_INT)
            .put("buildType", if (context.applicationInfo.flags and android.content.pm.ApplicationInfo.FLAG_DEBUGGABLE != 0) "debug" else "release")
            .put("sampleId", sample.id).put("scope", "graph + synchronization + output materialization")
            .put("thermalStart", thermal.currentThermalStatus)
        val start = clock()
        try {
            // Benchmark never retries a configuration after warm-up or measurement starts.
            val attempt = if (fallbackReason == null) {
                val mirageInput = if (model == Model.Mirage) miragePaddedSize(bitmap) else null
                runtime.open(model, settings.mode, settings.threads, false, mirageInput)
            } else {
                runtime.cpu(model, settings.mode, settings.threads, fallbackReason)
            }
            attempt.use { session ->
                backend = session.backend
                metadata.put("modelSha256", session.modelHash).put("loadMs", elapsed(start))
                val preprocess = clock()
                val input = prepareImage(bitmap, model, session.inputLayout)
                metadata.put("inputShape", JSONArray(input.tensor.shape.toList()))
                session.prepare(input.tensor).use { invocation ->
                    metadata.put("preprocessMs", elapsed(preprocess))
                    progress("${sample.id} · ${settings.mode.title} · Warm-up 0/5 · Đo 0/50")
                    repeat(5) {
                        currentCoroutineContext().ensureActive()
                        invocation.run()
                        backend = session.backend
                        warmup++
                        progress("${sample.id} · ${settings.mode.title} · Warm-up $warmup/5 · Đo 0/50")
                    }
                    var lastOutput = emptyList<Tensor>()
                    repeat(50) {
                        currentCoroutineContext().ensureActive()
                        val t0 = clock()
                        lastOutput = invocation.run()
                        timings += elapsed(t0)
                        progress("${sample.id} · ${settings.mode.title} · Warm-up 5/5 · Đo ${timings.size}/50")
                    }
                    val postprocess = clock()
                    if (model == Model.Mirage) restoredBitmap(lastOutput, input, session.outputLayout).recycle()
                    else yoloInstances(lastOutput, input, model, session.outputLayout)
                    metadata.put("postprocessExampleMs", elapsed(postprocess))
                }
            }
        } catch (error: CancellationException) {
            status = "Incomplete"
            cancelled = error
        } catch (error: Unavailable) {
            status = "Unsupported"
            failure = error.message
        } catch (error: Exception) {
            status = "Failed"
            failure = error.message
        } catch (error: LinkageError) {
            status = "Unsupported"
            failure = error.message
        } catch (error: OutOfMemoryError) {
            status = "Failed"
            failure = "Không đủ bộ nhớ."
        }
        val execution = backend?.takeUnless { status == "Unsupported" && it.actual == Actual.Unverified }
            ?: Backend(settings.mode, Actual.Unsupported, "—", failure)
        metadata.put("speedup", JSONObject.NULL)
            .put("speedupStatus", "N/A: chưa có cặp CPU/GPU hoặc CPU/Hybrid được xác minh.")
        metadata.put("backend", execution.json()).put("status", status).put("failure", failure ?: JSONObject.NULL)
            .put("thermalEnd", thermal.currentThermalStatus).put("warmup", warmup).put("measured", timings.size)
            .put("batchEndToEndMs", elapsed(start)).put("inferenceMs", JSONArray(timings))
        val executionLabel = if (fallbackReason == null) execution.actual.title else "CPU-only (fallback)"
        var summary = "${sample.id} · $executionLabel · $status · $warmup/5 + ${timings.size}/50"
        if (status == "Complete" && timings.size == 50) {
            val mean = timings.average()
            val std = sqrt(timings.sumOf { (it - mean) * (it - mean) } / timings.size)
            val ordered = timings.sorted()
            metadata.put("meanMs", mean).put("stdMs", std).put("minMs", ordered.first()).put("maxMs", ordered.last())
                .put("medianMs", (ordered[24] + ordered[25]) / 2).put("p95Ms", ordered[47])
            summary += "\nMean ${fmt(mean)} ms · min ${fmt(ordered.first())} · max ${fmt(ordered.last())} · SD ${fmt(std)}"
        }
        if (failure != null) summary += "\n$failure"
        val record = results.save("Benchmark", model.title, summary, metadata)
        cancelled?.let { throw it }
        return record
    }
}

private fun qualityJson(clean: Bitmap?, input: Bitmap, restored: Bitmap): Any =
    if (clean == null) JSONObject.NULL else JSONObject().put("before", quality(clean, input).json())
        .put("after", quality(clean, restored).json()).put("config", "RGB 8-bit; SSIM uniform 11×11 valid window")

private fun qualitySummary(data: Any): String {
    if (data !is JSONObject) return "PSNR / SSIM N/A · thiếu ảnh sạch"
    val before = data.getJSONObject("before")
    val after = data.getJSONObject("after")
    fun psnr(value: JSONObject) = (value.get("psnrDb") as? Number)?.let { fmt(it.toDouble()) } ?: "+∞"
    return "PSNR ${psnr(before)} → ${psnr(after)} dB · SSIM ${fmt(before.getDouble("ssim"), 4)} → ${fmt(after.getDouble("ssim"), 4)}"
}

fun fmt(number: Double, digits: Int = 2) = String.format(java.util.Locale.US, "%.${digits}f", number)

private fun predictions(instances: List<Instance>, width: Int, height: Int) = JSONArray(instances.map {
    val box = it.box
    val row = JSONObject().put("categoryId", it.category).put("score", it.score.toDouble())
        .put("bbox", JSONArray(listOf(box.left, box.top, box.right - box.left, box.bottom - box.top)))
    if (it.mask != null) {
        val runs = JSONArray()
        var start = it.mask.nextSetBit(0)
        while (start >= 0) {
            val end = it.mask.nextClearBit(start)
            runs.put(JSONArray(listOf(start, end - start)))
            start = it.mask.nextSetBit(end)
        }
        row.put("mask", JSONObject().put("encoding", "row-major-runs").put("width", width).put("height", height).put("runs", runs))
    }
    row
})
