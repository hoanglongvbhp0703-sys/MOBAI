package vn.mirage.mobile

import android.content.Context
import android.graphics.Bitmap
import java.io.File
import java.security.MessageDigest
import org.json.JSONObject

enum class Degradation(val dataset: String) {
    Noise("BSD68"), Rain("Rain100L"), Haze("SOTS"), Blur("GoPro"), LowLight("LOL-v1")
}

enum class Model(val stem: String, val title: String) {
    Mirage("mirage-small-5deg", "MIRAGE Small 5-degradation"),
    Detection("yolo11n", "YOLO11n Detection"),
    Segmentation("yolo11n-seg", "YOLO11n Segmentation"),
    Classification("yolo11n-cls", "YOLO11n Classification")
}

enum class Mode(val title: String) {
    CPU("CPU-only"), GPU("GPU-only"), Auto("Hybrid / Auto"), All("Tất cả chế độ")
}

data class Sample(
    val id: String,
    val group: Degradation,
    val split: String,
    val input: String,
    val width: Int,
    val height: Int,
    val clean: String? = null,
    val annotation: String? = null,
    val cocoId: Int? = null,
    val local: Boolean = false,
    val checksums: Map<String, String> = emptyMap(),
)

data class ModelAsset(val file: File, val manifest: JSONObject)

enum class Actual(val title: String) {
    CPU("CPU-only"), GPU("GPU-only"), Hybrid("Hybrid CPU/GPU"),
    Unverified("Unverified"), Unsupported("Unsupported")
}

data class Backend(
    val requested: Mode,
    val actual: Actual,
    val runtime: String,
    val reason: String? = null,
    val cpuNodes: Int? = null,
    val gpuNodes: Int? = null,
) {
    fun json() = JSONObject().put("requested", requested.title).put("actual", actual.title)
        .put("runtime", runtime).put("reason", reason ?: JSONObject.NULL)
        .put("cpuNodes", cpuNodes).put("gpuNodes", gpuNodes)
}

class Unavailable(message: String) : Exception(message)

data class Box(val left: Float, val top: Float, val right: Float, val bottom: Float) {
    val area get() = (right - left).coerceAtLeast(0f) * (bottom - top).coerceAtLeast(0f)

    fun overlap(other: Box, crowd: Boolean = false): Double {
        val intersection = (minOf(right, other.right) - maxOf(left, other.left)).coerceAtLeast(0f) *
            (minOf(bottom, other.bottom) - maxOf(top, other.top)).coerceAtLeast(0f)
        val denominator = if (crowd) area else area + other.area - intersection
        return if (denominator > 0f) (intersection / denominator).toDouble() else 0.0
    }
}

data class Instance(val category: Int, val score: Float, val box: Box, val mask: java.util.BitSet? = null)

data class Timings(val load: Double, val preprocess: Double, val inference: Double, val postprocess: Double, val total: Double) {
    fun json() = JSONObject().put("loadMs", load).put("preprocessMs", preprocess).put("inferenceMs", inference)
        .put("postprocessMs", postprocess).put("endToEndMs", total)
}

data class Inference<T>(val result: T, val backend: Backend, val timing: Timings)
data class Classification(val id: Int, val label: String, val probability: Float)

data class Preview(
    val label: String,
    val bitmap: Bitmap,
    val instances: List<Instance> = emptyList(),
    val classifications: List<Classification> = emptyList(),
)

val cocoIds = listOf(1,2,3,4,5,6,7,8,9,10,11,13,14,15,16,17,18,19,20,21,22,23,24,25,27,28,31,32,33,34,35,36,37,38,39,40,41,42,43,44,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,67,70,72,73,74,75,76,77,78,79,80,81,82,84,85,86,87,88,89,90)
val cocoNames = ("person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,backpack,umbrella,handbag,tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,surfboard,tennis racket,bottle,wine glass,cup,fork,knife,spoon,bowl,banana,apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,couch,potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,keyboard,cell phone,microwave,oven,toaster,sink,refrigerator,book,clock,vase,scissors,teddy bear,hair drier,toothbrush").split(',')
fun categoryName(id: Int) = cocoNames.getOrNull(cocoIds.indexOf(id)) ?: id.toString()

fun sha256(stream: java.io.InputStream): String = stream.use {
    val digest = MessageDigest.getInstance("SHA-256")
    val block = ByteArray(128 * 1024)
    while (true) {
        val count = it.read(block)
        if (count < 0) break
        digest.update(block, 0, count)
    }
    digest.digest().joinToString("") { byte -> "%02x".format(byte.toInt() and 255) }
}

class ModelStore(private val context: Context) {
    private val checked = mutableMapOf<String, ModelAsset>()
    fun get(model: Model, mobileGpu: Boolean): ModelAsset {
        val ext = if (mobileGpu) "tflite" else "onnx"
        val filename = "${model.stem}.$ext"
        return checked.getOrPut(filename) {
            val manifest = try {
                context.assets.open("models/$filename.json").bufferedReader().use { JSONObject(it.readText()) }
            } catch (_: java.io.FileNotFoundException) {
                throw Unavailable("Thiếu model $filename và manifest SHA-256.")
            }
            require(manifest.getString("precision") == "FP32") { "Chỉ hỗ trợ tensor FP32." }
            val hash = manifest.getString("sha256")
            require(hash.matches(Regex("[0-9a-f]{64}"))) { "SHA-256 model không hợp lệ." }
            val file = File(context.filesDir, "models/$hash.$ext")
            if (!file.exists() || sha256(file.inputStream()) != hash) {
                file.parentFile?.mkdirs()
                val temp = File.createTempFile("model-", ".tmp", file.parentFile)
                try {
                    context.assets.open("models/$filename").use { input -> temp.outputStream().use { input.copyTo(it) } }
                    require(sha256(temp.inputStream()) == hash) { "SHA-256 không khớp cho $filename." }
                    check(temp.renameTo(file)) { "Không lưu được model $filename." }
                } finally {
                    temp.delete()
                }
            }
            ModelAsset(file, manifest)
        }
    }

    val classificationLabels: List<String> by lazy {
        val labels = get(Model.Classification, mobileGpu = false).manifest.getJSONArray("labels")
        require(labels.length() == 1000) { "YOLO11n-cls cần đúng 1.000 nhãn ImageNet." }
        List(labels.length(), labels::getString)
    }

    fun available() = context.assets.list("models").orEmpty().toSet()
}
