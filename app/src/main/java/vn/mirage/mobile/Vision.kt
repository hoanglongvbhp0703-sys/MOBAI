package vn.mirage.mobile

import android.graphics.Bitmap
import android.util.Size
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import java.util.BitSet
import kotlin.math.floor
import kotlin.math.round
import kotlin.math.roundToInt

private const val SIDE = 640
private const val MASK_SIDE = 160
private const val CLASSIFICATION_SIDE = 224
const val DISPLAY_THRESHOLD = 0.25f
private const val EVALUATION_THRESHOLD = 0.001f
private const val NMS_THRESHOLD = 0.7
private const val MAX_DETECTIONS = 300

data class Prepared(val tensor: Tensor, val width: Int, val height: Int, val left: Int = 0, val top: Int = 0,
                    val scaleX: Float = 1f, val scaleY: Float = 1f)

private fun pixels(bitmap: Bitmap) = IntArray(bitmap.width * bitmap.height).apply {
    bitmap.getPixels(this, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)
}

private fun rgbTensor(pixels: IntArray, width: Int, height: Int, layout: String): Tensor {
    require(layout == "NCHW" || layout == "NHWC") { "Layout không được hỗ trợ: $layout." }
    val channelsFirst = layout == "NCHW"
    val values = FloatArray(3 * pixels.size)
    pixels.forEachIndexed { index, pixel ->
        for (channel in 0..2) {
            val target = if (channelsFirst) channel * pixels.size + index else index * 3 + channel
            values[target] = ((pixel ushr (16 - channel * 8)) and 255) / 255f
        }
    }
    val shape = if (channelsFirst) intArrayOf(1, 3, height, width) else intArrayOf(1, height, width, 3)
    return Tensor(shape, values)
}

internal fun miragePaddedSize(bitmap: Bitmap): Size =
    Size((bitmap.width + 7) / 8 * 8, (bitmap.height + 7) / 8 * 8)

fun prepareImage(bitmap: Bitmap, model: Model, layout: String): Prepared {
    val width = bitmap.width
    val height = bitmap.height
    if (model == Model.Mirage) {
        val paddedSize = miragePaddedSize(bitmap)
        val paddedWidth = paddedSize.width
        val paddedHeight = paddedSize.height
        val source = pixels(bitmap)
        fun reflect(index: Int, size: Int): Int {
            if (size == 1) return 0
            val end = 2 * (size - 1)
            val remainder = index % end
            return minOf(remainder, end - remainder)
        }
        val padded = IntArray(paddedWidth * paddedHeight) {
            val x = reflect(it % paddedWidth, width)
            val y = reflect(it / paddedWidth, height)
            source[y * width + x]
        }
        return Prepared(rgbTensor(padded, paddedWidth, paddedHeight, layout), width, height)
    }

    if (model == Model.Classification) {
        val side = CLASSIFICATION_SIDE
        val shortEdge = minOf(width, height)
        val resizedWidth = (width.toLong() * side / shortEdge).toInt()
        val resizedHeight = (height.toLong() * side / shortEdge).toInt()
        val left = round((resizedWidth - side) / 2.0).toInt()
        val top = round((resizedHeight - side) / 2.0).toInt()
        val crop = Bitmap.createBitmap(side, side, Bitmap.Config.ARGB_8888)
        val values = try {
            Canvas(crop).drawBitmap(bitmap, null, Rect(-left, -top, resizedWidth - left, resizedHeight - top),
                Paint(Paint.FILTER_BITMAP_FLAG))
            pixels(crop)
        } finally {
            crop.recycle()
        }
        return Prepared(rgbTensor(values, side, side, layout), width, height)
    }

    val scale = minOf(SIDE.toFloat() / width, SIDE.toFloat() / height)
    val targetWidth = (width * scale).roundToInt().coerceIn(1, SIDE)
    val targetHeight = (height * scale).roundToInt().coerceIn(1, SIDE)
    val left = (SIDE - targetWidth) / 2
    val top = (SIDE - targetHeight) / 2
    val squared = Bitmap.createBitmap(SIDE, SIDE, Bitmap.Config.ARGB_8888)
    val values = try {
        val canvas = Canvas(squared)
        canvas.drawColor(Color.rgb(114, 114, 114))
        canvas.drawBitmap(bitmap, null, Rect(left, top, left + targetWidth, top + targetHeight), Paint(Paint.FILTER_BITMAP_FLAG))
        pixels(squared)
    } finally {
        squared.recycle()
    }
    return Prepared(rgbTensor(values, SIDE, SIDE, layout), width, height, left, top,
        targetWidth.toFloat() / width, targetHeight.toFloat() / height)
}

fun restoredBitmap(outputs: List<Tensor>, image: Prepared, layout: String): Bitmap {
    val tensor = outputs.single()
    require(layout == "NCHW" || layout == "NHWC")
    val nchw = layout == "NCHW"
    require(tensor.shape.size == 4 && tensor.shape[0] == 1 && tensor.shape[if (nchw) 1 else 3] == 3)
    val height = tensor.shape[if (nchw) 2 else 1]
    val width = tensor.shape[if (nchw) 3 else 2]
    require(width >= image.width && height >= image.height)
    val colors = IntArray(image.width * image.height) { index ->
        val offset = (index / image.width) * width + index % image.width
        fun channel(c: Int): Int {
            val value = tensor.data[if (nchw) c * width * height + offset else offset * 3 + c]
            require(value.isFinite()) { "MIRAGE trả giá trị không hữu hạn." }
            return (value.coerceIn(0f, 1f) * 255).roundToInt()
        }
        Color.rgb(channel(0), channel(1), channel(2))
    }
    return Bitmap.createBitmap(colors, image.width, image.height, Bitmap.Config.ARGB_8888)
}

fun yoloClassification(outputs: List<Tensor>, labels: List<String>): List<Classification> {
    val scores = outputs.single()
    require(scores.shape.contentEquals(intArrayOf(1, labels.size)) &&
        scores.data.all { it.isFinite() && it in 0f..1f } &&
        kotlin.math.abs(scores.data.sum() - 1f) < 0.01f) { "Đầu ra xác suất YOLO11n-cls không hợp lệ." }
    return scores.data.indices.sortedByDescending { scores.data[it] }.take(5).map { id ->
        Classification(id, labels[id], scores.data[id])
    }
}

private data class Candidate(val category: Int, val score: Float, val box: Box, val index: Int)

fun yoloInstances(outputs: List<Tensor>, image: Prepared, model: Model, layout: String): List<Instance> =
    yoloInstanceSequence(outputs, image, model, layout).toList()

internal fun yoloInstanceSequence(
    outputs: List<Tensor>, image: Prepared, model: Model, layout: String, maskCategories: Set<Int>? = null,
): Sequence<Instance> {
    val seg = model == Model.Segmentation
    val channels = if (seg) 116 else 84
    val prediction = outputs.single { it.shape.size == 3 }
    require(prediction.shape[0] == 1)
    val channelsFirst = prediction.shape[1] == channels
    require(channelsFirst || prediction.shape[2] == channels) { "Đầu ra YOLO cần $channels kênh." }
    val count = prediction.shape[if (channelsFirst) 2 else 1]
    fun value(channel: Int, index: Int) = prediction.data[if (channelsFirst) channel * count + index else index * channels + channel]
    val candidates = ArrayList<Candidate>()
    for (index in 0 until count) {
        var category = 0
        var score = value(4, index)
        for (classIndex in 1 until 80) {
            val other = value(4 + classIndex, index)
            if (other > score) {
                score = other
                category = classIndex
            }
        }
        if (!score.isFinite() || score < EVALUATION_THRESHOLD) continue
        val x = value(0, index)
        val y = value(1, index)
        val w = value(2, index)
        val h = value(3, index)
        // Ultralytics TFLite emits normalized box coordinates. ONNX uses 640-space pixels.
        val units = if (layout == "NHWC") SIDE.toFloat() else 1f
        val box = Box((x - w / 2) * units, (y - h / 2) * units, (x + w / 2) * units, (y + h / 2) * units)
        if (box.area > 0f) candidates += Candidate(cocoIds[category], score, box, index)
    }
    val selected = ArrayList<Candidate>()
    val byClass = mutableMapOf<Int, MutableList<Candidate>>()
    for (next in candidates.sortedByDescending { it.score }) {
        val previous = byClass.getOrPut(next.category) { mutableListOf() }
        if (previous.any { it.box.overlap(next.box) > NMS_THRESHOLD }) continue
        previous += next
        selected += next
        if (selected.size == MAX_DETECTIONS) break
    }
    val proto = if (seg) outputs.single { it.shape.size == 4 } else null
    if (proto != null) {
        require(proto.shape.contentEquals(intArrayOf(1, 32, MASK_SIDE, MASK_SIDE)) ||
            proto.shape.contentEquals(intArrayOf(1, MASK_SIDE, MASK_SIDE, 32))) { "Đầu ra prototype YOLO không phù hợp." }
    }
    return selected.asSequence().mapNotNull { candidate ->
        val raw = candidate.box
        fun x(value: Float) = ((value - image.left) / image.scaleX).coerceIn(0f, image.width.toFloat())
        fun y(value: Float) = ((value - image.top) / image.scaleY).coerceIn(0f, image.height.toFloat())
        val box = Box(x(raw.left), y(raw.top), x(raw.right), y(raw.bottom))
        if (box.area <= 0f) return@mapNotNull null
        val mask = proto?.takeIf { maskCategories == null || candidate.category in maskCategories }?.let {
            decodeMask(it, FloatArray(32) { c -> value(84 + c, candidate.index) }, raw, box, image)
        }
        Instance(candidate.category, candidate.score, box, mask)
    }
}

private fun decodeMask(proto: Tensor, coefficients: FloatArray, raw: Box, box: Box, image: Prepared): BitSet {
    val first = proto.shape[1] == 32
    val logits = FloatArray(MASK_SIDE * MASK_SIDE)
    val scale = SIDE.toFloat() / MASK_SIDE
    for (y in 0 until MASK_SIDE) for (x in 0 until MASK_SIDE) {
        if (x * scale < raw.left || x * scale >= raw.right || y * scale < raw.top || y * scale >= raw.bottom) continue
        val index = y * MASK_SIDE + x
        for (c in coefficients.indices) {
            logits[index] += coefficients[c] * proto.data[if (first) c * logits.size + index else index * 32 + c]
        }
    }
    val mask = BitSet()
    val startX = floor(box.left).toInt()
    val endX = kotlin.math.ceil(box.right).toInt()
    val startY = floor(box.top).toInt()
    val endY = kotlin.math.ceil(box.bottom).toInt()
    for (y in startY until endY) {
        val py = (((y + 0.5f) * image.scaleY + image.top) / scale - 0.5f).coerceIn(0f, MASK_SIDE - 1f)
        val y0 = py.toInt()
        val y1 = minOf(y0 + 1, MASK_SIDE - 1)
        val dy = py - y0
        for (x in startX until endX) {
            val px = (((x + 0.5f) * image.scaleX + image.left) / scale - 0.5f).coerceIn(0f, MASK_SIDE - 1f)
            val x0 = px.toInt()
            val x1 = minOf(x0 + 1, MASK_SIDE - 1)
            val dx = px - x0
            val upper = logits[y0 * MASK_SIDE + x0] * (1 - dx) + logits[y0 * MASK_SIDE + x1] * dx
            val lower = logits[y1 * MASK_SIDE + x0] * (1 - dx) + logits[y1 * MASK_SIDE + x1] * dx
            if (upper * (1 - dy) + lower * dy > 0f) mask.set(y * image.width + x)
        }
    }
    return mask
}
