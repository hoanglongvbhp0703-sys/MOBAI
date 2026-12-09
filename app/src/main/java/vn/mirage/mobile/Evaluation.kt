package vn.mirage.mobile

import android.graphics.Bitmap
import java.util.BitSet
import kotlin.math.log10
import org.json.JSONArray
import org.json.JSONObject

data class Quality(val psnr: Double, val ssim: Double) {
    fun json() = JSONObject().put("psnrDb", if (psnr.isFinite()) psnr else "+Infinity").put("ssim", ssim)
}

fun quality(reference: Bitmap, prediction: Bitmap): Quality {
    require(reference.width == prediction.width && reference.height == prediction.height) { "Ảnh sạch và ảnh so sánh không cùng kích thước." }
    val width = reference.width
    val height = reference.height
    val left = IntArray(width * height)
    val right = IntArray(left.size)
    reference.getPixels(left, 0, width, 0, 0, width, height)
    prediction.getPixels(right, 0, width, 0, 0, width, height)
    val stride = width + 1
    val horizontal = minOf(11, width)
    val vertical = minOf(11, height)
    val n = (horizontal * vertical).toDouble()
    val c1 = 6.5025
    val c2 = 58.5225
    val sums = Array(5) { LongArray(stride * (height + 1)) }
    var squaredError = 0L
    var ssim = 0.0
    for (shift in listOf(16, 8, 0)) {
        val row = LongArray(5)
        for (y in 0 until height) {
            row.fill(0)
            for (x in 0 until width) {
                val a = (left[y * width + x] ushr shift and 255).toLong()
                val b = (right[y * width + x] ushr shift and 255).toLong()
                squaredError += (a - b) * (a - b)
                row[0] += a; row[1] += b; row[2] += a * a; row[3] += b * b; row[4] += a * b
                val offset = (y + 1) * stride + x + 1
                for (k in row.indices) sums[k][offset] = sums[k][offset - stride] + row[k]
            }
        }
        for (y in 0..height - vertical) for (x in 0..width - horizontal) {
            val start = y * stride + x
            val end = start + vertical * stride
            fun average(k: Int): Double {
                val values = sums[k]
                return (values[end + horizontal] - values[end] - values[start + horizontal] + values[start]) / n
            }
            val a = average(0)
            val b = average(1)
            val variance = average(2) - a * a + average(3) - b * b
            val covariance = average(4) - a * b
            ssim += ((2 * a * b + c1) * (2 * covariance + c2)) / ((a * a + b * b + c1) * (variance + c2))
        }
    }
    val mse = squaredError / (3.0 * left.size)
    val psnr = if (mse == 0.0) Double.POSITIVE_INFINITY else 10 * log10(255.0 * 255.0 / mse)
    return Quality(psnr, ssim / (3.0 * (width - horizontal + 1) * (height - vertical + 1)))
}

data class Truth(val category: Int, val box: Box, val mask: BitSet?, val ignore: Boolean, val crowd: Boolean)

data class EvaluationLabel(val ignore: Boolean, val crowd: Boolean)
class EvaluationMatch(val score: Float, val similarities: DoubleArray)
data class EvaluatedImage(
    val id: String,
    val labels: Map<Int, List<EvaluationLabel>>,
    val before: Map<Int, List<EvaluationMatch>>,
    val after: Map<Int, List<EvaluationMatch>>,
)

internal fun matchDetections(
    predictions: Sequence<Instance>, truth: Map<Int, List<Truth>>, segmentation: Boolean,
): Map<Int, List<EvaluationMatch>> {
    val matches = mutableMapOf<Int, MutableList<EvaluationMatch>>()
    // NMS yields predictions in descending score order, as required by the evaluator.
    for (instance in predictions) {
        val ranked = matches.getOrPut(instance.category) { mutableListOf() }
        if (ranked.size == 100) continue
        val labels = truth[instance.category].orEmpty()
        ranked += EvaluationMatch(instance.score, DoubleArray(labels.size) { iou(instance, labels[it], segmentation) })
    }
    return matches
}
data class AveragePrecision(val ap50: Double, val ap5095: Double) {
    fun json() = JSONObject().put("ap50", ap50).put("ap50_95", ap5095)
}
data class MapReport(val overall: AveragePrecision, val classes: Map<Int, AveragePrecision>) {
    fun json() = overall.json().put("classes", JSONObject().also { output ->
        classes.forEach { (id, ap) -> output.put(id.toString(), ap.json()) }
    })
}

fun evaluate(images: List<EvaluatedImage>, restored: Boolean): MapReport? {
    val classes = images.flatMap { image ->
        image.labels.filterValues { labels -> labels.any { !it.ignore && !it.crowd } }.keys
    }.distinct().sorted()
    if (classes.isEmpty()) return null

    val scores = classes.associateWith { category ->
        val truth = images.map { it.labels[category].orEmpty() }
        val positives = truth.sumOf { image -> image.count { !it.ignore && !it.crowd } }
        val ranked = images.flatMapIndexed { imageIndex, image ->
            val predictions = if (restored) image.after else image.before
            predictions[category].orEmpty().map { PredictionMatch(imageIndex, it.score, it.similarities) }
        }.sortedByDescending { it.score }
        val ap = (50..95 step 5).map { percent ->
            val used = truth.map { BooleanArray(it.size) }
            val recall = ArrayList<Double>()
            val precision = ArrayList<Double>()
            var correct = 0
            var incorrect = 0
            for ((image, _, similarities) in ranked) {
                var best = -1
                var threshold = percent / 100.0
                val ground = truth[image]
                for (index in ground.indices) {
                    val gt = ground[index]
                    if (used[image][index] && !gt.crowd) continue
                    if (best >= 0 && !ground[best].ignore && !ground[best].crowd && (gt.ignore || gt.crowd)) break
                    if (similarities[index] < threshold) continue
                    best = index
                    threshold = similarities[index]
                }
                if (best >= 0) {
                    used[image][best] = true
                    if (ground[best].ignore || ground[best].crowd) continue
                    correct++
                } else {
                    incorrect++
                }
                recall += correct.toDouble() / positives
                precision += correct.toDouble() / (correct + incorrect)
            }
            for (index in precision.lastIndex - 1 downTo 0) {
                precision[index] = maxOf(precision[index], precision[index + 1])
            }
            var pointer = 0
            (0..100).sumOf { index ->
                val target = index / 100.0
                while (pointer < recall.size && recall[pointer] < target) pointer++
                precision.getOrElse(pointer) { 0.0 }
            } / 101
        }
        AveragePrecision(ap.first(), ap.average())
    }
    return MapReport(AveragePrecision(scores.values.map { it.ap50 }.average(), scores.values.map { it.ap5095 }.average()), scores)
}

private data class PredictionMatch(val image: Int, val score: Float, val similarities: DoubleArray)

private fun iou(instance: Instance, truth: Truth, segmentation: Boolean): Double {
    if (!segmentation) return instance.box.overlap(truth.box, truth.crowd)
    val a = instance.mask ?: return 0.0
    val b = truth.mask ?: return if (truth.ignore || truth.crowd) instance.box.overlap(truth.box, true) else 0.0
    val intersection = (a.clone() as BitSet).apply { and(b) }.cardinality()
    val aSize = a.cardinality()
    val denominator = if (truth.crowd) aSize else aSize + b.cardinality() - intersection
    return if (denominator > 0) intersection.toDouble() / denominator else 0.0
}

fun cocoTruth(document: JSONObject, sample: Sample, segmentation: Boolean): List<Truth> {
    val id = requireNotNull(sample.cocoId)
    val images = document.getJSONArray("images")
    val declaration = (0 until images.length()).map(images::getJSONObject).singleOrNull { it.getInt("id") == id }
    require(declaration != null && declaration.getInt("width") == sample.width && declaration.getInt("height") == sample.height) {
        "COCO image id/kích thước không khớp với ${sample.id}."
    }
    val annotations = document.getJSONArray("annotations")
    return (0 until annotations.length()).map(annotations::getJSONObject).filter { it.getInt("image_id") == id }.map { item ->
        val category = item.getInt("category_id")
        require(category in cocoIds) { "COCO category_id không hợp lệ: $category." }
        val xywh = item.getJSONArray("bbox")
        val x = xywh.getDouble(0).toFloat()
        val y = xywh.getDouble(1).toFloat()
        val w = xywh.getDouble(2).toFloat()
        val h = xywh.getDouble(3).toFloat()
        val box = Box(x, y, x + w, y + h)
        require(x >= 0 && y >= 0 && w > 0 && h > 0 && box.right <= sample.width + 0.001 && box.bottom <= sample.height + 0.001) {
            "COCO bounding box nằm ngoài ảnh hoặc có diện tích bằng 0."
        }
        val crowd = item.optInt("iscrowd") == 1
        val ignore = item.optInt("ignore") == 1
        val source = item.opt("segmentation")
        val mask = if (segmentation) {
            when (source) {
                is JSONObject -> decodeRle(source, sample.width, sample.height)
                is JSONArray -> decodePolygons(source, sample.width, sample.height)
                else -> null
            }
        } else null
        require(!segmentation || mask != null && !mask.isEmpty) { "Thiếu mask hợp lệ cho annotation ${item.optInt("id")}." }
        Truth(category, box, mask, ignore, crowd)
    }
}

private fun decodeRle(source: JSONObject, width: Int, height: Int): BitSet {
    val size = source.getJSONArray("size")
    require(size.getInt(0) == height && size.getInt(1) == width)
    val runs = when (val counts = source.get("counts")) {
        is JSONArray -> List(counts.length(), counts::getInt)
        is String -> {
            val decoded = ArrayList<Int>()
            var index = 0
            while (index < counts.length) {
                var shift = 0
                var run: Long = 0
                var value: Int
                do {
                    require(index < counts.length && shift <= 35)
                    value = counts[index++].code - 48
                    require(value in 0..63)
                    run = run or ((value and 31).toLong() shl shift)
                    shift += 5
                } while (value and 32 != 0)
                if (value and 16 != 0) run = run or (-1L shl shift)
                if (decoded.size > 2) run += decoded[decoded.size - 2]
                require(run in 0..Int.MAX_VALUE.toLong())
                decoded += run.toInt()
            }
            decoded
        }
        else -> error("COCO RLE counts không hợp lệ.")
    }
    val result = BitSet()
    val limit = Math.multiplyExact(width, height)
    var offset = 0
    runs.forEachIndexed { index, run ->
        require(run >= 0 && run <= limit - offset)
        if (index % 2 == 1) for (pixel in offset until offset + run) {
            result.set((pixel % height) * width + pixel / height)
        }
        offset += run
    }
    require(offset == limit)
    return result
}

private fun decodePolygons(polygons: JSONArray, width: Int, height: Int): BitSet {
    val result = BitSet()
    repeat(polygons.length()) { index ->
        val polygon = polygons.getJSONArray(index)
        require(polygon.length() >= 6 && polygon.length() % 2 == 0)
        val points = List(polygon.length() / 2) { polygon.getDouble(it * 2) to polygon.getDouble(it * 2 + 1) }
        val low = kotlin.math.floor(points.minOf { it.second }).toInt().coerceIn(0, height)
        val high = kotlin.math.ceil(points.maxOf { it.second }).toInt().coerceIn(0, height)
        for (line in low until high) {
            val y = line + 0.5
            val crossings = points.indices.mapNotNull { vertex ->
                val (ax, ay) = points[vertex]
                val (bx, by) = points[(vertex + 1) % points.size]
                if ((ay > y) == (by > y)) null else ax + (bx - ax) * (y - ay) / (by - ay)
            }.sorted()
            crossings.chunked(2).forEach { pair ->
                if (pair.size == 2) {
                    val start = kotlin.math.ceil(pair[0] - 0.5).toInt().coerceIn(0, width)
                    val end = kotlin.math.ceil(pair[1] - 0.5).toInt().coerceIn(start, width)
                    result.set(line * width + start, line * width + end)
                }
            }
        }
    }
    return result
}
