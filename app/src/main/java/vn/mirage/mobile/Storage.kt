package vn.mirage.mobile

import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri
import java.io.File
import java.util.UUID
import org.json.JSONArray
import org.json.JSONObject

class DatasetStore(private val context: Context) {
    private val imported get() = File(context.filesDir, "imported").apply { mkdirs() }
    private val verified = mutableSetOf<String>()

    fun list(): List<Sample> {
        val bundled = try {
            json("manifest.json").also { require(it.getInt("schemaVersion") == 1) }.getJSONArray("images")
        } catch (_: java.io.FileNotFoundException) {
            JSONArray()
        }
        val original = (0 until bundled.length()).map { parse(bundled.getJSONObject(it), false) }
        val custom = imported.listFiles { file -> file.extension == "json" }.orEmpty().sortedBy { it.name }.map {
            parse(JSONObject(it.readText()), true)
        }
        require((original + custom).map { it.id }.distinct().size == original.size + custom.size) { "ID ảnh bị trùng." }
        return original + custom
    }

    private fun parse(item: JSONObject, local: Boolean): Sample {
        val input = item.getString("input")
        val clean = item.optString("clean").takeIf { it.isNotBlank() }
        val annotation = item.optString("annotation").takeIf { it.isNotBlank() }
        val paths = listOfNotNull(input, clean, annotation)
        val checksums = if (local) emptyMap() else item.getJSONObject("sha256").let { manifest ->
            paths.associateWith { path ->
                require(path.split('/').all { it.isNotBlank() && it != "." && it != ".." } && '\\' !in path)
                manifest.getString(path).also { require(it.matches(Regex("[0-9a-f]{64}"))) }
            }
        }
        val sample = Sample(item.getString("id"), Degradation.valueOf(item.getString("group")), item.getString("split"),
            input, item.getInt("width"), item.getInt("height"), clean, annotation,
            if (annotation != null) item.getInt("cocoImageId") else null, local, checksums)
        require(sample.width > 0 && sample.height > 0)
        if (!local) {
            require(sample.split == "test" || sample.split.startsWith("test/"))
            require(item.getString("source").startsWith("https://"))
            if (sample.group == Degradation.Noise) require(item.getInt("sigma") == 25 && item.has("seed"))

        }
        return sample
    }

    private fun source(sample: Sample, path: String) =
        if (sample.local) ImageDecoder.createSource(File(imported, path))
        else ImageDecoder.createSource(context.assets, "datasets/$path")

    private fun verify(sample: Sample, path: String) {
        val expected = sample.checksums[path] ?: return
        val key = "$path:$expected"
        if (key !in verified) {
            require(sha256(context.assets.open("datasets/$path")) == expected) { "SHA-256 không khớp: $path." }
            verified += key
        }
    }

    fun open(sample: Sample, path: String): Bitmap {
        verify(sample, path)
        val image = decode(source(sample, path))
        if (image.width != sample.width || image.height != sample.height) {
            image.recycle()
            error("Kích thước ảnh không khớp manifest.")
        }
        return image
    }

    fun thumbnail(sample: Sample, path: String = sample.input, maxSide: Int = 440): Bitmap =
        decode(source(sample, path), maxSide)

    fun truth(sample: Sample, segmentation: Boolean): List<Truth>? = sample.annotation?.let {
        verify(sample, it)
        cocoTruth(json(it), sample, segmentation)
    }

    private fun json(path: String) = context.assets.open("datasets/$path").bufferedReader().use { JSONObject(it.readText()) }

    fun import(uri: Uri, group: Degradation): Sample {
        val bitmap = decode(ImageDecoder.createSource(context.contentResolver, uri))
        val id = UUID.randomUUID().toString()
        val filename = "$id.png"
        val output = File(imported, filename)
        try {
            output.outputStream().use { check(bitmap.compress(Bitmap.CompressFormat.PNG, 100, it)) }
            val json = JSONObject().put("id", id).put("group", group.name).put("split", "SAF")
                .put("input", filename).put("width", bitmap.width).put("height", bitmap.height)
            writeAtomic(File(imported, "$id.json"), json.toString())
            return parse(json, true)
        } catch (error: Throwable) {
            output.delete()
            throw error
        } finally {
            bitmap.recycle()
        }
    }

    private fun decode(source: ImageDecoder.Source, maxSide: Int? = null): Bitmap = ImageDecoder.decodeBitmap(source) { decoder, info, _ ->
        if (maxSide != null) {
            val width = info.size.width
            val height = info.size.height
            val longer = maxOf(width, height)
            if (longer > maxSide) {
                decoder.setTargetSize((width.toLong() * maxSide / longer).toInt().coerceAtLeast(1),
                    (height.toLong() * maxSide / longer).toInt().coerceAtLeast(1))
            }
        }
        decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
        decoder.setTargetColorSpace(android.graphics.ColorSpace.get(android.graphics.ColorSpace.Named.SRGB))
    }.let { bitmap ->
        if (bitmap.config == Bitmap.Config.ARGB_8888) bitmap else {
            val converted = bitmap.copy(Bitmap.Config.ARGB_8888, false)
            bitmap.recycle()
            checkNotNull(converted)
        }
    }
}

data class Record(val id: String, val data: JSONObject) {
    val kind get() = data.getString("kind")
    val title get() = data.getString("title")
    val summary get() = data.getString("summary")
}

class ResultStore(private val context: Context) {
    private val index by lazy {
        androidx.room.Room.databaseBuilder(context.applicationContext, ResearchDatabase::class.java, "research.db")
            .build().results()
    }
    private val directory get() = File(context.filesDir, "results").apply { mkdirs() }

    fun save(kind: String, title: String, summary: String, details: JSONObject, image: Bitmap? = null): Record {
        val id = "${System.currentTimeMillis()}-${UUID.randomUUID()}"
        val png = File(directory, "$id.png")
        val record = JSONObject().put("schemaVersion", 1).put("id", id).put("kind", kind).put("title", title)
            .put("summary", summary).put("timestampMs", System.currentTimeMillis()).put("details", details)
        try {
            if (image != null) {
                png.outputStream().use { check(image.compress(Bitmap.CompressFormat.PNG, 100, it)) }
                record.put("png", png.name)
            }
            writeAtomic(File(directory, "$id.json"), record.toString(2))
        } catch (error: Throwable) {
            png.delete()
            throw error
        }
        index.upsert(StoredResult.from(record))
        return Record(id, record)
    }

    fun list(): List<Record> {
        val files = directory.listFiles { file -> file.extension == "json" }.orEmpty().associateBy { it.nameWithoutExtension }
        val indexed = index.list().associateBy { it.id }
        (indexed.keys - files.keys).forEach(index::delete)
        val records = files.values.map { file ->
            val data = JSONObject(file.readText())
            val id = data.getString("id")
            check(file.nameWithoutExtension == id) { "ID kết quả không khớp tệp." }
            if (id !in indexed) index.upsert(StoredResult.from(data))
            Record(id, data)
        }
        return records.sortedByDescending { it.id }
    }

    fun remove(record: Record) {
        check(File(directory, "${record.id}.json").delete()) { "Không xóa được kết quả." }
        index.delete(record.id)
        File(directory, "${record.id}.png").delete()
    }

    fun export(uri: Uri, record: Record, type: String) {
        val output = context.contentResolver.openOutputStream(uri, "wt") ?: error("Không mở được tệp xuất.")
        output.use {
            when (type) {
                "png" -> File(directory, "${record.id}.png").inputStream().use { png -> png.copyTo(it) }
                "csv" -> {
                    fun field(value: Any) = "\"" + value.toString().replace("\"", "\"\"") + "\""
                    val result = record.data.getJSONObject("details")
                    val fields = listOf("id", "kind", "title", "summary", "status", "warmup", "measured", "run", "inferenceMs", "detailsJson")
                    fun row(run: Any, latency: Any) = listOf(record.id, record.kind, record.title, record.summary,
                        result.optString("status"), result.optString("warmup"), result.optString("measured"), run, latency, result)
                        .joinToString(",") { value -> field(value) }
                    val timings = result.optJSONArray("inferenceMs")
                    val rows = if (timings == null || timings.length() == 0) listOf(row("", ""))
                    else List(timings.length()) { index -> row(index + 1, timings.getDouble(index)) }
                    it.write((fields.joinToString(",") + "\n" + rows.joinToString("\n")).toByteArray())
                }
                else -> it.write(record.data.toString(2).toByteArray())
            }
        }
    }
}

private fun writeAtomic(target: File, value: String) {
    val temporary = File.createTempFile("record-", ".tmp", target.parentFile)
    try {
        temporary.writeText(value)
        check(temporary.renameTo(target)) { "Không lưu được ${target.name}." }
    } finally {
        temporary.delete()
    }
}
