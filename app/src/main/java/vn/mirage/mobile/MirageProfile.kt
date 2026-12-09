package vn.mirage.mobile

import android.util.JsonReader
import java.io.File

internal fun webGpuExecutionFromProfile(
    model: Model, mode: Mode, runtime: String, profile: File, hybridCpuNode: String,
): Backend {
    var cpu = 0
    var gpu = 0
    var assignedCpuNode = false
    var unknown = false
    JsonReader(profile.reader().buffered()).use { reader ->
        reader.beginArray()
        while (reader.hasNext()) {
            var name = ""
            var category = ""
            var provider = ""
            var op = ""
            reader.beginObject()
            while (reader.hasNext()) {
                when (reader.nextName()) {
                    "cat" -> category = reader.nextString()
                    "name" -> name = reader.nextString()
                    "args" -> {
                        reader.beginObject()
                        while (reader.hasNext()) {
                            when (reader.nextName()) {
                                "provider" -> provider = reader.nextString()
                                "op_name" -> op = reader.nextString()
                                else -> reader.skipValue()
                            }
                        }
                        reader.endObject()
                    }
                    else -> reader.skipValue()
                }
            }
            reader.endObject()
            if (category != "Node" || !name.endsWith("_kernel_time") || op.startsWith("Memcpy")) continue
            when (provider) {
                "CPUExecutionProvider" -> {
                    cpu++
                    if (name == "${hybridCpuNode}_kernel_time") assignedCpuNode = true
                }
                "WebGpuExecutionProvider" -> gpu++
                else -> unknown = true
            }
        }
        reader.endArray()
    }
    if (unknown || gpu == 0) throw Unavailable("Profile ${model.title} không xác minh được toán tử WebGPU.")
    if (mode == Mode.GPU && cpu != 0) throw Unavailable("${model.title} cần $cpu toán tử CPU trong lần chạy này.")
    if (mode == Mode.Auto && !assignedCpuNode) {
        throw Unavailable("Profile ${model.title} chưa xác minh lớp tích chập được chỉ định chạy trên CPU.")
    }
    val actual = if (cpu == 0) Actual.GPU else Actual.Hybrid
    return Backend(mode, actual, runtime, cpuNodes = cpu, gpuNodes = gpu)
}
