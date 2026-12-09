package vn.mirage.mobile

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtException
import ai.onnxruntime.OrtProvider
import ai.onnxruntime.OrtSession
import android.util.Size
import android.os.SystemClock
import java.io.Closeable
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.channels.FileChannel
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.CompatibilityList
import org.tensorflow.lite.gpu.GpuDelegate

fun clock() = SystemClock.elapsedRealtimeNanos()
fun elapsed(start: Long) = (clock() - start) / 1e6

data class Tensor(val shape: IntArray, val data: FloatArray) {
    init {
        require(shape.all { it > 0 } && shape.fold(1L) { count, size -> Math.multiplyExact(count, size.toLong()) } == data.size.toLong())
    }
}

interface RuntimeSession : Closeable {
    val backend: Backend
    val inputLayout: String
    val outputLayout: String
    val modelHash: String
    fun prepare(input: Tensor): Invocation
}

interface Invocation : Closeable {
    fun run(): List<Tensor>
}

class RuntimeFactory(private val store: ModelStore, private val cacheDir: File) {
    fun open(
        model: Model, mode: Mode, threads: Int, fallback: Boolean, mirageInput: Size? = null,
        verifiedYolo: Boolean = false,
    ): RuntimeSession {
        if (mode == Mode.CPU) return cpu(model, mode, threads, null)
        require(mode != Mode.All)
        val webGpu = model == Model.Mirage ||
            (verifiedYolo && (model == Model.Detection || model == Model.Segmentation))
        if (mode == Mode.GPU && !webGpu) {
            throw Unavailable("GPU-only cần execution plan. API Java của delegate chưa xác minh được toàn bộ toán tử.")
        }
        return try {
            if (webGpu) onnx(model, mode, threads, null, webGpu = true, mirageInput = mirageInput)
            else gpu(model, threads)
        } catch (error: Exception) {
            if (mode != Mode.Auto || !fallback) throw Unavailable(error.message ?: "Không khởi tạo được GPU.")
            cpu(model, mode, threads, error.message ?: "Lỗi GPU")
        } catch (error: LinkageError) {
            if (mode != Mode.Auto || !fallback) throw Unavailable(error.message ?: "Thiếu thư viện GPU.")
            cpu(model, mode, threads, error.message ?: "Thiếu thư viện GPU")
        }
    }

    fun cpu(model: Model, requested: Mode, threads: Int, reason: String?): RuntimeSession =
        onnx(model, requested, threads, reason, webGpu = false)

    private fun onnx(
        model: Model, requested: Mode, threads: Int, reason: String?, webGpu: Boolean, mirageInput: Size? = null,
    ): RuntimeSession {
        val asset = store.get(model, false)
        val env = OrtEnvironment.getEnvironment()
        if (webGpu && OrtProvider.WEBGPU !in OrtEnvironment.getAvailableProviders()) {
            throw Unavailable("ONNX Runtime trên thiết bị không có WebGPU.")
        }
        val options = OrtSession.SessionOptions()
        val profileDirectory = try {
            if (webGpu) File.createTempFile("webgpu-profile-", null, cacheDir).apply {
                check(delete() && mkdir()) { "Không tạo được thư mục profile WebGPU." }
            } else null
        } catch (failure: Throwable) {
            options.close()
            throw failure
        }
        val hybridCpuNode = if (model == Model.Mirage) "/output/Conv" else "/model.0/conv/Conv"
        val session = try {
            options.setIntraOpNumThreads(threads)
            options.setInterOpNumThreads(1)
            if (profileDirectory != null) {
                options.enableProfiling(File(profileDirectory, "ort").absolutePath)
                if (model == Model.Mirage) {
                    val size = checkNotNull(mirageInput)
                    options.setSymbolicDimensionValue("height", size.height.toLong())
                    options.setSymbolicDimensionValue("width", size.width.toLong())
                }
                options.setMemoryPatternOptimization(false)
                if (requested == Mode.GPU) {
                    options.addConfigEntry("session.disable_cpu_ep_fallback", "1")
                    options.addWebGPU(emptyMap())
                } else {
                    options.addWebGPU(mapOf("forceCpuNodeNames" to hybridCpuNode))
                }
            }
            env.createSession(asset.file.absolutePath, options)
        } catch (failure: Throwable) {
            try {
                options.close()
            } finally {
                profileDirectory?.deleteRecursively()
            }
            if (webGpu && failure is OrtException) {
                throw Unavailable("${model.title} ${requested.title}: ${failure.message}")
            }
            throw failure
        }
        return object : RuntimeSession {
            private val runtime = "ONNX Runtime ${env.version}" + if (webGpu) " WebGPU" else ""
            override var backend = Backend(requested, if (webGpu) Actual.Unverified else Actual.CPU, runtime, reason)
                private set
            override val inputLayout = "NCHW"
            override val outputLayout = "NCHW"
            override val modelHash = asset.manifest.getString("sha256")

            override fun prepare(input: Tensor): Invocation {
                val size = input.data.size * Float.SIZE_BYTES
                val buffer = ByteBuffer.allocateDirect(size).order(ByteOrder.nativeOrder()).asFloatBuffer()
                buffer.put(input.data).rewind()
                val tensor = OnnxTensor.createTensor(env, buffer, input.shape.map(Int::toLong).toLongArray())
                val values = mapOf(session.inputNames.single() to tensor)
                return object : Invocation {
                    override fun run() = session.run(values).use { result ->
                        if (webGpu && backend.actual == Actual.Unverified) {
                            val profile = File(session.endProfiling())
                            backend = try {
                                webGpuExecutionFromProfile(model, requested, runtime, profile, hybridCpuNode)
                            } finally {
                                profile.delete()
                            }
                        }
                        result.map { entry ->
                            val output = entry.value as OnnxTensor
                            val data: FloatBuffer = output.floatBuffer
                            Tensor(output.info.shape.map(Math::toIntExact).toIntArray(), FloatArray(data.remaining()).also { data.get(it) })
                        }
                    }
                    override fun close() = tensor.close()
                }
            }

            override fun close() {
                try {
                    session.close()
                } finally {
                    try {
                        options.close()
                    } finally {
                        profileDirectory?.deleteRecursively()
                    }
                }
            }
        }
    }

    private fun gpu(model: Model, threads: Int): RuntimeSession {
        val asset = store.get(model, true)
        val inputLayout = asset.manifest.getString("inputLayout")
        val outputLayout = asset.manifest.getString("outputLayout")
        val hash = asset.manifest.getString("sha256")
        val compatibility = CompatibilityList()
        val delegate = try {
            if (!compatibility.isDelegateSupportedOnThisDevice) throw Unavailable("Thiết bị không hỗ trợ LiteRT GPU delegate.")
            GpuDelegate(compatibility.bestOptionsForThisDevice.setPrecisionLossAllowed(false))
        } finally {
            compatibility.close()
        }
        val interpreter = try {
            RandomAccessFile(asset.file, "r").use {
                val buffer = it.channel.map(FileChannel.MapMode.READ_ONLY, 0, it.length())
                Interpreter(buffer, Interpreter.Options().setNumThreads(threads).addDelegate(delegate))
            }
        } catch (error: Throwable) {
            delegate.close()
            throw error
        }
        return object : RuntimeSession {
            override val backend = Backend(Mode.Auto, Actual.Unverified, "LiteRT 2.17.0 GPU delegate",
                "API Java không cung cấp phân bổ toán tử CPU/GPU.")
            override val inputLayout = inputLayout
            override val outputLayout = outputLayout
            override val modelHash = hash

            override fun prepare(input: Tensor): Invocation {
                val declared = interpreter.getInputTensor(0)
                require(declared.dataType() == DataType.FLOAT32)
                require(declared.shape().contentEquals(input.shape)) {
                    "Model GPU cần input ${declared.shape().contentToString()}, ảnh hiện tại tạo ${input.shape.contentToString()}."
                }
                val source = ByteBuffer.allocateDirect(input.data.size * Float.SIZE_BYTES).order(ByteOrder.nativeOrder())
                source.asFloatBuffer().put(input.data)
                val outputs = (0 until interpreter.outputTensorCount).associateWith {
                    val tensor = interpreter.getOutputTensor(it)
                    require(tensor.dataType() == DataType.FLOAT32)
                    ByteBuffer.allocateDirect(tensor.numBytes()).order(ByteOrder.nativeOrder())
                }
                return object : Invocation {
                    override fun run(): List<Tensor> {
                        source.rewind()
                        outputs.values.forEach(ByteBuffer::rewind)
                        interpreter.runForMultipleInputsOutputs(arrayOf(source), outputs.mapValues { it.value as Any })
                        return outputs.map { (index, buffer) ->
                            buffer.rewind()
                            val floats = buffer.asFloatBuffer()
                            Tensor(interpreter.getOutputTensor(index).shape(), FloatArray(floats.remaining()).also { floats.get(it) })
                        }
                    }

                    override fun close() = Unit
                }
            }

            override fun close() {
                try {
                    interpreter.close()
                } finally {
                    delegate.close()
                }
            }
        }
    }
}
