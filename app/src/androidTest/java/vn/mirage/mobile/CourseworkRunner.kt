package vn.mirage.mobile

import android.app.Activity
import android.app.Instrumentation
import android.graphics.Bitmap
import android.os.Bundle
import kotlinx.coroutines.runBlocking

/** Repeatable offline checks using the same sessions and result storage as the UI. */
class CourseworkRunner : Instrumentation() {
    private lateinit var args: Bundle

    override fun onCreate(arguments: Bundle) {
        args = arguments
        start()
    }

    override fun onStart() {
        val output = Bundle()
        try {
            runBlocking {
                val data = DatasetStore(targetContext)
                val research = Research(targetContext, data, ResultStore(targetContext), ModelStore(targetContext))
                val samples = data.list().filterNot { it.local }
                val job = args.getString("job") ?: "tiles"
                val progress: (String) -> Unit = { android.util.Log.i("MirageCheck", it) }
                val result = when (job) {
                    "tiles" -> {
                        for ((w, h) in listOf(1 to 19, 256 to 256, 257 to 255, 481 to 321, 1280 to 720)) {
                            val src = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
                            src.setPixels(IntArray(w * h) { it or 0xff000000.toInt() }, 0, w, 0, 0, w, h)
                            val dst = stitchMirage(src) { tile, _, _ ->
                                check(tile.width == 256 && tile.height == 256)
                                tile
                            }
                            check(src.sameAs(dst))
                            src.recycle()
                            dst.recycle()
                        }
                        val one = research.processRestoration(samples.take(1), Settings(), progress)
                        check(one.previews.all { it.bitmap.width == samples.first().width && it.bitmap.height == samples.first().height })
                        one
                    }
                    "benchmark" -> research.benchmark(samples.take(1), Model.Mirage,
                        Settings(Mode.valueOf(args.getString("mode") ?: "All")), progress)
                    else -> {
                        val group = args.getString("group")
                        val selected = samples.filter { group == null || it.group.name == group }
                        check(selected.size == if (group == null) 25 else 5)
                        research.evaluation(selected, Model.valueOf(job),
                            Settings(Mode.valueOf(args.getString("mode") ?: "CPU")), progress)
                    }
                }
                output.putString("stream", result.records.joinToString("\n") { it.id + " " + it.summary })
                output.putString("ids", result.records.joinToString(",") { it.id })
            }
            finish(Activity.RESULT_OK, output)
        } catch (error: Throwable) {
            output.putString("stream", error.stackTraceToString())
            finish(Activity.RESULT_CANCELED, output)
        }
    }
}
