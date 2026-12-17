package vn.mirage.mobile

import android.graphics.Bitmap

internal const val TILE = 256
private const val STRIDE = TILE - 32

// Split the overlap at its midpoint so each output pixel is written exactly once.
private data class Span(val origin: Int, val start: Int, val end: Int)

private fun spans(length: Int): List<Span> {
    if (length <= TILE) return listOf(Span(0, 0, length))
    val distance = length - TILE
    val steps = (distance + STRIDE - 1) / STRIDE
    fun origin(i: Int) = (i.toLong() * distance / steps).toInt()
    fun split(i: Int) = (origin(i) + TILE + origin(i + 1)) / 2
    return (0..steps).map { i ->
        Span(origin(i), if (i == 0) 0 else split(i - 1), if (i == steps) length else split(i))
    }
}

private fun mirror(i: Int, length: Int): Int {
    if (length == 1) return 0
    val period = 2 * (length - 1)
    val p = i % period
    return minOf(p, period - p)
}

internal fun mirageTile(source: Bitmap, x: Int = 0, y: Int = 0): Bitmap {
    val w = minOf(TILE, source.width - x)
    val h = minOf(TILE, source.height - y)
    val pixels = IntArray(TILE * TILE)
    source.getPixels(pixels, 0, TILE, x, y, w, h)
    if (w < TILE || h < TILE) {
        for (row in 0 until TILE) for (col in 0 until TILE) {
            if (row >= h || col >= w) pixels[row * TILE + col] = pixels[mirror(row, h) * TILE + mirror(col, w)]
        }
    }
    return Bitmap.createBitmap(pixels, TILE, TILE, Bitmap.Config.ARGB_8888)
}

internal suspend fun stitchMirage(
    source: Bitmap, transform: suspend (Bitmap, Int, Int) -> Bitmap,
): Bitmap {
    val xs = spans(source.width)
    val ys = spans(source.height)
    val output = Bitmap.createBitmap(source.width, source.height, Bitmap.Config.ARGB_8888)
    val pixels = IntArray(TILE * TILE)
    var index = 0
    try {
        for (y in ys) for (x in xs) {
            val tile = mirageTile(source, x.origin, y.origin)
            try {
                val result = transform(tile, ++index, xs.size * ys.size)
                try {
                    val w = x.end - x.start
                    val h = y.end - y.start
                    result.getPixels(pixels, 0, w, x.start - x.origin, y.start - y.origin, w, h)
                    output.setPixels(pixels, 0, w, x.start, y.start, w, h)
                } finally {
                    if (result !== tile) result.recycle()
                }
            } finally {
                tile.recycle()
            }
        }
        return output
    } catch (error: Throwable) {
        output.recycle()
        throw error
    }
}
