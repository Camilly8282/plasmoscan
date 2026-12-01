package android.graphics

// Versões mínimas das classes do Android, só para testar o algoritmo na JVM.
object Color {
    @JvmStatic fun red(c: Int) = (c shr 16) and 0xFF
    @JvmStatic fun green(c: Int) = (c shr 8) and 0xFF
    @JvmStatic fun blue(c: Int) = c and 0xFF
}

class Rect(@JvmField var left: Int, @JvmField var top: Int, @JvmField var right: Int, @JvmField var bottom: Int) {
    fun width() = right - left
    fun height() = bottom - top
    override fun toString() = "Rect($left,$top,$right,$bottom)"
}

class Bitmap(val width: Int, val height: Int, private val px: IntArray) {
    fun getPixels(out: IntArray, offset: Int, stride: Int, x: Int, y: Int, w: Int, h: Int) {
        for (j in 0 until h) for (i in 0 until w) out[offset + j * stride + i] = px[(y + j) * width + (x + i)]
    }
    companion object {
        @JvmStatic fun createScaledBitmap(src: Bitmap, w: Int, h: Int, filter: Boolean): Bitmap {
            val out = IntArray(w * h)
            for (j in 0 until h) for (i in 0 until w) out[j * w + i] = src.px[(j * src.height / h) * src.width + (i * src.width / w)]
            return Bitmap(w, h, out)
        }
    }
}
