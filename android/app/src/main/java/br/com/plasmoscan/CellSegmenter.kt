package br.com.plasmoscan

import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Rect
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Segmentação de hemácias em Kotlin puro (sem OpenCV, para manter o app leve).
 *
 * Mesma ideia do ml/plasmoscan/segment.py: canal verde -> desfoque -> limiar de Otsu
 * -> abertura morfológica -> preenchimento de buracos -> componentes conectados
 * -> filtro por área em relação à mediana.
 *
 * Diferença: aqui não há watershed, então hemácias muito encostadas podem virar
 * um bloco só e ser descartadas pelo filtro de área.
 */
object CellSegmenter {

    private const val MAX_SIDE = 1200
    private const val MIN_AREA_RATIO = 0.35
    private const val MAX_AREA_RATIO = 2.8
    private const val MARGIN = 0.15

    /** Retorna os retângulos das células nas coordenadas da imagem original. */
    fun segment(src: Bitmap): List<Rect> {
        val scale = min(1f, MAX_SIDE.toFloat() / max(src.width, src.height))
        val bmp = if (scale < 1f) {
            Bitmap.createScaledBitmap(src, (src.width * scale).roundToInt(), (src.height * scale).roundToInt(), true)
        } else src
        val w = bmp.width
        val h = bmp.height
        val px = IntArray(w * h)
        bmp.getPixels(px, 0, w, 0, 0, w, h)

        // 1) canal verde + desfoque de caixa 5x5
        val green = IntArray(w * h) { Color.green(px[it]) }
        val blur = boxBlur(green, w, h, 2)

        // 2) Otsu: células (mais escuras) = 1
        val t = otsu(blur)
        var mask = BooleanArray(w * h) { blur[it] <= t }

        // 3) abertura (remove ruído) e fechamento (une bordas)
        repeat(2) { mask = erode(mask, w, h) }
        repeat(2) { mask = dilate(mask, w, h) }
        repeat(2) { mask = dilate(mask, w, h) }
        repeat(2) { mask = erode(mask, w, h) }

        // 4) preenche buracos (palidez central da hemácia)
        mask = fillHoles(mask, w, h)

        // 5) componentes conectados
        val regions = components(mask, w, h)
        if (regions.isEmpty()) return emptyList()
        val areas = regions.map { it.area }.sorted()
        val median = areas[areas.size / 2].toDouble()

        val inv = 1f / scale
        return regions
            .filter { it.area.toDouble() in (MIN_AREA_RATIO * median)..(MAX_AREA_RATIO * median) }
            .map { r ->
                val side = (max(r.w, r.h) * (1 + 2 * MARGIN)).roundToInt()
                val cx = r.x + r.w / 2
                val cy = r.y + r.h / 2
                val x0 = max(0, cx - side / 2)
                val y0 = max(0, cy - side / 2)
                val x1 = min(w, x0 + side)
                val y1 = min(h, y0 + side)
                Rect((x0 * inv).roundToInt(), (y0 * inv).roundToInt(), (x1 * inv).roundToInt(), (y1 * inv).roundToInt())
            }
            .map { Rect(max(0, it.left), max(0, it.top), min(src.width, it.right), min(src.height, it.bottom)) }
            .filter { it.width() > 4 && it.height() > 4 }
    }

    private data class Region(val x: Int, val y: Int, val w: Int, val h: Int, val area: Int)

    private fun boxBlur(a: IntArray, w: Int, h: Int, r: Int): IntArray {
        val tmp = IntArray(w * h)
        val out = IntArray(w * h)
        for (y in 0 until h) {
            var sum = 0
            for (x in -r..r) sum += a[y * w + x.coerceIn(0, w - 1)]
            for (x in 0 until w) {
                tmp[y * w + x] = sum / (2 * r + 1)
                sum += a[y * w + (x + r + 1).coerceIn(0, w - 1)] - a[y * w + (x - r).coerceIn(0, w - 1)]
            }
        }
        for (x in 0 until w) {
            var sum = 0
            for (y in -r..r) sum += tmp[y.coerceIn(0, h - 1) * w + x]
            for (y in 0 until h) {
                out[y * w + x] = sum / (2 * r + 1)
                sum += tmp[(y + r + 1).coerceIn(0, h - 1) * w + x] - tmp[(y - r).coerceIn(0, h - 1) * w + x]
            }
        }
        return out
    }

    private fun otsu(a: IntArray): Int {
        val hist = IntArray(256)
        a.forEach { hist[it.coerceIn(0, 255)]++ }
        val total = a.size.toDouble()
        var sumAll = 0.0
        for (i in 0..255) sumAll += i * hist[i].toDouble()
        var sumB = 0.0
        var wB = 0.0
        var best = 0.0
        var thr = 127
        for (i in 0..255) {
            wB += hist[i]
            if (wB == 0.0) continue
            val wF = total - wB
            if (wF == 0.0) break
            sumB += i * hist[i].toDouble()
            val mB = sumB / wB
            val mF = (sumAll - sumB) / wF
            val between = wB * wF * (mB - mF) * (mB - mF)
            if (between > best) {
                best = between
                thr = i
            }
        }
        return thr
    }

    private fun erode(m: BooleanArray, w: Int, h: Int): BooleanArray = BooleanArray(w * h) { i ->
        val x = i % w
        val y = i / w
        m[i] && (x == 0 || m[i - 1]) && (x == w - 1 || m[i + 1]) && (y == 0 || m[i - w]) && (y == h - 1 || m[i + w])
    }

    private fun dilate(m: BooleanArray, w: Int, h: Int): BooleanArray = BooleanArray(w * h) { i ->
        val x = i % w
        val y = i / w
        m[i] || (x > 0 && m[i - 1]) || (x < w - 1 && m[i + 1]) || (y > 0 && m[i - w]) || (y < h - 1 && m[i + w])
    }

    /** Pinta o fundo a partir das bordas; o que não for alcançado é célula (inclusive buracos internos). */
    private fun fillHoles(m: BooleanArray, w: Int, h: Int): BooleanArray {
        val outside = BooleanArray(w * h)
        val stack = ArrayDeque<Int>()
        fun push(i: Int) {
            if (!m[i] && !outside[i]) {
                outside[i] = true
                stack.addLast(i)
            }
        }
        for (x in 0 until w) {
            push(x); push((h - 1) * w + x)
        }
        for (y in 0 until h) {
            push(y * w); push(y * w + w - 1)
        }
        while (stack.isNotEmpty()) {
            val i = stack.removeAt(stack.lastIndex)
            val x = i % w
            val y = i / w
            if (x > 0) push(i - 1)
            if (x < w - 1) push(i + 1)
            if (y > 0) push(i - w)
            if (y < h - 1) push(i + w)
        }
        return BooleanArray(w * h) { !outside[it] }
    }

    private fun components(m: BooleanArray, w: Int, h: Int): List<Region> {
        val seen = BooleanArray(w * h)
        val out = ArrayList<Region>()
        val stack = ArrayDeque<Int>()
        for (start in 0 until w * h) {
            if (!m[start] || seen[start]) continue
            var minX = w; var minY = h; var maxX = 0; var maxY = 0; var area = 0
            seen[start] = true
            stack.addLast(start)
            while (stack.isNotEmpty()) {
                val i = stack.removeAt(stack.lastIndex)
                val x = i % w
                val y = i / w
                area++
                if (x < minX) minX = x
                if (x > maxX) maxX = x
                if (y < minY) minY = y
                if (y > maxY) maxY = y
                if (x > 0 && m[i - 1] && !seen[i - 1]) { seen[i - 1] = true; stack.addLast(i - 1) }
                if (x < w - 1 && m[i + 1] && !seen[i + 1]) { seen[i + 1] = true; stack.addLast(i + 1) }
                if (y > 0 && m[i - w] && !seen[i - w]) { seen[i - w] = true; stack.addLast(i - w) }
                if (y < h - 1 && m[i + w] && !seen[i + w]) { seen[i + w] = true; stack.addLast(i + w) }
            }
            if (area >= 30) out.add(Region(minX, minY, maxX - minX + 1, maxY - minY + 1, area))
        }
        return out
    }
}
