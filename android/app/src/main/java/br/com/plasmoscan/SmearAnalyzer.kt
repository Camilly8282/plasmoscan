package br.com.plasmoscan

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect

data class CellResult(val box: Rect, val probability: Float, val flagged: Boolean)

data class SmearResult(val cells: List<CellResult>, val annotated: Bitmap) {
    val total get() = cells.size
    val suspicious get() = cells.count { it.flagged }
    val parasitemiaPct get() = if (total == 0) 0f else 100f * suspicious / total
}

/** Junta segmentação + classificação e desenha o resultado sobre a foto. */
object SmearAnalyzer {

    fun analyze(photo: Bitmap, classifier: Classifier): SmearResult {
        val boxes = CellSegmenter.segment(photo)
        val cells = boxes.map { box ->
            val crop = Bitmap.createBitmap(photo, box.left, box.top, box.width(), box.height())
            val p = classifier.probability(crop)
            crop.recycle()
            CellResult(box, p, p >= classifier.threshold)
        }
        return SmearResult(cells, annotate(photo, cells))
    }

    private fun annotate(photo: Bitmap, cells: List<CellResult>): Bitmap {
        val out = photo.copy(Bitmap.Config.ARGB_8888, true)
        val c = Canvas(out)
        val stroke = (out.width / 400f).coerceAtLeast(2f)
        val ok = Paint().apply { style = Paint.Style.STROKE; strokeWidth = stroke; color = Color.argb(200, 80, 200, 120) }
        val bad = Paint().apply { style = Paint.Style.STROKE; strokeWidth = stroke * 2.2f; color = Color.rgb(229, 72, 77) }
        val label = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(229, 72, 77); textSize = stroke * 9f; isFakeBoldText = true }
        for (cell in cells) {
            c.drawRect(cell.box, if (cell.flagged) bad else ok)
            if (cell.flagged) {
                c.drawText("%.2f".format(cell.probability), cell.box.left.toFloat(), (cell.box.top - stroke * 2).coerceAtLeast(label.textSize), label)
            }
        }
        return out
    }
}
