package br.com.plasmoscan

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import org.json.JSONObject
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.max
import kotlin.math.roundToInt

/**
 * Classificador TFLite: recebe o recorte de UMA hemácia e devolve a probabilidade de estar parasitada.
 *
 * Pré-processamento IGUAL ao do treino (ml/plasmoscan/data.py):
 * redimensiona mantendo a proporção, centraliza num quadrado IMG_SIZE x IMG_SIZE com fundo preto,
 * RGB float32 com valores 0–255. A normalização acontece dentro do modelo.
 */
class Classifier private constructor(private val interpreter: Interpreter, val threshold: Float) : AutoCloseable {

    private val input: ByteBuffer = ByteBuffer.allocateDirect(4 * IMG_SIZE * IMG_SIZE * 3).order(ByteOrder.nativeOrder())
    private val output = Array(1) { FloatArray(1) }
    private val canvasBmp = Bitmap.createBitmap(IMG_SIZE, IMG_SIZE, Bitmap.Config.ARGB_8888)
    private val canvas = Canvas(canvasBmp)
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val pixels = IntArray(IMG_SIZE * IMG_SIZE)

    fun probability(cell: Bitmap): Float {
        val s = IMG_SIZE.toFloat() / max(cell.width, cell.height)
        val w = max(1, (cell.width * s).roundToInt())
        val h = max(1, (cell.height * s).roundToInt())
        val scaled = Bitmap.createScaledBitmap(cell, w, h, true)
        canvas.drawColor(Color.BLACK)
        canvas.drawBitmap(scaled, ((IMG_SIZE - w) / 2).toFloat(), ((IMG_SIZE - h) / 2).toFloat(), paint)
        if (scaled !== cell) scaled.recycle()

        canvasBmp.getPixels(pixels, 0, IMG_SIZE, 0, 0, IMG_SIZE, IMG_SIZE)
        input.rewind()
        for (p in pixels) {
            input.putFloat(Color.red(p).toFloat())
            input.putFloat(Color.green(p).toFloat())
            input.putFloat(Color.blue(p).toFloat())
        }
        input.rewind()
        interpreter.run(input, output)
        return output[0][0]
    }

    override fun close() = interpreter.close()

    companion object {
        const val IMG_SIZE = 96 // precisa ser igual a ml/plasmoscan/config.py
        private const val MODEL = "plasmoscan.tflite"
        private const val META = "model_meta.json"

        /** Retorna null se o modelo ainda não foi copiado para assets/. */
        fun create(context: Context): Classifier? {
            val model: MappedByteBuffer = try {
                context.assets.openFd(MODEL).use { fd ->
                    FileInputStream(fd.fileDescriptor).channel.use { ch ->
                        ch.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
                    }
                }
            } catch (e: Exception) {
                return null
            }
            val threshold = try {
                context.assets.open(META).bufferedReader().use { JSONObject(it.readText()).optDouble("limiar", 0.5).toFloat() }
            } catch (e: Exception) {
                0.5f
            }
            val options = Interpreter.Options().setNumThreads(4)
            return Classifier(Interpreter(model, options), threshold)
        }
    }
}
