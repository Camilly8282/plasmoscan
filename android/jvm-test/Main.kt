import android.graphics.Bitmap
import br.com.plasmoscan.CellSegmenter
import java.io.File
import javax.imageio.ImageIO

fun main(args: Array<String>) {
    val img = ImageIO.read(File(args[0]))
    val px = IntArray(img.width * img.height)
    img.getRGB(0, 0, img.width, img.height, px, 0, img.width)
    val t0 = System.nanoTime()
    val boxes = CellSegmenter.segment(Bitmap(img.width, img.height, px))
    println("celulas=${boxes.size} tempo_ms=${(System.nanoTime() - t0) / 1_000_000}")
    File(args[1]).writeText(boxes.joinToString("\n") { "${it.left},${it.top},${it.right},${it.bottom}" })
}
