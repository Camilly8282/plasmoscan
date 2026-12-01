package br.com.plasmoscan

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.net.Uri
import android.os.Bundle
import android.view.View
import android.widget.Button
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.FileProvider
import androidx.exifinterface.media.ExifInterface
import java.io.File
import java.util.Locale
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private val worker = Executors.newSingleThreadExecutor()
    private var classifier: Classifier? = null
    private var pendingPhoto: Uri? = null

    private lateinit var progress: ProgressBar
    private lateinit var imgResult: ImageView
    private lateinit var panel: LinearLayout
    private lateinit var txtVerdict: TextView
    private lateinit var txtDetails: TextView

    private val takePicture = registerForActivityResult(ActivityResultContracts.TakePicture()) { ok ->
        val uri = pendingPhoto
        if (ok && uri != null) analyze(uri)
    }

    private val pickImage = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) analyze(uri)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        progress = findViewById(R.id.progress)
        imgResult = findViewById(R.id.imgResult)
        panel = findViewById(R.id.panelResult)
        txtVerdict = findViewById(R.id.txtVerdict)
        txtDetails = findViewById(R.id.txtDetails)

        findViewById<Button>(R.id.btnCamera).setOnClickListener {
            val dir = File(cacheDir, "fotos").apply { mkdirs() }
            val file = File(dir, "lamina_${System.currentTimeMillis()}.jpg")
            val uri = FileProvider.getUriForFile(this, "$packageName.fileprovider", file)
            pendingPhoto = uri
            takePicture.launch(uri)
        }
        findViewById<Button>(R.id.btnGallery).setOnClickListener { pickImage.launch("image/*") }

        worker.execute {
            val c = Classifier.create(this)
            runOnUiThread {
                classifier = c
                if (c == null) showMessage(getString(R.string.no_model))
            }
        }
    }

    private fun analyze(uri: Uri) {
        val clf = classifier ?: run {
            showMessage(getString(R.string.no_model))
            return
        }
        progress.visibility = View.VISIBLE
        panel.visibility = View.GONE
        worker.execute {
            val photo = loadBitmap(uri)
            if (photo == null) {
                runOnUiThread {
                    progress.visibility = View.GONE
                    Toast.makeText(this, R.string.error_image, Toast.LENGTH_LONG).show()
                }
                return@execute
            }
            val result = SmearAnalyzer.analyze(photo, clf)
            runOnUiThread { showResult(result) }
        }
    }

    private fun showResult(r: SmearResult) {
        progress.visibility = View.GONE
        imgResult.setImageBitmap(r.annotated)
        imgResult.visibility = View.VISIBLE
        panel.visibility = View.VISIBLE
        if (r.total == 0) {
            txtVerdict.text = getString(R.string.no_cells)
            txtDetails.text = ""
            return
        }
        txtVerdict.text = if (r.suspicious > 0) "⚠ Células suspeitas encontradas" else "Nenhuma célula suspeita"
        txtVerdict.setTextColor(getColor(if (r.suspicious > 0) R.color.alert else R.color.text))
        txtDetails.text = String.format(
            Locale("pt", "BR"),
            "Hemácias analisadas: %d\nSuspeitas: %d\nParasitemia estimada: %.2f%%\nLimiar do modelo: %.2f\n\n" +
                "Caixas vermelhas = suspeitas. Analise vários campos da lâmina e confirme sempre com o microscopista.",
            r.total, r.suspicious, r.parasitemiaPct, classifier?.threshold ?: 0.5f,
        )
    }

    private fun showMessage(msg: String) {
        panel.visibility = View.VISIBLE
        txtVerdict.text = "Atenção"
        txtDetails.text = msg
    }

    /** Lê a imagem reduzida (economiza memória) e corrige a rotação da câmera (EXIF). */
    private fun loadBitmap(uri: Uri): Bitmap? = try {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
        var sample = 1
        while (maxOf(bounds.outWidth, bounds.outHeight) / (sample * 2) >= 2000) sample *= 2
        val bmp = contentResolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, BitmapFactory.Options().apply { inSampleSize = sample })
        }
        val rotation = contentResolver.openInputStream(uri)?.use {
            when (ExifInterface(it).getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)) {
                ExifInterface.ORIENTATION_ROTATE_90 -> 90f
                ExifInterface.ORIENTATION_ROTATE_180 -> 180f
                ExifInterface.ORIENTATION_ROTATE_270 -> 270f
                else -> 0f
            }
        } ?: 0f
        if (bmp != null && rotation != 0f) {
            Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, Matrix().apply { postRotate(rotation) }, true)
        } else bmp
    } catch (e: Exception) {
        null
    }

    override fun onDestroy() {
        super.onDestroy()
        worker.execute { classifier?.close() }
        worker.shutdown()
    }
}
