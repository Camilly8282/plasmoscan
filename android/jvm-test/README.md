# Teste da segmentação (Kotlin) no computador

Compila o `CellSegmenter.kt` do app junto com versões mínimas de `Bitmap`, `Color` e `Rect`
e roda numa imagem, sem precisar de celular nem do Android SDK.

```bash
# precisa do kotlinc (https://kotlinlang.org/docs/command-line.html)
kotlinc ../app/src/main/java/br/com/plasmoscan/CellSegmenter.kt stubs Main.kt -include-runtime -d seg.jar
java -jar seg.jar minha_lamina.png caixas.txt
```

Saída: número de células encontradas e um arquivo com uma caixa por linha (`esquerda,topo,direita,base`).
Compare com `python ml/predict_smear.py` para garantir que app e Python segmentam igual.
