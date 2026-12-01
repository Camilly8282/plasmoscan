# 🔬 PlasmoScan

**Apoio à triagem de malária em fotos de lâminas de sangue, offline, no celular.**

O app fotografa a lâmina pela ocular do microscópio, encontra cada hemácia, usa um modelo de
visão computacional para marcar as que parecem parasitadas e estima a parasitemia
(% de hemácias infectadas). Tudo roda no aparelho, sem internet, pensado para postos de
saúde do interior da Amazônia.

> ⚠️ **Projeto de pesquisa e educação.** É uma ferramenta de **apoio**: não substitui o exame
> feito por microscopista, não é dispositivo médico registrado e todo resultado precisa ser
> confirmado por profissional habilitado.

---

## Como funciona

```
Foto da lâmina ──► Segmentação (OpenCV / Kotlin) ──► recorte de cada hemácia
                                                          │
             Resultado ◄── Parasitemia estimada ◄── Classificador (TensorFlow Lite)
   (caixas vermelhas = suspeitas)
```

| Etapa | Onde | Tecnologia |
|---|---|---|
| Treino do modelo | Colab / PC | Python, TensorFlow, MobileNetV2 (transfer learning) |
| Segmentação das hemácias | Python e app | OpenCV (Python) · Kotlin puro (app) |
| Inferência offline | App Android | TensorFlow Lite |
| Escolha do limiar | Treino | Limiar ajustado para sensibilidade ≥ 95% na validação |

## Estrutura

```
plasmoscan/
├── ml/                         # Python: dados, treino, exportação e testes
│   ├── PlasmoScan_Colab.ipynb  # ⭐ comece por aqui (treino com GPU grátis)
│   ├── train.py                # treina e escolhe o limiar
│   ├── export_tflite.py        # gera plasmoscan.tflite para o app
│   ├── predict_smear.py        # analisa uma foto de lâmina inteira
│   ├── plasmoscan/             # segmentação, modelo, dados, dados sintéticos
│   └── tests/                  # testes de ponta a ponta
├── android/                    # App Kotlin (abra esta pasta no Android Studio)
│   ├── app/src/main/java/br/com/plasmoscan/
│   │   ├── MainActivity.kt     # câmera/galeria e tela de resultado
│   │   ├── CellSegmenter.kt    # segmentação em Kotlin puro
│   │   ├── Classifier.kt       # TensorFlow Lite
│   │   └── SmearAnalyzer.kt    # junta tudo e desenha as caixas
│   └── jvm-test/               # testa a segmentação Kotlin no computador
└── docs/PLANO.md               # plano do projeto, validação e ética
```

## Passo a passo

### 1. Treinar o modelo (Google Colab)
1. Abra `ml/PlasmoScan_Colab.ipynb` no [Google Colab](https://colab.research.google.com) e ative a **GPU**.
2. Envie este projeto (zip) pela barra lateral ou clone do seu GitHub.
3. Rode as células: o notebook baixa o dataset do NIH, treina, mostra as métricas e exporta o `.tflite`.
4. Baixe o `android_assets.zip` no final.

### 2. Rodar o app
1. Copie `plasmoscan.tflite`, `labels.txt` e `model_meta.json` para `android/app/src/main/assets/`.
2. Abra a pasta `android/` no **Android Studio** (Ladybug ou mais novo) e espere o Gradle sincronizar.
3. Conecte o celular (modo desenvolvedor) e clique em ▶ **Run**.

### 3. Rodar no computador (opcional)
```bash
cd ml
pip install -r requirements.txt
python -m pytest -q tests                                  # testes com dados sintéticos
python train.py --source caminho/cell_images               # treino (CPU é lento; prefira o Colab)
python export_tflite.py --model artifacts/plasmoscan.keras
python predict_smear.py foto_lamina.jpg --model artifacts/android_assets/plasmoscan.tflite
```

## Dados

- **Treino inicial:** [NIH/NLM Malaria Cell Images](https://lhncbc.nlm.nih.gov/LHC-research/LHC-projects/image-processing/malaria-datasheet.html):
  27.558 recortes de hemácias (metade parasitadas) de esfregaço fino corado por Giemsa,
  com *P. falciparum*, de 150 pacientes infectados e 50 saudáveis, coletados em Bangladesh.
- **Atenção:** na Amazônia predomina o *P. vivax* e o exame de rotina no Brasil é a gota espessa.
  Por isso o modelo inicial é uma **prova de conceito**: ele precisa ser validado e ajustado
  com lâminas locais antes de qualquer uso real (ver `docs/PLANO.md`).

## O que já foi testado

- ✅ Pipeline Python completo (treino → exportação TFLite → análise de lâmina) com dados sintéticos.
- ✅ Segmentação em Python e em Kotlin: as duas acharam 70 de 70 hemácias em 3 lâminas sintéticas.
- ✅ Divisão treino/validação/teste por paciente.
- ⏳ Treino com o dataset real: rode o notebook. O ambiente onde o projeto foi montado não tinha acesso ao dataset.
- ⏳ Compilação do app: abra no Android Studio. O código foi revisado, mas não foi compilado com o Android SDK.

## Licença e créditos

Dataset: Rajaraman S. et al., *Pre-trained convolutional neural networks as feature extractors toward
improved malaria parasite detection in thin blood smear images*, PeerJ, 2018 (NIH/NLM).
