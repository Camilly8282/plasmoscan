"""Configurações compartilhadas entre treino, exportação e inferência.

ATENÇÃO: IMG_SIZE e a normalização precisam ser IGUAIS no app Android
(ver android/app/src/main/java/.../Classifier.kt).
"""

IMG_SIZE = 96  # lado da imagem de cada célula, em pixels (entrada do modelo)
CLASSES = ["nao_infectada", "parasitada"]  # índice 0 e 1 (saída sigmoide = prob. de "parasitada")
SEED = 42

# Sensibilidade mínima desejada ao escolher o limiar de decisão.
# Em triagem, perder um caso positivo (falso negativo) é pior que um falso alarme.
TARGET_SENSITIVITY = 0.95
