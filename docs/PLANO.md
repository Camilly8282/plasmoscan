# Plano do projeto PlasmoScan

## 1. Problema

A malária é endêmica na Amazônia. Segundo o Ministério da Saúde, cerca de 99,9% dos casos do
país se concentram na região amazônica. O diagnóstico de rotina é feito pelo **exame
microscópico da gota espessa** ou por **teste rápido (TDR)**. O teste rápido não quantifica a
parasitemia.

A microscopia depende de profissional treinado, e em comunidades distantes nem sempre há
microscopista experiente disponível. Uma ferramenta que **ajude** a triar lâminas e a
priorizar as suspeitas pode acelerar o atendimento.

## 2. Objetivo

Um app Android **offline** que, a partir da foto de uma lâmina:
1. encontra as hemácias;
2. marca as que parecem parasitadas;
3. estima a parasitemia;
4. deixa claro que o resultado precisa de confirmação.

## 3. Arquitetura

| Componente | Decisão | Por quê |
|---|---|---|
| Modelo | MobileNetV2 com transfer learning, entrada 96×96 | Leve (poucos MB) e rápido em celular simples |
| Alternativa | CNN pequena (`--arch small`) | Para aparelhos muito fracos |
| Segmentação no app | Kotlin puro, sem OpenCV | APK menor e menos dependências |
| Limiar | Escolhido na validação para sensibilidade ≥ 95% | Em triagem, deixar passar um positivo é o pior erro |
| Execução | 100% no aparelho (TFLite), sem permissão de internet | Funciona no interior e não envia dados de pacientes |

## 4. Etapas

### Fase 1: prova de conceito digital (2–3 semanas)
- [ ] Treinar no Colab com o dataset do NIH (divisão por paciente).
- [ ] Registrar sensibilidade, especificidade e AUC no conjunto de teste.
- [ ] Exportar o TFLite e rodar o app no celular com fotos do próprio dataset.
- [ ] Medir o tempo de análise por lâmina no celular.

### Fase 2: gota espessa e *P. vivax* (1–2 meses)
- [ ] Usar os datasets de **gota espessa** do NIH/NLM, que incluem *P. falciparum* e *P. vivax* (150 pacientes cada).
- [ ] Na gota espessa as hemácias se rompem: a segmentação muda de "achar hemácias" para "achar parasitas e leucócitos".
- [ ] Estimar parasitas por microlitro (contagem em relação aos leucócitos).

### Fase 3: validação local (com parceria)
- [ ] Buscar parceria com instituição de referência em malária em Manaus e com a faculdade.
- [ ] Projeto aprovado em **Comitê de Ética em Pesquisa (CEP)** antes de usar qualquer lâmina de paciente.
- [ ] Imagens **anonimizadas**, sem nome nem dado pessoal, conforme a LGPD.
- [ ] Comparar o app com o laudo de microscopistas experientes (padrão-ouro) e publicar os resultados.

### Fase 4: hardware e campo
- [ ] Adaptador de celular para a ocular do microscópio (impressão 3D).
- [ ] Modo "vários campos": somar a análise de vários campos da mesma lâmina.
- [ ] Relatório em PDF para anexar ao prontuário (sempre como apoio).

## 5. Riscos e limitações

| Risco | Como tratar |
|---|---|
| Dataset de outra região e outra espécie (*P. falciparum*, Bangladesh) | Validar e ajustar com lâminas locais (fases 2 e 3) |
| Variação de coloração, foco e iluminação entre microscópios | Aumento de dados de cor e brilho no treino; guia de captura no app |
| Hemácias encostadas viram um bloco só na segmentação do app | Filtro de área; evoluir para watershed ou um detector (ex.: SSD/YOLO leve) |
| Falsos negativos | Limiar para sensibilidade alta e aviso de confirmação obrigatória |
| Uso como diagnóstico definitivo | Avisos claros no app; uso só em pesquisa até validação e registro adequados |

## 6. Como apresentar (portfólio e Semana de Engenharia)

**PlasmoScan: apoio à triagem de malária, offline, no celular.** App Android que analisa fotos
de lâminas de sangue com visão computacional: segmenta as hemácias, identifica as suspeitas de
infecção com um modelo TensorFlow Lite e estima a parasitemia, sem internet. Foi pensado para
postos de saúde do interior da Amazônia.

*Stack:* Python · TensorFlow · OpenCV · TensorFlow Lite · Kotlin · Android.

> Coloque as métricas reais **depois** de treinar com o dataset. Não use números que ainda não mediu.
