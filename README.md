# Classificação do grau de torra de café com EfficientNetB0

Projeto Final - Processamento de Imagens - UTFPR

## Equipe
- Gabriel Henrique de Almeida Souza - RA 2504162

## Abordagem
Foi usada a abordagem com CNN pré-treinada e fine-tuning. O modelo escolhido foi a **EfficientNetB0** (pesos do ImageNet), diferente da MobileNetV2 usada em aula.

O treino foi feito em duas fases:
1. Base congelada, treinando só as camadas novas do final (Adam, lr = 1e-3).
2. Fine-tuning: as 40 últimas camadas da EfficientNetB0 foram liberadas para treino (menos as de BatchNormalization), com lr = 1e-5.

Mudanças em relação ao código da aula:
- MobileNetV2 trocada por EfficientNetB0
- Fine-tuning das últimas camadas (na aula a base ficava sempre congelada)
- Camadas finais: GlobalAveragePooling → BatchNorm → Dropout(0.4) → Dense(256, L2) → Dropout(0.3) → Softmax
- Taxa de aprendizado diferente em cada fase, label smoothing de 0.1 na loss
- Data augmentation com rotação, zoom e contraste, além dos flips
- `image_dataset_from_directory` no lugar do `ImageDataGenerator`, sem `rescale=1./255` (a EfficientNet já normaliza a entrada)

### Hiperparâmetros
| Parâmetro | Valor |
|---|---|
| Tamanho da imagem | 224 × 224 × 3 |
| Batch size | 32 |
| Épocas | fase 1: 10 / fase 2: até 20 (early stopping) |
| Taxa de aprendizado | fase 1: 1e-3 / fase 2: 1e-5 (ReduceLROnPlateau) |
| Camadas liberadas no fine-tuning | 40 últimas |
| Dropout | 0.4 e 0.3 |
| Regularização L2 (Dense 256) | 1e-4 |
| Label smoothing | 0.1 |
| Seed | 42 |

Bibliotecas: TensorFlow/Keras, scikit-learn, NumPy, Pandas, Matplotlib, Seaborn, kagglehub.

Ambiente: Google Colab com GPU T4, TensorFlow 2.21.

## Links
- Repositório: https://github.com/Gahas2004/projeto-final-pdi
- Vídeo de apresentação:
  - GitHub: https://github.com/Gahas2004/projeto-final-pdi/blob/main/Video_Projeto_Final_Gabriel.mp4
  - Google Drive: https://drive.google.com/file/d/1NwM_JTrMQrQdRf6TWDgJh1lnxlipYRvm/view?usp=sharing
- Dataset: https://www.kaggle.com/datasets/gpiosenka/coffee-bean-dataset-resized-224-x-224

## Dataset
Coffee Bean Dataset, com 4 classes (Dark, Green, Light, Medium) e imagens 224 × 224. O Kaggle já separa treino e teste, e 15% do treino foi usado para validação:

| Conjunto | Imagens |
|---|---|
| Treino | 1020 |
| Validação | 180 |
| Teste | 400 |

## Resultados (conjunto de teste)
**Acurácia: 97,00%** (400 imagens de teste)

| Classe | Precisão | Recall | F1-score |
|---|---|---|---|
| Dark | 1,0000 | 0,8900 | 0,9418 |
| Green | 1,0000 | 1,0000 | 1,0000 |
| Light | 1,0000 | 0,9900 | 0,9950 |
| Medium | 0,8929 | 1,0000 | 0,9434 |
| **Média** | **0,9732** | **0,9700** | **0,9700** |

O principal erro foi confundir grãos Dark com Medium (11 de 100 imagens), que são as torras com cores mais próximas.

![Matriz de confusão](https://raw.githubusercontent.com/Gahas2004/projeto-final-pdi/main/resultados/matriz_confusao.png)

Os outros gráficos (histórico de treino, métricas por classe e exemplos) estão na pasta `resultados/`.

## Estrutura do repositório
```
├── Projeto_Final_EfficientNetB0.ipynb   notebook do projeto (Colab)
├── Video_Projeto_Final_Gabriel.mp4      vídeo de apresentação
├── resultados/
│   ├── matriz_confusao.png              matriz de confusão do teste
│   ├── metricas_por_classe.png          precisão, recall e F1 por classe
│   ├── historico_treinamento.png        acurácia e perda por época
│   ├── exemplos_teste.png               exemplos de predições no teste
│   ├── amostras.png                     amostras do conjunto de treino
│   ├── relatorio.txt                    classification report completo
│   ├── metricas.csv                     métricas por classe
│   ├── log_treino.csv                   log das épocas do fine-tuning
│   └── efficientnetb0_coffee.keras      modelo treinado
└── README.md
```

## Como executar
1. Abrir `Projeto_Final_EfficientNetB0.ipynb` no Google Colab com GPU (T4).
2. Executar todas as células. O dataset é baixado do Kaggle pelo `kagglehub`.
3. Para usar o dataset do Drive, coloque o caminho na variável `caminho_drive`.
