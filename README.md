# Classificação do grau de torra de café com EfficientNetB0

Projeto Final - Processamento de Imagens - UTFPR

## Equipe
- Gabriel Henrique de Almeida Souza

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

Bibliotecas: TensorFlow/Keras, scikit-learn, NumPy, Pandas, Matplotlib, Seaborn, kagglehub.

## Links
- Repositório: https://github.com/Gahas2004/projeto-final-pdi
- Vídeo de apresentação: https://github.com/Gahas2004/projeto-final-pdi/blob/main/Video_Projeto_Final_Gabriel.mp4 | https://drive.google.com/file/d/1NwM_JTrMQrQdRf6TWDgJh1lnxlipYRvm/view?usp=sharing
- Dataset: https://www.kaggle.com/datasets/gpiosenka/coffee-bean-dataset-resized-224-x-224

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

![Matriz de confusão](resultados/matriz_confusao.png)

Os outros gráficos (histórico de treino, métricas por classe e exemplos) estão na pasta `resultados/`.

## Como executar
1. Abrir `Projeto_Final_EfficientNetB0.ipynb` no Google Colab com GPU (T4).
2. Executar todas as células. O dataset é baixado do Kaggle pelo `kagglehub`.
3. Para usar o dataset do Drive, coloque o caminho na variável `caminho_drive`.

O dataset do Kaggle tem 1200 imagens de treino e 400 de teste. 15% do treino foi separado para validação.
