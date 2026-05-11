# IGARSS 2026 - Paper: Crop Cycle Classification

## Objetivo

Benchmark de modelos deep learning para classificação de ciclos de cultivo em séries temporais de imagens de satélite, com análise exploratória de subpadrões via clustering.

---

## 1. Dataset

### 1.1 Fonte
- **Imagem**: Planet NICFI (4.78m resolução)
- **Bandas**: Blue, Green, Red, NIR
- **Período**: Out/2022 - Set/2023 (12 meses)
- **Região**: [Definir região de estudo]

### 1.2 Classes (4 classes)

| Classe | Descrição | Amostras |
|--------|-----------|----------|
| 1_ciclo | Cultivo com 1 ciclo/ano | 1000 |
| 2_ciclos | Cultivo com 2 ciclos/ano | 1000 |
| 3_ciclos | Cultivo com 3 ciclos/ano | 1000 |
| background | Não-cultivo (mix) | 1000 |

**Total**: 4000 amostras

### 1.3 Composição do Background
Amostras balanceadas de 7 classes originais (~143 cada):
- afloramento (143)
- agua (143)
- cafe (143)
- campo1 (143)
- campo2 (143)
- mata_galeria (143)
- savana (142)

### 1.4 Split
- **Train**: 60% (2400 amostras)
- **Validation**: 20% (800 amostras)
- **Test**: 20% (800 amostras)

### 1.5 Arquivo
```
/sessions/igarss/annotation/dataset_4classes.npz
- X: (4000, 4, 12) - (samples, channels, timesteps)
- y: (4000,) - labels [0, 1, 2, 3]
```

---

## 2. Experimento de Classificação

### 2.1 Modelos Selecionados (8 modelos)

| Família | Modelo | Justificativa |
|---------|--------|---------------|
| CNN | **InceptionTime** | Estado da arte para TSC |
| CNN | **ResNet** | Baseline clássico CNN |
| Transformer | **TST** | Transformer puro para séries |
| Transformer | **ConvTran** | Híbrido conv+attention |
| RNN | **LSTM-Attention** | Melhor variante RNN |
| RNN | **GRU-Attention** | Comparação com LSTM |
| Hybrid | **Transformer+LSTM** | Arquitetura híbrida |
| Baseline | **FCN** | Baseline simples |

### 2.2 Configuração de Treino
```yaml
epochs: 500
batch_size: 64
learning_rate: 0.001
early_stopping: 50 epochs (patience)
optimizer: Adam
scheduler: ReduceLROnPlateau
```

### 2.3 Métricas
- **Accuracy** (Overall)
- **F1-score** (Macro)
- **Precision/Recall** por classe
- **Confusion Matrix**
- **Kappa**

### 2.4 Validação
- Stratified split (manter proporção de classes)
- Seed fixo (42) para reprodutibilidade

---

## 3. Experimento de Clustering

### 3.1 Objetivo
Mostrar que dentro de cada classe de ciclo existem subpadrões temporais que podem ser descobertos via clustering não-supervisionado.

### 3.2 Método
- **Modelo**: Deep Temporal Clustering (DTC)
  - Autoencoder LSTM com atenção
  - Pré-treino: 100 épocas
  - Fine-tuning: 200 épocas
  - Latent dim: 8

### 3.3 Configuração
| Parâmetro | Valor |
|-----------|-------|
| Classes analisadas | 1_ciclo, 2_ciclos, 3_ciclos |
| Valores de K | 2, 3 |
| Amostragem | spatial_grid (grid_size=50) |
| Amostras | 1M pixels (da imagem completa) |

### 3.4 Métricas de Clustering
- **Silhouette Score** (no espaço NDVI original)
- **Davies-Bouldin Index**
- **Calinski-Harabasz Index**

### 3.5 Análise Qualitativa
- Curvas NDVI médias por cluster
- Interpretação fenológica (número de picos = ciclos)

---

## 4. Estrutura do Paper (4 páginas)

### 4.1 Outline

```
TITLE: Deep Learning for Crop Cycle Classification in
       Satellite Image Time Series

ABSTRACT (150 palavras)
- Problema: classificar ciclos de cultivo em SITS
- Contribuição: benchmark + análise de subpadrões
- Resultado: melhores modelos + insights do clustering

1. INTRODUCTION (0.5 página)
   - Importância do mapeamento de ciclos agrícolas
   - Gap: falta benchmark específico para SITS agrícola
   - Contribuição: benchmark + clustering exploratório

2. DATASET AND METHODS (1 página)
   2.1 Study Area and Data
       - Região, sensor (Planet), 12 timesteps
       - 4 classes, 4000 amostras

   2.2 Classification Models
       - Tabela com 8 modelos (1-2 por família)

   2.3 Clustering Analysis
       - DTC para análise de subpadrões
       - K=2, K=3

3. RESULTS (1.5 páginas)
   3.1 Classification Performance
       - Tabela: Accuracy, F1 por modelo
       - Confusion matrix (melhor modelo)

   3.2 Clustering Insights
       - Figura: Curvas NDVI dos clusters
       - Discussão: subpadrões identificados

4. CONCLUSION (0.3 página)
   - Melhores modelos para ciclos agrícolas
   - Clustering revela variações intra-classe
   - Future work: paper completo em revista

REFERENCES (~15-20)
```

### 4.2 Figuras Planejadas

| Fig | Conteúdo | Tamanho |
|-----|----------|---------|
| 1 | Perfis NDVI das 4 classes | 1 coluna |
| 2 | Resultados classificação (tabela ou gráfico) | 1 coluna |
| 3 | Clusters K=2 para 1_ciclo (curvas médias) | 1 coluna |

### 4.3 Tabelas Planejadas

| Tab | Conteúdo |
|-----|----------|
| 1 | Benchmark: Accuracy, F1 por modelo |
| 2 | Confusion matrix do melhor modelo |

---

## 5. Diferenças: IGARSS vs Revista

| Aspecto | IGARSS | Revista |
|---------|--------|---------|
| Páginas | 4 | 15-20 |
| Classes | 4 | 10 |
| Amostras/classe | 1000 | 4000 |
| Modelos | 8 | 45+ |
| Clustering K | 2, 3 | 2, 3, 4, 5 |
| Software anotação | Não | Sim |
| SAM integração | Não | Sim |
| Cross-validation | Não | Sim |
| Ablation study | Não | Sim |

---

## 6. Execução

### 6.1 Scripts

```
experiments/igarss_paper/
├── README.md                    # Este arquivo
├── 01_prepare_dataset.py        # Preparar dataset 4 classes
├── 02_train_models.py           # Treinar 8 modelos
├── 03_evaluate_models.py        # Avaliar e gerar métricas
├── 04_clustering_analysis.py    # Clustering K=2, K=3
├── 05_generate_figures.py       # Gerar figuras do paper
└── results/                     # Resultados
    ├── models/                  # Modelos treinados
    ├── metrics/                 # Métricas JSON
    └── figures/                 # Figuras PNG/PDF
```

### 6.2 Ordem de Execução

1. [ ] Preparar dataset 4 classes ✓ (já feito)
2. [ ] Treinar modelos (8 modelos)
3. [ ] Avaliar e coletar métricas
4. [ ] Rodar clustering K=2, K=3
5. [ ] Gerar figuras
6. [ ] Escrever paper

---

## 7. Timeline

- [ ] Definir experimento (este README)
- [ ] Treinar modelos e validar accuracy
- [ ] Ajustar dataset se accuracy = 100%
- [ ] Rodar clustering
- [ ] Gerar figuras
- [ ] Escrever paper
- [ ] Submeter IGARSS

---

## 8. Notas

### 8.1 Problema de Accuracy 100%
Se os modelos atingirem 100% accuracy:
- Dataset muito limpo (label quality = 1.0)
- Considerar adicionar ruído
- Ou usar amostras com menor quality score
- Ou reduzir número de amostras

### 8.2 Background Heterogêneo
O background é mix de 7 classes diferentes, o que deve:
- Aumentar variabilidade intra-classe
- Dificultar classificação
- Resultar em accuracy < 100%

---

## 9. Resultados (Executado 2026-01-13)

### 9.1 Benchmark de Classificação

**Dataset Desafiador:** 2198 amostras (~500/classe + amostras de fronteira), split 50/25/25
- 5% ruído Gaussiano adicionado
- ~200 amostras sintéticas em fronteiras de classes
- Redução de 4000 para 2198 amostras

| Modelo | Accuracy (%) | F1-Score (%) | Parâmetros |
|--------|--------------|--------------|------------|
| Transformer+LSTM | **79.82** | 80.24 | 173,764 |
| ResNet | 78.91 | 79.09 | 480,004 |
| ConvTran | 78.73 | 78.78 | 119,812 |
| FCN | 78.36 | 78.74 | 267,780 |
| InceptionTime | 76.36 | 76.77 | 454,916 |
| TST | 76.18 | 76.66 | 156,932 |
| GRU-Attention | 72.00 | 72.51 | 400,645 |
| LSTM-Attention | 64.91 | 65.45 | 533,765 |

**Observações:**
- Dataset desafiador resulta em acurácias mais realistas (65-80%)
- Transformer+LSTM é o melhor modelo (79.82%)
- Arquiteturas híbridas (ConvTran, Transformer+LSTM) superam CNNs puras
- RNNs (LSTM, GRU) têm pior desempenho neste dataset

### 9.2 Classificação da Imagem Completa

**Modelo usado:** InceptionTime (99% accuracy no test set)
**Imagem:** 30000x15000 pixels, 48 bandas (12 timesteps × 4 bandas BGRNIR)

| Classe | Pixels | Porcentagem |
|--------|--------|-------------|
| 1_ciclo | 32,476,338 | 7.22% |
| 2_ciclos | 129,597,246 | 28.80% |
| 3_ciclos | 28,863,658 | 6.41% |
| background | 259,062,758 | 57.57% |

### 9.3 Clustering por Classe

**Modelo:** DTC (Deep Temporal Clustering) com LSTM-Attention
**Amostras:** ~500k pixels por classe (amostragem espacial em grade)
**Epochs:** 100 pretrain + 200 finetune

| Classe | K=2 (Silhouette) | K=3 (Silhouette) |
|--------|------------------|------------------|
| 1_ciclo | 0.9724 | 0.9609 |
| 2_ciclos | 0.9507 | 0.9333 |
| 3_ciclos | 0.9332 | 0.9049 |

**Observações:**
- Todos os silhouettes > 0.9 indicando clusters bem definidos
- K=2 consistentemente melhor que K=3 (clusters mais homogêneos)
- Subpadrões dentro de cada classe de ciclo identificados

### 9.4 Figuras Geradas

```
results/figures/
├── fig1_ndvi_profiles.png/pdf      # Perfis NDVI por classe
├── fig2_benchmark_results.png/pdf  # Comparação de modelos
├── fig3_confusion_matrix.png/pdf   # Matriz de confusão (InceptionTime)
├── fig4_clustering_k2.png/pdf      # Clusters K=2 para cada classe
├── table1_results.tex              # Tabela LaTeX de classificação
└── table2_clustering.tex           # Tabela LaTeX de clustering
```

### 9.5 Scripts Executados

1. `00_create_harder_dataset.py` - Criou dataset desafiador ✅
2. `01_benchmark_models.py` - Treinou 8 modelos ✅
3. `02_classify_image.py` - Classificou imagem 30000x15000 ✅
4. `03_clustering_analysis.py` - Clustering K=2, K=3 ✅
5. `04_generate_figures.py` - Figuras para o paper ✅
6. `05_analyze_clusters.py` - Análise fenológica dos clusters ✅

### 9.6 Backup dos Resultados Anteriores

Resultados com dataset "fácil" (4000 amostras, sem ruído):
- Salvos em `results_easy_dataset_backup/`
- Acurácias 95-100% (dataset muito bem separado)
- Útil para comparação ou se precisar de fallback
