## Integrantes do grupo

| Nome

| Denilson Santos
| Gabriel Arlisson
| João Arthur Nascimento Mascarenhas
| Tony Cleriston Oliveira
| Vinicius Cerqueira Oliveira

---

## Como executar

```powershell
# 1. Instalar dependencias
python -m pip install -r requirements.txt

# 2. Baixar o dataset
python download_data.py

# 3. Rodar pipeline completo (preparação, clusterização, regressão, comparação)
python main.py

# 4. Predicao final
python predict.py --age 40 --sex male --bmi 30 --children 2 --smoker sim --region northwest
```

---

## Preparação do dataset

O dataset **Insurance Cost** possui registros com 7 colunas: `age`, `sex`, `bmi`, `children`, `smoker`, `region`, `charges`.

Etapas aplicadas em [main.py](main.py):

1. **Carregamento** via pandas.
2. **Label Encoding** nas variáveis binárias:
   - `sex`: `female → 0`, `male → 1`
   - `smoker`: `no → 0`, `yes → 1`
3. **One-Hot Encoding** em `region` (4 colunas: `region_northeast`, `region_northwest`, `region_southeast`, `region_southwest`).
4. **Separação X / y**: `y = charges`; `X` = demais colunas.
5. **Normalização** com `StandardScaler` (essencial para K-Means, que é baseado em distância).

Os encoders e o scaler são salvos em `artifacts/preprocess.joblib` para reutilização no `predict.py`.

---

## Clusterização

**Algoritmo escolhido:** **K-Means** (`sklearn.cluster.KMeans`, `n_init=10`, `random_state=42`).

### Definição do número de clusters

Foi varrido `k = 2..8`, calculando **inércia (Elbow)** e **Silhouette Score**:

| k - Inércia - Silhouette

| 2  10118.25 - 0.1764
| 3  8339.07  - 0.2509
| **4**  **6570.68** - **0.3321** ← escolhido
| 5  6147.24  - 0.3030
| 6  5818.21  - 0.2939
| 7  5586.31  - 0.2655
| 8  5262.59  - 0.2549

O **k = 4** foi escolhido por apresentar o **maior Silhouette Score (0.3321)**, indicando a melhor coesão/separação. O gráfico está em [figures/elbow_silhouette.png](figures/elbow_silhouette.png).

### Visualização

- [figures/clusters_pca.png](figures/clusters_pca.png) — projeção 2D via PCA dos clusters.
- [figures/charges_por_cluster.png](figures/charges_por_cluster.png) — boxplot de `charges` por cluster.

## Regressão Global

Foram treinados três algoritmos em **80% treino / 20% teste** (`random_state=42`) com todo o dataset:

| Modelo                  | MAE     | MSE        | RMSE    | R2        
--------------------------+---------+------------+---------+---------
| LinearRegression        | 4181.19 | 33.596.916 | 5796.28 | 0.7836 |
| **KNNRegressor (k=5)**  | **3514.20** | **30.618.142** | **5533.37** | **0.8028** |
| DecisionTreeRegressor   | 3225.58 | 45.218.564 | 6724.47 | 0.7087 |

> **Melhor modelo global:** **KNNRegressor** (R² = 0.8028, RMSE = 5533.37).

---

## Regressão por Cluster

Para cada cluster foi treinado um modelo separado (mesmos 3 algoritmos, mesma divisão 80/20), métricas completas (todos os modelos por cluster) em [artifacts/resultados.json](artifacts/resultados.json).

---

## Comparação dos resultados

| Abordagem | RMSE |
|-----------|------|
| Regressão Global (melhor: KNN)             | **5533.37** |
| Regressão por Cluster (RMSE médio ponderado por tamanho) | **5043.71** |

**Redução do erro:** ≈ **8,8%** ao usar a abordagem por cluster.

- **Qual teve menor erro?** A regressão **por cluster** (RMSE ponderado = 5043,71 vs. 5533,37 do global).

- **A clusterização melhorou a predição?** **Sim**, R² subiu de 0,80 global para **0,93** local.

- **Por quê?** Os clusters agrupam observações com perfis semelhantes reduzindo a variabilidade dentro do grupo, um modelo treinado dentro de um grupo mais homogêneo consegue ajustar relações locais que ficam diluídas no modelo global.

- **Qual abordagem é mais adequada?** A **regressão por cluster**, desde que cada cluster tenha amostras suficientes (≥ ~50). No nosso caso todos os clusters têm 300+ registros, o que sustenta os modelos locais.

---

## Predição Final

Script: [predict.py](predict.py). Exemplo do enunciado:

```powershell
python predict.py --age 40 --sex male --bmi 30 --children 2 --smoker sim --region northwest
```

Aceita também `--smoker yes/no/sim/nao` e qualquer das 4 regiões do dataset.

---

## Conclusão da equipe

A análise mostrou que a **segmentação prévia do dataset via K-Means melhorou o desempenho preditivo** do custo de seguro médico. Evidenciando que perfis homogêneos permitem ajustes locais mais precisos. O **KNN Regressor** dominou em todas as configurações por capturar bem relações não lineares, especialmente o forte impacto de `smoker` e `bmi`, sem o sobreajuste apresentado pela Árvore de Decisão. Concluímos que a estratégia **clusterizar → regredir por grupo** é mais adequada para este problema, com a ressalva de exigir clusters com amostras suficientes para evitar variância excessiva nos modelos locais.
