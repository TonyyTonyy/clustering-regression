from __future__ import annotations

import os
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from ..config import (
    FIGURES_DIR,
    KMEANS_PATH,
    K_MAX,
    K_MIN,
    RANDOM_STATE,
    RESUMO_CLUSTERS_PATH,
)
from ..utils import info, success, metric, step, table_header, table_row


def escolher_k(X_scaled, k_min: int = K_MIN, k_max: int = K_MAX) -> int:
    step(f"Escolhendo k otimo (range {k_min}..{k_max})")
    ks = list(range(k_min, k_max + 1))
    inercias, sils = [], []

    table_header(["k", "inercia", "silhouette"], [4, 12, 12])
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = km.fit_predict(X_scaled)
        inercias.append(km.inertia_)
        sils.append(silhouette_score(X_scaled, labels))
        table_row([k, f"{km.inertia_:.2f}", f"{sils[-1]:.4f}"], [4, 12, 12])

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(ks, inercias, "o-", color="tab:blue", label="Inercia (Elbow)")
    ax1.set_xlabel("Numero de clusters (k)")
    ax1.set_ylabel("Inercia", color="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(ks, sils, "s--", color="tab:red", label="Silhouette")
    ax2.set_ylabel("Silhouette Score", color="tab:red")
    plt.title("Elbow + Silhouette para escolha de k")
    fig.tight_layout()
    saida = os.path.join(FIGURES_DIR, "elbow_silhouette.png")
    plt.savefig(saida, dpi=120)
    plt.close()
    success(f"Grafico salvo: {saida}")

    k_best = ks[int(np.argmax(sils))]
    metric("k escolhido (maior silhouette)", k_best)
    return k_best


def aplicar_kmeans(X_scaled, k: int):
    info(f"Treinando KMeans final com k={k}")
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
    labels = km.fit_predict(X_scaled)
    joblib.dump(km, KMEANS_PATH)
    success(f"Modelo KMeans salvo em {KMEANS_PATH}")
    return km, labels


def visualizar_clusters(X_scaled, labels, y) -> None:
    info("Gerando visualizacoes (PCA 2D + boxplot)")

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_2d = pca.fit_transform(X_scaled)
    plt.figure(figsize=(8, 6))
    sc = plt.scatter(X_2d[:, 0], X_2d[:, 1], c=labels, cmap="viridis", s=25, alpha=0.8)
    plt.colorbar(sc, label="Cluster")
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.title("Clusters visualizados via PCA (2D)")
    plt.tight_layout()
    saida1 = os.path.join(FIGURES_DIR, "clusters_pca.png")
    plt.savefig(saida1, dpi=120)
    plt.close()

    plt.figure(figsize=(8, 5))
    data_box = [y[labels == c] for c in sorted(np.unique(labels))]
    plt.boxplot(data_box, tick_labels=[f"C{c}" for c in sorted(np.unique(labels))])
    plt.ylabel("charges (US$)")
    plt.title("Distribuicao de charges por cluster")
    plt.tight_layout()
    saida2 = os.path.join(FIGURES_DIR, "charges_por_cluster.png")
    plt.savefig(saida2, dpi=120)
    plt.close()

    success(f"Figuras salvas: {saida1}, {saida2}")


def interpretar_clusters(df, labels):
    step("Interpretacao dos clusters")
    df_i = df.copy()
    df_i["cluster"] = labels
    resumo = df_i.groupby("cluster").agg(
        n=("charges", "size"),
        idade_media=("age", "mean"),
        bmi_medio=("bmi", "mean"),
        filhos_medio=("children", "mean"),
        prop_fumantes=("smoker", "mean"),
        prop_homens=("sex", "mean"),
        charges_medio=("charges", "mean"),
    ).round(2)
    print(resumo)
    resumo.to_csv(RESUMO_CLUSTERS_PATH)
    success(f"Resumo salvo em {RESUMO_CLUSTERS_PATH}")
    return resumo
