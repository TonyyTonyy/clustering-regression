from __future__ import annotations

import joblib
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor

from ..config import (
    MODELO_GLOBAL_PATH,
    MODELOS_CLUSTER_PATH,
    RANDOM_STATE,
    TEST_SIZE,
)
from ..utils import info, success, warn, metric, step, table_header, table_row


def modelos_disponiveis() -> dict:
    return {
        "LinearRegression": LinearRegression(),
        "KNNRegressor": KNeighborsRegressor(n_neighbors=5),
        "DecisionTreeRegressor": DecisionTreeRegressor(random_state=RANDOM_STATE),
    }


def avaliar(y_true, y_pred) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_true, y_pred)
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}


def _print_resultados(prefix: str, metricas_por_modelo: dict) -> None:
    table_header(
        [f"{prefix} modelo", "MAE", "RMSE", "R2"], [25, 12, 12, 10]
    )
    for nome, m in metricas_por_modelo.items():
        table_row(
            [nome, f"{m['MAE']:.2f}", f"{m['RMSE']:.2f}", f"{m['R2']:.4f}"],
            [25, 12, 12, 10],
        )


def regressao_global(X_scaled, y) -> tuple[dict, str]:
    step("Regressao Global")
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_scaled, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    resultados = {}
    melhor_nome, melhor_r2, melhor_modelo = None, -np.inf, None
    for nome, modelo in modelos_disponiveis().items():
        modelo.fit(X_tr, y_tr)
        resultados[nome] = avaliar(y_te, modelo.predict(X_te))
        if resultados[nome]["R2"] > melhor_r2:
            melhor_r2 = resultados[nome]["R2"]
            melhor_nome = nome
            melhor_modelo = modelo

    _print_resultados("global", resultados)
    metric(f"melhor modelo global ({melhor_nome}) R2", melhor_r2)

    melhor_modelo.fit(X_scaled, y)
    joblib.dump(
        {"nome": melhor_nome, "modelo": melhor_modelo}, MODELO_GLOBAL_PATH
    )
    success(f"Modelo global salvo em {MODELO_GLOBAL_PATH}")
    return resultados, melhor_nome


def regressao_por_cluster(X_scaled, y, labels) -> dict:
    step("Regressao por Cluster")
    resultados = {}
    modelos_finais = {}

    for c in sorted(np.unique(labels)):
        mask = labels == c
        Xc, yc = X_scaled[mask], y[mask]
        info(f"Cluster {c} -> {mask.sum()} amostras")
        if len(yc) < 10:
            warn(f"Cluster {c} tem poucos dados; pulando treino separado.")
            continue

        X_tr, X_te, y_tr, y_te = train_test_split(
            Xc, yc, test_size=TEST_SIZE, random_state=RANDOM_STATE
        )
        metricas_cluster = {}
        melhor_nome, melhor_r2, melhor_modelo = None, -np.inf, None
        for nome, modelo in modelos_disponiveis().items():
            modelo.fit(X_tr, y_tr)
            metricas_cluster[nome] = avaliar(y_te, modelo.predict(X_te))
            if metricas_cluster[nome]["R2"] > melhor_r2:
                melhor_r2 = metricas_cluster[nome]["R2"]
                melhor_nome = nome
                melhor_modelo = modelo

        _print_resultados(f"cluster {c}", metricas_cluster)
        metric(f"melhor modelo do cluster {c} ({melhor_nome}) R2", melhor_r2)

        melhor_modelo.fit(Xc, yc)
        modelos_finais[int(c)] = {"nome": melhor_nome, "modelo": melhor_modelo}
        resultados[int(c)] = {
            "n": int(mask.sum()),
            "melhor": melhor_nome,
            "metricas": metricas_cluster,
        }

    joblib.dump(modelos_finais, MODELOS_CLUSTER_PATH)
    success(f"Modelos por cluster salvos em {MODELOS_CLUSTER_PATH}")
    return resultados
