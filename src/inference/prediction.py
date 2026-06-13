from __future__ import annotations

import os
import joblib
import pandas as pd

from ..config import (
    KMEANS_PATH,
    MODELO_GLOBAL_PATH,
    MODELOS_CLUSTER_PATH,
    PREPROCESS_PATH,
)

def _normalizar_smoker(v: str) -> str:
    v = str(v).strip().lower()
    if v in {"sim", "yes", "s", "y", "1", "true"}:
        return "yes"
    if v in {"nao", "não", "no", "n", "0", "false"}:
        return "no"
    raise ValueError(f"valor invalido para smoker: {v}")


def _normalizar_sex(v: str) -> str:
    v = str(v).strip().lower()
    if v in {"male", "m", "masculino", "homem"}:
        return "male"
    if v in {"female", "f", "feminino", "mulher"}:
        return "female"
    raise ValueError(f"valor invalido para sex: {v}")


def _normalizar_region(v: str) -> str:
    v = str(v).strip().lower()
    validos = {"northeast", "northwest", "southeast", "southwest"}
    if v not in validos:
        raise ValueError(f"region deve ser uma de {validos}")
    return v

_CACHE: dict = {}

def _carregar_artefatos():
    if _CACHE:
        return _CACHE
    for path in (PREPROCESS_PATH, KMEANS_PATH, MODELO_GLOBAL_PATH, MODELOS_CLUSTER_PATH):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Artefato ausente: {path}. Rode 'python main.py' antes."
            )
    _CACHE["pre"] = joblib.load(PREPROCESS_PATH)
    _CACHE["km"] = joblib.load(KMEANS_PATH)
    _CACHE["global"] = joblib.load(MODELO_GLOBAL_PATH)
    _CACHE["clusters"] = joblib.load(MODELOS_CLUSTER_PATH)
    return _CACHE

def prever(age, sex, bmi, children, smoker, region) -> dict:
    """Retorna cluster + custo previsto (global e por cluster) para uma entrada."""
    art = _carregar_artefatos()
    pre = art["pre"]
    km = art["km"]
    glob = art["global"]
    clusters = art["clusters"]

    sex = _normalizar_sex(sex)
    smoker = _normalizar_smoker(smoker)
    region = _normalizar_region(region)

    linha = {
        "age": float(age),
        "sex": int(pre["le_sex"].transform([sex])[0]),
        "bmi": float(bmi),
        "children": int(children),
        "smoker": int(pre["le_smoker"].transform([smoker])[0]),
        "region_northeast": 1 if region == "northeast" else 0,
        "region_northwest": 1 if region == "northwest" else 0,
        "region_southeast": 1 if region == "southeast" else 0,
        "region_southwest": 1 if region == "southwest" else 0,
    }
    feature_names = pre["feature_names"]
    X = pd.DataFrame([[linha[c] for c in feature_names]], columns=feature_names).values
    X_scaled = pre["scaler"].transform(X)

    cluster = int(km.predict(X_scaled)[0])

    if cluster in clusters:
        info = clusters[cluster]
        custo_cluster = float(info["modelo"].predict(X_scaled)[0])
        nome_cluster = info["nome"]
    else:
        custo_cluster = None
        nome_cluster = None

    custo_global = float(glob["modelo"].predict(X_scaled)[0])

    return {
        "cluster": cluster,
        "modelo_cluster": nome_cluster,
        "custo_previsto_cluster_usd": custo_cluster,
        "modelo_global": glob["nome"],
        "custo_previsto_global_usd": custo_global,
    }
