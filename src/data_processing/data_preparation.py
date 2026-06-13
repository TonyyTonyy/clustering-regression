from __future__ import annotations

import os
import joblib
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

from ..config import DATA_PATH, PREPROCESS_PATH
from ..utils import info, success, error


def carregar_e_preparar():
    if not os.path.exists(DATA_PATH):
        error(f"Arquivo {DATA_PATH} nao encontrado. Rode: python download_data.py")
        raise FileNotFoundError(DATA_PATH)

    info(f"Carregando dataset: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    success(f"Dataset carregado: {df.shape[0]} linhas x {df.shape[1]} colunas")

    info("Aplicando Label Encoding em 'sex' e 'smoker'")
    le_sex = LabelEncoder()
    le_smoker = LabelEncoder()
    df["sex"] = le_sex.fit_transform(df["sex"])       
    df["smoker"] = le_smoker.fit_transform(df["smoker"]) 

    info("Aplicando One-Hot Encoding em 'region'")
    df = pd.get_dummies(df, columns=["region"], prefix="region", dtype=int)

    y = df["charges"].values
    X_df = df.drop(columns=["charges"])
    feature_names = X_df.columns.tolist()
    X = X_df.values.astype(float)

    info("Normalizando features com StandardScaler")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    joblib.dump(
        {
            "scaler": scaler,
            "le_sex": le_sex,
            "le_smoker": le_smoker,
            "feature_names": feature_names,
        },
        PREPROCESS_PATH,
    )
    success(f"Pre-processadores salvos em {PREPROCESS_PATH}")

    return df, X, X_scaled, y, feature_names
