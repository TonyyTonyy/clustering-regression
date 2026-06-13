from __future__ import annotations

import json

from ..config import RESULTADOS_PATH
from ..utils import metric, step, success


def comparar(resultados_global: dict, resultados_clusters: dict, labels) -> dict:
    step("Comparacao final")

    melhor_global = min(resultados_global.values(), key=lambda m: m["RMSE"])
    rmse_global = melhor_global["RMSE"]

    n_total = len(labels)
    rmse_pond = 0.0
    for info_c in resultados_clusters.values():
        m = info_c["metricas"][info_c["melhor"]]
        rmse_pond += (info_c["n"] / n_total) * m["RMSE"]

    melhor_abordagem = "por_cluster" if rmse_pond < rmse_global else "global"

    metric("RMSE Global (melhor modelo)", rmse_global)
    metric("RMSE Medio Ponderado por Cluster", rmse_pond)
    metric("Abordagem vencedora", melhor_abordagem.upper())

    relatorio = {
        "rmse_global": rmse_global,
        "rmse_ponderado_clusters": rmse_pond,
        "melhor_abordagem": melhor_abordagem,
        "resultados_global": resultados_global,
        "resultados_clusters": resultados_clusters,
    }
    with open(RESULTADOS_PATH, "w", encoding="utf-8") as f:
        json.dump(relatorio, f, indent=2, ensure_ascii=False)
    success(f"Relatorio salvo em {RESULTADOS_PATH}")
    return relatorio
