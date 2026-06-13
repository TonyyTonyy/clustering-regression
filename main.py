from src.config import ensure_dirs
from src.data_processing import carregar_e_preparar
from src.evaluation import comparar
from src.models import (
    aplicar_kmeans,
    escolher_k,
    interpretar_clusters,
    regressao_global,
    regressao_por_cluster,
    visualizar_clusters,
)
from src.utils import banner, success


def main() -> None:
    ensure_dirs()
    banner("Pipeline Clusterizacao + Regressao")

    # 1. Preparacao
    df, _, X_scaled, y, _ = carregar_e_preparar()

    # 2. Clusterizacao
    k = escolher_k(X_scaled)
    _, labels = aplicar_kmeans(X_scaled, k)
    visualizar_clusters(X_scaled, labels, y)
    interpretar_clusters(df, labels)

    # 3 & 4. Regressao
    res_global, _ = regressao_global(X_scaled, y)
    res_cluster = regressao_por_cluster(X_scaled, y, labels)

    # 5. Comparacao
    comparar(res_global, res_cluster, labels)

    success("Pipeline concluido. Artefatos em 'artifacts/' e graficos em 'figures/'.")


if __name__ == "__main__":
    main()
