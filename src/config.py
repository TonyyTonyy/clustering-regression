import os

# Raiz do projeto = pasta pai de src/
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))

# Pastas de dados/artefatos
DATA_DIR = os.path.join(BASE_DIR, "data")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
FIGURES_DIR = os.path.join(BASE_DIR, "figures")

# Arquivos
DATA_PATH = os.path.join(DATA_DIR, "insurance.csv")
PREPROCESS_PATH = os.path.join(ARTIFACTS_DIR, "preprocess.joblib")
KMEANS_PATH = os.path.join(ARTIFACTS_DIR, "kmeans.joblib")
MODELO_GLOBAL_PATH = os.path.join(ARTIFACTS_DIR, "modelo_global.joblib")
MODELOS_CLUSTER_PATH = os.path.join(ARTIFACTS_DIR, "modelos_por_cluster.joblib")
RESULTADOS_PATH = os.path.join(ARTIFACTS_DIR, "resultados.json")
RESUMO_CLUSTERS_PATH = os.path.join(ARTIFACTS_DIR, "resumo_clusters.csv")

# Hiperparametros
RANDOM_STATE = 42
TEST_SIZE = 0.2
K_MIN = 2
K_MAX = 8

# URL de fallback do dataset
DATASET_URL = (
    "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/"
    "master/insurance.csv"
)


def ensure_dirs():
    """Garante que as pastas de saida existem."""
    for d in (DATA_DIR, ARTIFACTS_DIR, FIGURES_DIR):
        os.makedirs(d, exist_ok=True)
