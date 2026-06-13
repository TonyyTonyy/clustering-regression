import os
import urllib.request

from src.config import DATA_PATH, DATASET_URL, ensure_dirs
from src.utils import info, success


def main() -> None:
    ensure_dirs()
    if os.path.exists(DATA_PATH):
        success(f"Dataset ja existe em: {DATA_PATH}")
        return
    info(f"Baixando dataset de {DATASET_URL}")
    urllib.request.urlretrieve(DATASET_URL, DATA_PATH)
    success(f"Dataset salvo em: {DATA_PATH}")


if __name__ == "__main__":
    main()
